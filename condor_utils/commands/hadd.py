import os
import re
import time
import shutil
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from condor_utils.core.helpers import chunk_list
from condor_utils.core.manager import CondorJobManager
from condor_utils.cli import get_common_parser, add_build_args

IO_THREADS = 16

def find_missing_files(files, logger):
    """
    The files that do not exist. Lists each parent directory once instead of a stat per file:
    on Lustre a stat waits on the OSTs (file size), a directory listing only on the MDS.
    """
    by_dir = {}
    for f in files:
        d, name = os.path.split(f)
        by_dir.setdefault(d, []).append(name)

    def missing_in(d):
        try:
            present = set(os.listdir(d))
        except OSError:
            present = set()
        return [os.path.join(d, n) for n in by_dir[d] if n not in present]

    logger.info(f"Checking {len(files)} input files in {len(by_dir)} directories...")
    missing = []
    step = max(1, len(by_dir) // 10)
    start = time.monotonic()
    with ThreadPoolExecutor(max_workers=IO_THREADS) as executor:
        futures = [executor.submit(missing_in, d) for d in by_dir]
        for n, fut in enumerate(as_completed(futures), 1):
            missing.extend(fut.result())
            if n % step == 0 or n == len(by_dir):
                logger.info(f"  checked {n}/{len(by_dir)} directories ({time.monotonic() - start:.0f} s)")
    return missing

def copy_files(pairs, logger):
    """Copies (src, dst) pairs in parallel."""
    if not pairs:
        return
    logger.info(f"Copying {len(pairs)} single-file run(s) directly to the final output...")
    with ThreadPoolExecutor(max_workers=IO_THREADS) as executor:
        for fut in as_completed([executor.submit(shutil.copy, str(s), str(d)) for s, d in pairs]):
            fut.result()

# condor user log events (first 3 characters of an event header line) -> job state
LOG_EVENT_STATE = {
    '000': 'idle',       # submitted
    '001': 'running',    # executing
    '004': 'idle',       # evicted
    '007': 'idle',       # shadow exception
    '009': 'removed',    # aborted (condor_rm)
    '010': 'suspended',
    '011': 'running',    # unsuspended
    '012': 'held',
    '013': 'idle',       # released
}

def parse_job_log(text, max_retries):
    """
    (state, hold reason) of one job from its condor user log: the state after its last event.
    A nonzero exit is retried by condor up to max_retries times, so it counts as idle until then.
    """
    state, reason, failures = 'unknown', None, 0
    lines = text.splitlines()
    for i, line in enumerate(lines):
        code = line[:3]
        if not (code.isdigit() and line[3:5] == ' ('):
            continue
        detail = lines[i + 1].strip() if i + 1 < len(lines) else ''
        if code == '005':  # terminated
            if '(return value 0)' in detail:
                state = 'done'
            else:
                failures += 1
                state = 'failed' if failures > max_retries else 'idle'
        elif code in LOG_EVENT_STATE:
            state = LOG_EVENT_STATE[code]
            if state == 'held':
                reason = detail
    return state, reason

class JobLogReader:
    """
    States of a stage's jobs from their condor user logs (<log_dir>/<prefix>*.log, one per job),
    instead of querying the schedd. A log is parsed again only when its size or mtime changed.
    """
    def __init__(self, log_dir, prefix, max_retries):
        self.log_dir = Path(log_dir)
        self.prefix = prefix
        self.max_retries = max_retries
        self.cache = {}

    def states(self):
        """(Counter of states, {log path: hold reason} of the held jobs)."""
        counts, held = Counter(), {}
        try:
            entries = [e for e in os.scandir(self.log_dir) if e.name.startswith(self.prefix) and e.name.endswith('.log')]
        except OSError:
            return counts, held
        for e in entries:
            try:
                st = e.stat()
            except OSError:
                continue
            key = (st.st_mtime_ns, st.st_size)
            cached = self.cache.get(e.path)
            if cached is None or cached[0] != key:
                with open(e.path, encoding='utf-8', errors='replace') as f:
                    cached = (key, parse_job_log(f.read(), self.max_retries))
                self.cache[e.path] = cached
            state, reason = cached[1]
            counts[state] += 1
            if state == 'held':
                held[e.path] = reason
        return counts, held

def submit_max_retries(sub_file):
    """max_retries from a submit file, 0 if it is not set."""
    m = re.search(r'^max_retries\s*=\s*(\d+)', Path(sub_file).read_text(encoding='utf-8'), re.MULTILINE)
    return int(m.group(1)) if m else 0

def format_duration(seconds):
    seconds = int(seconds)
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h}h{m:02d}m" if h else f"{m}m{s:02d}s"

def wait_for_outputs(manager, stage, out_dir, pattern, expected, n_jobs, log_prefix, sub_file, poll=30, heartbeat=300):
    """
    Waits until expected files matching pattern are in out_dir. Logs the progress, the states of
    the stage's n_jobs jobs (read from their condor user logs), the rate and an ETA when they
    change (and every heartbeat seconds). Returns False if no job is left to run (all done,
    failed or removed) with outputs still missing.
    """
    logger = manager.logger
    log_dir = manager.condor_log_dir or (manager.output_dir / 'logs')
    reader = JobLogReader(log_dir, log_prefix, submit_max_retries(sub_file))
    start = time.monotonic()
    last_line, last_log = None, 0.0
    reported_held = set()
    stalled_polls = 0
    while True:
        done = len(list(out_dir.glob(pattern)))
        elapsed = time.monotonic() - start
        if done >= expected:
            logger.info(f"{stage} complete: {done}/{expected} files in {format_duration(elapsed)}.")
            return True

        counts, held = reader.states()
        # jobs without a log yet are still to start
        counts['idle'] += max(0, n_jobs - sum(counts.values()))
        jobs = ", ".join(f"{counts[k]} {k}" for k in ('idle', 'running', 'held'))
        others = [f"{counts[k]} {k}" for k in ('suspended', 'failed', 'removed', 'unknown') if counts[k]]
        if others:
            jobs += ", " + ", ".join(others)

        line = f"{stage}: {done}/{expected} done ({100 * done / expected:.1f}%) | jobs: {jobs}"
        now = time.monotonic()
        if line != last_line or now - last_log >= heartbeat:
            eta = ""
            if done > 0 and elapsed >= 60:
                rate = done / elapsed
                eta = f" | {rate * 60:.1f}/min, ETA {format_duration((expected - done) / rate)}"
            logger.info(f"{line} | elapsed {format_duration(elapsed)}{eta}")
            last_line, last_log = line, now

        new_held = {p: r for p, r in held.items() if p not in reported_held}
        if new_held:
            path, reason = next(iter(new_held.items()))
            logger.warning(f"{len(new_held)} job(s) newly held, e.g. {Path(path).name}: {reason}")
            reported_held.update(new_held)

        # nothing left to run but outputs missing: the jobs failed. Two polls in a row, so an
        # output still being copied back is not counted as missing.
        if sum(counts[k] for k in ('idle', 'running', 'held', 'suspended', 'unknown')) == 0:
            stalled_polls += 1
            if stalled_polls >= 2:
                logger.error(f"{stage}: no job left to run but only {done}/{expected} outputs; "
                             f"see the job logs in {log_dir} and the stdout/error in {manager.output_dir}.")
                return False
        else:
            stalled_polls = 0
        time.sleep(poll)

def collect_run_files(input_path, logger):
    """
    ROOT files to merge, grouped by run: {run_name: [files]}.
    A directory holds one subdirectory per run (files in it or in its hist/).
    A list file holds one ROOT file per line; each file goes to its run directory,
    the parent directory (or the one above it for hist/), as in directory mode.
    """
    runs = {}
    if input_path.is_dir():
        for run_dir in [d for d in input_path.iterdir() if d.is_dir()]:
            root_files = list(run_dir.glob('*.root'))
            if not root_files:
                root_files = list(run_dir.glob('hist/*.root'))
            if not root_files:
                logger.warning(f"No root files found for run {run_dir.name}, skipping.")
                continue
            runs[run_dir.name] = root_files
        return runs

    lines = [l.strip() for l in input_path.read_text(encoding='utf-8').splitlines() if l.strip() and not l.startswith('#')]
    missing = find_missing_files(lines, logger)
    if missing:
        logger.critical(f"{len(missing)} file(s) in {input_path} do not exist, e.g. {missing[0]}")
        sys.exit(1)
    for line in lines:
        rfile = Path(line)
        run_dir = rfile.parent.parent if rfile.parent.name == 'hist' else rfile.parent
        runs.setdefault(run_dir.name, []).append(rfile)
    return runs

def hadd_jobs(args):
    manager = CondorJobManager(args, job_name="hadd")
    manager.add_file_to_check(args.condor_script)
    manager.validate_paths()

    input_path = Path(args.input_dir).resolve()
    if not input_path.exists():
        manager.logger.critical(f'Input: {input_path} does not exist!')
        sys.exit(1)

    files_per_job = args.hadd_max

    manager.log_initialization({
        'Input': input_path,
        'Files Per Job': files_per_job,
    })

    manager.prepare_directories()

    partial_dir = manager.output_dir / 'partial'
    for subdir in ['stdout', 'error', 'output']:
        (partial_dir / subdir).mkdir(parents=True, exist_ok=True)

    manager.copy_dependencies()

    manager.logger.info("Starting STAGE 1: Partial Merging")

    runs = collect_run_files(input_path, manager.logger)
    job_counter = 0
    stage1_jobs_list = manager.output_dir / 'jobs_stage1.list'

    manager.logger.info(f'Runs: {", ".join(f"{run} ({len(files)} files)" for run, files in runs.items())}')
    manager.logger.info(f'{len(runs)} runs, {sum(len(f) for f in runs.values())} files')

    single_copies = []
    with open(stage1_jobs_list, mode='w', encoding='utf-8') as f_list:
        for run_name, root_files in runs.items():
            if len(root_files) == 1:
                single_copies.append((root_files[0], manager.output_dir / 'output' / f"{run_name}.root"))
                continue

            chunks = list(chunk_list(root_files, files_per_job))
            for i, chunk in enumerate(chunks):
                chunk_list_filename = manager.output_dir / 'files' / f'{run_name}_part_{i}.list'
                chunk_list_filename.parent.mkdir(exist_ok=True)

                with open(chunk_list_filename, mode='w', encoding='utf-8') as f_chunk:
                    for rfile in chunk:
                        f_chunk.write(f"{rfile}\n")

                partial_output_name = f"partial-{run_name}-{i}.root"
                f_list.write(f"{chunk_list_filename},{partial_output_name},{partial_dir}/output\n")
                job_counter += 1

    arguments = "$(list_file) $(out_name) $(out_dir)"
    manager.write_submit_file(arguments=arguments, sub_file_name="stage1.sub",
                              stdout_dir="partial/stdout", error_dir="partial/error", log_prefix="stage1")

    if job_counter > 0:
        manager.logger.info(f"Submitting {job_counter} partial merge jobs...")
        manager.finalize_submission(queue_arg="list_file,out_name,out_dir from jobs_stage1.list", sub_file_name="stage1.sub", execute=True)
        # copied while the jobs run, both wait on reading the inputs
        copy_files(single_copies, manager.logger)

        if not wait_for_outputs(manager, "Stage 1", partial_dir / 'output', '*.root', job_counter,
                                n_jobs=job_counter, log_prefix='stage1-', sub_file=manager.output_dir / 'stage1.sub'):
            manager.logger.critical("Stage 1 incomplete, not starting stage 2.")
            sys.exit(1)
    else:
        copy_files(single_copies, manager.logger)
        manager.logger.info("No partial merge jobs to submit for Stage 1.")

    manager.logger.info("Starting STAGE 2: Final Merging")

    stage2_jobs_list = manager.output_dir / 'jobs_stage2.list'
    stage2_counter = 0
    moved = 0

    # one listing of the partial outputs, grouped by run (partial-<run>-<i>.root)
    partials_by_run = {}
    for pfile in (partial_dir / 'output').glob('partial-*.root'):
        run_name = pfile.name[len('partial-'):].rsplit('-', 1)[0]
        partials_by_run.setdefault(run_name, []).append(pfile)

    with open(stage2_jobs_list, mode='w', encoding='utf-8') as f_list:
        for run_name in runs:
            partial_files = partials_by_run.get(run_name, [])

            if not partial_files:
                continue

            if len(partial_files) == 1:
                src = partial_files[0]
                dst = manager.output_dir / 'output' / f"{run_name}.root"
                shutil.move(str(src), str(dst))
                moved += 1
                continue

            final_list_filename = manager.output_dir / 'files' / f'{run_name}_final.list'
            with open(final_list_filename, mode='w', encoding='utf-8') as f_final:
                for pfile in partial_files:
                    f_final.write(f"{pfile}\n")

            final_output_name = f"{run_name}.root"
            f_list.write(f"{final_list_filename},{final_output_name},{manager.output_dir}/output\n")
            stage2_counter += 1

    if moved:
        manager.logger.info(f"{moved} run(s) had 1 partial file: moved directly to the final output.")

    manager.write_submit_file(arguments=arguments, sub_file_name="stage2.sub", log_prefix="stage2")

    if stage2_counter > 0:
        manager.logger.info(f"Submitting {stage2_counter} final merge jobs...")
        manager.finalize_submission(queue_arg="list_file,out_name,out_dir from jobs_stage2.list", sub_file_name="stage2.sub", execute=True)
        manager.logger.info("All jobs submitted. Ctrl-C stops only this progress report, not the jobs.")
        if not wait_for_outputs(manager, "Stage 2", manager.output_dir / 'output', '*.root', len(runs),
                                n_jobs=stage2_counter, log_prefix='stage2-', sub_file=manager.output_dir / 'stage2.sub'):
            sys.exit(1)
    else:
        manager.logger.info("No final merge jobs to submit for Stage 2.")
    manager.logger.info(f"Merged files: {manager.output_dir / 'output'}")

def setup_hadd_subparsers(subparsers):
    hadd_parser = subparsers.add_parser('hadd', help='hadd condor jobs.')
    hadd_parser.add_argument('-i', '--input-dir', type=str, required=True, help='Directory of runs to combine output, or a list file of ROOT files (one per line, grouped by their run directory).')
    hadd_parser.add_argument('-o', '--output-dir', type=str, default='scratch/test', help='Output Directory. Default: scratch/test')
    hadd_parser.add_argument('-n', '--hadd-max', type=int, default=10, help='Hadd Max at once. Default: 10')
    hadd_parser.add_argument('-s', '--memory', type=float, default=1.0, help='Memory (units of GB). Default: 1.0 GB.')
    hadd_parser.add_argument('--retry-memory-step', type=float, default=0.5, help='Memory in GB to add if job is evicted for exceeding memory. Default: 0.5 GB. Set to 0 to disable.')
    hadd_parser.add_argument('--retry-memory-max', type=float, default=6.0, help='Ceiling / max memory in GB for automatic memory retries. Default: 6.0 GB.')
    hadd_parser.add_argument('--retry-request-memory', type=str, default=None, help='Explicit retry_request_memory setting (e.g. "1.5GB"). If None, computed as memory + retry_memory_step up to retry_memory_max.')
    hadd_parser.add_argument('--priority', type=int, default=0, help='Condor job priority, passed as condor_submit -a "priority = N" (higher runs first among your jobs). Default: 0.')
    hadd_parser.add_argument('-m', '--max-retries', type=int, default=3, help='Max Condor job retries on failure. Default: 3.')
    hadd_parser.add_argument('-l', '--condor-log-dir', type=str, default='/tmp/anarde/dump', help='Condor Log Directory.')
    hadd_parser.add_argument('-f', '--condor-script', type=str, default='scripts/workers/genHadd.sh', help='Condor Script.')
    add_build_args(hadd_parser, myinstall=False)
    hadd_parser.set_defaults(func=hadd_jobs)
