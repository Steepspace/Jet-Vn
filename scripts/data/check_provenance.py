#!/usr/bin/env python3
"""
Run the provenance-tree checks of offline/packages/metadata in parallel over a list of ROOT files.

The files are split into groups, and each group is checked with one call of the binaries:
  - data (the directory above tree/ is a run number, .../<run>/tree/tree-*.root): one group per
    run. check_provenance only compares entries with the same cdb_timestamp (= run), so this gives
    the same answer as one chain of all files. A run with more than --chunk-size files is split.
  - data+MC overlay (.../<sample>/<run>/tree/, e.g. Jet10/72955): as data, one group per sample and
    run, split into chunks of --chunk-size files.
  - MC (the directory above tree/ is a sample name, e.g. .../MB/tree/tree-*.root): each sample is
    split into chunks of --chunk-size files.
Groups that share a timestamp (the chunks of a run or sample, the overlay samples of one run, all
MC samples) are then compared with each other by a final check_provenance on the first file of
every group (within a group all files were already found identical, so one file stands for it).

Per group:
  1. check_provenance                 all jobs used the same CDB payloads
  2. cdb-frozen-tag-check TAG         (only with --tag TAG) payloads match the global tag TAG
  3. extract-cdb-info -o group.yaml   (only with --extract) payloads as YAML; merged at the end
A group whose check ends with exit code 2 (missing file / tree / branch) is retried one file at a
time to find the bad files; the group is then checked again without them.

check_provenance also compares the payloads only carried in from the input DSTs (the CDB payloads
of the production that made the input DSTs), and has no switch for that. When it finds a
difference, extract-cdb-info (which by default lists only what the jobs used) is asked which of
the differing payloads the jobs themselves used. A difference only in payloads the jobs did not
use is reported as INPUT-ONLY: the jobs ran with the same calibrations, but the input DSTs were
made with different ones. INPUT-ONLY does not fail the check (exit code) unless --strict-input.

Opening the files is what takes the time (~0.1 s per file, little CPU), so many more workers
than cores are fine (--jobs). The CDB is queried once per tag check, limited by --cdb-jobs.

Each call of a binary costs ~0.8 s CPU of ROOT start-up, which dominates for one-file runs (e.g.
2700 per-run merged files: 7 min -> well under a minute). So runs that are a single group are
checked together, up to --batch-files files per call: check_provenance only compares entries of
the same timestamp, so a batch gives the same answer for each run. Runs named in a difference (or
any batch that cannot be attributed: bad files, mixed global tags, a timestamp that is no run of
the batch) are checked again one by one, so their results and logs are as without batching.

Output (--outdir, default: provenance/ next to the file list):
  logs/<group>.log     commands and full output of each group
  logs/cross_group.log the comparison between groups
  summary.tsv          one line per group: status, bad files, differing payloads, global tags
  bad_files.list       files that could not be read
  cdb.yaml             merged extract-cdb-info output (with --extract)
  yaml/                per-group / per-batch extract-cdb-info output (with --extract)
The output of an earlier run (these files only, nothing else in the directory) is removed first,
unless --keep-output.

Exit code: 0 everything OK, 1 something differs or files are bad.

Usage:
    python3 scripts/data/check_provenance.py /sphenix/user/anarde/sEPD-Study/f4a_bkgsub/11-26-26/tree.list
    python3 scripts/data/check_provenance.py LIST --tag ProdA_2024 --extract
    python3 scripts/data/check_provenance.py LIST --tag ProdA_2024 --extract --extract-input   # full YAML, jobs-only tag check
    python3 scripts/data/check_provenance.py LIST --runs 72401 72038 -v
    python3 scripts/data/check_provenance.py MC.list --chunk-size 200
    python3 scripts/data/check_provenance.py OVERLAY.list --runs Jet10      # one overlay sample
    python3 scripts/data/check_provenance.py LIST --dry-run      # show the grouping only
"""

import argparse
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path

from tqdm import tqdm

BINARIES = ("check_provenance", "cdb-frozen-tag-check", "extract-cdb-info")
# what the script writes into --outdir (removed at the start of a run unless --keep-output)
OUTPUTS = ("logs", "yaml", "summary.tsv", "bad_files.list", "cdb.yaml")

# check_provenance output
RE_PROV_PAYLOAD = re.compile(r"^timestamp (\d+), payload (\S+): ")
RE_PROV_TAG = re.compile(r"^\s+cdb_globaltag:(.*)$")
RE_PROV_COUNT = re.compile(r"^\s+\d+ entr(?:y|ies)\s+(.*)$")
# extract-cdb-info YAML
RE_YAML_TS = re.compile(r"^(\d+):")
RE_YAML_TYPE = re.compile(r"^  (\S.*?):(?: (.*))?$")
RE_YAML_ITEM = re.compile(r"^    - ")
# cdb-frozen-tag-check output, e.g. "MBD_PILEUP @53756 (27 entries, from input DSTs)"
RE_TAG_PAYLOAD = re.compile(r"^(\S+) @(\d+) \(")


@dataclass
class Group:
    name: str  # sample, or <sample>_<chunk>, with "/" -> "_" (log file name)
    sample: str  # directory key, e.g. 72401, Jet10/72955, MB
    run: str  # run number (last part of the key), None for MC without run directory
    files: list


@dataclass
class Result:
    group: Group
    prov_status: str = "-"  # OK / DIFFERENT / INPUT-ONLY / ERROR
    prov_payloads: list = field(default_factory=list)  # differing payloads the jobs used
    input_payloads: list = field(default_factory=list)  # differing payloads only from the input DSTs
    globaltags: str = ""
    tag_status: str = "-"
    tag_payloads: list = field(default_factory=list)
    bad_files: list = field(default_factory=list)
    yaml: str = ""
    log: list = field(default_factory=list)

    def ok(self, strict_input=False):
        return (
            not self.bad_files
            and (self.prov_status == "OK" or (self.prov_status == "INPUT-ONLY" and not strict_input))
            and self.tag_status in ("-", "OK")
            and bool(self.group.files)
        )


STATUS = {0: "OK", 1: "DIFFERENT", 2: "ERROR"}


# ---- grouping -------------------------------------------------------------------------------------


def file_dir(path):
    """
    The directory above tree/ (or the file's directory if it is not in tree/). A file named after
    its run (merged per run, e.g. .../merged/output/67597.root) counts as its own directory
    .../merged/output/67597, so it gets the run like a .../67597/tree/ directory would.
    """
    p = Path(path)
    if p.stem.isdigit():
        return str(p.parent / p.stem)
    parent = p.parent
    return str(parent.parent if parent.name == "tree" else parent)


def natural_key(s):
    """tree-1-2.root before tree-1-10.root"""
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", s)]


def make_groups(files, mode, chunk_size):
    """
    Key of a file: its directory above tree/, relative to what all files have in common, e.g.
      data      .../11-26-26/72401/tree/...                 -> 72401         (run 72401)
      overlay   .../11-27-26-overlay-72955/Jet10/72955/tree -> Jet10/72955   (run 72955)
      MC        .../11-23-26-hijing-mb/MB/tree/...          -> MB            (no run)
      per run   .../event_qa/11-26-26/merged/output/67597.root -> 67597      (run 67597)
    The run is the last part of the key if it is a number.
    run mode: one group per key, split into chunks only if it has more than chunk_size files.
    chunk mode: every key split into chunks of chunk_size.
    """
    by_dir = defaultdict(list)
    for f in files:
        by_dir[file_dir(f)].append(f)
    dirs = list(by_dir)
    common = os.path.commonpath(dirs) if len(dirs) > 1 else os.path.dirname(dirs[0])
    by_key = {os.path.relpath(d, common): fs for d, fs in by_dir.items()}

    def run_of(key):
        last = key.rsplit("/", 1)[-1]
        return last if last.isdigit() else None

    if mode == "auto":
        mode = "run" if all(run_of(k) for k in by_key) else "chunk"

    groups = []
    for key in sorted(by_key, key=natural_key):
        fs = sorted(by_key[key], key=natural_key)
        name = key.replace("/", "_")
        if mode == "run" and len(fs) <= chunk_size:
            groups.append(Group(name=name, sample=key, run=run_of(key), files=fs))
            continue
        nchunks = (len(fs) + chunk_size - 1) // chunk_size
        width = max(3, len(str(nchunks - 1)))
        for i in range(nchunks):
            groups.append(Group(name=f"{name}_{i:0{width}d}", sample=key, run=run_of(key),
                                files=fs[i * chunk_size:(i + 1) * chunk_size]))
    return mode, groups


# ---- running the binaries --------------------------------------------------------------------------


def run(cmd, timeout):
    """Run cmd, return (exit code, stdout + stderr). Exit code 2 on timeout."""
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return p.returncode, p.stdout + p.stderr
    except subprocess.TimeoutExpired:
        return 2, f"TIMEOUT after {timeout} s\n"


def cmd_text(cmd, nfiles):
    """Command for the log, with the file list shortened."""
    head = [c for c in cmd if not c.endswith(".root")]
    return " ".join(head) + f" <{nfiles} files>"


def parse_provenance(out):
    """
    Differing payloads {(timestamp, type): True if some entries do not have the type at all},
    and the cdb_globaltag summary.
    """
    payloads = {}
    tags = ""
    current = None
    for line in out.splitlines():
        if m := RE_PROV_PAYLOAD.match(line):
            current = (m.group(1), m.group(2))
            payloads[current] = False
        elif current and (m := RE_PROV_COUNT.match(line)):
            payloads[current] = payloads[current] or m.group(1).strip() == "(missing)"
        else:
            current = None
            if m := RE_PROV_TAG.match(line):
                tags = m.group(1).strip()
    return payloads, tags


def parse_yaml_counts(text):
    """extract-cdb-info YAML -> {(timestamp, type): number of urls}"""
    counts = {}
    ts = key = None
    for line in text.splitlines():
        if m := RE_YAML_TS.match(line):
            ts = m.group(1)
        elif ts and (m := RE_YAML_TYPE.match(line)):
            key = (ts, m.group(1).strip('"'))
            counts[key] = 1 if m.group(2) else 0
        elif key and RE_YAML_ITEM.match(line):
            counts[key] += 1
    return counts


def classify_differences(files, payloads, bins, args):
    """
    Split the differing payloads of check_provenance into those the jobs used and those only
    carried in from the input DSTs, using extract-cdb-info (jobs' payloads only, without -i).
    A payload counts as input-only if the jobs did not use the type at all, or used a single url
    for it and no entry lacks the type (an entry lacking a type the other jobs used would be a
    real difference). Returns (used, input_only, log lines).
    """
    if not bins["extract-cdb-info"]:
        return sorted({t for _, t in payloads}), [], ["extract-cdb-info not found: not classifying"]
    cmd = [bins["extract-cdb-info"], "-t", args.tree, *files]
    rc, out = run(cmd, args.timeout)
    log = [f"$ {cmd_text(cmd, len(files))}  (payloads the jobs used, to classify the differences)"]
    if rc != 0:
        return sorted({t for _, t in payloads}), [], log + [out]
    jobs = parse_yaml_counts(out)
    used, input_only = set(), set()
    for (ts, typ), missing in payloads.items():
        n = jobs.get((ts, typ), 0)
        if n == 0 or (n == 1 and not missing):
            input_only.add(typ)
        else:
            used.add(typ)
    input_only -= used
    log.append(f"used by the jobs: {', '.join(sorted(used)) or '-'}; only from input DSTs: {', '.join(sorted(input_only)) or '-'}")
    return sorted(used), sorted(input_only), log


def prov_status(rc, used):
    status = STATUS.get(rc, "ERROR")
    return "INPUT-ONLY" if status == "DIFFERENT" and not used else status


def parse_tag(out):
    return sorted({m.group(1) for line in out.splitlines() if (m := RE_TAG_PAYLOAD.match(line))})


def find_bad_files(files, bins, treename, timeout):
    """Files on which check_provenance alone fails with exit code 2, with the error message."""
    bad = []
    for f in files:
        rc, out = run([bins["check_provenance"], "-t", treename, f], timeout)
        if rc == 2:
            bad.append((f, out.strip().splitlines()[-1] if out.strip() else "exit code 2"))
    return bad


def check_group(group, args, bins, cdb_sem, yaml_dir):
    res = Result(group=group)
    files = list(group.files)
    verbose = ["-v"] if args.verbose else []

    # 1. same payloads in all jobs
    cmd = [bins["check_provenance"], "-t", args.tree, *verbose, *files]
    rc, out = run(cmd, args.timeout)
    res.log += [f"$ {cmd_text(cmd, len(files))}", out]
    if rc == 2:
        # find the bad files, then check again without them
        bad = find_bad_files(files, bins, args.tree, args.timeout)
        res.bad_files = [f for f, _ in bad]
        res.log += ["bad files:"] + [f"  {f}: {msg}" for f, msg in bad]
        files = [f for f in files if f not in set(res.bad_files)]
        group.files = files
        if files:
            cmd = [bins["check_provenance"], "-t", args.tree, *verbose, *files]
            rc, out = run(cmd, args.timeout)
            res.log += [f"$ {cmd_text(cmd, len(files))}  (without bad files)", out]
    if not files:
        res.prov_status = "ERROR"
        return res
    payloads, res.globaltags = parse_provenance(out)
    if rc == 1 and payloads:
        res.prov_payloads, res.input_payloads, log = classify_differences(files, payloads, bins, args)
        res.log += log
    res.prov_status = prov_status(rc, res.prov_payloads) if payloads else STATUS.get(rc, "ERROR")

    # 2. payloads against a global tag
    if args.tag:
        cmd = [bins["cdb-frozen-tag-check"], "-t", args.tree, *(["-i"] if args.tag_input else []), *verbose, args.tag, *files]
        with cdb_sem:
            rc, out = run(cmd, args.timeout)
        res.log += [f"$ {cmd_text(cmd, len(files))}", out]
        res.tag_status = STATUS.get(rc, "ERROR")
        res.tag_payloads = parse_tag(out)

    # 3. payloads as YAML
    if yaml_dir:
        ypath = yaml_dir / f"{group.name}.yaml"
        cmd = [bins["extract-cdb-info"], "-t", args.tree, *(["-i"] if args.extract_input else []), "-o", str(ypath), *files]
        rc, out = run(cmd, args.timeout)
        res.log += [f"$ {cmd_text(cmd, len(files))}", out]
        if rc == 0:
            res.yaml = str(ypath)
    return res


def make_batches(groups, batch_files, jobs):
    """
    Work items: lists of groups checked in one call. Only groups that are the only group of their
    run are batched (chunks of a run, overlay samples of one run and MC stay single, they are
    compared with each other afterwards). Batch size: enough batches to keep all workers busy,
    at most batch_files files.
    """
    per_run = Counter(g.run for g in groups if g.run)
    batchable = [g for g in groups if g.run and per_run[g.run] == 1]
    single = [[g] for g in groups if not (g.run and per_run[g.run] == 1)]
    if batch_files <= 1 or len(batchable) < 2:
        return [[g] for g in groups]
    nfiles = sum(len(g.files) for g in batchable)
    size = max(1, min(batch_files, -(-nfiles // jobs)))
    batches, current, n = [], [], 0
    for g in batchable:
        if current and n + len(g.files) > size:
            batches.append(current)
            current, n = [], 0
        current.append(g)
        n += len(g.files)
    if current:
        batches.append(current)
    return batches + single


def check_batch(batch, idx, args, bins, cdb_sem, yaml_dir, log_dir):
    """Check several runs in one call; runs that need a closer look are checked one by one."""
    if len(batch) == 1:
        return [check_group(batch[0], args, bins, cdb_sem, yaml_dir)]
    bname = f"batch_{idx:04d}"
    files = [f for g in batch for f in g.files]
    by_ts = {int(g.run): g for g in batch}
    verbose = ["-v"] if args.verbose else []
    log = [f"batch of {len(batch)} runs: {' '.join(g.name for g in batch)}"]
    redo = set()
    redo_all = None

    def attribute(timestamps, why):
        nonlocal redo_all
        for ts in timestamps:
            g = by_ts.get(int(ts))
            if g is None:
                redo_all = redo_all or f"{why} at timestamp {ts}, which is no run of the batch"
            else:
                redo.add(g.name)

    cmd = [bins["check_provenance"], "-t", args.tree, *verbose, *files]
    rc, out = run(cmd, args.timeout)
    log += [f"$ {cmd_text(cmd, len(files))}", out]
    payloads, tags = parse_provenance(out)
    if rc not in (0, 1) or (rc == 1 and not payloads):
        redo_all = f"check_provenance exit code {rc}"
    elif re.search(r"\(\d+\)", tags):
        redo_all = "several global tags"
    else:
        attribute({ts for ts, _ in payloads}, "difference")

    if args.tag and not redo_all:
        cmd = [bins["cdb-frozen-tag-check"], "-t", args.tree, *(["-i"] if args.tag_input else []), *verbose, args.tag, *files]
        with cdb_sem:
            rc_tag, out = run(cmd, args.timeout)
        log += [f"$ {cmd_text(cmd, len(files))}", out]
        tag_ts = {m.group(2) for line in out.splitlines() if (m := RE_TAG_PAYLOAD.match(line))}
        if rc_tag not in (0, 1) or (rc_tag == 1 and not tag_ts):
            redo_all = f"cdb-frozen-tag-check exit code {rc_tag}"
        else:
            attribute(tag_ts, "tag mismatch")

    if redo_all:
        redo = {g.name for g in batch}
        log.append(f"checking all runs one by one: {redo_all}")
    elif redo:
        log.append(f"checking one by one: {' '.join(sorted(redo, key=natural_key))}")
    ok_groups = [g for g in batch if g.name not in redo]

    ypath = ""
    if yaml_dir and ok_groups:
        ok_files = [f for g in ok_groups for f in g.files]
        ypath = yaml_dir / f"{bname}.yaml"
        cmd = [bins["extract-cdb-info"], "-t", args.tree, *(["-i"] if args.extract_input else []), "-o", str(ypath), *ok_files]
        rc_y, out = run(cmd, args.timeout)
        log += [f"$ {cmd_text(cmd, len(ok_files))}", out]
        ypath = str(ypath) if rc_y == 0 else ""

    (log_dir / f"{bname}.log").write_text("\n".join(log))
    results = []
    for g in batch:
        if g.name in redo:
            results.append(check_group(g, args, bins, cdb_sem, yaml_dir))
        else:
            results.append(Result(group=g, prov_status="OK", globaltags=tags, tag_status="OK" if args.tag else "-",
                                  yaml=ypath, log=[f"OK, checked together with {len(batch) - 1} other runs: logs/{bname}.log"]))
    return results


def cross_group_check(results, args, bins, outdir):
    """
    Compare groups that share a timestamp with each other, through the first good file of every
    group (within a group all files were already found identical, so one file stands for it):
    the chunks of a run or MC sample, and the samples of one run (overlay Jet10/72955 vs
    Jet20/72955). All MC groups without a run directory are compared together (check_provenance
    still separates them by cdb_timestamp). Runs with a single group (plain data) need nothing.
    Returns {label: (status, differing payloads used by the jobs, input-only payloads, description)}.
    """
    buckets = defaultdict(list)  # label -> groups
    for r in results:
        if r.group.files and r.prov_status != "ERROR":
            buckets[f"run {r.group.run}" if r.group.run else "MC"].append(r)
    out_lines = []
    status = {}
    for label, rs in sorted(buckets.items(), key=lambda kv: natural_key(kv[0])):
        if len(rs) < 2:
            continue
        reps = [r.group.files[0] for r in rs]
        per_sample = Counter(r.group.sample for r in rs)
        desc = ", ".join(f"{s}: {n} group{'s' if n > 1 else ''}" for s, n in sorted(per_sample.items(), key=lambda kv: natural_key(kv[0])))
        cmd = [bins["check_provenance"], "-t", args.tree, "-v", *reps]
        rc, out = run(cmd, args.timeout)
        payloads, _ = parse_provenance(out)
        out_lines += [f"==== {label}: first file of each of {len(reps)} groups ({desc})",
                      f"$ {cmd_text(cmd, len(reps))}", out]
        used, input_only = [], []
        if rc == 1 and payloads:
            used, input_only, log = classify_differences(reps, payloads, bins, args)
            out_lines += log
        status[label] = (prov_status(rc, used) if payloads else STATUS.get(rc, "ERROR"), used, input_only, desc)
    if out_lines:
        (outdir / "logs" / "cross_group.log").write_text("\n".join(out_lines))
    return status


# ---- main ------------------------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("filelist", help="text file with one ROOT file per line")
    parser.add_argument("--outdir", default=None, help="output directory (default: provenance/ next to the file list)")
    parser.add_argument("--tree", default="provenance", help="name of the provenance tree")
    parser.add_argument("--group", choices=["auto", "run", "chunk"], default="auto",
                        help="auto: per run if every directory above tree/ is a number, else chunks")
    parser.add_argument("--chunk-size", type=int, default=100, help="files per group (larger runs / samples are split)")
    parser.add_argument("--runs", nargs="+", default=None, help="only these runs / samples / directory names (e.g. 72401, Jet10, Jet10/72955)")
    parser.add_argument("--skip-runs", nargs="+", default=[], help="skip these runs / samples")
    parser.add_argument("--tag", default=None, help="also check the payloads against this global tag (cdb-frozen-tag-check)")
    parser.add_argument("--tag-input", action="store_true",
                        help="with --tag: also check the payloads only carried in from the input DSTs (-i)")
    parser.add_argument("--extract", action="store_true", help="also write the payloads as YAML (extract-cdb-info) and merge them")
    parser.add_argument("--extract-input", action="store_true",
                        help="with --extract: also list the payloads only carried in from the input DSTs (-i)")
    parser.add_argument("--strict-input", action="store_true",
                        help="INPUT-ONLY differences (only in payloads from the input DSTs) fail the check too")
    parser.add_argument("--batch-files", type=int, default=200,
                        help="max files per call when checking several single-group runs together (0: no batching)")
    parser.add_argument("-j", "--jobs", type=int, default=32, help="parallel groups (file-open bound, so > cores is fine)")
    parser.add_argument("--cdb-jobs", type=int, default=8, help="max parallel CDB queries for --tag")
    parser.add_argument("--timeout", type=int, default=1800, help="timeout per binary call [s]")
    parser.add_argument("-v", "--verbose", action="store_true", help="pass -v: list the entries with the odd payloads")
    parser.add_argument("--bindir", default=None, help="directory of the binaries (default: $OFFLINE_MAIN/bin, then PATH)")
    parser.add_argument("--dry-run", action="store_true", help="only show the grouping")
    parser.add_argument("--no-progress", action="store_true", help="no progress bar")
    parser.add_argument("--keep-output", action="store_true",
                        help="do not remove the output of an earlier run (logs/, yaml/, summary.tsv, ...) first")
    parser.add_argument("--no-probe", action="store_true",
                        help="do not stop when the first file has no readable provenance tree")
    args = parser.parse_args()

    # binaries
    bins = {}
    bindir = args.bindir or (os.path.join(os.environ["OFFLINE_MAIN"], "bin") if "OFFLINE_MAIN" in os.environ else None)
    for b in BINARIES:
        cand = os.path.join(bindir, b) if bindir else None
        bins[b] = cand if cand and os.access(cand, os.X_OK) else shutil.which(b)
    needed = ["check_provenance"] + (["cdb-frozen-tag-check"] if args.tag else []) + (["extract-cdb-info"] if args.extract else [])
    missing = [b for b in needed if not bins[b]]
    if missing:
        sys.exit(f"cannot find {', '.join(missing)} (set up the sPHENIX environment or use --bindir)")
    if not bins["extract-cdb-info"]:
        print("warning: extract-cdb-info not found, differences cannot be classified as INPUT-ONLY")

    # files and groups
    listpath = Path(args.filelist)
    files = [line.strip() for line in listpath.read_text().splitlines() if line.strip() and not line.startswith("#")]
    if not files:
        sys.exit(f"no files in {listpath}")
    mode, groups = make_groups(files, args.group, args.chunk_size)
    def matches(g, names):
        # a run number, a full key (Jet10/72955) or any part of it (Jet10)
        return g.sample in names or any(part in names for part in g.sample.split("/"))

    if args.runs:
        groups = [g for g in groups if matches(g, set(args.runs))]
    groups = [g for g in groups if not matches(g, set(args.skip_runs))]
    if not groups:
        sys.exit("no groups left after --runs / --skip-runs")
    nfiles = sum(len(g.files) for g in groups)
    sizes = [len(g.files) for g in groups]
    nsamples = len({g.sample for g in groups})
    nruns = len({g.run for g in groups if g.run})
    print(f"{nfiles} files, {len(groups)} groups ({mode} mode, {nsamples} directories, {nruns} runs), "
          f"{min(sizes)}-{max(sizes)} files per group")

    batches = make_batches(groups, args.batch_files, args.jobs)
    nbatched = sum(len(b) for b in batches if len(b) > 1)
    if nbatched:
        print(f"{nbatched} runs checked together in {sum(len(b) > 1 for b in batches)} batches, {len(batches)} calls in all")

    if args.dry_run:
        for g in groups:
            print(f"  {g.name:>20}  {len(g.files):5d} files  {g.files[0]}")
        return 0

    # quick probe: productions made before the provenance tree was written have none at all, which
    # would otherwise mean retrying every file one by one
    probe = groups[0].files[0]
    rc, out = run([bins["check_provenance"], "-t", args.tree, probe], args.timeout)
    if rc == 2 and not args.no_probe:
        sys.exit(f"first file failed, stopping (use --no-probe to check all anyway):\n  {probe}\n{out.rstrip()}")

    outdir = Path(args.outdir) if args.outdir else listpath.resolve().parent / "provenance"
    # remove the output of an earlier run, so logs / YAML of other settings do not pile up; only
    # what this script writes, nothing else that may be in outdir
    if not args.keep_output:
        cleared = [p for p in (outdir / n for n in OUTPUTS) if p.exists()]
        for p in cleared:
            shutil.rmtree(p) if p.is_dir() else p.unlink()
        if cleared:
            print(f"cleared earlier output in {outdir}/: {' '.join(p.name for p in cleared)}")
    (outdir / "logs").mkdir(parents=True, exist_ok=True)
    yaml_dir = None
    if args.extract:
        yaml_dir = outdir / "yaml"
        yaml_dir.mkdir(exist_ok=True)
    print(f"output in {outdir}/")

    # run
    cdb_sem = threading.Semaphore(args.cdb_jobs)
    results = []
    t0 = time.time()
    nfailed = 0
    # bar counted in files (groups differ in size); tqdm.write prints without garbling the bar
    with tqdm(total=nfiles, unit="file", unit_scale=False, disable=args.no_progress, dynamic_ncols=True,
              bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} files [{elapsed}<{remaining}, {rate_fmt}]{postfix}") as bar, \
            ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futures = {pool.submit(check_batch, b, i, args, bins, cdb_sem, yaml_dir, outdir / "logs"):
                   sum(len(g.files) for g in b) for i, b in enumerate(batches)}
        for fut in as_completed(futures):
            for r in fut.result():
                results.append(r)
                (outdir / "logs" / f"{r.group.name}.log").write_text("\n".join(r.log))
                if not r.ok(args.strict_input):
                    nfailed += 1
                    bar.set_postfix_str(f"{nfailed} groups with problems", refresh=False)
                    tqdm.write(f"  {r.group.name}: provenance {r.prov_status}, tag {r.tag_status}, "
                               f"{len(r.bad_files)} bad files  -> logs/{r.group.name}.log")
            bar.update(futures[fut])

    order = {g.name: i for i, g in enumerate(groups)}
    results.sort(key=lambda r: order[r.group.name])

    # groups sharing a timestamp: chunks, overlay samples of one run
    cross = cross_group_check(results, args, bins, outdir)

    # merged YAML
    if args.extract:
        ymls = [r.yaml for r in results if r.yaml]
        if ymls:
            rc, out = run([bins["extract-cdb-info"], "-o", str(outdir / "cdb.yaml"), *ymls], args.timeout)
            if rc != 0:
                print(f"merging YAML failed:\n{out}")

    # summary.tsv and bad_files.list
    with open(outdir / "summary.tsv", "w") as f:
        f.write("group\tsample\tnfiles\tnbad\tprovenance\tprov_payloads\tinput_only_payloads\ttag\ttag_payloads\tglobaltags\n")
        for r in results:
            f.write("\t".join([
                r.group.name, r.group.sample, str(len(r.group.files)), str(len(r.bad_files)),
                r.prov_status, ",".join(r.prov_payloads) or "-", ",".join(r.input_payloads) or "-",
                r.tag_status, ",".join(r.tag_payloads) or "-", r.globaltags or "-",
            ]) + "\n")
    bad_files = [f for r in results for f in r.bad_files]
    (outdir / "bad_files.list").write_text("".join(f"{f}\n" for f in bad_files))

    # printed summary
    prov = Counter(r.prov_status for r in results)
    print(f"\n==== {len(results)} groups, {nfiles} files, {time.time() - t0:.0f} s")
    print("check_provenance:     " + ", ".join(f"{k} {v}" for k, v in sorted(prov.items())))
    if args.tag:
        tag = Counter(r.tag_status for r in results)
        print(f"{'tag ' + args.tag + ':':22s}" + ", ".join(f"{k} {v}" for k, v in sorted(tag.items())))
    print(f"bad files:            {len(bad_files)}" + (f"  -> {outdir}/bad_files.list" if bad_files else ""))

    gt = Counter()
    for r in results:
        # "tagA" or "tagA (3) tagB (2)": count groups per tag
        for t in re.sub(r"\(\d+\)", "", r.globaltags).split():
            gt[t] += 1
    print("cdb_globaltag:        " + ", ".join(f"{t} ({n} groups)" for t, n in gt.most_common()))

    for label, attr in (("differing payloads (used by the jobs)", "prov_payloads"),
                        ("differing payloads (only from input DSTs)", "input_payloads"),
                        (f"payloads not matching {args.tag}", "tag_payloads")):
        cnt = Counter(p for r in results for p in getattr(r, attr))
        if cnt:
            print(f"{label}:")
            for p, n in cnt.most_common():
                print(f"  {p:40s} in {n} groups")

    cross_bad = False
    for label, (st, used, input_only, what) in cross.items():
        detail = "; ".join(x for x in (", ".join(used), (f"input only: {', '.join(input_only)}" if input_only else "")) if x)
        print(f"groups of {label} vs each other: {st} ({what})" + (f": {detail}" if detail else "")
              + ("  -> logs/cross_group.log" if st != "OK" else ""))
        cross_bad = cross_bad or not (st == "OK" or (st == "INPUT-ONLY" and not args.strict_input))

    if args.extract and (outdir / "cdb.yaml").exists():
        print(f"payloads:             {outdir}/cdb.yaml")
    print(f"per group:            {outdir}/summary.tsv")

    all_ok = all(r.ok(args.strict_input) for r in results) and not cross_bad
    print("OK" if all_ok else "PROBLEMS FOUND")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
