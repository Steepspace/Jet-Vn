import math
import sys
from pathlib import Path
from condor_utils.core.manager import CondorJobManager
from condor_utils.core.helpers import chunk_list, parse_calib_list
from condor_utils.cli import get_common_parser, add_build_args

# centrality calib payloads per run: subdirectory -> file name
CENT_CALIB_FILES = {
    'divs': 'cdb_centrality_{run}.root',
    'scales': 'cdb_centrality_scale_{run}.root',
    'vertexscales': 'cdb_centrality_vertex_scale_{run}.root',
}

def create_event_qa_jobs(args):
    manager = CondorJobManager(args, job_name="Event QA")
    manager.add_file_to_check(args.f4a_macro)
    manager.add_file_to_check(args.calo_calib_macro)
    manager.add_file_to_check(args.ep_reco_macro)
    manager.add_dir_to_check(args.src_dir)

    calib_list = Path(args.calib).resolve() if args.calib else None
    if calib_list:
        manager.add_file_to_check(calib_list)

    # centrality calib directory: divs/, scales/, vertexscales/ with per-run payloads
    cent_calib = Path(args.cent_calib).resolve() if args.cent_calib else None
    if cent_calib:
        for sub in CENT_CALIB_FILES:
            manager.add_dir_to_check(cent_calib / sub)

    manager.validate_paths()

    manager.log_initialization({
        'Calib List': calib_list if calib_list else "Not Provided (Using CDB)",
        'Centrality Calib': cent_calib if cent_calib else "Not Provided (Using CDB)",
        'Fun4All Macro': Path(args.f4a_macro).resolve(),
        'Calo Calib Macro': Path(args.calo_calib_macro).resolve(),
        'Event Plane Reco Macro': Path(args.ep_reco_macro).resolve(),
        'Source Directory': Path(args.src_dir).resolve(),
        'DST Per Job': args.dst_per_job
    })

    files_dir = manager.prepare_directories()
    extra_files = [args.f4a_macro, args.calo_calib_macro, args.ep_reco_macro]
    if calib_list:
        extra_files.append(calib_list)
    manager.copy_dependencies(extra_files=extra_files, extra_dirs=[args.src_dir])

    # Q vector calibration per run ('default': CDB). Without --calib every job uses the CDB.
    calib_map = parse_calib_list(calib_list, manager.logger)
    # centrality calib per job: the directory (the worker copies the run's 3 payloads to scratch) or 'default' (CDB).
    # Every run must have all 3 payloads: no silent fallback to the CDB for some runs.
    missing_cent_runs = set()

    def cent_column(run):
        if not cent_calib:
            return 'default'
        if not all((cent_calib / sub / pattern.format(run=run)).is_file() for sub, pattern in CENT_CALIB_FILES.items()):
            missing_cent_runs.add(run)
        return str(cent_calib)

    manager.prepare_job_lists(dst_per_job=args.dst_per_job, files_dir=files_dir, calib_map=calib_map, extra_columns=cent_column)

    if missing_cent_runs:
        manager.logger.critical(f"{len(missing_cent_runs)} run(s) have no complete centrality calib in {cent_calib}: {', '.join(sorted(missing_cent_runs, key=int))}")
        sys.exit(1)

    if calib_list:
        jobs = [l for l in (manager.output_dir / 'jobs.list').read_text(encoding='utf-8').splitlines() if l.strip()]
        n_default = sum(1 for l in jobs if l.split(',')[1] == 'default')
        if n_default:
            manager.logger.warning(f"{n_default} of {len(jobs)} job(s) have no Q vector calib entry for their run, using the CDB")

    arguments = f"{manager.output_dir / Path(args.f4a_macro).name} $(input_dst) $(input_calib) test-$(ClusterId)-$(Process).root {args.events} {args.dbtag} {manager.output_dir}/output $(cent_calib)"
    manager.write_submit_file(arguments=arguments)
    manager.finalize_submission(queue_arg="input_dst,input_calib,cent_calib from jobs.list")


def create_sepd_qa_jobs(args):
    manager = CondorJobManager(args, job_name="sEPD QA")
    manager.add_file_to_check(args.sepd_macro)
    manager.add_file_to_check(args.sepd_bin)
    if args.calo_mbd_file:
        manager.add_file_to_check(args.calo_mbd_file)
    manager.validate_paths()

    files_per_job = args.files_per_job

    init_info = {
        'Files Per Job': files_per_job,
        'Events': args.events if args.events else "All",
        'Verbosity': args.verbosity,
        'sEPD QA Macro': Path(args.sepd_macro).resolve(),
        'sEPD QA Bin': Path(args.sepd_bin).resolve(),
    }
    if args.calo_mbd_file:
        init_info['Calo-MBD File'] = Path(args.calo_mbd_file).resolve()
        init_info['Sigma Cut'] = args.sigma_cut

    manager.log_initialization(init_info)

    files_dir = manager.prepare_directories()
    extra_files = [args.sepd_macro, args.sepd_bin]
    if args.calo_mbd_file:
        extra_files.append(args.calo_mbd_file)
    manager.copy_dependencies(extra_files=extra_files)

    run_trees = {}
    input_lines = manager.input_list.read_text(encoding='utf-8').splitlines()

    for line in input_lines:
        line = line.strip()
        if not line:
            continue
        tree_path = Path(line)
        if tree_path.parent.name == "tree":
            run_id = tree_path.parent.parent.name
        else:
            run_id = tree_path.parent.name
        if run_id not in run_trees:
            run_trees[run_id] = []
        run_trees[run_id].append(str(tree_path))

    jobs_list_file = manager.output_dir / 'jobs.list'
    jobs_list_file.unlink(missing_ok=True)
    total_jobs = 0

    with open(jobs_list_file, mode='w', encoding='utf-8') as f_jobs:
        for run_id, trees in run_trees.items():
            for i, chunk in enumerate(chunk_list(trees, files_per_job)):
                chunk_file = files_dir / f'{run_id}_part_{i}.list'
                chunk_file.write_text("\n".join(chunk) + "\n", encoding='utf-8')
                f_jobs.write(f"{chunk_file}\n")
                total_jobs += 1

    manager.logger.info(f"Total jobs prepared: {total_jobs}")

    calo_mbd_arg = f" {manager.output_dir / Path(args.calo_mbd_file).name} {args.sigma_cut}" if args.calo_mbd_file else ""
    arguments = f"{manager.output_dir / Path(args.sepd_bin).name} $(input_tree_list) {args.events} {manager.output_dir}/output {args.verbosity}{calo_mbd_arg}"
    queue_arg = "input_tree_list from jobs.list"

    sub_file_name = f"{manager.condor_script.stem}.sub"
    manager.write_submit_file(arguments=arguments, sub_file_name=sub_file_name)
    manager.finalize_submission(queue_arg=queue_arg, sub_file_name=sub_file_name)

def setup_qa_subparsers(subparsers):
    # event_qa
    event_qa = subparsers.add_parser('event_qa', parents=[get_common_parser()], help='Create condor submission directory for Event QA.')
    add_build_args(event_qa)
    event_qa.add_argument('-f', '--f4a-macro', type=str, default='macros/fun4all/Fun4All_EventQA.C', help='Fun4All Macro.')
    event_qa.add_argument('-f5', '--calo-calib-macro', type=str, default='macros/fun4all/Calo_Calib.C', help='Calo_Calib Macro.')
    event_qa.add_argument('-f7', '--ep-reco-macro', type=str, default='macros/fun4all/EventPlane_Reco.C', help='EventPlane_Reco Macro (sEPD event plane, included by Fun4All_EventQA).')
    event_qa.add_argument('-i2_calib', '--calib', type=str, default=None, help='Q Vector Calibrations, one file per run (e.g. files/calib/sEPD-EventPlaneCalib.list). Runs without an entry use the CDB. (Optional)')
    event_qa.add_argument('--cent-calib', type=str, default=None, help='Centrality calib directory with divs/, scales/, vertexscales/ per-run payloads (e.g. /sphenix/user/anarde/sEPD-Study/centrality_calib), used instead of the CDB for MinimumBiasClassifier and CentralityReco. Every run must have all 3. (Optional)')
    event_qa.set_defaults(
        dst_per_job=5,
        memory=1,
        condor_script='scripts/workers/genFun4All_EventQA.sh',
        func=create_event_qa_jobs
    )

    # sepd_qa
    sepd_qa = subparsers.add_parser('sepd_qa', parents=[get_common_parser()], help='Create condor submission directory for sEPD QA.')
    add_build_args(sepd_qa, myinstall=False, short_flag=False)
    sepd_qa.add_argument('-f', '--sepd-macro', type=str, default='macros/analysis/sEPD-QA.C', help='sEPD-QA Macro. Default: macros/analysis/sEPD-QA.C')
    sepd_qa.add_argument('-b', '--sepd-bin', type=str, default='bin/sEPD-QA', help='sEPD-QA Bin. Default: bin/sEPD-QA')
    sepd_qa.add_argument('-p', '--files-per-job', type=int, default=100, help='Number of trees per job list. Default: 100')
    sepd_qa.add_argument('-v', '--verbosity', type=int, default=0, help='Verbosity. Default: 0')
    sepd_qa.add_argument('-c', '--calo-mbd-file', type=str, default=None, help='Optional ROOT file containing h2CaloE_MBD for sigma cut.')
    sepd_qa.add_argument('--sigma-cut', type=float, default=3.5, help='Sigma cut threshold for Calo-MBD cut. Default: 3.5')
    sepd_qa.set_defaults(
        memory=1.0,
        condor_script='scripts/workers/gensEPDQA.sh',
        func=create_sepd_qa_jobs
    )
