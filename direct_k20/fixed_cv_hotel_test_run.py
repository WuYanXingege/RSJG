"""Run the explicitly requested HOTEL frozen test after its development failure."""

import argparse
import fcntl
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback

from bcep.contracts import require
from joint_flow_fourfold.report import public_metadata

from .common import ASSETS, DOC as ORIGINAL_DOC, ENVIRONMENT, SEEDS, SOURCE
from .common import digest, immutable, read, status, write
from .fixed_cv_student_run import RUN as DEVELOPMENT_RUN
from .fixed_k20_inputs import _open_archived_test_baseline
from .group_slot_recombination.data import dev_reference
from .interaction_run import _gpu, _load


BASE = '59735b1cba2f7344953dce99c9623a3a1240d3d5'
RUN = ASSETS / 'fixed_cv_hotel_exploratory_20261129'
DOC = ORIGINAL_DOC.parent / RUN.name
BRANCH = 'experiment/fixed-cv-hotel-exploratory-test-20261129'
SCOPE = 'hotel_exploratory_after_development_fail'
FOCUS = 'N2_8'
FOLD = 'hotel'
SHARED = dict(allocator_fraction=.18, start_free_mib=6144, yield_free_mib=3500)
SERIAL = dict(allocator_fraction=.82, start_free_mib=12500, yield_free_mib=0)
OOM, YIELD = 76, 75
SOURCES = (
    'direct_k20/fixed_cv_hotel_test_run.py', 'direct_k20/fixed_cv_student_eval.py',
    'direct_k20/fixed_cv_student.py', 'direct_k20/model.py', 'direct_k20/fixed_k20_center.py',
    'direct_k20/fixed_k20_inputs.py', 'ebjd/metrics.py', 'ebjd/sampling.py',
)


def _sources():
    return {name: digest(SOURCE/name) for name in SOURCES}


def _copy(source, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        temp = dest.with_suffix(dest.suffix+'.tmp')
        temp.write_bytes(source.read_bytes())
        temp.replace(dest)
    require(digest(dest)==digest(source), 'the archived development artifact changed')


def _prepare():
    from .fixed_cv_student_eval import freeze_test

    archived = ORIGINAL_DOC.parent/'fixed_cv_student_20261129'/'progress_20261129_1505'
    source_dev = DEVELOPMENT_RUN/'dev'/FOLD
    dev = read(source_dev/'SCORE_RECEIPT.json')
    train_path = DEVELOPMENT_RUN/FOLD/'TRAINING_COMPLETE.json'
    trained = read(train_path)
    old_config = DEVELOPMENT_RUN/'RUN_CONFIG.json'
    old_sha = digest(old_config)
    prior = dev['protocol']['identity']
    require(public_metadata(dev)==read(archived/'dev'/FOLD/'SCORE_RECEIPT.json')
            and not dev['decision']['passed'] and dev['protocol']['config_sha256']==old_sha
            and trained['fold']==FOLD and trained['completed_epochs']==12
            and digest(trained['final_checkpoint'])==trained['final_sha256']==prior['final_sha256']
            and read(archived/'HOTEL_TOP5.json')['entries'][0]['sha256']==trained['final_sha256'],
            'HOTEL frozen checkpoint or original development result differs from the archive')
    check_files = ('PREDICTIONS_FROZEN.json', 'EXPORT_CONFIG.json', 'SCORE_RECEIPT.json', *dev['output_sha256'])
    for name in check_files:
        _copy(source_dev/name, RUN/'dev'/FOLD/name)
    _copy(old_config, RUN/'DEV_RUN_CONFIG.json')
    _copy(train_path, RUN/FOLD/'TRAINING_COMPLETE.json')
    config_path = RUN/'RUN_CONFIG.json'
    config = dict(base_commit=BASE, fold=FOLD, test_scope=SCOPE, original_development_passed=False,
                  original_development_config_sha256=old_sha,
                  development_score_sha256=digest(source_dev/'SCORE_RECEIPT.json'),
                  final_sha256=trained['final_sha256'], final_epoch=12, S0_sha256=prior['S0_sha256'], S0_epoch=24,
                  j_drop=7, seeds=list(SEEDS), K=20, frames=12, ddim_steps=20, eta=0., source_sha256=_sources(),
                  additional_training_updates=0, windows_per_seed=445, agents_per_seed=1197,
                  focus=FOCUS, focus_windows_per_seed=301, focus_agents_per_seed=1053,
                  resource=dict(companion=SHARED, serial_fallback=SERIAL, original_training_uninterrupted=True),
                  command='python -m direct_k20.fixed_cv_hotel_test_run')
    immutable(config_path, config)
    identity = prior | dict(phase='test', config_sha256=digest(config_path), test_scope=SCOPE)
    freeze = freeze_test(RUN,FOLD,identity)
    return config, identity, freeze


def _baseline(identity):
    require((RUN/'test'/FOLD/'FROZEN_TEST.json').is_file(), 'heldout must be frozen first')
    dev = dev_reference(FOLD, RUN)
    return _open_archived_test_baseline(FOLD,dev,identity,RUN)


def _worker(shared):
    import torch
    from bcep_v2.runtime import configure_cuda
    from .fixed_cv_student import FixedCVStudent
    from .fixed_cv_student_eval import export_fold

    config, identity, _ = _prepare()
    require(config['source_sha256']==_sources(), 'additional inference sources changed')
    resources = SHARED if shared else SERIAL
    torch.set_num_threads(2)
    configure_cuda()
    torch.cuda.set_per_process_memory_fraction(resources['allocator_fraction'])
    device = torch.device('cuda:0')
    parent = os.getppid()
    interrupted = False
    checked = time.monotonic()

    def stop(_signal, _frame):
        nonlocal interrupted
        interrupted = True

    def should_yield():
        nonlocal checked
        if interrupted or os.getppid()!=parent:
            return True
        if shared and time.monotonic()-checked >= 30:
            checked = time.monotonic()
            return _gpu()['free_mib'] < resources['yield_free_mib']
        return False

    signal.signal(signal.SIGUSR1, stop)
    signal.signal(signal.SIGTERM, stop)
    directory = RUN/'test'/FOLD
    try:
        ref = _baseline(identity)
        absent = ref.missing_pairs()
        replay = ref.repair(absent)
        immutable(directory/'S0_REPLAY.json', replay | dict(reused_pairs=len(ref.rows)-len(absent)))
        assets, original = _load(FOLD,identity,device)
        model = FixedCVStudent(original,identity['j_drop']).to(device)
        saved = torch.load(identity['final_checkpoint'], map_location='cpu', weights_only=False)
        require(saved['completed_epoch']==12 and digest(identity['final_checkpoint'])==identity['final_sha256'],
                'the test worker must load the frozen HOTEL epoch 12 exactly')
        model.load_state_dict(saved['student'], strict=True)
        model.eval().requires_grad_(False)
        receipt = export_fold(assets,model,RUN,identity,ref,ref.read_path,should_yield=should_yield)
        if receipt is None:
            return YIELD
        immutable(directory/'EXPORT_COMPLETE.json',receipt)
    except torch.OutOfMemoryError as error:
        write(RUN/'LATEST_OOM.json', dict(shared=shared, unix=time.time(), detail=str(error)))
        traceback.print_exc()
        return OOM
    return 0


def _execute():
    done = RUN/'test'/FOLD/'EXPORT_COMPLETE.json'
    if done.is_file():
        return
    log = RUN/'hotel_test.log'
    fallback = RUN/'SERIAL_FALLBACK.json'
    for attempt in range(1,5):
        shared = not fallback.exists()
        resource = SHARED if shared else SERIAL
        lock_path = ASSETS/('auxiliary_gpu_companion.lock' if shared else 'auxiliary_gpu.lock')
        with lock_path.open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            gpu = _gpu()
            while gpu['free_mib'] < resource['start_free_mib']:
                status(RUN,'WAITING_FOR_GPU_MEMORY',share_gpu=shared,gpu=gpu)
                time.sleep(30)
                gpu = _gpu()
            command = [sys.executable,'-m','direct_k20.fixed_cv_hotel_test_run','--worker',
                       'shared' if shared else 'serial']
            with log.open('a',buffering=1) as lf:
                child = subprocess.Popen(command,cwd=SOURCE,stdout=lf,stderr=subprocess.STDOUT,
                                         pass_fds=(lock.fileno(),))
                status(RUN,'HOTEL_FROZEN_TEST_EXPORTING',pid=child.pid,share_gpu=shared,gpu=gpu,attempt=attempt)
                code = child.wait()
        if code==0:
            require(done.is_file(), 'worker stopped without a prediction seal')
            return
        if shared and code in (OOM,YIELD):
            detail = read(RUN/'LATEST_OOM.json') if code==OOM else None
            immutable(fallback,dict(unix=time.time(),exit_code=code,oom=detail,continue_from_existing_shards=True))
        status(RUN,'RECOVERING_SAME_HOTEL_TEST',attempt=attempt,exit_code=code)
        time.sleep(10)
    raise RuntimeError('HOTEL test export failed repeatedly; see hotel_test.log')


def _archive():
    from .fixed_cv_hotel_test_report import build_report

    DOC.mkdir(parents=True,exist_ok=True)
    build_report(RUN,DOC)
    for name in ('RUN_CONFIG.json','START.json','WALL_TIME.json','SERIAL_FALLBACK.json'):
        if (RUN/name).is_file():
            write(DOC/name,public_metadata(read(RUN/name)))
    write(DOC/'ARTIFACT_SHA256.json',{str(p.relative_to(DOC)):digest(p)
          for p in sorted(DOC.rglob('*')) if p.is_file() and p.name!='ARTIFACT_SHA256.json'})
    require(subprocess.check_output(['git','branch','--show-current'],text=True).strip()==BRANCH,
            'wrong branch for HOTEL follow-up archive')
    require(not subprocess.check_output(['git','diff','--cached','--name-only'],text=True).strip(),
            'unexpected staged changes')
    subprocess.run(['git','add',str(DOC.relative_to(SOURCE))],check=True)
    subprocess.run(['git','diff','--cached','--check'],check=True)
    if subprocess.call(['git','diff','--cached','--quiet']):
        subprocess.run(['git','commit','-m','Archive HOTEL K20 five-seed exploratory frozen test'],check=True)
    subprocess.run(['git','push','-u','origin',BRANCH],check=True)
    sha = subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    remote = subprocess.check_output(['git','ls-remote','origin','refs/heads/'+BRANCH],text=True).split()[0]
    require(sha==remote,'HOTEL exploratory archive remote hash differs')
    write(RUN/'DELIVERY.json',dict(sha=sha,verified_remote_sha=remote,branch=BRANCH))
    status(RUN,'COMPLETE',sha=sha)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker',choices=('shared','serial'))
    args = parser.parse_args()
    if args.worker:
        return _worker(args.worker=='shared')
    require(all(os.environ.get(k)==v for k,v in ENVIRONMENT.items()), 'wrong launch CUDA environment')
    RUN.mkdir(parents=True,exist_ok=True)
    with (RUN/'controller.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (RUN/'DELIVERY.json').exists():
            return 0
        if not (RUN/'START.json').exists():
            immutable(RUN/'START.json',dict(unix=time.time(),pid=os.getpid()))
        from .fixed_cv_student_eval import score_fold
        config, identity, _ = _prepare()
        _execute()
        ref = _baseline(identity)
        status(RUN,'SCORING_FULLY_SEALED_HOTEL_TEST',windows=len(ref.indices),seeds=list(SEEDS))
        receipt = score_fold(RUN,identity,ref,ref.read_path)
        for group in ('all', FOCUS):
            expected = (config['windows_per_seed'], config['agents_per_seed']) if group=='all' else (
                config['focus_windows_per_seed'], config['focus_agents_per_seed'])
            row = receipt['groups'][group]
            require(expected==(row['windows'],row['agents']) and row['seeds']==5, 'test population changed')
        require(receipt['new_ddim_calls']==2225 and config['source_sha256']==_sources(),
                'fixed HOTEL test export or source identity changed')
        write(RUN/'WALL_TIME.json',dict(seconds=time.time()-read(RUN/'START.json')['unix']))
        status(RUN,'ARCHIVING_HOTEL_RESULTS')
        _archive()
    return 0


if __name__=='__main__':
    try:
        sys.exit(main())
    except Exception:
        if '--worker' not in sys.argv:
            status(RUN,'INTERRUPTED_RESUME_SAME_TEST',traceback=traceback.format_exc())
        raise
