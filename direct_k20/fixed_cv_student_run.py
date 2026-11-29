"""Run one resumable K20 CV-slot fine-tuning experiment per admitted fold."""

import argparse
import fcntl
from hashlib import sha256
import os
import signal
import subprocess
import sys
import time
import traceback

from bcep.contracts import require
from joint_flow_fourfold.report import public_metadata

from .common import ASSETS, DOC as ORIGINAL_DOC, ENVIRONMENT, SEEDS, SOURCE
from .common import digest, immutable, read, status, write
from .fixed_k20_inputs import fixed_inputs, _open_archived_test_baseline
from .group_slot_recombination import data as regroup
from .interaction_run import _gpu, _load


BASE = '88f99b3dc2212b5cb5aeeb0e379f7e157fbe227e'
RUN = ASSETS / 'fixed_cv_student_20261129'
DOC = ORIGINAL_DOC.parent / RUN.name
BRANCH = 'experiment/fixed-cv-trainable19-20261129'
SLOTS = {'hotel': 7, 'univ': 3}
FOCUS = {'hotel': 'N2_8', 'univ': 'N9plus'}
MAIN_BASELINE = {'hotel': 'native S24', 'univ': 'fixed 19+1 from S16'}
RESOURCE = dict(allocator_fraction=.82, free_mib=12500, one_GPU_worker=True)
YIELD, OOM = 75, 76
SOURCE_FILES = (
    'direct_k20/fixed_cv_student.py', 'direct_k20/fixed_cv_student_train.py',
    'direct_k20/fixed_cv_student_run.py', 'direct_k20/fixed_cv_student_eval.py',
    'direct_k20/model.py', 'direct_k20/train.py', 'direct_k20/interaction_train.py',
    'direct_k20/fixed_k20_center.py', 'direct_k20/fixed_k20_inputs.py', 'ebjd/metrics.py', 'ebjd/sampling.py',
)


def _sources():
    return {name: digest(SOURCE/name) for name in SOURCE_FILES}


def _verify_sources(config):
    repair = RUN/'CONTROLLER_RECOVERY.json'
    expected = config['source_sha256']
    if repair.exists():
        recovery = read(repair)
        require(recovery['config_sha256']==digest(RUN/'RUN_CONFIG.json'), 'initial configuration changed')
        expected = recovery['source_sha256']
    require(expected==_sources(), 'experiment sources changed')


def _record_controller_recovery(config):
    path = RUN/'CONTROLLER_RECOVERY.json'
    if path.exists():
        return
    require("multiple values for keyword argument 'unix'" in (RUN/'controller.log').read_text()
            and not any((RUN/fold/'training/checkpoints/last.pt').exists() for fold in SLOTS),
            'controller startup recovery must precede training')
    runner = 'direct_k20/fixed_cv_student_run.py'
    original = config['source_sha256']
    current = _sources()
    diff = {name for name in original if original[name] != current[name]}
    blob = subprocess.check_output(['git','show',f"{config['implementation_commit']}:{runner}"])
    require(diff == {runner} and sha256(blob).hexdigest()==original[runner],
            'controller startup recovery only permits the recorded runner repair')
    immutable(path, dict(config_sha256=digest(RUN/'RUN_CONFIG.json'), source_sha256=current,
                         repair_commit=subprocess.check_output(['git','rev-parse','HEAD'], text=True).strip(),
                         reason='remove duplicated unix from worker status details', parameter_updates=0))


def _train_cache(ref):
    cached = regroup.open_training_cache(ref)
    published = regroup.DOC / ref.fold / 'TRAIN_CACHE_RECEIPT.json'
    require(read(published)['sha256'] == cached.identity['cache_sha256'],
            'train endpoint cache does not match the archived receipt')
    require(cached.indices == tuple(ref.split['train_indices'])
            and cached.identity['S0_sha256'] == ref.identity['S0_sha256'],
            'train endpoint cache does not match the original train member set or weights')
    return cached


def prepare():
    from .fixed_cv_student_train import RECIPE

    inputs, refs, dev = fixed_inputs()
    for fold, fixed in inputs.items():
        cache = _train_cache(refs[fold])
        fixed.update(j_drop=SLOTS[fold], focus=FOCUS[fold], main_baseline=MAIN_BASELINE[fold],
                     train_endpoint_cache=cache.identity, dev_path_cache=dev[fold].identity)
    path = RUN/'RUN_CONFIG.json'
    old = read(path) if path.exists() else None
    commit = old['implementation_commit'] if old else subprocess.check_output(
        ['git', 'rev-parse', 'HEAD'], text=True).strip()
    config = dict(
        base_commit=BASE, implementation_commit=commit, source_sha256=old['source_sha256'] if old else _sources(),
        inputs=inputs, folds=list(SLOTS), training=RECIPE, K=20, frames=12, observed_frames=8, dt=.4,
        development_seed=2035, test_seeds=list(SEEDS), only_candidate_epoch=12, precision='FP32',
        ddim_steps=20, proposal_eta=0., complete_native_endpoints_computed=20, native_bridge_slots=20,
        trainable=['19 retained queries', 'personal', 'edge', 'latent'],
        frozen=['CV query buffer', 'spatial encoder', 'Flow', 'CandidateHead', 'DDIM bridge'],
        training_retention='all completed epochs plus last; only epoch 12 is eligible for development scoring',
        development_gate=dict(tolerance_m=1e-6, strictly_lower=['all/JFDE','focus/JFDE','all/minFDE'],
                              maximum_increase=['all/JADE','focus/JADE','all/minADE','focus/minADE','focus/minFDE']),
        test_scope='five-seed exploratory frozen replay for each fold passing independently',
        resource=RESOURCE, environment=ENVIRONMENT, command='python -m direct_k20.fixed_cv_student_run',
    )
    immutable(path, config)
    return config, refs, dev


def _identity(fold, phase, config):
    base = config['inputs'][fold] | dict(config_sha256=digest(RUN/'RUN_CONFIG.json'), phase=phase)
    if phase=='epoch0':
        return base
    path = RUN/fold/'TRAINING_COMPLETE.json'
    result = read(path)
    require(result['completed_epochs']==12 and digest(result['final_checkpoint'])==result['final_sha256'],
            'final evaluation requires the complete epoch 12 checkpoint')
    return base | dict(final_checkpoint=result['final_checkpoint'], final_epoch=12,
                      final_sha256=result['final_sha256'], training_receipt_sha256=digest(path))


def _development_base(dev, fold):
    cache = dev[fold]
    cache.output = RUN/fold/'recovered_dev_S0'

    def read_base(index, seed):
        require(seed == 2035, 'development only uses seed 2035')
        return cache.read_path(index)

    return cache, read_base


def _test_base(fold, ref, identity):
    path = RUN/'test'/fold/'FROZEN_TEST.json'
    require(path.is_file(), 'heldout baseline may only open after an independent frozen test decision')
    decision = read(RUN/'dev'/fold/'SCORE_RECEIPT.json')['decision']
    require(decision['passed'], 'heldout blocked for the failed development fold')
    base = _open_archived_test_baseline(fold, ref, identity, RUN/fold)
    return base, base.read_path


def _done(fold, stage):
    if stage == 'train':
        return RUN/fold/'TRAINING_COMPLETE.json'
    filename = 'REPLAY.json' if stage == 'epoch0' else 'EXPORT_COMPLETE.json'
    return RUN/stage/fold/filename


def _worker(fold, stage):
    import torch
    from bcep_v2.runtime import configure_cuda
    from .fixed_cv_student import FixedCVStudent

    config, refs, dev = prepare()
    _verify_sources(config)
    device = torch.device('cuda:0')
    torch.set_num_threads(2)
    configure_cuda()
    torch.cuda.set_per_process_memory_fraction(RESOURCE['allocator_fraction'])
    parent = os.getppid()
    interrupted = False

    def stop(_signal, _frame):
        nonlocal interrupted
        interrupted = True

    def should_yield():
        return interrupted or os.getppid()!=parent

    signal.signal(signal.SIGUSR1, stop)
    signal.signal(signal.SIGTERM, stop)
    folder = RUN/fold
    original = config['inputs'][fold]
    try:
        # Load the same upstream and strict native S0 state for all stages.
        assets, native = _load(fold, original, device)
        student = FixedCVStudent(native, original['j_drop']).to(device)
        if stage == 'train':
            from .fixed_cv_student_train import train

            cache = _train_cache(refs[fold])
            marker = folder/'DDIM_MEMORY_RECOVERY.json'
            chunk = read(marker)['slot_chunk'] if marker.exists() else 0
            result = train(assets, student, cache, folder/'training',
                           original | dict(config_sha256=digest(RUN/'RUN_CONFIG.json')),
                           device=device, slot_chunk=chunk, dense_agents=24, should_yield=should_yield)
        else:
            from .fixed_cv_student_eval import export_fold, verify_epoch0

            identity = _identity(fold, stage, config)
            ref = refs[fold]
            if stage == 'test':
                ref, read_base = _test_base(fold, ref, identity)
                absent = ref.missing_pairs()
                replay = ref.repair(absent)
                immutable(RUN/stage/fold/'S0_REPLAY.json', replay)
            else:
                cache, read_base = _development_base(dev, fold)
                replay = cache.repair_if_needed(device)
                immutable(folder/'S0_DEV_REPLAY.json', replay)
            if stage == 'epoch0':
                result = verify_epoch0(assets, student.eval().requires_grad_(False), RUN,
                                       identity, ref, read_base, should_yield=should_yield)
            else:
                saved = torch.load(identity['final_checkpoint'], map_location='cpu', weights_only=False)
                require(saved['completed_epoch']==12, 'only the final complete epoch can predict')
                student.load_state_dict(saved['student'], strict=True)
                student.eval().requires_grad_(False)
                result = export_fold(assets, student, RUN, identity, ref, read_base, should_yield=should_yield)
        if result is None:
            return YIELD
        immutable(_done(fold,stage), result)
    except torch.OutOfMemoryError as error:
        write(folder/'GPU_OOM.json', dict(stage=stage, unix=time.time(), detail=str(error),
              peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
              peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20))
        traceback.print_exc()
        return OOM
    return 0


def _execute(fold, stage):
    done = _done(fold, stage)
    if done.exists():
        return
    (RUN/fold).mkdir(exist_ok=True)
    command = [sys.executable, '-m', 'direct_k20.fixed_cv_student_run', '--worker', fold, stage]
    with (ASSETS/'auxiliary_gpu.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            status(RUN, 'WAITING_FOR_GPU_LOCK', fold=fold, stage=stage)
            fcntl.flock(lock, fcntl.LOCK_EX)
        failures = 0
        while failures < 3:
            gpu = _gpu()
            while gpu['free_mib'] < RESOURCE['free_mib']:
                status(RUN, 'WAITING_FOR_GPU_MEMORY', fold=fold, stage=stage, gpu=gpu)
                time.sleep(30)
                gpu = _gpu()
            with (RUN/f'{fold}_{stage}.log').open('a', buffering=1) as log:
                child = subprocess.Popen(command, cwd=SOURCE, stdout=log, stderr=subprocess.STDOUT,
                                         pass_fds=(lock.fileno(),))
                record = dict(pid=child.pid, fold=fold, stage=stage, gpu=gpu, command=command, unix=time.time())
                write(RUN/'ACTIVE_CHILD.json', record)
                status(RUN, 'FIXED_CV_STUDENT_WORKER_RUNNING', **{k:v for k,v in record.items() if k!='unix'})
                code = child.wait()
            if code == 0:
                require(done.exists(), f'{fold} {stage} did not seal a completion receipt')
                return
            if code != YIELD:
                failures += 1
            if stage == 'train' and code == OOM:
                marker = RUN/fold/'DDIM_MEMORY_RECOVERY.json'
                previous = read(marker) if marker.exists() else dict(slot_chunk=0, history=[])
                smaller = {0:5, 5:2, 2:1, 1:1}[previous['slot_chunk']]
                write(marker, dict(slot_chunk=smaller, history=previous['history']+[read(RUN/fold/'GPU_OOM.json')]))
            status(RUN, 'RESUMING_SAME_RUN', fold=fold, stage=stage, failures=failures, exit_code=code)
            if failures < 3:
                time.sleep(15)
    raise RuntimeError(f'{fold} {stage} failed repeatedly, inspect {fold}_{stage}.log')


def _archive(tested):
    from .fixed_cv_student_report import build_report

    DOC.mkdir(parents=True, exist_ok=True)
    build_report(RUN, DOC)
    for fold in SLOTS:
        folder = DOC/fold
        folder.mkdir(exist_ok=True)
        source = RUN/fold
        for path in (source/'TRAINING_COMPLETE.json', source/'S0_DEV_REPLAY.json',
                     source/'DDIM_MEMORY_RECOVERY.json', source/'training'/'PREFLIGHT.json',
                     source/'training'/'EPOCH_METRICS.json', source/'training'/'checkpoints'/'TOP5.json',
                     RUN/'epoch0'/fold/'REPLAY.json'):
            if path.is_file():
                write(folder/path.name, public_metadata(read(path)))
    for name in ('RUN_CONFIG.json', 'START.json', 'WALL_TIME.json', 'ALL_TEST_FOLDS_SEALED.json',
                 'CONTROLLER_RECOVERY.json'):
        if (RUN/name).is_file():
            write(DOC/name, public_metadata(read(RUN/name)))
    write(DOC/'ARTIFACT_SHA256.json', {str(path.relative_to(DOC)): digest(path)
          for path in sorted(DOC.rglob('*')) if path.is_file() and path.name!='ARTIFACT_SHA256.json'})
    require(subprocess.check_output(['git','branch','--show-current'], text=True).strip()==BRANCH,
            'archive branch differs from the experiment')
    require(not subprocess.check_output(['git','diff','--cached','--name-only'], text=True).strip(),
            'archive cannot include unrelated staged files')
    subprocess.run(['git','add',str(DOC.relative_to(SOURCE))], check=True)
    subprocess.run(['git','diff','--cached','--check'], check=True)
    if subprocess.call(['git','diff','--cached','--quiet']):
        subprocess.run(['git','commit','-m','Archive fixed CV slot HOTEL and UNIV evaluation'], check=True)
    subprocess.run(['git','push','-u','origin',BRANCH], check=True)
    sha = subprocess.check_output(['git','rev-parse','HEAD'], text=True).strip()
    remote = subprocess.check_output(['git','ls-remote','origin','refs/heads/'+BRANCH], text=True).split()[0]
    require(sha==remote, 'remote archive hash differs')
    write(RUN/'DELIVERY.json', dict(sha=sha, verified_remote_sha=remote, branch=BRANCH))
    status(RUN, 'COMPLETE', sha=sha, tested_folds=tested)


def _run(args):
    from .fixed_cv_student_eval import freeze_test, score_fold
    from .interaction_train import record_r12_metrics

    config, refs, dev = prepare()
    if args.recover_controller_status:
        _record_controller_recovery(config)
    _verify_sources(config)
    if args.prepare_only or (RUN/'DELIVERY.json').exists():
        return 0
    if not (RUN/'START.json').exists():
        immutable(RUN/'START.json', dict(unix=time.time(), pid=os.getpid(), gpu=_gpu(),
            source_commit=config['implementation_commit'], command=[sys.executable,'-m','direct_k20.fixed_cv_student_run']))
    for fold in SLOTS:
        _execute(fold, 'epoch0')
    decisions = {}
    for fold in SLOTS:
        _execute(fold, 'train')
        _execute(fold, 'dev')
        identity = _identity(fold, 'dev', config)
        _, read_base = _development_base(dev, fold)
        status(RUN, 'SCORING_DEVELOPMENT', fold=fold)
        receipt = score_fold(RUN, identity, refs[fold], read_base)
        decisions[fold] = receipt['decision']['passed']
        # The single authorized validation epoch provides the only ranked snapshot.
        record_r12_metrics(RUN/fold/'training', _final_dev_metrics(receipt))
    test_identities = {}
    for fold, passed in decisions.items():
        if passed:
            identity = _identity(fold, 'test', config)
            freeze_test(RUN, fold, identity)
            test_identities[fold] = identity
    for fold in test_identities:
        _execute(fold, 'test')
    if test_identities:
        immutable(RUN/'ALL_TEST_FOLDS_SEALED.json', dict(
            scope='complete test predictions for every independently passed fold',
            folds={fold:digest(RUN/'test'/fold/'PREDICTIONS_FROZEN.json') for fold in test_identities},
        ))
    for fold, identity in test_identities.items():
        ref, read_base = _test_base(fold, refs[fold], identity)
        status(RUN, 'SCORING_FROZEN_TEST', fold=fold)
        score_fold(RUN, identity, ref, read_base)
    tested = list(test_identities)
    _verify_sources(config)
    write(RUN/'WALL_TIME.json', dict(seconds=time.time()-read(RUN/'START.json')['unix'], tested_folds=tested))
    status(RUN, 'ARCHIVING_RESULTS', tested_folds=tested)
    _archive(tested)
    return 0


def _final_dev_metrics(receipt):
    row = receipt['groups']['all']
    return {metric: row[f'new_{metric}_m'] for metric in ('JADE','JFDE','minADE','minFDE')}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker', nargs=2, metavar=('FOLD','STAGE'))
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--recover-controller-status', action='store_true')
    args = parser.parse_args()
    if args.worker:
        fold, stage = args.worker
        require(fold in SLOTS and stage in ('epoch0','train','dev','test'), 'invalid worker scope')
        return _worker(fold,stage)
    require(all(os.environ.get(k)==v for k,v in ENVIRONMENT.items()), 'use the fixed CUDA and CPU environment')
    RUN.mkdir(parents=True, exist_ok=True)
    with (RUN/'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        return _run(args)


if __name__ == '__main__':
    try:
        sys.exit(main())
    except Exception:
        if '--worker' not in sys.argv:
            status(RUN, 'INTERRUPTED_RESUME_SAME_RUN', traceback=traceback.format_exc())
        raise
