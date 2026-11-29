"""Run the one prescribed UNIV observation-count rule through frozen test scoring."""

import argparse
import fcntl
import hashlib
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback

import numpy as np
import torch

from bcep.contracts import require
from bcep_formal.data import FormalData
from joint_flow_fourfold.report import public_metadata, read_csv
from joint_flow_frozen_test.run import forbid_heldout_truth

from .common import ASSETS, ATOL, DOC as MAIN_DOC, ENVIRONMENT, METRICS, RTOL, SEEDS, SOURCE
from .common import digest, immutable, read, status, window_key, write
from .interaction_diagnosis.assets import read_arrays, save_npz
from .interaction_run import _gpu, _load
from .univ_density_route import CV_SLOT, DENSE, FIXED, THRESHOLD, load_router, observed_route


NAME = 'univ_density_route_20261129'
RUN = ASSETS / NAME
DOC = MAIN_DOC.parent / NAME
BRANCH = 'experiment/univ-density-route-frozen-20261129'
BASE = '65374df20e8a2efd5381fd8aafac67d64c5066fe'
OLD = '8f40189270ac40bf112422ea674486fdfb7d5e96'
HOTEL = 'e03125670815535862320e70d735689dff53ff5f'
DIRECT = '03849f58392865ccad823e4cb0b58e3ef0778132'
SCOPE = 'exploratory_univ_density_route'
SOURCES = (
    'direct_k20/univ_density_route.py', 'direct_k20/univ_density_route_run.py',
    'direct_k20/univ_density_route_inputs.py', 'direct_k20/univ_density_route_score.py',
    'direct_k20/univ_density_route_report.py',
    'direct_k20/fixed_cv_student.py', 'direct_k20/fixed_cv_student_eval.py',
    'direct_k20/fixed_k20_center.py', 'direct_k20/univ_cv_attribution_cache.py',
    'direct_k20/model.py', 'ebjd/sampling.py', 'ebjd/metrics.py',
)
COUNTS = {'dev': (622, 561, 61), 'test': (947, 40, 907)}
FREE_MIB = 12500
YIELD = 75


def _sources():
    return {name:digest(SOURCE/name) for name in SOURCES}


def _prepare():
    from .univ_density_route_inputs import prepare_development

    dev = prepare_development()
    config = dict(base_commit=BASE, old_fixed_commit=OLD, hotel_reference_commit=HOTEL,
                  direct_reference_commit=DIRECT, scope=SCOPE, original_univ_gate='FAIL',
                  threshold=THRESHOLD, j_drop=CV_SLOT, folds=['univ'], training_updates=0,
                  branches={FIXED:'observed N <= 8; S16',DENSE:'observed N >= 9; epoch 12'},
                  development_seed=2035, test_seeds=list(SEEDS),
                  metric_comparison_tolerance_m=ATOL, K=20, observation_frames=8,
                  frames=12, dt=.4, DDIM_steps=20, eta=0., precision='FP32',
                  source_sha256=_sources(), upstream=dev.identity_hashes,
                  model_checkpoints={FIXED:dev.identity['S0_sha256'],DENSE:dev.identity['final_sha256']},
                  GPU_minimum_free_mib=FREE_MIB, GPU_allocator_fraction=.82, environment=ENVIRONMENT,
                  command='python -m direct_k20.univ_density_route_run')
    immutable(RUN/'RUN_CONFIG.json',config)
    return config, dev


def _sha_array(array):
    return hashlib.sha256(array.tobytes(order='C')).hexdigest()


def _locked_path(directory, expected):
    return Path(directory)/f"seed_{expected['seed']}"/f"{expected['window']}.npz"


def _read_new(directory, expected):
    path = _locked_path(directory,expected)
    meta = read(path.with_suffix('.json'))
    require(all(meta[k]==v for k,v in expected.items())
            and meta['file_sha256']==digest(path) and meta['new_DDIM_calls']==1,
            'stored dense trajectory or fixed export identity changed')
    n = expected['n']
    arrays = read_arrays(path, {'paths':(20,n,12,2),'goals':(20,n,2)})
    np.testing.assert_allclose(arrays['paths'][..., -1, :],arrays['goals'],atol=ATOL,rtol=RTOL)
    return arrays['paths'], meta


def _hash_row(ref, index, ordinal, seed, n, source, base, paths, meta):
    return dict(window=f'window_{ordinal:04d}', n=n, seed=seed, source=source,
                member_sha256=window_key(ref.split,index),
                baseline_sha256=_sha_array(base), routed_sha256=_sha_array(paths),
                baseline_endpoint_sha256=_sha_array(base[..., -1, :]),
                routed_endpoint_sha256=_sha_array(paths[..., -1, :]),
                new_DDIM_calls=meta['new_DDIM_calls'] if meta else 0,
                source_file_sha256=meta['file_sha256'] if meta else None)


def _verify_pair(base, paths, n, source):
    require(base.shape==paths.shape==(20,n,12,2) and base.dtype==paths.dtype==np.float32
            and np.isfinite(base).all() and np.isfinite(paths).all(), 'invalid original K20 paths')
    if source == FIXED:
        require(_sha_array(base)==_sha_array(paths), 'small-window frozen prediction must exactly match S16')
    else:
        np.testing.assert_allclose(paths[CV_SLOT],base[CV_SLOT],atol=ATOL,rtol=RTOL)


def _export(phase, source_data, dev, *, get_router=None, should_yield=None):
    ref = source_data.ref
    directory = RUN/phase
    directory.mkdir(parents=True,exist_ok=True)
    config_path = directory/'EXPORT_CONFIG.json'
    protocol = dict(phase=phase, purpose=ref.purpose, seeds=list(ref.seeds),
                    config_sha256=digest(RUN/'RUN_CONFIG.json'),
                    test_freeze_sha256=digest(RUN/'FROZEN_TEST.json') if phase=='test' else None,
                    identities=dev.identity_hashes, observed_count_threshold=THRESHOLD,K=20,frames=12)
    immutable(config_path,protocol)
    export_sha = digest(config_path)
    reader = FormalData(ref.split,phase='export',verify=False)
    started = time.monotonic()
    pairs, new = [], []
    small_count = dense_count = 0
    endpoints = dict(base=True,new=True)
    router = None
    with forbid_heldout_truth():
        for ordinal,index in enumerate(ref.indices,1):
            if should_yield and should_yield():
                return None
            record = ref.split['records'][index]
            require(digest(record['path'])==record['sha256'], 'original record changed')
            observed = reader.batch([index],ref.purpose,truth=False)
            source,n = observed_route(observed)
            require(tuple(observed.agent_ids[0])==tuple(ref.split['members'][index]['agent_ids'])
                    and bool(observed.valid.all()) and not bool(observed.future.count_nonzero()),
                    'observation-only packed order changed')
            small_count += source==FIXED
            dense_count += source==DENSE
            prepared = first = None
            for seed in ref.seeds:
                base = source_data.read_base(index,seed)
                expected = dict(window=f'window_{ordinal:04d}', n=n, seed=seed,
                                source=source, export_sha256=export_sha,
                                member_sha256=window_key(ref.split,index),
                                record_sha256=record['sha256'], original_base_sha256=_sha_array(base))
                meta = None
                if source == FIXED:
                    paths = base
                elif phase == 'dev':
                    paths = dev.read_new(index,seed)
                else:
                    path = _locked_path(directory,expected)
                    side = path.with_suffix('.json')
                    if side.is_file():
                        paths,meta = _read_new(directory,expected)
                    else:
                        tick = time.monotonic()
                        if router is None:
                            router = get_router()
                        if prepared is None:
                            prepared = router.prepare(index,observed)
                            require(prepared.source==source and prepared.key==expected['member_sha256'],
                                    'deployment route or bridge noise key changed')
                        candidate, goals = router.decode(prepared,seed)
                        paths, anchors = candidate.cpu().numpy(), goals.cpu().numpy()
                        if path.is_file():
                            orphan = read_arrays(path,{'paths':paths.shape,'goals':anchors.shape})
                            require(np.array_equal(orphan['paths'],paths)
                                    and np.array_equal(orphan['goals'],anchors), 'orphaned trajectory failed replay')
                        else:
                            save_npz(path,paths=paths,goals=anchors)
                        device = router.assets.device
                        meta = expected | dict(file_sha256=digest(path), new_DDIM_calls=1,
                            inference_seconds=time.monotonic()-tick,
                            peak_GPU_allocated_mib=torch.cuda.max_memory_allocated(device)/2**20,
                            peak_GPU_reserved_mib=torch.cuda.max_memory_reserved(device)/2**20)
                        immutable(side,meta)
                        _read_new(directory,expected)
                    new.append(meta)
                _verify_pair(base,paths,n,source)
                row = _hash_row(ref,index,ordinal,seed,n,source,base,paths,meta)
                pairs.append(row)
                if first is None:
                    first = row
                endpoints['base'] &= row['baseline_endpoint_sha256']==first['baseline_endpoint_sha256']
                endpoints['new'] &= row['routed_endpoint_sha256']==first['routed_endpoint_sha256']
            if ordinal%25==0 or ordinal==len(ref.indices):
                progress = dict(phase=phase, windows=ordinal, total=len(ref.indices),
                                pairs=len(pairs), new_DDIM_calls=len(new), seconds=time.monotonic()-started)
                write(directory/'PROGRESS.json',progress)
                print(progress,flush=True)
    require((len(ref.indices),small_count,dense_count)==COUNTS[phase]
            and len(pairs)==len(ref.indices)*len(ref.seeds)
            and len(new)==(dense_count*len(ref.seeds) if phase=='test' else 0),
            'prediction seal does not cover the fixed cohort or one branch per pair')
    core = dict(protocol=protocol, config_sha256=protocol['config_sha256'], phase=phase,
                windows=len(ref.indices), routed_pairs=len(pairs), rows=pairs,
                small_windows=small_count,dense_windows=dense_count, endpoint_bitwise_equal=endpoints,
                truth_reads=0, training_updates=0, new_DDIM_calls=len(new),
                inference_seconds=math.fsum(m['inference_seconds'] for m in new),
                peak_GPU_allocated_mib=max((m['peak_GPU_allocated_mib'] for m in new),default=0.),
                peak_GPU_reserved_mib=max((m['peak_GPU_reserved_mib'] for m in new),default=0.))
    path = directory/'PREDICTIONS_FROZEN.json'
    if path.exists():
        result = read(path)
        require(all(result[k]==v for k,v in core.items()), 'original sealed rows changed')
    else:
        result = core | dict(seal_unix=time.time(),export_seconds=time.monotonic()-started)
        immutable(path,result)
    return result


def _pair_reader(phase, source_data, dev, seal):
    ref = source_data.ref
    directory = RUN/phase
    export_sha = digest(directory/'EXPORT_CONFIG.json')
    pairs = {(index,seed):(ordinal,seal['rows'][(ordinal-1)*len(ref.seeds)+offset])
             for ordinal,index in enumerate(ref.indices,1) for offset,seed in enumerate(ref.seeds)}

    def read_pair(index, seed):
        ordinal, row = pairs[index,seed]
        base = source_data.read_base(index,seed)
        source,n = row['source'],row['n']
        meta = None
        if source == FIXED:
            paths = base
        elif phase == 'dev':
            paths = dev.read_new(index,seed)
        else:
            expected = {key:row[key] for key in ('window','n','seed','source','member_sha256')}
            expected.update(export_sha256=export_sha,record_sha256=ref.split['records'][index]['sha256'],
                            original_base_sha256=_sha_array(base))
            paths,meta = _read_new(directory,expected)
        _verify_pair(base,paths,n,source)
        require(row==_hash_row(ref,index,ordinal,seed,n,source,base,paths,meta), 'prediction differs from seal')
        return base,paths,row

    return read_pair


def _check_dev(receipt, dev):
    prior = dev.prior['groups']
    ratios = dict(JADE=61/622,JFDE=61/622,minADE=601/2800,minFDE=601/2800)
    comparisons = {}
    for metric,weight in ratios.items():
        row = receipt['groups']['all']
        native = row[f'delta_{metric}_cm']/100
        dense = prior['N9plus']
        algebra = (dense[f'new_{metric}_m']-dense[f'fixed19plus1_{metric}_m'])*weight
        require(abs(row[f'base_{metric}_m']-prior['all'][f'fixed19plus1_{metric}_m'])<=ATOL
                and abs(receipt['groups']['N9plus'][f'new_{metric}_m']-dense[f'new_{metric}_m'])<=ATOL
                and abs(algebra-native)<=ATOL
                and receipt['groups']['Nle8'][f'delta_{metric}_cm']==0.,
                'development routing replay does not match fixed source and weighted archive')
        comparisons[metric] = dict(routed_delta_m=native, archived_algebra_m=algebra,
                                   difference_m=native-algebra, dense_weight=weight)
    check = dict(passed=True, comparisons=comparisons, prior_full_model_development_gate='FAIL',
                 selection_for_this_run='fixed rule before development replay')
    immutable(RUN/'DEV_REPLAY_CHECK.json', check)
    return check


def _freeze_test():
    check = RUN/'DEV_REPLAY_CHECK.json'
    require(read(check)['passed'], 'test requires exact reproduction of the development routing rule')
    path = RUN/'FROZEN_TEST.json'
    body = dict(dev_score_sha256=digest(RUN/'dev'/'SCORE_RECEIPT.json'),
                dev_replay_sha256=digest(check),config_sha256=digest(RUN/'RUN_CONFIG.json'),
                split_purpose='heldout_confirmation',folds=['univ'],seeds=list(SEEDS),
                threshold=THRESHOLD,j_drop=CV_SLOT,scope=SCOPE)
    if path.exists():
        require(all(read(path)[key]==value for key,value in body.items()),'frozen test scope changed')
    else:
        immutable(path,body | dict(freeze_unix=time.time()))


def _worker():
    from bcep_v2.runtime import configure_cuda
    from .univ_density_route_inputs import open_test

    config,dev = _prepare()
    test = open_test(dev,RUN)
    configure_cuda()
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(config['GPU_allocator_fraction'])
    parent, interrupted = os.getppid(), False

    def stop(_signal,_frame):
        nonlocal interrupted
        interrupted = True

    def should_yield():
        return interrupted or os.getppid()!=parent

    def get_router():
        assets,native = _load('univ',dev.identity,torch.device('cuda:0'))
        require(assets.split==test.ref.split, 'loaded encoder or bridge split differs')
        return load_router(assets,native,dev.identity,live_branches=(DENSE,))

    signal.signal(signal.SIGUSR1,stop)
    signal.signal(signal.SIGTERM,stop)
    output = _export('test',test,dev,get_router=get_router,should_yield=should_yield)
    return YIELD if output is None else 0


def _execute_test():
    if (RUN/'test'/'PREDICTIONS_FROZEN.json').exists():
        return
    with (ASSETS/'auxiliary_gpu.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        for attempt in range(1,4):
            gpu = _gpu()
            while gpu['free_mib'] < FREE_MIB:
                status(RUN,'WAITING_FOR_GPU_MEMORY',gpu=gpu)
                time.sleep(30)
                gpu = _gpu()
            args = [sys.executable,'-m','direct_k20.univ_density_route_run','--worker']
            with (RUN/'test_inference.log').open('a',buffering=1) as log:
                worker = subprocess.Popen(args,cwd=SOURCE,stdout=log,stderr=subprocess.STDOUT,
                                          pass_fds=(lock.fileno(),))
                status(RUN,'TEST_DENSE_INFERENCE',pid=worker.pid,gpu=gpu,attempt=attempt)
                code = worker.wait()
            if code==0:
                require((RUN/'test'/'PREDICTIONS_FROZEN.json').is_file(), 'incomplete test export')
                return
            status(RUN,'RECOVERING_SAME_TEST',exit_code=code,attempt=attempt)
            if attempt<3:
                time.sleep(15)
    raise RuntimeError('test inference failed repeatedly; see test_inference.log')


def _check_test(receipt):
    folder = MAIN_DOC.parent/'fixed_k20_cv_followup_20261128'/'univ_test'
    old = {(row['group'],int(row['seed'])):row for row in read_csv(folder/'PER_SEED.csv')}
    bound = 0.
    for row in read_csv(RUN/'test'/'PER_SEED.csv'):
        group = 'N2_8' if row['group']=='Nle8' else row['group']
        ref = old[group,int(row['seed'])]
        require((row['windows'],row['agents'])==(ref['windows'],ref['agents']),
                'routed test baseline uses a different membership')
        bound = max(bound,*(abs(float(row[f'base_{m}_m'])-float(ref[f'final_{m}_m'])) for m in METRICS))
    require(bound<=ATOL and all(receipt['groups']['Nle8'][f'delta_{m}_cm']==0. for m in METRICS),
            'test reference or small-window exact replay changed')
    immutable(RUN/'TEST_REPLAY_CHECK.json',dict(baseline_archived_max_abs_m=bound,small_group_exact=True))


def _publish():
    from .univ_density_route_report import build_report

    DOC.mkdir(parents=True,exist_ok=True)
    build_report(RUN,DOC)
    for name in ('RUN_CONFIG.json','START.json','WALL_TIME.json','DEV_REPLAY_CHECK.json',
                 'FROZEN_TEST.json','TEST_REPLAY_CHECK.json'):
        write(DOC/name,public_metadata(read(RUN/name)))
    write(DOC/'ARTIFACT_SHA256.json',{str(p.relative_to(DOC)):digest(p)
          for p in sorted(DOC.rglob('*')) if p.is_file() and p.name!='ARTIFACT_SHA256.json'})
    require(subprocess.check_output(['git','branch','--show-current'],text=True).strip()==BRANCH,
            'result branch differs from isolated execution')
    require(not subprocess.check_output(['git','diff','--cached','--name-only'],text=True).strip(),
            'unexpected staged files')
    subprocess.run(['git','add',str(DOC.relative_to(SOURCE))],check=True)
    subprocess.run(['git','diff','--cached','--check'],check=True)
    if subprocess.call(['git','diff','--cached','--quiet']):
        subprocess.run(['git','commit','-m','Archive UNIV frozen density rule and mixed exploratory five-fold means'],check=True)
    subprocess.run(['git','push','-u','origin',BRANCH],check=True)
    sha = subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    remote = subprocess.check_output(['git','ls-remote','origin','refs/heads/'+BRANCH],text=True).split()[0]
    require(sha==remote,'remote experiment commit differs')
    write(RUN/'DELIVERY.json',dict(sha=sha,verified_remote_sha=remote,branch=BRANCH))
    status(RUN,'COMPLETE',sha=sha)


def _run():
    from .univ_density_route_inputs import open_test
    from .univ_density_route_score import score_phase

    torch.set_num_threads(1)
    config,dev = _prepare()
    if not (RUN/'START.json').exists():
        immutable(RUN/'START.json',dict(unix=time.time(),pid=os.getpid(),
            source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
            command=[sys.executable,'-m','direct_k20.univ_density_route_run']))
    status(RUN,'DEVELOPMENT_CACHE_REPLAY')
    seal = _export('dev',dev,dev)
    receipt = score_phase(RUN,'dev',dev.ref,_pair_reader('dev',dev,dev,seal),seal)
    _check_dev(receipt,dev)
    _freeze_test()
    _execute_test()
    status(RUN,'SCORING_FULLY_SEALED_TEST')
    test = open_test(dev,RUN)
    seal = read(RUN/'test'/'PREDICTIONS_FROZEN.json')
    receipt = score_phase(RUN,'test',test.ref,_pair_reader('test',test,dev,seal),seal)
    _check_test(receipt)
    require(config['source_sha256']==_sources(),'experiment sources changed before archive')
    write(RUN/'WALL_TIME.json',dict(seconds=time.time()-read(RUN/'START.json')['unix']))
    status(RUN,'ARCHIVING_RESULTS')
    _publish()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker',action='store_true')
    args = parser.parse_args()
    if args.worker:
        return _worker()
    require(all(os.environ.get(k)==v for k,v in ENVIRONMENT.items()), 'use the locked CUDA environment')
    RUN.mkdir(parents=True,exist_ok=True)
    with (RUN/'controller.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (RUN/'DELIVERY.json').exists():
            _run()
    return 0


if __name__=='__main__':
    try:
        sys.exit(main())
    except Exception:
        if '--worker' not in sys.argv:
            status(RUN,'INTERRUPTED_RESUME_SAME_TEST',traceback=traceback.format_exc())
        raise
