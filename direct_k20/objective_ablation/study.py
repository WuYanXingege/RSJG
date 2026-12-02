"""Train objective controls, then freeze both before native test exports."""
import csv
import os
import statistics
import time
from contextlib import contextmanager

import torch
from bcep_formal.data import FormalData
from bcep_joint.common import seed_all
from bcep_v2.runtime import configure_cuda
from direct_k20.assets import load_fold
from direct_k20.evaluate import _read_prediction, export_fold, verify_export
from direct_k20.model import Student
from direct_k20.train import train_fold
from ebjd.metrics import MetricAccumulator, hard_metric_statistics
from joint_flow_fourfold.inputs import state_hash
from joint_flow_fourfold.scoring import _window_metrics
from .common import (DOC,EARLY,FULL,GROUPS,COUNTS,METRICS,MODELS,ORIGINAL,RUN,SEEDS,cache,config,csvwrite,digest,
                     full_rows,immutable,read,reference,require,write,FOLD,in_group,OPTIONS)


def variant_identity(identity, label):
    require(label in MODELS[:2], 'unknown objective control')
    if label == 'No-distillation':
        require(identity.get('teacher_supervision') == 'None' and
                'trajectory_supervision' not in identity, 'No-distillation identity differs')
    else:
        require(identity.get('trajectory_supervision') is False and
                'teacher_supervision' not in identity, 'No-trajectory identity differs')


def train(assets, label):
    supervision = cache(assets)
    seed_all(3201)
    student = Student().cuda()
    require(state_hash(student) == read(DOC/'ASSET_CHECK.json')['initial_student_sha256'],
            'initial student differs from native Full')
    from bcep_formal.control import install
    install()
    with instrument_memory(label):
        result = train_fold(assets, student, supervision, RUN/label/'training',
                            **OPTIONS[label], should_yield=lambda: (RUN/label/'YIELD_GPU').exists())
    if result is None:
        raise SystemExit(75)
    variant_identity(result['identity'], label)
    require(result['completed_epochs'] == 24 and
            digest(result['selected_checkpoint']) == result['selected_sha256'], 'variant incomplete')
    history = read(RUN/label/'training/EPOCH_METRICS.json')
    full = read(ORIGINAL/'training/EPOCH_METRICS.json')
    require(len(history) == len(full) == 24, 'incomplete epoch history')
    for actual, baseline in zip(history, full, strict=True):
        for key in ('epoch', 'windows', 'agents', 'multi_windows', 'update'):
            require(actual[key] == baseline[key], f'logical batch changed: {key}')
        for key in ('train_ddim_calls', 'sampled_agents'):
            expected = baseline[key] if OPTIONS[label]['trajectory_supervision'] else 0
            require(actual[key] == expected, f'actual trajectory sampling differs: {key}')
        require(bool(actual['dev']) == bool(baseline['dev']), 'development schedule changed')
    write(RUN/label/'TRAINING_PARITY.json', dict(fold=FOLD, model=label, completed_epochs=24,
        native_history_sha256=digest(ORIGINAL/'training/EPOCH_METRICS.json'),
        control_history_sha256=digest(RUN/label/'training/EPOCH_METRICS.json'),
        matched_fields=['epoch', 'windows', 'agents', 'multi_windows', 'update'],
        actual_training_DDIM='native Full equal' if OPTIONS[label]['trajectory_supervision'] else 'zero',
        training_ddim_calls=result['train_ddim_calls']))
    return result


@contextmanager
def instrument_memory(label):
    """Observe real backward calls without changing operators or parameter gradients."""
    from direct_k20 import train as native
    original_microbatch, original_trajectory = native._train_microbatch, native._trajectory
    path = RUN/label/'GPU_MEMORY.json'
    record = read(path) if path.exists() else dict(device=torch.cuda.get_device_name(),
        trajectory_supervision=OPTIONS[label]['trajectory_supervision'], first_trajectory_backward=None,
        peak_allocated_bytes=0, peak_reserved_bytes=0,
        peak_scope='worker CUDA cumulative peak including native preflight and development')
    pending = {}

    def trajectory(*args, **kwargs):
        value = original_trajectory(*args, **kwargs)
        if kwargs.get('input_grad') and record['first_trajectory_backward'] is None:
            def inspect_gradient(grad):
                pending['trajectory_output_gradient_finite'] = bool(torch.isfinite(grad).all())
                pending['trajectory_output_gradient_norm'] = float(grad.double().norm())
            value.register_hook(inspect_gradient)
        return value

    def measured(assets, student, cache, index, selected, weights):
        value = original_microbatch(assets, student, cache, index, selected, weights)
        peak, reserved = torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()
        changed = peak > record['peak_allocated_bytes'] or reserved > record['peak_reserved_bytes']
        record['peak_allocated_bytes'] = max(peak, record['peak_allocated_bytes'])
        record['peak_reserved_bytes'] = max(reserved, record['peak_reserved_bytes'])
        if selected and record['first_trajectory_backward'] is None:
            gradients = [p.grad for p in student.parameters() if p.grad is not None]
            finite = bool(gradients) and all(bool(torch.isfinite(g).all()) for g in gradients)
            nonzero = any(bool(g.count_nonzero()) for g in gradients)
            frozen_clean = all(p.grad is None and not p.requires_grad
                               for module in (assets.provider, assets.model) for p in module.parameters())
            require(pending.get('trajectory_output_gradient_finite') and
                    pending.get('trajectory_output_gradient_norm', 0.) > 0 and
                    finite and nonzero and frozen_clean, 'first actual trajectory backward failed')
            record['first_trajectory_backward'] = dict(unix=time.time(), index=index,
                people=len(assets.split['members'][index]['agent_ids']),
                peak_allocated_bytes=peak, peak_reserved_bytes=reserved,
                finite_loss=bool(torch.isfinite(value).all()), student_gradients_finite=finite,
                student_gradients_nonzero=nonzero, frozen_parameter_gradients_absent=frozen_clean, **pending)
            changed = True
        if changed:
            write(path, record)
        return value

    native._train_microbatch, native._trajectory = measured, trajectory
    try:
        yield
    finally:
        record['peak_allocated_bytes'] = max(torch.cuda.max_memory_allocated(), record['peak_allocated_bytes'])
        record['peak_reserved_bytes'] = max(torch.cuda.max_memory_reserved(), record['peak_reserved_bytes'])
        write(path, record)
        native._train_microbatch, native._trajectory = original_microbatch, original_trajectory


@contextmanager
def export_yield_boundary(label):
    """Native exporter resumes shards; pause only before the next complete window."""
    from bcep_formal.control import pause_requested
    from direct_k20 import evaluate as native
    original = native.window_key
    last_index = None
    completed_windows = 0
    started = time.monotonic()
    path = RUN/label/'EXPORT_RUNTIME.json'
    record = read(path) if path.exists() else dict(attempts=[])

    def boundary(split, index):
        nonlocal last_index, completed_windows
        if index != last_index:
            if last_index is not None:
                completed_windows += 1
            if pause_requested() or (RUN/'export/YIELD_GPU').exists():
                write(RUN/'export/PROGRESS.json', dict(stage='yielded', variant=label,
                    verified_complete_windows_this_attempt=completed_windows, unix=time.time()))
                raise SystemExit(75)
            last_index = index
        return original(split, index)

    native.window_key = boundary
    try:
        yield
    finally:
        native.window_key = original
        record['attempts'].append(dict(wall_seconds=time.monotonic()-started, unix=time.time(),
            completed_seal=(RUN/label/'test/PREDICTIONS_FROZEN.json').exists()))
        record['total_export_attempt_wall_seconds'] = sum(x['wall_seconds'] for x in record['attempts'])
        write(path, record)


def gpu_assets():
    torch.set_num_threads(2)
    configure_cuda()
    torch.cuda.set_per_process_memory_fraction(float(os.environ['DK20_GPU_FRACTION']))
    assets=load_fold(FOLD,RUN,'cuda')
    require(assets.frozen_states()==read(DOC/'ASSET_CHECK.json')['frozen_state_hashes'],'upstream state differs')
    return assets


def train_one(label):
    require(label in MODELS[:2], 'unknown objective control')
    import fcntl
    (RUN/label).mkdir(parents=True,exist_ok=True)
    with (RUN/label/'worker.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        train(gpu_assets(),label)


def export_both():
    selected={}
    for label in MODELS[:2]:
        result=read(RUN/label/'training/TRAINING_RESULT.json')
        variant_identity(result['identity'], label)
        require(result['completed_epochs']==24 and
                digest(result['selected_checkpoint'])==result['selected_sha256'],'incomplete training pair')
        selected[label]={k:result[k] for k in ('selected_epoch','selected_checkpoint','selected_sha256')}
    from bcep_formal.control import install
    install()
    assets=gpu_assets()
    selected['Full']=read(EARLY/'FROZEN_STUDENTS.json')['folds'][FOLD]
    barrier=RUN/'FROZEN_STUDENTS.json'
    immutable(barrier,dict(selected=selected,config_sha256=digest(DOC/'CONFIG.json'),
                           training_truth='train_only',K=20,seeds=list(SEEDS)))
    public={label:dict(epoch=v['selected_epoch'],sha256=v['selected_sha256']) for label,v in selected.items()}
    immutable(DOC/'FROZEN.json',dict(weights=public,freeze_sha256=digest(barrier),fold=FOLD))
    for label in MODELS[:2]:
        write(RUN/'PHASE.json',dict(stage='export',variant=label))
        ck=selected[label]
        require(digest(ck['selected_checkpoint'])==ck['selected_sha256'],'frozen checkpoint changed')
        payload=torch.load(ck['selected_checkpoint'],weights_only=False,map_location='cpu')
        variant_identity(payload['identity'], label)
        require(payload['completed_epoch']==ck['selected_epoch'], 'frozen epoch mismatch')
        student=Student().cuda().eval().requires_grad_(False)
        student.load_state_dict(payload['student'],strict=True)
        with export_yield_boundary(label):
            export_fold(assets,student,ck,barrier,RUN/label/'test',status_root=RUN/label,benchmark=False)
        del student, payload
        torch.cuda.empty_cache()


def score():
    torch.set_num_threads(1)
    ref=reference()
    barrier=RUN/'FROZEN_STUDENTS.json'
    selected=read(barrier)['selected']
    rows={}
    proofs={}
    for label in MODELS[:2]:
        rows[label],proofs[label]=verify_export(FOLD,ref,RUN/label/'test',barrier,selected[label])
    rows['Full'],proofs['Full']=full_rows(ref)
    seal=RUN/'ALL_PREDICTIONS_SEALED.json'
    if not seal.exists():
        immutable(seal,dict(models=proofs,freeze_sha256=digest(barrier),seal_unix=time.time(),new_pairs=2*COUNTS["all"][0]*len(SEEDS)))
    sealed=read(seal)
    require(sealed['models']==proofs and sealed['freeze_sha256']==digest(barrier),'global prediction seal changed')
    first_truth=time.time()
    require(first_truth>=sealed['seal_unix'],'unsealed predictions')
    reader=FormalData(ref['split'],'scoring',verify=False)
    totals={(label,seed,g):MetricAccumulator() for label in MODELS for seed in SEEDS for g in GROUPS}
    windows=[]
    for idx in ref['indices']:
        batch=reader.batch([idx],'heldout_confirmation',truth=True)
        n=int(batch.valid.sum())
        for seed in SEEDS:
            result=dict(seed=seed,window=rows['Full'][seed,idx]['window'],people=n)
            for label in MODELS:
                info=rows[label][seed,idx]
                directory=FULL if label=='Full' else RUN/label/'test'
                require(info['n']==n and info['window']==result['window'],'misaligned sample')
                path=directory/info['file']
                require(digest(path)==info['sha256'],'prediction changed during scoring')
                pred=torch.from_numpy(_read_prediction(path,n))[None]
                stats=hard_metric_statistics(pred,batch.future,batch.valid)
                stats_row=_window_metrics(stats,'')
                if n==1:
                    require(stats_row['JADE']==stats_row['minADE'] and stats_row['JFDE']==stats_row['minFDE'],
                            'singleton joint/marginal mismatch')
                result.update({label+'_'+m:stats_row[m] for m in METRICS})
                result[label+'_L']=float(stats.agent_minfde.double().mean())
                result[label+'_G']=stats_row['JFDE']-result[label+'_L']
                for g in GROUPS:
                    if in_group(n,g):
                        totals[label,seed,g].update_statistics(stats)
            for other in MODELS[:2]:
                prefix='Full_minus_'+other+'_'
                for m in (*METRICS,'L','G'):
                    result[prefix+m+'_cm']=100*(result['Full_'+m]-result[other+'_'+m])
                require(abs(result[prefix+'JFDE_cm']-result[prefix+'L_cm']-result[prefix+'G_cm'])<1e-10,'paired decomposition differs')
            windows.append(result)
    official={(int(r['seed']),r['group']):r for r in csv.DictReader((EARLY/'PER_SEED.csv').open()) if r['fold']==FOLD}
    per_seed=[]
    main=[]
    contrasts=[]
    paired_seed=[]
    for group in GROUPS:
        for label in MODELS:
            metrics=[]
            for seed in SEEDS:
                z=totals[label,seed,group].as_dict() if COUNTS[group][0] else dict(scene_count=0,agent_count=0)
                require((z['scene_count'],z['agent_count'])==COUNTS[group],'incorrect population')
                if label=='Full' and COUNTS[group][0] and group!='N_2_8':
                    require(all(abs(z[m]-float(official[seed,group]['new_'+m]))<1e-6 for m in METRICS),'Full replay differs')
                item=dict(model=label,seed=seed,group=group,windows=z['scene_count'],people=z['agent_count'])
                item.update({m:z[m] if COUNTS[group][0] else None for m in METRICS})
                per_seed.append(item)
                metrics.append(item)
            record=dict(model=label,group=group,windows=metrics[0]['windows'],people=metrics[0]['people'])
            record.update({m+'_m':statistics.mean(u[m] for u in metrics) if COUNTS[group][0] else None for m in METRICS})
            record.update({m+'_sample_sd_m':statistics.stdev(u[m] for u in metrics) if COUNTS[group][0] else None for m in METRICS})
            main.append(record)
        for label in MODELS[:2]:
            item=dict(contrast='Full - '+label,group=group,windows=COUNTS[group][0],people=COUNTS[group][1])
            for seed in SEEDS:
                row=dict(contrast='Full - '+label,group=group,seed=seed,windows=COUNTS[group][0],people=COUNTS[group][1])
                row.update({m+'_cm':100*(totals['Full',seed,group].as_dict()[m]-totals[label,seed,group].as_dict()[m])
                    if COUNTS[group][0] else None for m in METRICS})
                paired_seed.append(row)
            for m in METRICS:
                vals=[100*(totals['Full',s,group].as_dict()[m]-totals[label,s,group].as_dict()[m]) for s in SEEDS] if COUNTS[group][0] else []
                item.update({m+'_mean_cm':statistics.mean(vals) if COUNTS[group][0] else None,
                             m+'_sample_sd_cm':statistics.stdev(vals) if COUNTS[group][0] else None})
            contrasts.append(item)
    from .decomposition import summarize
    decomposition=summarize(windows)
    csvwrite('PER_WINDOW.csv',windows)
    csvwrite('PER_SEED.csv',per_seed)
    csvwrite('RESULTS.csv',main)
    csvwrite('PAIRED.csv',contrasts)
    csvwrite('PAIRED_PER_SEED.csv',paired_seed)
    write(DOC/'SCORE_RECEIPT.json',dict(global_seal_sha256=digest(seal),freeze_sha256=digest(barrier),
        seal_unix=sealed['seal_unix'],first_new_test_truth_unix=first_truth,prediction_seals=proofs,
        test_ddim_calls={label:COUNTS['all'][0]*len(SEEDS) if label!='Full' else 0 for label in MODELS},verified_window_seed_pairs_per_student=COUNTS["all"][0]*len(SEEDS),
        files={n:digest(DOC/n) for n in ('PER_WINDOW.csv','PER_SEED.csv','RESULTS.csv','PAIRED.csv','PAIRED_PER_SEED.csv','LG_PER_SEED.csv','LG_SUMMARY.csv','LG_PAIRED.csv')},decomposition=decomposition))
    from .report import report
    report(main,contrasts)
    write(DOC/'REPORT_COMPLETE.json',dict(status='complete',score_receipt_sha256=digest(DOC/'SCORE_RECEIPT.json'),
        report_sha256=digest(DOC/'README.md'),files={name:digest(DOC/name) for name in
            ('SELECTION.csv','TRAINING_LOG.csv','RUNTIME.json','FROZEN.json','CONFIG.json')}))


if __name__=='__main__':
    import sys
    try:
        if sys.argv[1] == 'train':
            train_one(sys.argv[2])
        else:
            import fcntl
            stage=sys.argv[1]
            (RUN/stage).mkdir(parents=True,exist_ok=True)
            with (RUN/stage/'worker.lock').open('a') as lock:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                {'export':export_both,'score':score}[stage]()
    except torch.cuda.OutOfMemoryError:
        import traceback
        traceback.print_exc()
        write(RUN/'OOM.json',dict(unix=time.time(),stage=sys.argv[1],
            variant=sys.argv[2] if len(sys.argv)>2 else None))
        sys.exit(75)
