"""Fixed-weight test sweep; seal all predictions before opening targets."""
import argparse
import csv
import fcntl
import gc
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import time
from collections import defaultdict
import numpy as np
import torch
from bcep.contracts import canonical_hash, digest, require
from bcep_joint.common import read, write
from bcep_formal.data import FormalData
from bcep_v2.runtime import configure_cuda
from direct_k20.assets import load_fold
from direct_k20.common import ASSETS, SOURCE, window_key
from direct_k20.model import Student, decode_student, student_endpoints, student_noise
from direct_k20.sdd import data as sdd_data
from direct_k20.sdd.student import load as load_sdd
from ebjd.metrics import MetricAccumulator, hard_metric_statistics
from joint_flow_dependency.inference import encode_observed, generate as generate_b
from joint_flow_fourfold.common import immutable

SEED=int(os.environ.get('DDIM5_SEED','2036'))
RUN=ASSETS/'direct_k20_ddim5_five_seed_20261202'/f'seed_{SEED}'
DOC=SOURCE/'docs/research/direct_k20_ddim5_five_seed_20261202'/f'seed_{SEED}'
FOLDS=('eth','hotel','zara1','zara2','sdd','univ')
STEPS=(5,20)
PURPOSE='heldout_confirmation'
METRICS=('JADE','JFDE','minADE','minFDE')
EXPECTED={'eth':(253,364),'hotel':(445,1197),'zara1':(705,2356),
          'zara2':(998,5910),'sdd':(1999,2829),'univ':(947,24334)}
BASE='6b30527e7059ab002f8c35687f8f2588486a09ab'


def csvwrite(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    require(bool(rows),'empty CSV')
    with path.with_suffix('.tmp').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    path.with_suffix('.tmp').replace(path)


def records(path):
    with path.open() as f:return list(csv.DictReader(f))


def log(stage,**kw):
    value=dict(stage=stage,unix=time.time(),**kw)
    write(RUN/'PROGRESS.json',value)
    print(json.dumps(value,ensure_ascii=False),flush=True)


def count_call(fold,purpose,steps):
    with (RUN/'DDIM_CALLS.jsonl').open('a') as f:
        f.write(json.dumps(dict(fold=fold,purpose=purpose,steps=steps,unix=time.time()))+'\n')


def groups(n):
    return ('all','N=1' if n==1 else 'N=2-8' if n<=8 else 'N>=9')


def setup():
    RUN.mkdir(parents=True,exist_ok=True);DOC.mkdir(parents=True,exist_ok=True)
    config=dict(base=BASE,folds=list(FOLDS),split=PURPOSE,seed=SEED,K=20,
        steps=list(STEPS),eta=0,precision='FP32',training_updates=0,
        model='native Direct-K20 Full; original development-selected weights',
        expected_counts={k:list(v) for k,v in EXPECTED.items()},baseline_steps=20,baseline='verified sealed native predictions',
        fixed='ordered endpoints, agent order, observed inputs, initial bridge noise',
        schedule='uniform native continuous time t=i/steps',
        scope='Post-hoc five-seed confirmation requested after viewing seed2035 step sweep; native weights fixed, 5 versus 20 steps',
        benchmark=dict(samples_per_nonempty_N_group=4,include_maximum_N=True,
            repetitions=5,warmups_per_condition=2,batch_windows=1,
            conditions=['Direct-K20@5','Direct-K20@10','Direct-K20@20','Direct-K20@40','B@20'],
            scope='resident GPU observations/maps to K20 complete paths; includes keyed noise; excludes IO, H2D, loading',
            synchronization='CUDA synchronize at timing boundaries',
            condition_order='rotate by repetition; single GPU worker'),
        metrics=dict(joint='equal windows',marginal='valid-agent weighted',
            ethucy='metres; equal-fold summary',sdd='per-video pixel conversion before aggregation'),
        tolerance=dict(atol=1e-6,rtol=1e-6),predictions_sealed_before_truth=True)
    immutable(DOC/'CONFIG.json',config)
    files=['direct_k20/model.py','direct_k20/ddim5_five_seed/worker.py','ebjd/sampling.py','ebjd/metrics.py']
    immutable(DOC/'CODE_IDENTITY.json',{p:digest(SOURCE/p) for p in files})


def full_paths(fold):
    if fold=='sdd':
        root=sdd_data.RUN
        return root/'student',root/'test',root/'test/SEALED.json'
    root=ASSETS/'direct_k20_joint_20261126'/fold
    return root/'training',root/'test',root/'test/PREDICTIONS_FROZEN.json'


def baseline_array(fold,row):
    _,root,_=full_paths(fold);path=root/row['file']
    require(digest(path)==row['sha256'],'baseline file changed')
    with np.load(path,allow_pickle=False) as z:
        array=z['Direct-K20' if fold=='sdd' else 'paths'].copy()
    require(array.shape==(20,row['n'],12,2) and array.dtype==np.float32 and np.isfinite(array).all(),
            'invalid baseline')
    return array


def load(fold):
    assets=load_sdd() if fold=='sdd' else load_fold(fold,RUN/fold/'loader','cuda')
    train,_,seal_path=full_paths(fold);tr=read(train/'TRAINING_RESULT.json')
    require(digest(tr['selected_checkpoint'])==tr['selected_sha256'],'student checkpoint changed')
    state=torch.load(tr['selected_checkpoint'],map_location='cpu',weights_only=False)
    student=Student();student.load_state_dict(state['student'],strict=True)
    student.cuda().eval().requires_grad_(False)
    rawrows=[r for r in read(seal_path)['rows'] if r['seed']==SEED]
    indices=assets.split[PURPOSE+'_indices'];rows=[]
    require(len(rawrows)==len(indices)==EXPECTED[fold][0],'wrong window count')
    for ordinal,(index,row) in enumerate(zip(indices,rawrows,strict=True)):
        require(row['member_sha256']==window_key(assets.split,index),'window order mismatch')
        require(row['n']==len(assets.split['members'][index]['agent_ids']),'agent count mismatch')
        baseline_array(fold,row);rows.append(dict(row,index=index,ordinal=ordinal))
    require(sum(r['n'] for r in rows)==EXPECTED[fold][1],'wrong total people')
    identity=dict(fold=fold,epoch=tr['selected_epoch'],student_sha256=tr['selected_sha256'],
        upstream=assets.identity,split_sha256=canonical_hash(assets.split),
        source_seal_sha256=digest(seal_path),config_sha256=digest(DOC/'CONFIG.json'),
        windows=len(rows),people=sum(r['n'] for r in rows))
    immutable(RUN/fold/'IDENTITY.json',identity)
    immutable(RUN/fold/'SPLIT.json',assets.split)
    immutable(RUN/fold/'SOURCE_ROWS.json',dict(rows=rows))
    public={k:v for k,v in identity.items() if k!='upstream'}
    public['upstream_identity_sha256']=canonical_hash(identity['upstream'])
    immutable(DOC/fold/'IDENTITY.json',public)
    return assets,student,rows


def tensor_hash(value):
    return hashlib.sha256(value.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def parameters(fold,assets,student):
    blocks={'student':student,'provider_observation_encoder':assets.provider.base.encoder,
        'conditional_flow':assets.provider.base.flow,'candidate_head':assets.provider.head,
        'bridge_observation_encoder':assets.model.bridge.encoder,'bridge_denoiser':assets.model.bridge.denoiser}
    seen=set();rows=[]
    for name,module in blocks.items():
        ps=[p for p in module.parameters() if id(p) not in seen];seen.update(id(p) for p in ps)
        rows.append(dict(fold=fold,component=name,parameters=sum(p.numel() for p in ps),
            FP32_parameter_bytes=sum(p.numel()*p.element_size() for p in ps),
            optimized_during_student_training=name=='student'))
    active=sum(r['parameters'] for r in rows)
    frozen=sum(r['parameters'] for r in rows if r['component']!='student')
    bcount=frozen+sum(p.numel() for p in assets.dependence.parameters())
    for label,total in [('deployed_Direct-K20_total',active),('deployed_B_total',bcount)]:
        rows.append(dict(fold=fold,component=label,parameters=total,FP32_parameter_bytes=total*4,
                         optimized_during_student_training=False))
    csvwrite(DOC/fold/'PARAMETERS.csv',rows)


@torch.no_grad()
def preflight(fold,assets,student,rows):
    target=DOC/fold/'PREFLIGHT.json'
    if target.exists():return
    reader=FormalData(assets.split,'export',verify=False)
    ranked=sorted(rows,key=lambda r:(r['n'],r['member_sha256']))
    checks=[]
    for row in (ranked[0],ranked[len(ranked)//2],ranked[-1]):
        obs=reader.batch([row['index']],PURPOSE,truth=False).to('cuda')
        c,f=encode_observed(assets.provider,obs)
        goals=student_endpoints(student,assets.provider,obs.observed[0],obs.semantic_maps[0],
            obs.valid[0],c,f,scene_id=obs.scene_ids[0],agent_ids=obs.agent_ids[0])
        bc=assets.model.encode_context(obs.observed,obs.semantic_maps,obs.valid)
        noise=student_noise(row['member_sha256'],obs.agent_ids[0],SEED,'cuda')
        base=torch.from_numpy(baseline_array(fold,row)).cuda()
        torch.testing.assert_close(goals,base[:,:,-1],atol=1e-6,rtol=1e-6)
        count_call(fold,'preflight',20)
        pred=decode_student(assets.model,bc,goals,noise,steps=20)[0]
        torch.testing.assert_close(pred,base,atol=1e-6,rtol=1e-6)
        require(torch.equal(noise,student_noise(row['member_sha256'],obs.agent_ids[0],SEED,'cuda')),
                'keyed noise failed replay')
        checks.append(dict(window=f"test_{row['ordinal']+1:04d}",n=row['n'],
            endpoint_max_abs_m=float((goals-base[:,:,-1]).abs().max()),
            path_max_abs_m=float((pred-base).abs().max()),noise_sha256=tensor_hash(noise)))
    immutable(target,dict(checks=checks,atol=1e-6,rtol=1e-6))


@torch.no_grad()
def measured_forward(fold,assets,student,obs,key,label,steps):
    count_call(fold,'benchmark_'+label,steps)
    torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();before=time.perf_counter()
    if label=='B':
        pred,_,_=generate_b(assets.model,assets.provider,assets.dependence,obs,seed=SEED)
        torch.cuda.synchronize()
        times=dict(endpoint_ms='',bridge_context_ms='',noise_ms='',decode_ms='')
    else:
        c,f=encode_observed(assets.provider,obs)
        goals=student_endpoints(student,assets.provider,obs.observed[0],obs.semantic_maps[0],obs.valid[0],
                               c,f,scene_id=obs.scene_ids[0],agent_ids=obs.agent_ids[0])
        torch.cuda.synchronize();t1=time.perf_counter()
        bc=assets.model.encode_context(obs.observed,obs.semantic_maps,obs.valid)
        torch.cuda.synchronize();t2=time.perf_counter()
        noise=student_noise(key,obs.agent_ids[0],SEED,'cuda')
        torch.cuda.synchronize();t3=time.perf_counter()
        pred=decode_student(assets.model,bc,goals,noise,steps=steps)
        torch.cuda.synchronize()
        times=dict(endpoint_ms=1000*(t1-before),bridge_context_ms=1000*(t2-t1),
                   noise_ms=1000*(t3-t2),decode_ms=1000*(time.perf_counter()-t3))
    elapsed=1000*(time.perf_counter()-before)
    require(bool(torch.isfinite(pred).all()),'nonfinite timing output')
    return dict(total_ms=elapsed,peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                peak_reserved_bytes=torch.cuda.max_memory_reserved(),**times)


@torch.no_grad()
def benchmark(fold,assets,student,rows):
    target=DOC/fold/'LATENCY_RAW.csv'
    if target.exists():return
    selected=[]
    for g in ('N=1','N=2-8','N>=9'):
        group=sorted([r for r in rows if g in groups(r['n'])],
            key=lambda r:canonical_hash(['ddim-efficiency-timing-v1',r['member_sha256']]))
        selected.extend(group[:4])
    largest=max(rows,key=lambda r:(r['n'],r['member_sha256']))
    if largest not in selected:selected.append(largest)
    reader=FormalData(assets.split,'export',verify=False)
    conditions=[('Direct-K20',s) for s in STEPS]+[('B',20)]
    for label,steps in conditions:
        r=selected[0];obs=reader.batch([r['index']],PURPOSE,truth=False).to('cuda')
        for _ in range(2):measured_forward(fold,assets,student,obs,r['member_sha256'],label,steps)
    results=[]
    for ordinal,r in enumerate(selected):
        obs=reader.batch([r['index']],PURPOSE,truth=False).to('cuda')
        for rep in range(5):
            for label,steps in conditions[rep:]+conditions[:rep]:
                result=measured_forward(fold,assets,student,obs,r['member_sha256'],label,steps)
                results.append(dict(fold=fold,window=f"test_{r['ordinal']+1:04d}",n=r['n'],
                    group=groups(r['n'])[1],repeat=rep,model=label,steps=steps,**result))
        log('BENCHMARK',fold=fold,windows=ordinal+1,total=len(selected))
    csvwrite(target,results)


def save_prediction(path,array):
    path.parent.mkdir(parents=True,exist_ok=True);temp=path.with_suffix('.tmp.npz')
    np.savez_compressed(temp,paths=array);temp.replace(path)


def check_array(path,row):
    require(digest(path)==row['sha256'],'sweep prediction changed')
    with np.load(path,allow_pickle=False) as z:array=z['paths']
    require(array.shape==(20,row['n'],12,2) and array.dtype==np.float32 and np.isfinite(array).all(),
            'invalid sweep prediction')
    return array


@torch.no_grad()
def export(fold,assets,student,rows):
    root=RUN/fold
    if (root/'SEALED.json').exists():return
    reader=FormalData(assets.split,'export',verify=False);result=[];start=time.perf_counter()
    for ordinal,row in enumerate(rows):
        if ordinal%25==0:
            free=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).splitlines()[0])
            if free<1800:
                log('YIELD_MEMORY',fold=fold,window=ordinal,free_MiB=free)
                raise SystemExit(75)
        base=baseline_array(fold,row);completed=[];need=[]
        for steps in STEPS:
            if steps==20:continue
            path=root/f'steps_{steps}/seed_{SEED}/{ordinal:04d}.npz';side=path.with_suffix('.json')
            expected=dict(window=f'test_{ordinal+1:04d}',index=row['index'],n=row['n'],seed=SEED,
                member_sha256=row['member_sha256'],steps=steps,file=str(path.relative_to(root)),
                baseline_sha256=row['sha256'],config_sha256=digest(DOC/'CONFIG.json'))
            if side.exists():
                prior=read(side);require(all(prior[k]==v for k,v in expected.items()),'resume identity differs')
                arr=check_array(path,prior)
                require(np.array_equal(arr[:,:,-1],base[:,:,-1]),'endpoint mismatch on resume')
                completed.append(prior)
            else:need.append((steps,path,expected))
        if need:
            record=assets.split['records'][row['index']]
            require(digest(record['path'])==record['sha256'],'observed record changed')
            obs=reader.batch([row['index']],PURPOSE,truth=False).to('cuda')
            require(obs.valid.all() and not obs.future.count_nonzero(),'export unexpectedly reads truth')
            require(list(obs.agent_ids[0])==assets.split['members'][row['index']]['agent_ids'],'agents misaligned')
            bc=assets.model.encode_context(obs.observed,obs.semantic_maps,obs.valid)
            goals=torch.from_numpy(base[:,:,-1].copy()).cuda()
            noise=student_noise(row['member_sha256'],obs.agent_ids[0],SEED,'cuda')
            for steps,path,expected in need:
                count_call(fold,'sweep_export',steps)
                torch.cuda.synchronize();tick=time.perf_counter()
                pred=decode_student(assets.model,bc,goals,noise,steps=steps)[0]
                torch.cuda.synchronize();elapsed=time.perf_counter()-tick
                require(torch.equal(pred[:,:,-1],goals),'ordered endpoints changed')
                save_prediction(path,pred.cpu().numpy())
                current=dict(expected,sha256=digest(path),decode_seconds=elapsed,
                    noise_sha256=tensor_hash(noise),endpoint_max_abs_m=0.)
                write(path.with_suffix('.json'),current);completed.append(current)
        result.extend(sorted(completed,key=lambda r:r['steps']))
        if ordinal%25==0 or ordinal+1==len(rows):
            log('EXPORT',fold=fold,windows=ordinal+1,total=len(rows),
                elapsed_seconds=time.perf_counter()-start,
                estimated_fold_remaining_seconds=(time.perf_counter()-start)/(ordinal+1)*(len(rows)-ordinal-1))
    require(len(result)==len(rows),'incomplete sweep')
    for r in result:check_array(root/r['file'],r)
    immutable(root/'SEALED.json',dict(fold=fold,rows=result,baseline_seal_sha256=digest(full_paths(fold)[2]),
        config_sha256=digest(DOC/'CONFIG.json'),future_reads=0,unix=time.time()))
    immutable(DOC/fold/'EXPORT_RECEIPT.json',dict(predictions=len(result),baseline_reused=len(rows),
        seal_sha256=digest(root/'SEALED.json'),future_reads=0,ordered_endpoint_max_abs_m=0.))


def sdd_truth(split):
    ordinal=0
    for shard in sdd_data.manifests()['test']['shards']:
        path=sdd_data.DATA/'test'/shard['path']
        require(digest(path)==shard['sha256'],'SDD truth source changed')
        with np.load(path,allow_pickle=True) as z:
            futures,agents,windows=z['future'],z['agent_ids'],z['window_keys']
        for future,people,window in zip(futures,agents,windows,strict=True):
            index=split[PURPOSE+'_indices'][ordinal];m=split['members'][index]
            require(people.astype(str).tolist()==m['agent_ids'],'SDD truth agent order differs')
            require(str(window)==f"{m['sequence']}:{m['frame_ids'][0]}-{m['frame_ids'][-1]}",
                    'SDD truth window differs')
            yield torch.from_numpy(future.copy())[None]/m['scale_m_per_px'];ordinal+=1


def score():
    require((RUN.parent/'ALL_SEALED.json').exists(),'all five seeds must be sealed before scoring')
    seals={}
    for fold in FOLDS:
        path=RUN/fold/'SEALED.json'
        for r in read(path)['rows']:check_array(RUN/fold/r['file'],r)
        seals[fold]=digest(path)
    global_seal=dict(folds=seals,future_reads=0,new_predictions=5347,reused_predictions=5347)
    immutable(RUN/'ALL_SEALED.json',global_seal)
    summaries=[];all_windows=[];replay=[]
    for fold in FOLDS:
        split=read(RUN/fold/'SPLIT.json');rows=read(RUN/fold/'SOURCE_ROWS.json')['rows']
        lookup={(r['index'],r['steps']):r for r in read(RUN/fold/'SEALED.json')['rows']}
        reader=FormalData(split,'scoring',verify=False)
        truth_iterator=sdd_truth(split) if fold=='sdd' else None;acc=defaultdict(MetricAccumulator)
        for row in rows:
            if fold=='sdd':
                truth=next(truth_iterator);scale=split['members'][row['index']]['scale_m_per_px']
                valid=torch.ones(1,row['n'],dtype=torch.bool)
            else:
                batch=reader.batch([row['index']],PURPOSE,truth=True)
                truth,valid=batch.future,batch.valid;scale=1.
            base=baseline_array(fold,row);base_metrics=None
            for steps in (20,5):
                array=base if steps==20 else check_array(RUN/fold/lookup[row['index'],steps]['file'],
                                                         lookup[row['index'],steps])
                stats=hard_metric_statistics(torch.from_numpy(array)[None]/scale,truth,valid)
                local=MetricAccumulator();local.update_statistics(stats);m=local.as_dict()
                if steps==20:base_metrics=m
                for g in groups(row['n']):acc[steps,g].update_statistics(stats)
                require(m['JFDE']==base_metrics['JFDE'] and m['minFDE']==base_metrics['minFDE'],
                        'anchored endpoint metrics changed')
                all_windows.append(dict(fold=fold,window=f"test_{row['ordinal']+1:04d}",seed=SEED,
                    n=row['n'],steps=steps,unit='px' if fold=='sdd' else 'm',
                    **{k:m[k] for k in METRICS},**{'delta_'+k:m[k]-base_metrics[k] for k in METRICS}))
        reference=records(SOURCE/('docs/research/sdd_direct_k20_v1/PER_SEED.csv' if fold=='sdd'
            else 'docs/research/continuous_joint_flow/direct_k20_joint_20261126/PER_SEED.csv'))
        old=next(r for r in reference if int(r['seed'])==SEED and r['group']=='all'
                 and (fold=='sdd' or r['fold']==fold))
        baseline=acc[20,'all'].as_dict();prefix='Direct-K20_' if fold=='sdd' else 'new_'
        for k in METRICS:
            require(np.isclose(baseline[k],float(old[prefix+k]),atol=1e-6,rtol=1e-6),
                    f'baseline score differs: {fold} {k}')
            replay.append(dict(fold=fold,metric=k,actual=baseline[k],archived=float(old[prefix+k]),
                               difference=baseline[k]-float(old[prefix+k])))
        for (steps,g),a in sorted(acc.items()):
            m=a.as_dict();ref=acc[20,g].as_dict()
            summaries.append(dict(fold=fold,group=g,seed=SEED,steps=steps,windows=m['scene_count'],
                people=m['agent_count'],unit='px' if fold=='sdd' else 'm',**{k:m[k] for k in METRICS},
                **{'delta_'+k:m[k]-ref[k] for k in METRICS}))
        log('SCORED',fold=fold,windows=len(rows))
    for steps in STEPS:
        included=[r for r in summaries if r['fold']!='sdd' and r['group']=='all' and r['steps']==steps]
        summaries.append(dict(fold='ETHUCY_equal_fold',group='all',seed=SEED,steps=steps,
            windows=sum(r['windows'] for r in included),people=sum(r['people'] for r in included),unit='m',
            **{k:float(np.mean([r[k] for r in included])) for k in METRICS},
            **{'delta_'+k:float(np.mean([r['delta_'+k] for r in included])) for k in METRICS}))
    csvwrite(DOC/'SUMMARY.csv',summaries);csvwrite(DOC/'PER_WINDOW.csv',all_windows)
    csvwrite(DOC/'BASELINE_REPLAY.csv',replay)
    write(DOC/'SCORE_RECEIPT.json',dict(status='COMPLETE',unique_windows=5347,seed=SEED,
        all_sealed_sha256=digest(RUN/'ALL_SEALED.json'),endpoint_metric_max_abs_difference=0,
        outputs={n:digest(DOC/n) for n in ('SUMMARY.csv','PER_WINDOW.csv','BASELINE_REPLAY.csv')}))


def summarize_benchmark():
    raw=[];ps=[]
    for fold in FOLDS:
        if (DOC/fold/'LATENCY_RAW.csv').exists():raw+=records(DOC/fold/'LATENCY_RAW.csv')
        if (DOC/fold/'PARAMETERS.csv').exists():ps+=records(DOC/fold/'PARAMETERS.csv')
    if ps:csvwrite(DOC/'PARAMETERS.csv',ps)
    if not raw:return
    csvwrite(DOC/'LATENCY_RAW.csv',raw);buckets=defaultdict(list)
    for r in raw:
        for group in ('sample_all',r['group']):
            buckets[r['fold'],r['model'],int(r['steps']),group].append(r)
    summary=[]
    for (fold,model,steps,group),rs in sorted(buckets.items()):
        x=np.array([float(r['total_ms']) for r in rs])
        summary.append(dict(fold=fold,model=model,steps=steps,group=group,
            windows=len({r['window'] for r in rs}),measurements=len(rs),
            mean_ms=float(x.mean()),median_ms=float(np.median(x)),p90_ms=float(np.quantile(x,.9)),
            peak_allocated_MiB=max(int(r['peak_allocated_bytes']) for r in rs)/2**20,
            **{k:float(np.mean([float(r[k]) for r in rs])) if model=='Direct-K20' else ''
               for k in ('endpoint_ms','bridge_context_ms','noise_ms','decode_ms')}))
    csvwrite(DOC/'LATENCY_SUMMARY.csv',summary)


def report():
    summarize_benchmark();complete=(DOC/'SCORE_RECEIPT.json').exists()
    lines=['# Direct-K20：DDIM 步数、参数量与推理时延','',
        '固定六个数据集原生 Full 的开发集入选权重，测试 seed=2035，K=20；仅改变 DDIM 步数。训练更新为 0。',
        '本轮经用户指定使用测试集作冻结推理对照，不据此重选权重或报告最佳步数。','',
        '状态：'+('全部评分完成。' if complete else '实验运行中，性能结果待全量预测封存后统一评分。'),'',
        '## 参数与计时口径','',
        '参数量包含线上学生、Provider 观测编码器、Flow、候选修正头、桥观测编码器和去噪器；不计旧配对头和教师依赖网络。'
        '另列 B 的线上参数。参数按对象去重，学生训练可更新部分单列。',
        '计时使用同一 RTX 5070 Ti、FP32、单窗 K20，输入已在 GPU。包含两路编码、噪声构造及完整桥；'
        '不含读盘、模型加载或输入搬运。按人数分层固定选窗，预热两次、重复五次，逐次同步 CUDA。'
        '分层样本总体不是测试集自然人数权重。显存峰值包含加载器驻留的未调用教师模块。','',
        '## 交付文件','',
        '- CONFIG.json：事前配置；各折 IDENTITY.json：权重与成员身份。',
        '- PARAMETERS.csv、LATENCY_RAW.csv、LATENCY_SUMMARY.csv：参数及同设备计时。',
        '- SUMMARY.csv、PER_WINDOW.csv：四项指标及相对 20 步的配对差。',
        '- BASELINE_REPLAY.csv、SCORE_RECEIPT.json：历史回放和评分收据。',
        '- RUNNING.json、HARDWARE.json：命令和硬件信息。','',
        '复现命令：bash direct_k20/ddim_efficiency/run.sh','']
    if complete:
        lines+=['## 四项测试指标','','| 数据 | 步数 | 单位 | JADE | JFDE | minADE | minFDE |',
                '|---|---:|---|---:|---:|---:|---:|']
        for r in records(DOC/'SUMMARY.csv'):
            if r['group']=='all':
                lines.append('| '+r['fold']+' | '+r['steps']+' | '+r['unit']+' | '+
                    ' | '.join(f"{float(r[k]):.6f}" for k in METRICS)+' |')
        lines+=['','各步数有序末帧保持一致，逐窗 JFDE 与 minFDE 差为零。'
                'JADE、minADE 反映中间路径对步数的响应；恒定 FDE 不计算相关系数。']
    (DOC/'README.md').write_text('\n'.join(lines)+'\n')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--mode',choices=['export','score','report'],default='export')
    args=parser.parse_args();setup()
    lock=(RUN/'RUN.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);start=time.time()
    if args.mode in ('all','benchmark','export'):
        configure_cuda();torch.set_num_threads(1);torch.cuda.set_per_process_memory_fraction(.30)
        write(DOC/'HARDWARE.json',dict(platform=platform.platform(),torch=torch.__version__,cuda=torch.version.cuda,
            gpu=torch.cuda.get_device_name(),gpu_properties=str(torch.cuda.get_device_properties(0)),
            nvidia_smi=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,name,driver_version,memory.total','--format=csv'],text=True),
            CPU_threads=torch.get_num_threads()))
    write(DOC/'RUNNING.json',dict(pid=os.getpid(),started_unix=start,
          command=f'DDIM5_SEED={SEED} python -m direct_k20.ddim5_five_seed.worker',mode=args.mode,training_updates=0))
    report()
    if args.mode in ('all','benchmark'):
        for fold in FOLDS:
            log('LOAD_BENCHMARK',fold=fold);assets,student,rows=load(fold)
            parameters(fold,assets,student);preflight(fold,assets,student,rows)
            benchmark(fold,assets,student,rows);report()
            del assets,student,rows;gc.collect();torch.cuda.empty_cache()
    if args.mode in ('all','export'):
        for fold in FOLDS:
            if (RUN/fold/'SEALED.json').exists():continue
            log('LOAD_EXPORT',fold=fold);assets,student,rows=load(fold)
            preflight(fold,assets,student,rows);export(fold,assets,student,rows)
            del assets,student,rows;gc.collect();torch.cuda.empty_cache()
    if args.mode in ('all','score'):score()
    report()
    write(DOC/'RUN_RECEIPT.json',dict(status='COMPLETE' if (DOC/'SCORE_RECEIPT.json').exists() else 'PARTIAL',
        mode=args.mode,process_wall_seconds=time.time()-start,training_updates=0,
        DDIM_attempts=sum(1 for _ in (RUN/'DDIM_CALLS.jsonl').open()) if (RUN/'DDIM_CALLS.jsonl').exists() else 0))
    log('DONE',mode=args.mode,seconds=time.time()-start)


if __name__=='__main__':main()
