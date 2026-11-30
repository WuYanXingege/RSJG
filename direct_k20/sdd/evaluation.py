"""Export all A/B/student test draws, verify the complete seal, then open targets."""
import csv
import statistics
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from bcep.contracts import canonical_hash, digest, require
from bcep_formal.data import FormalData
from bcep_joint.common import read, write
from bcep_joint.inference import generate as generate_a
from direct_k20.common import SEEDS, window_key
from direct_k20.evaluate import _predict
from direct_k20.model import Student
from direct_k20.train import METRICS
from ebjd.metrics import MetricAccumulator, hard_metric_statistics
from joint_flow_dependency.inference import generate as generate_b
from joint_flow_fourfold.common import immutable
from .data import DATA, DOC, RUN, manifests
from .student import load

MODELS=('A','B','Direct-K20')
GROUPS=('all','N=1','N=2-8','N>=9')
TEST='heldout_confirmation'


def csvwrite(path,rows):
    tmp=path.with_suffix('.tmp')
    with tmp.open('w',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def validate(path,row):
    require(digest(path)==row['sha256'],'prediction hash mismatch')
    with np.load(path) as z:
        require(set(z.files)==set(MODELS),'missing forecast')
        arrays={k:z[k] for k in MODELS}
    for pred in arrays.values():
        require(pred.shape==(20,row['n'],12,2) and pred.dtype==np.float32 and np.isfinite(pred).all(),
                'invalid prediction')
    return arrays


@torch.no_grad()
def export(assets,student,identity):
    directory=RUN/'test'
    reader=FormalData(assets.split,'export',verify=False)
    ids=assets.split[TEST+'_indices']
    rows=[]
    freeze_hash=canonical_hash(identity)
    for seed in SEEDS:
        for ordinal,i in enumerate(ids):
            key=window_key(assets.split,i)
            member=assets.split['members'][i]
            path=directory/f'{seed}/{ordinal:04d}.npz'
            sidecar=path.with_suffix('.json')
            row=dict(window=ordinal,seed=seed,member_sha256=key,n=len(member['agent_ids']),
                     freeze_sha256=freeze_hash,file=str(path.relative_to(directory)))
            if sidecar.exists():
                saved=read(sidecar)
                require(all(saved[k]==v for k,v in row.items()),'prediction source changed')
                row=saved
            else:
                obs=reader.batch([i],TEST,truth=False).to('cuda')
                require(not obs.future.count_nonzero() and obs.valid.all() and
                        list(obs.agent_ids[0])==member['agent_ids'],'invalid input')
                goal=assets.provider.candidates(obs.observed[0],obs.semantic_maps[0],obs.valid[0],
                            obs.scene_ids[0],obs.agent_ids[0],seed,assets.geometry,refined=True)
                a=generate_a(assets.model,obs.observed,obs.semantic_maps,obs.valid,obs.scene_ids,
                             obs.agent_ids,goal[None],seed,mode='H')[1]
                b=generate_b(assets.model,assets.provider,assets.dependence,obs,seed=seed)[0]
                student_path=_predict(assets,student,obs,key,seed)
                arrays={name:p[0].cpu().numpy() for name,p in zip(MODELS,(a,b,student_path))}
                path.parent.mkdir(parents=True,exist_ok=True)
                tmp=path.with_suffix('.tmp.npz')
                np.savez_compressed(tmp,**arrays)
                tmp.replace(path)
                row['sha256']=digest(path)
                write(sidecar,row)
            rows.append(row)
    require(len(rows)==len({(r['seed'],r['window']) for r in rows})==9995,'test coverage incomplete')
    for row in rows:
        validate(directory/row['file'],row)
    seal=dict(identity=identity,prediction_files=len(rows),ddim_calls_per_model=len(rows),rows=rows)
    immutable(directory/'SEALED.json',seal)
    return rows


def score(split, rows, *, directory=RUN/'test', doc=DOC, models=MODELS, read_arrays=validate):
    seal=read(directory/'SEALED.json')
    require(rows==seal['rows'] and len(rows)==9995,'missing full prediction seal')
    keys={(row['seed'],row['window']):row for row in rows}
    manifest=manifests()['test']
    ids=split[TEST+'_indices']
    ordinal=0
    all_diffs=[]
    endpoints_max=0.
    by_seed=defaultdict(MetricAccumulator)
    for shard in manifest['shards']:
        path=DATA/'test'/shard['path']
        require(digest(path)==shard['sha256'],'test truth shard changed')
        with np.load(path,allow_pickle=True) as z:
            futures,agents,windows=z['future'],z['agent_ids'],z['window_keys']
        for future,agents_here,window in zip(futures,agents,windows,strict=True):
            i=ids[ordinal]
            m=split['members'][i]
            n=len(m['agent_ids'])
            require(agents_here.astype(str).tolist()==m['agent_ids'] and
                    str(window)==f"{m['sequence']}:{m['frame_ids'][0]}-{m['frame_ids'][-1]}",'target order changed')
            scale=m['scale_m_per_px']
            truth=torch.from_numpy(future.copy())[None]/scale
            valid=torch.ones((1,n),dtype=torch.bool)
            subgroup='N=1' if n==1 else ('N=2-8' if n<=8 else 'N>=9')
            first=None
            for seed in SEEDS:
                row=keys[seed,ordinal]
                require(row['member_sha256']==window_key(split,i),'score key mismatch')
                arrays=read_arrays(directory/row['file'],row)
                end=arrays[models[-1]][:,:,-1]
                if first is None:
                    first=end.copy()
                else:
                    endpoints_max=max(endpoints_max,float(np.abs(first-end).max()))
                    np.testing.assert_allclose(end,first,atol=1e-6,rtol=1e-6)
                result=dict(window=ordinal,seed=seed,n=n,group=subgroup)
                for name in models:
                    pred=torch.from_numpy(arrays[name])[None]/scale
                    stats=hard_metric_statistics(pred,truth,valid)
                    local=MetricAccumulator()
                    local.update_statistics(stats)
                    for group in ('all',subgroup):
                        by_seed[seed,group,name].update_statistics(stats)
                    for k in METRICS:
                        result[f'{name}_{k}']=local.as_dict()[k]
                for k in METRICS:
                    result['delta_'+k]=result[models[-1]+'_'+k]-result[models[1]+'_'+k]
                all_diffs.append(result)
            ordinal+=1
    require(ordinal==1999,'incomplete score')
    per_seed=[]
    for group in GROUPS:
        for seed in SEEDS:
            r=dict(group=group,seed=seed)
            for name in models:
                metric=by_seed[seed,group,name].as_dict()
                r.update(windows=metric['scene_count'],people=metric['agent_count'])
                r.update({name+'_'+k:metric[k] for k in METRICS})
            r.update({'delta_'+k:r[models[-1]+'_'+k]-r[models[1]+'_'+k] for k in METRICS})
            per_seed.append(r)
    csvwrite(doc/'PER_WINDOW.csv',all_diffs)
    csvwrite(doc/'PER_SEED.csv',per_seed)
    table=[]
    for group in GROUPS:
        group_rows=[r for r in per_seed if r['group']==group]
        for name in (*models,'delta'):
            row=dict(group=group,model=name,windows=group_rows[0]['windows'],people=group_rows[0]['people'])
            for metric in METRICS:
                values=[r[name+'_'+metric] for r in group_rows]
                row[metric+'_px']=statistics.mean(values)
                row[metric+'_sd_px']=statistics.stdev(values)
            table.append(row)
    csvwrite(doc/'SUMMARY.csv',table)
    write(doc/'SCORE_RECEIPT.json',dict(seal_sha256=digest(directory/'SEALED.json'),unique_windows=ordinal,
          pairs=len(rows),student_endpoint_max_seed_difference_m=endpoints_max,student_train_epochs=24,
          DDIM_test_calls_per_model=len(rows),outputs={p:digest(doc/p) for p in ('PER_WINDOW.csv','PER_SEED.csv','SUMMARY.csv')}))
    return table


def run():
    start=time.time()
    assets=load()
    train=read(RUN/'student/TRAINING_RESULT.json')
    checkpoint=train['selected_checkpoint']
    require(digest(checkpoint)==train['selected_sha256'],'selected student changed')
    state=torch.load(checkpoint,map_location='cpu',weights_only=False)
    require(state['identity']==train['identity'] and state['completed_epoch']==train['selected_epoch'],'student identity differs')
    student=Student().cuda().eval().requires_grad_(False)
    student.load_state_dict(state['student'],strict=True)
    identity=dict(upstream=assets.identity,student_epoch=train['selected_epoch'],student_sha256=train['selected_sha256'],
            config_sha256=digest(DOC/'CONFIG.json'),source={p.name:digest(p) for p in Path(__file__).parent.glob('*.py')},
            split_sha256=read(DOC/'SPLIT.json')['split_sha256'],seeds=list(SEEDS),test_windows=1999,unit='px',K=20,DDIM=20)
    immutable(DOC/'FROZEN.json',identity)
    rows=export(assets,student,identity)
    result=score(assets.split,rows)
    write(DOC/'TEST_TIMING.json',dict(wall_seconds=time.time()-start,peak_allocated_bytes=torch.cuda.max_memory_allocated()))
    return result


if __name__=='__main__':
    run()
