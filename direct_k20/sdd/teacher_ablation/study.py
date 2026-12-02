"""Train one SDD single-teacher student, or seal and score both frozen students."""
import csv
import os
import sys
import tempfile
from pathlib import Path
from statistics import mean, stdev

import numpy as np
import torch
from bcep.contracts import canonical_hash, digest, require
from bcep_joint.common import read, write
from bcep_formal.data import FormalData
from direct_k20.assets import TeacherCache
from direct_k20.common import ASSETS, SOURCE, SEEDS, window_key
from direct_k20.evaluate import _predict
from direct_k20.model import Student
from direct_k20.train import METRICS, RECIPE, _latest, _record_history, train_fold
from direct_k20.sdd import data, evaluation, student
from joint_flow_fourfold.common import immutable

RUN = ASSETS / 'sdd_teacher_ablation_v1'
DOC = SOURCE / 'docs/research/sdd_teacher_ablation_v1'
BASE = 'fd9f51712b33b9b3a22947956e6f870f8480a0fd'
NAMES = ('A-only', 'B-only', 'Full')
FULL = data.RUN / 'student'
FTEST = data.RUN / 'test'
TEST = RUN / 'test'


def setup():
    RUN.mkdir(exist_ok=True)
    DOC.mkdir(parents=True, exist_ok=True)
    base_files = read(data.DOC / 'ARTIFACT_SHA256.json')
    for name, expected in base_files.items():
        require(digest(data.DOC/name) == expected, 'baseline archive changed: '+name)
    identity = read(FULL/'TRAIN_IDENTITY.json')
    full = read(FULL/'TRAINING_RESULT.json')
    require(full['identity'] == identity and full['selected_epoch'] == 24 and
            digest(full['selected_checkpoint']) == full['selected_sha256'] == read(data.DOC/'WEIGHTS.json')['student']['sha256'], 'Full identity')
    require(digest(data.LOCK)==read(data.DOC/'SPLIT.json')['split_sha256'], 'split identity')
    require(digest(FTEST/'SEALED.json')==read(data.DOC/'SCORE_RECEIPT.json')['seal_sha256'], 'Full seal')
    require(identity['recipe']==RECIPE, 'training recipe changed')
    immutable(DOC/'CONFIG.json',dict(base=BASE,recipe=RECIPE,variants=list(NAMES),teacher_weights={'A-only':[.25,0],'B-only':[0,.25],'Full':[.25,.25]},
              development_units='original pixels',split_sha256=digest(data.LOCK),teacher_cache=identity['cache'],
              full_sha256=full['selected_sha256'],test_seeds=list(SEEDS),K=20,
              retention='All 24 completed epochs plus best, selected, final and last. Rank the four prescribed development checkpoints only.'))
    return identity


def audit():
    identity = setup()
    history=read(FULL/'EPOCH_METRICS.json')
    with tempfile.TemporaryDirectory(dir=RUN) as tmp:
        check=Path(tmp)/'checkpoints'
        check.mkdir()
        for row in history:
            source=FULL/'checkpoints'/row['file']
            require(digest(source)==row['sha256'],'completed checkpoint changed')
            state=torch.load(source,weights_only=False,map_location='cpu')
            require(state['completed_epoch']==row['epoch'] and state['cursor']==0 and
                    {'optimizer','student','scheduler','rng','order','history','trajectory_sampler_rng','update'}<=state.keys(),'incomplete recovery')
            os.link(source,check/row['file'])
        _record_history(Path(tmp),check,history)
        require(read(check/'TOP5.json')==read(FULL/'checkpoints/TOP5.json') and _latest(check,identity)['completed_epoch']==24,'retention/recovery check')
    immutable(DOC/'RETENTION_CHECK.json',dict(retained_complete_epochs=len(history), ranked_scheduled_epochs=4, recovered_epoch=24))


def train(label):
    require(label in NAMES[:2] and (DOC/'RETENTION_CHECK.json').exists(),'variant/retention')
    identity=setup()
    assets=student.load()
    assets.dev_B=student.baseline(assets)
    folder=FULL/'teacher_cache'
    cache=TeacherCache(folder,read(folder/'MANIFEST.json'),read(folder/'TRAIN_B_SCALES.json'))
    require(cache.identity==identity['cache'] and assets.identity==identity['upstream'] and
            assets.dev_B==identity['development_B_px'],'teacher cache or reference changed')
    record=train_fold(assets,None,cache,RUN/label,teachers=label)
    require(record['completed_epochs']==24 and record['identity']==dict(identity,teacher_supervision=label),'variant identity mismatch')


def freeze():
    config=setup()
    selected={}
    for label in NAMES:
        d=FULL if label=='Full' else RUN/label
        res=read(d/'TRAINING_RESULT.json')
        expected=config if label=='Full' else dict(config,teacher_supervision=label)
        require(res['identity']==expected and res['completed_epochs']==24 and digest(res['selected_checkpoint'])==res['selected_sha256'],'invalid weight')
        selected[label]={k:res[k] for k in ('selected_checkpoint','selected_epoch','selected_sha256')}
    immutable(DOC/'FROZEN.json',{k:{'epoch':v['selected_epoch'],'sha256':v['selected_sha256']} for k,v in selected.items()})
    return selected


def predictions(path,row):
    require(digest(path)==row['sha256'],'student shard changed')
    fullrow=row['full']
    out={'Full':evaluation.validate(FTEST/fullrow['file'],fullrow)['Direct-K20']}
    with np.load(path) as z:
        require(set(z.files)==set(NAMES[:2]), 'missing student')
        for name in NAMES[:2]:
            arr=z[name]
            require(arr.shape==out['Full'].shape and arr.dtype==np.float32 and np.isfinite(arr).all(),'invalid forecast')
            out[name]=arr
    return out


@torch.no_grad()
def export(should_yield=None):
    selected=freeze()
    assets=student.load()
    students={}
    for label in NAMES[:2]:
        state=torch.load(selected[label]['selected_checkpoint'],weights_only=False,map_location='cpu')
        model=Student().cuda().eval().requires_grad_(False)
        model.load_state_dict(state['student'],strict=True)
        students[label]=model
    reader=FormalData(assets.split,'export',verify=False)
    fullseal=read(FTEST/'SEALED.json')
    fullrows={(v['seed'],v['window']):v for v in fullseal['rows']}
    require(len(fullrows)==9995 and fullseal['identity']==read(data.DOC/'FROZEN.json'),'Full population')
    freeze_sha=digest(DOC/'FROZEN.json')
    rows=[]
    for seed in SEEDS:
        for ordinal,idx in enumerate(assets.split[evaluation.TEST+'_indices']):
            if should_yield and should_yield():
                return False
            full=fullrows[seed,ordinal]
            key=window_key(assets.split,idx)
            member=assets.split['members'][idx]
            require(full['member_sha256']==key and full['n']==len(member['agent_ids']),'Full alignment')
            path=TEST/f'{seed}/{ordinal:04d}.npz'
            row=dict(window=ordinal,seed=seed,n=full['n'],member_sha256=key,full=full,freeze_sha256=freeze_sha,file=str(path.relative_to(TEST)))
            side=path.with_suffix('.json')
            if side.exists():
                old=read(side)
                require(all(old[k]==v for k,v in row.items()) and digest(path)==old['sha256'],'invalid partial shard')
                row=old
            else:
                obs=reader.batch([idx],evaluation.TEST,truth=False).to('cuda')
                require(obs.valid.all() and not obs.future.count_nonzero() and list(obs.agent_ids[0])==member['agent_ids'],'observed-only alignment')
                arrays={k:_predict(assets,m,obs,key,seed)[0].cpu().numpy() for k,m in students.items()}
                path.parent.mkdir(parents=True,exist_ok=True)
                tmp=path.with_suffix('.tmp.npz')
                np.savez_compressed(tmp,**arrays)
                tmp.replace(path)
                row['sha256']=digest(path)
                write(side,row)
            rows.append(row)
            if should_yield and (ordinal % 25 == 0 or ordinal == 1998):
                write(TEST/'PROGRESS.json',dict(seed=seed,completed_pairs=len(rows),total_pairs=9995))
    require(len(rows)==9995,'partial export')
    for row in rows:
        predictions(TEST/row['file'],row)
    immutable(TEST/'SEALED.json',dict(rows=rows,freeze_sha256=freeze_sha,full_seal_sha256=digest(FTEST/'SEALED.json')))
    return True


def score():
    torch.set_num_threads(1)
    rows=read(TEST/'SEALED.json')['rows']
    table=evaluation.score(read(data.LOCK),rows,directory=TEST,doc=DOC,models=NAMES,read_arrays=predictions)
    def records(path):
        with path.open() as handle:
            return list(csv.DictReader(handle))
    old={(v['group'],v['seed']):v for v in records(data.DOC/'PER_SEED.csv')}
    per=records(DOC/'PER_SEED.csv')
    for r in per:
        archived=old[r['group'],r['seed']]
        for m in METRICS:
            require(abs(float(archived['Direct-K20_'+m])-float(r['Full_'+m]))<1e-8,'Full replay changed')
    counts={'all':(1999,2829), 'N=1':(1472,1472), 'N=2-8':(523,1309), 'N>=9':(4,48)}
    for row in per:
        require((int(row['windows']),int(row['people']))==counts[row['group']],'group coverage changed')
    archived_windows=records(data.DOC/'PER_WINDOW.csv')
    window_rows=records(DOC/'PER_WINDOW.csv')
    require(len(window_rows)==len(archived_windows)==9995,'window count changed')
    for original,current in zip(archived_windows,window_rows,strict=True):
        require(all(original[k]==current[k] for k in ('window','seed','group','n')), 'window key changed')
        require(all(abs(float(original['Direct-K20_'+k])-float(current['Full_'+k]))<1e-7 for k in METRICS),'Full window replay mismatch')
    paired=[]
    for group in evaluation.GROUPS:
        for variant in NAMES[:2]:
            ds=[{m:float(r['Full_'+m])-float(r[variant+'_'+m]) for m in METRICS} for r in per if r['group']==group]
            require(len(ds)==5,'seed coverage')
            row=dict(group=group,comparison='Full minus '+variant)
            for m in METRICS:
                row[m]=mean(v[m] for v in ds)
                row[m+'_sd']=stdev(v[m] for v in ds)
            paired.append(row)
    evaluation.csvwrite(DOC/'PAIRED.csv',paired)
    main=[r for r in table if r['model'] in NAMES]
    evaluation.csvwrite(DOC/'MAIN_TABLES.csv',main)
    lines=['# SDD 双教师消融','', '五个推理种子分别评 K=20。单位为原图像素。']
    for group in evaluation.GROUPS:
        part=[r for r in main if r['group']==group]
        lines+=['',f"## {group}（{part[0]['windows']} 窗，{part[0]['people']} 人次）",'','| 学生 | JADE | JFDE | minADE | minFDE |','|---|---:|---:|---:|---:|']
        for r in part:
            lines.append('| '+' | '.join([r['model']]+[f"{r[m+'_px']:.4f}" for m in METRICS])+' |')
    lines+=['','2–8 人组的同种子配对结果（均值 ± 样本标准差，px）：']
    for r in paired:
        if r['group']=='N=2-8':
            lines.append(f"- {r['comparison']}：JFDE {r['JFDE']:+.4f} ± {r['JFDE_sd']:.4f}，minFDE {r['minFDE']:+.4f} ± {r['minFDE_sd']:.4f}。")
    lines+=['','N≥9 仅四窗，作描述性报告。联合项按窗等权，边缘项按人次加权。Full 复用 S24 与 9,995 个封存预测。新增两次独立训练，每次 24 轮。','','复现命令：从本分支运行 `bash direct_k20/sdd/teacher_ablation/run.sh`。']
    teachers=[row for row in records(data.DOC/'SUMMARY.csv') if row['model'] in ('A','B')]
    evaluation.csvwrite(DOC/'TEACHER_REFERENCE.csv',teachers)
    lines+=['','## 教师参考','', '下列全体测试指标来自冻结的教师本身。','','| 教师 | JADE | JFDE | minADE | minFDE |','|---|---:|---:|---:|---:|']
    for row in teachers:
        if row['group']=='all':
            lines.append('| '+' | '.join([row['model']]+[f"{float(row[m+'_px']):.4f}" for m in METRICS])+' |')
    selection=[]
    for name in NAMES:
        directory=FULL if name=='Full' else RUN/name
        record=read(directory/'TRAINING_RESULT.json')
        for epoch in read(directory/'EPOCH_METRICS.json'):
            if epoch['dev']:
                selection.append(dict(student=name,epoch=epoch['epoch'],sha256=epoch['sha256'],
                       selected=epoch['epoch']==record['selected_epoch'],max_ratio=epoch['dev']['max_ratio'],
                       mean_ratio=epoch['dev']['mean_ratio'],**{k+'_px':epoch['dev']['metrics'][k] for k in METRICS}))
    evaluation.csvwrite(DOC/'SELECTION.csv',selection)
    lines+=['', '各生效权重的轮次和 SHA256 见 FROZEN.json，全部候选轮次的开发集成绩见 SELECTION.csv。']
    (DOC/'README.md').write_text('\n'.join(lines)+'\n')
    receipt=read(DOC/'SCORE_RECEIPT.json')
    receipt.update(full_replay_per_seed_groups=20,full_new_ddim_calls=0,additional_student_trainings=2,paired_sha256=digest(DOC/'PAIRED.csv'))
    write(DOC/'SCORE_RECEIPT.json',receipt)


if __name__=='__main__':
    phase=sys.argv[1]
    if phase=='train':
        train(sys.argv[2])
    else:
        {'audit':audit,'export':export,'score':score}[phase]()
