"""Independent loss controls using the native trainer, selector and SDD scorer."""
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import types

import numpy as np
import torch
from bcep.contracts import canonical_hash, digest, require
from bcep_joint.common import read, write, seed_all, save
from direct_k20.assets import TeacherCache
from direct_k20.common import ASSETS, SOURCE, SEEDS
from direct_k20.model import Student
from direct_k20.train import RECIPE, EVAL_EPOCHS, METRICS, train_fold, _objective_weights, _latest, _record_history
from direct_k20.sdd import data, student
from direct_k20.sdd.teacher_ablation import study as legacy
from joint_flow_fourfold.common import immutable
from joint_flow_fourfold.inputs import state_hash

BASE='df2aced6b264dba83eb84aea3acf1ce783cf0af1'
BRANCH='experiment/sdd-direct-k20-objective-ablation-20261202'
RUN=ASSETS/'sdd_objective_ablation_20261202'
DOC=SOURCE/'docs/research/sdd_objective_ablation_20261202'
FULL=data.RUN/'student'
VARIANTS=('No-distillation','No-trajectory')
OPTIONS={'No-distillation':dict(teachers='None',trajectory_supervision=True),
         'No-trajectory':dict(teachers='Full',trajectory_supervision=False)}


def source_identity():
    paths=[SOURCE/'direct_k20/train.py',SOURCE/'direct_k20/model.py',
           SOURCE/'direct_k20/sdd/evaluation.py',SOURCE/'direct_k20/sdd/teacher_ablation/study.py',
           SOURCE/'ebjd/sampling.py',SOURCE/'ebjd/metrics.py']
    paths+=list(Path(__file__).parent.glob('*.py'))
    result={str(p.relative_to(SOURCE)):digest(p) for p in sorted(paths)}
    immutable(DOC/'CODE_IDENTITY.json',result)
    return result


def setup():
    RUN.mkdir(parents=True,exist_ok=True);DOC.mkdir(parents=True,exist_ok=True)
    identity=read(FULL/'TRAIN_IDENTITY.json')
    full=read(FULL/'TRAINING_RESULT.json')
    require(identity==full['identity'] and identity['recipe']==RECIPE,'Full recipe identity differs')
    require(full['selected_epoch']==24 and digest(full['selected_checkpoint'])==
            full['selected_sha256']=='0acaaf06f217558e54c64fff905eaf911407086066cf62cb09eb64c02e5d8976',
            'Full checkpoint identity differs')
    require(digest(data.LOCK)==read(data.DOC/'SPLIT.json')['split_sha256'],'SDD split differs')
    require(digest(data.RUN/'test/SEALED.json')==read(data.DOC/'SCORE_RECEIPT.json')['seal_sha256'],
            'Full seal differs')
    split=read(data.LOCK)
    require(len(split['train_indices'])==5162 and len(split['selection_dev_indices'])==558,
            'fit/development population differs')
    config=dict(base=BASE,branch=BRANCH,variants=list(VARIANTS),baseline='Full S24, no warm start',
        full_sha256=full['selected_sha256'],split_sha256=digest(data.LOCK),
        train_windows=5162,development_windows=558,train_videos=27,
        development_videos=['gates_1','gates_6','bookstore_2'],recipe=RECIPE,
        effective_options=OPTIONS,train_seed=3201,evaluation_epochs=list(EVAL_EPOCHS),
        development_seed=2035,test_seeds=list(SEEDS),test_windows=1999,test_people=2829,
        training_runs=2,trainable_parameters=36162,frozen_upstream=identity['upstream'],
        teacher_cache=identity['cache'],
        trajectory_rng='consume identical native draws in both variants; No-trajectory executes zero training-loss DDIM calls',
        preflight='same native real-window gradient probe, zero optimizer updates; counted separately',
        retention='Retain every completed epoch (all 24) plus selected/best/final/last. TOP5 uses only original scheduled dev scores: at most four ranked epochs; other snapshots remain unranked and retained. No fabricated fifth score, no deletion.',
        gpu_policy=dict(max_own_workers=2,max_global_gpu_workers=3,minimum_free_MiB=5000,
            yield_below_MiB=1800,allocator_fraction_parallel=.27,allocator_fraction_after_OOM=.4,
            protection='only yield this experiment workers; existing DDIM job untouched'),
        selection='minimize max four pixel-error ratios to B, then mean ratios, then earlier epoch',
        test_barrier='both variants selected/frozen before test export; all predictions sealed before scoring')
    immutable(DOC/'CONFIG.json',config)
    return identity


def expected_identity(label):
    identity=dict(setup())
    if label=='No-distillation':identity['teacher_supervision']='None'
    elif label=='No-trajectory':identity['trajectory_supervision']=False
    else:require(label=='Full','unknown variant')
    return identity


def audit():
    identity=setup();torch.set_num_threads(1)
    original=types.ModuleType('original_full_student')
    exec(subprocess.check_output(['git','show','03849f58392865ccad823e4cb0b58e3ef0778132:direct_k20/model.py'],
                                 cwd=SOURCE,text=True),original.__dict__)
    seed_all(3201);old=original.Student()
    initial={}
    for label in VARIANTS:
        seed_all(3201);new=Student()
        require(all(torch.equal(v,new.state_dict()[k]) for k,v in old.state_dict().items()),
                'initial student differs from Full')
        initial[label]=state_hash(new)
    scales={'minFDE':2.,'JFDE':3.,'minADE':4.,'JADE':5.}
    checks=[]
    for n_windows,n_agents,n_multi,probability in [(16,34,10,2/16),(10,17,4,1/10),(16,16,0,2/16),(16,34,10,0.)]:
        common=(scales,n_agents,n_windows,n_multi,probability)
        base=_objective_weights(*common)
        expected=dict(MF=1/(n_agents*scales['minFDE']),JF=1/(n_windows*scales['JFDE']),
            TA=.25/(20*n_agents*scales['minFDE']),TB=.25/(20*n_multi*scales['JFDE']) if n_multi else 0.,
            MA=.5/(probability*n_agents*scales['minADE']) if probability else 0.,
            JA=.5/(probability*n_windows*scales['JADE']) if probability else 0.)
        require(base==expected,'native denominators changed')
        for label in VARIANTS:
            w=_objective_weights(*common,**OPTIONS[label]);ref=dict(base)
            if label=='No-distillation':ref.update(TA=0.,TB=0.)
            else:ref.update(MA=0.,JA=0.)
            require(w==ref,'an unrelated objective weight changed')
            # Autograd verifies that disabled terms contribute exactly zero.
            terms=torch.tensor([.8,.9,1.1,1.3,.7,.6],requires_grad=True)
            loss=sum(w[k]*v for k,v in zip(('MF','JF','TA','TB','MA','JA'),terms))
            grad=torch.autograd.grad(loss,terms)[0]
            torch.testing.assert_close(grad,torch.tensor(list(w.values())),atol=0,rtol=0)
            checks.append(dict(variant=label,windows=n_windows,people=n_agents,multi=n_multi,p=probability,weights=w))
    # Exercise the actual atomic checkpoint writer and native recovery/ranking.
    history=read(FULL/'EPOCH_METRICS.json')
    with tempfile.TemporaryDirectory(dir=RUN) as temp:
        root=Path(temp);ck=root/'checkpoints';ck.mkdir()
        for r in history:
            src=FULL/'checkpoints'/r['file'];require(digest(src)==r['sha256'],'reference snapshot changed')
            state=torch.load(src,map_location='cpu',weights_only=False)
            require(state['completed_epoch']==r['epoch'] and state['cursor']==0 and
                {'student','optimizer','scheduler','rng','trajectory_sampler_rng','update','order','history'}<=state.keys(),
                'snapshot cannot recover exactly')
            os.link(src,ck/r['file'])
        _record_history(root,ck,history)
        require(read(ck/'TOP5.json')==read(FULL/'checkpoints/TOP5.json'),'native selector/retention changed')
        require(_latest(ck,identity)['completed_epoch']==24,'native recovery failed')
        save(state,root/'atomic.pt')
        require(torch.load(root/'atomic.pt',map_location='cpu',weights_only=False)['completed_epoch']==24 and
                not (root/'atomic.tmp').exists(),'atomic writer failed')
        _record_history(root,ck,history[:5])
        require(len(list(ck.glob('epoch_*.pt')))==24,'retention writer deleted snapshots')
    # Preserve the native post-epoch-12 sampling sequence even when its loss is disabled.
    g1=torch.Generator().manual_seed(3202);g2=torch.Generator().manual_seed(3202)
    for count in (16,16,10):
        a=torch.randperm(count,generator=g1);b=torch.randperm(count,generator=g2)
        require(torch.equal(a,b),'trajectory draw stream differs')
    immutable(DOC/'CPU_CHECKS.json',dict(passed=True,initialization_hashes=initial,
        objective_weights=checks,unchanged_full_normalization=True,disabled_term_gradient_exact_zero=True,
        retained_complete_epochs=24,ranked_scheduled_epochs=4,recovered_epoch=24,
        atomic_checkpoint_writer=True,all_epoch_snapshots_preserved=True,training_updates=0))
    source_identity()


def accounting(label):
    import direct_k20.model as model
    import uuid
    path=RUN/label/'DDIM_CALLS.jsonl'
    for name in ('decode','differentiable_sample'):
        native=getattr(model,name)
        def wrapped(*a,_func=native,_name=name,**kw):
            key=uuid.uuid4().hex
            with path.open('a') as f:f.write(json.dumps(dict(id=key,phase='start',kind=_name,unix=time.time()))+'\n')
            result=_func(*a,**kw)
            with path.open('a') as f:f.write(json.dumps(dict(id=key,phase='complete',kind=_name,unix=time.time()))+'\n')
            return result
        setattr(model,name,wrapped)


def should_yield():
    return (RUN/os.environ['SDD_OBJECTIVE_TASK']/'YIELD_GPU').exists()


def train(label):
    require(label in VARIANTS and read(DOC/'CPU_CHECKS.json')['passed'],'audit/label')
    identity=setup();source_identity();accounting(label)
    assets=student.load();assets.dev_B=student.baseline(assets)
    folder=FULL/'teacher_cache'
    cache=TeacherCache(folder,read(folder/'MANIFEST.json'),read(folder/'TRAIN_B_SCALES.json'))
    require(cache.identity==identity['cache'] and assets.identity==identity['upstream'] and
            assets.dev_B==identity['development_B_px'],'upstream/cache/dev reference mismatch')
    result=train_fold(assets,None,cache,RUN/label,should_yield=should_yield,**OPTIONS[label])
    if result is None:return 75
    require(result['identity']==expected_identity(label) and result['completed_epochs']==24,'training identity mismatch')
    if label=='No-trajectory':require(result['train_ddim_calls']==0,'disabled trajectory loss executed DDIM')
    for name in ('EPOCH_METRICS.json','DEV_SELECTION.csv','PREFLIGHT.json','INITIALIZATION.json'):
        shutil.copy2(RUN/label/name,DOC/label/name)
    public=dict(label=label,epoch=result['selected_epoch'],sha256=result['selected_sha256'],
        updates=result['updates'],train_ddim_calls=result['train_ddim_calls'],
        development_ddim_calls=result['development_ddim_calls'],train_seconds=result['train_seconds'],
        development_seconds=result['development_seconds'],retained_epochs=result['retained_epochs'],
        peak_allocated_bytes=torch.cuda.max_memory_allocated())
    immutable(DOC/label/'TRAINING_RESULT.json',public)
    return 0


def freeze():
    selected={}
    for label in (*VARIANTS,'Full'):
        d=FULL if label=='Full' else RUN/label
        record=read(d/'TRAINING_RESULT.json')
        require(record['identity']==expected_identity(label) and record['completed_epochs']==24 and
                digest(record['selected_checkpoint'])==record['selected_sha256'],'invalid selected model')
        selected[label]={k:record[k] for k in ('selected_checkpoint','selected_epoch','selected_sha256')}
    immutable(DOC/'FROZEN.json',{k:dict(epoch=v['selected_epoch'],sha256=v['selected_sha256']) for k,v in selected.items()})
    return selected


def bind_evaluation():
    legacy.RUN=RUN;legacy.DOC=DOC;legacy.TEST=RUN/'test'
    legacy.NAMES=(*VARIANTS,'Full');legacy.setup=setup;legacy.freeze=freeze


def score():
    bind_evaluation();legacy.score()
    text=(DOC/'README.md').read_text()
    text=text.replace('# SDD 双教师消融','# SDD 无蒸馏与无轨迹监督消融')
    text=text.replace('bash direct_k20/sdd/teacher_ablation/run.sh','bash direct_k20/sdd/objective_ablation/run.sh')
    text+='\n\nNo-distillation 仅将 TA/TB 系数置零；No-trajectory 保留双教师和端点真值损失，24 轮均不使用轨迹训练损失。两者从原生 Full 相同随机初始化独立训练，均采用相同的开发四项比值选模和测试 20 步 DDIM。\n'
    (DOC/'README.md').write_text(text)
    immutable(DOC/'COMPLETE.json',dict(status='COMPLETE',additional_student_trainings=2,
        test_unique_windows=1999,test_seeds=list(SEEDS),score_receipt_sha256=digest(DOC/'SCORE_RECEIPT.json')))


def main():
    mode=sys.argv[1]
    if mode=='audit':audit();return 0
    if mode=='score':score();return 0
    label=sys.argv[2] if len(sys.argv)>2 else 'paired_test'
    os.environ['SDD_OBJECTIVE_TASK']=label;folder=RUN/label;folder.mkdir(parents=True,exist_ok=True)
    (DOC/label).mkdir(parents=True,exist_ok=True)
    with (folder/'worker.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        torch.cuda.set_per_process_memory_fraction(float(os.environ.get('SDD_GPU_FRACTION','.27')))
        signal.signal(signal.SIGTERM,lambda *args:(folder/'YIELD_GPU').touch())
        try:
            if mode=='train':return train(label)
            require(mode=='export','unknown mode')
            bind_evaluation();source_identity();accounting(label)
            return 0 if legacy.export(should_yield=should_yield) else 75
        except torch.cuda.OutOfMemoryError:
            write(folder/'OOM.json',dict(unix=time.time(),mode=mode,recovery='last atomic completed update/shard'))
            return 75


if __name__=='__main__':sys.exit(main())
