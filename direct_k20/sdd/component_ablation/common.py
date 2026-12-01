import csv
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from bcep.contracts import canonical_hash, digest, require
from bcep_joint.common import read, write
from direct_k20.common import ASSETS, SOURCE, SEEDS, window_key
from direct_k20.model import QUERY_PERMUTATION_SALT
from direct_k20.sdd import data, evaluation
from direct_k20.train import METRICS, RECIPE
from joint_flow_fourfold.common import immutable

BASE='4e2a828afc0a5b48af337f8ea56c807b3768b5f0'
BRANCH='experiment/sdd-direct-k20-component-ablation'
RUN=ASSETS/'sdd_component_ablation_v1'
DOC=SOURCE/'docs/research/sdd_component_ablation_v1'
FULL=data.RUN/'student'
FTEST=data.RUN/'test'
LABELS=('S1','S2','B1','B2','Line')
MODELS=('Full',*LABELS)
COUNTS={'all':(1999,2829),'N=1':(1472,1472),'N=2-8':(523,1309),'N>=9':(4,48)}
FULL_SHA='0acaaf06f217558e54c64fff905eaf911407086066cf62cb09eb64c02e5d8976'
ATOL=RTOL=1e-6

def records(path):
    with Path(path).open() as f:return list(csv.DictReader(f))

def source_identity():
    paths=[SOURCE/p for p in ('direct_k20/model.py','direct_k20/train.py','direct_k20/evaluate.py','ebjd/denoiser.py','ebjd/sampling.py','ebjd/metrics.py')]
    paths+=list(Path(__file__).parent.glob('*.py'))+list(Path(__file__).parent.glob('*.sh'))
    value=dict(files={str(p.relative_to(SOURCE)):digest(p) for p in sorted(paths)})
    immutable(DOC/'CODE_IDENTITY.json',value)
    return value

def setup():
    RUN.mkdir(parents=True,exist_ok=True);DOC.mkdir(parents=True,exist_ok=True)
    full=read(FULL/'TRAINING_RESULT.json');identity=read(FULL/'TRAIN_IDENTITY.json')
    require(full['identity']==identity and full['selected_epoch']==24 and
            full['selected_sha256']==digest(full['selected_checkpoint'])==FULL_SHA,'Full checkpoint changed')
    for name,h in read(data.DOC/'ARTIFACT_SHA256.json').items():
        require(digest(data.DOC/name)==h,'Full archive changed: '+name)
    require(digest(data.LOCK)==read(data.DOC/'SPLIT.json')['split_sha256'],'split changed')
    require(identity['recipe']==RECIPE,'original recipe differs')
    require(digest(FTEST/'SEALED.json')==read(data.DOC/'SCORE_RECEIPT.json')['seal_sha256'],'Full seal differs')
    summary=next(r for r in records(data.DOC/'SUMMARY.csv') if r['group']=='all' and r['model']=='Direct-K20')
    require([f'{float(summary[m+"_px"]):.4f}' for m in METRICS]==['9.5210','14.7648','8.3196','12.3455'],'Full archived scores differ')
    config=dict(base=BASE,branch=BRANCH,dataset='SDD',training_runs_max=2,recipe=RECIPE,
        full_epoch=24,full_sha256=FULL_SHA,full_seal_sha256=digest(FTEST/'SEALED.json'),
        split_sha256=digest(data.LOCK),train_windows=5162,dev_windows=558,
        dev_videos=['gates_1','gates_6','bookstore_2'],test_counts={k:list(v) for k,v in COUNTS.items()},
        test_seeds=list(SEEDS),K=20,DDIM_steps=20,eta=0,precision='FP32',
        interventions={'S1':'Student edge skipped; interaction=zeros_like(personal)',
            'S2':'Independent identity-keyed query permutations before personal; same-slot edge retained',
            'B1':'S24 ordered endpoints/noise; disable hidden += gate*physical_feedback only',
            'B2':'S24 ordered endpoints/noise; last three blocks combined=observed only',
            'Line':'S24 ordered endpoints; linear interpolation from last observation; final frame exact'},
        query_salt=QUERY_PERMUTATION_SALT,query_key='salt, observed scene prefix and start frame, stable agent ID, source query index; SHA256 sort; N=1 identity',
        teacher_supervision='Full TA/TB=.25; unchanged ground-truth and trajectory losses',
        initialization='Same seed 3201 and exact Full constructor parameter draw order; no S24 warm start',
        retention='Retain all 24 complete resumable epoch snapshots plus selected/best/final/last. TOP5 ranks only the four prescribed dev-evaluated epochs; no fifth evaluation or fabricated rank.',
        paired_difference='variant minus Full in pixels; ddof=1 over five paired seed differences',
        endpoint_tolerance=dict(atol_m=ATOL,rtol=RTOL,metric_atol_px=ATOL,metric_rtol=RTOL),
        gpu_policy=dict(max_own_workers=2,max_global_workers=3,minimum_free_MiB=5000,
                        yield_below_MiB=2000,allocator_fraction=.27,OOM_recovery='same last checkpoint, reduce own concurrency'),
        output_scope='One fixed component comparison, no threshold/checkpoint search beyond prescribed development selector')
    immutable(DOC/'CONFIG.json',config)
    return identity

def full_rows():
    seal=read(FTEST/'SEALED.json')
    rows=seal['rows']
    require(len(rows)==len({(r['seed'],r['window']) for r in rows})==9995,'Full incomplete')
    return rows

def full_array(row):return evaluation.validate(FTEST/row['file'],row)['Direct-K20']

def variant_array(label,row):
    root=RUN/label/'test';path=root/row['file']
    require(digest(path)==row['sha256'],'prediction checksum differs')
    with np.load(path,allow_pickle=False) as z:
        require(z.files==['paths'],'unexpected prediction fields');arr=z['paths']
    require(arr.dtype==np.float32 and arr.shape==(20,row['n'],12,2) and np.isfinite(arr).all(),'invalid prediction')
    return arr

def progress(stage,**kw):
    r=dict(stage=stage,unix=time.time(),**kw);write(RUN/'PROGRESS.json',r);print(r,flush=True)

def freeze(label):
    setup()
    if label in ('S1','S2'):
        tr=read(RUN/label/'TRAINING_RESULT.json')
        require(tr['completed_epochs']==24 and tr['selected_sha256']==digest(tr['selected_checkpoint']) and
                tr['identity']['component_intervention']['name']==label,'student freeze mismatch')
        result=dict(label=label,epoch=tr['selected_epoch'],sha256=tr['selected_sha256'],checkpoint=tr['selected_checkpoint'])
    else:
        tr=read(FULL/'TRAINING_RESULT.json')
        result=dict(label=label,epoch=24,sha256=FULL_SHA,checkpoint=tr['selected_checkpoint'])
    result.update(config_sha256=digest(DOC/'CONFIG.json'),source_sha256=canonical_hash(source_identity()))
    immutable(RUN/label/'FROZEN.json',result)
    public={k:v for k,v in result.items() if k!='checkpoint'}
    immutable(DOC/label/'FROZEN.json',public)
    return result

def should_yield():
    return (RUN/os.environ.get('SDD_COMPONENT_TASK','controller')/'YIELD_GPU').exists()
