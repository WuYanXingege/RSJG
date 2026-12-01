"""Fold-local identities; all Full predictions are native learned K20."""
import csv
import json
import os
import subprocess
from pathlib import Path
from bcep.contracts import canonical_hash,digest,require
from bcep_joint.common import read,write
from direct_k20 import common as base
from direct_k20.assets import TeacherCache
from direct_k20.evaluate import verify_export
from direct_k20.references import FORMAL,_discover_fold
from direct_k20.train import METRICS,RECIPE
from joint_flow_fourfold.common import immutable

SRC=base.SOURCE
FOLDS=('univ','hotel','zara2')
ALL_FOLDS=('eth','hotel','univ','zara1','zara2')
FOLD=os.environ.get('DK20_ABLATION_FOLD','univ')
require(FOLD in FOLDS,'unknown new ablation fold')
ROOT_RUN=base.ASSETS/'ethucy_fivefold_teacher_ablation_v1'
ROOT_DOC=SRC/'docs/research/continuous_joint_flow/ethucy_fivefold_teacher_ablation_v1'
RUN=ROOT_RUN/FOLD
DOC=ROOT_DOC/FOLD
ORIGINAL=base.RUN/FOLD
EARLY=base.RUN
FULL=ORIGINAL/'test'
ARCHIVE='docs/research/continuous_joint_flow/direct_k20_joint_20261126'
ARCHIVE_SHA='03849f58392865ccad823e4cb0b58e3ef0778132'
BASE_SHA='6c0bb6d72ceac43ab8e1a774bc0afeb67ae5ff34'
MODELS=('A-only','B-only','Full')
GROUPS=('all','single','multi','N_2_8','N_ge_9')
SEEDS=base.SEEDS
BRANCH='experiment/ethucy-fivefold-dual-teacher-ablation'


def archive(name):
    return subprocess.check_output(['git','show',f'{ARCHIVE_SHA}:{ARCHIVE}/{name}'],cwd=SRC)


PINNED=json.loads(archive('FROZEN_STUDENTS.json'))['folds'][FOLD]
FULL_SHA=PINNED['selected_sha256']
FULL_EPOCH=PINNED['selected_epoch']
require(FULL_EPOCH=={'univ':16,'hotel':24,'zara2':24}[FOLD],'Full epoch differs')


def in_group(n,g):
    return g=='all' or (g=='single' and n==1) or (g=='multi' and n>1) or (g=='N_2_8' and 2<=n<=8) or (g=='N_ge_9' and n>=9)


def counts():
    rows=[r for r in read(FULL/'PREDICTIONS_FROZEN.json')['rows'] if r['seed']==2035]
    result={g:(sum(in_group(r['n'],g) for r in rows),sum(r['n'] for r in rows if in_group(r['n'],g))) for g in GROUPS}
    expected={'univ':(947,0,947,40,907),'hotel':(445,144,301,301,0),'zara2':(998,77,921,707,214)}[FOLD]
    require(tuple(result[g][0] for g in GROUPS)==expected,'official observed population differs')
    return result


COUNTS=counts()


def csvwrite(name,rows,directory=None):
    folder=DOC if directory is None else Path(directory)
    folder.mkdir(parents=True,exist_ok=True)
    path=folder/name;tmp=path.with_suffix('.tmp')
    require(bool(rows),'empty CSV')
    with tmp.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    tmp.replace(path)


def reference():
    return _discover_fold(FOLD,read(FORMAL/'FROZEN_MODELS.json'))


def full_rows(ref):
    official=json.loads(archive('SCORE_RECEIPT.json'))
    frozen=read(EARLY/'FROZEN_STUDENTS.json')['folds'][FOLD]
    require(all(frozen[k]==PINNED[k] for k in ('selected_epoch','selected_sha256','training_receipt_sha256')),'Full identity changed')
    require(PINNED['selected_checkpoint']==frozen['selected_checkpoint'] or PINNED['selected_checkpoint']=='<host-path-sha256:'+canonical_hash(frozen['selected_checkpoint'])+'>','archived host path identity differs')
    require(official['global_prediction_seal_sha256']==digest(EARLY/'ALL_PREDICTIONS_SEALED.json')
            and digest(EARLY/'FROZEN_STUDENTS.json')==read(EARLY/'ALL_PREDICTIONS_SEALED.json')['freeze_barrier_sha256'],'historical seal changed')
    require(official['output_sha256']['PER_SEED.csv']==digest(EARLY/'PER_SEED.csv'),'archive score mismatch')
    require(digest(frozen['selected_checkpoint'])==FULL_SHA,'Full checkpoint mismatch')
    rows,proof=verify_export(FOLD,ref,FULL,EARLY/'FROZEN_STUDENTS.json',frozen)
    require(proof['sha256']==read(EARLY/'ALL_PREDICTIONS_SEALED.json')['folds'][FOLD]['sha256'],'Full seal mismatch')
    return rows,proof


def cache(assets):
    folder=ORIGINAL/'cache/teacher_cache';old=read(ORIGINAL/'training/TRAIN_IDENTITY.json')
    obj=TeacherCache(folder,read(folder/'MANIFEST.json'),read(folder/'TRAIN_B_SCALES.json'))
    require(old['upstream']==assets.identity and old['cache']==obj.identity and old['recipe']==RECIPE,'teacher or recipe mismatch')
    require(tuple(assets.split['train_indices'])==obj.indices and all(r['member_sha256']==canonical_hash(assets.split['members'][i]) and
        r['record_sha256']==assets.split['records'][i]['sha256'] for i,r in obj.rows.items()),'train membership mismatch')
    return obj


def config():
    DOC.mkdir(parents=True,exist_ok=True);RUN.mkdir(parents=True,exist_ok=True)
    upstream=read(ORIGINAL/'training/TRAIN_IDENTITY.json')
    result=dict(fold=FOLD,base_commit=BASE_SHA,standard_commit=ARCHIVE_SHA,
        full_checkpoint_epoch=FULL_EPOCH,full_checkpoint_sha256=FULL_SHA,full_candidates='native learned K20; no CV or routing',
        upstream=upstream['upstream'],teacher_cache=upstream['cache'],standard_recipe=RECIPE,
        teacher_coefficients={'A-only':[.25,0],'B-only':[0,.25],'Full':[.25,.25]},
        normalization='unchanged: TA/(20*people*BminFDE); TB/(20*multi_windows*BJFDE); joint window-equal and marginal person-weighted',
        singletons='TB skipped; original truth and sampled trajectory losses retained',
        train_seed=3201,dev_seed=2035,test_seeds=list(SEEDS),K=20,epochs=24,
        selection='minimum(maximum B-normalized dev ratio, mean ratio, epoch), only epochs 12/16/20/24',
        groups={g:dict(windows=n,people=a) for g,(n,a) in COUNTS.items()},
        retention='All 24 complete resumable epoch snapshots plus selected/best/final/last. TOP5 uses only the four prescribed validation epochs; no fifth validated snapshot is invented.',
        shuffle=dict(repetitions=32,rng=f'PCG64 SHA256 [{FOLD}-full-permute-v1, seed, anonymous_window, kind]',new_DDIM=0),
        decomposition='L=window mean of per-person minimum FDE, G=JFDE-L; both window-equal',
        gpu_policy=dict(max_workers_per_gpu=3,memory_fraction=.27,start_min_free_MiB=4500,yield_min_free_MiB=1500),
        training_runs_allowed_this_fold=2)
    immutable(DOC/'CONFIG.json',result)


def freeze_source():
    target=ROOT_DOC/'CODE_IDENTITY.json'
    if target.exists():
        record=read(target)
        require(all(digest(SRC/n)==h for n,h in record['files'].items()),'frozen source changed')
        return record
    paths=sorted((SRC/'direct_k20/fivefold_teacher_ablation').glob('*.py'))+sorted((SRC/'direct_k20/fivefold_teacher_ablation').glob('*.sh'))
    paths += [SRC/p for p in ('direct_k20/model.py','direct_k20/train.py','direct_k20/assets.py','direct_k20/evaluate.py','ebjd/metrics.py')]
    record=dict(source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=SRC,text=True).strip(),
        files={str(p.relative_to(SRC)):digest(p) for p in paths})
    immutable(target,record);return record
