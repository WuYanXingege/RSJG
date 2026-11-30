"""Identities of the original ETH student, teachers, test export and cache."""
import csv
import json
import subprocess
from pathlib import Path

from bcep.contracts import canonical_hash, digest, require
from bcep_joint.common import read, write
from direct_k20 import common as base
from direct_k20.assets import TeacherCache
from direct_k20.evaluate import verify_export
from direct_k20.references import FORMAL, _discover_fold
from direct_k20.train import METRICS, RECIPE
from joint_flow_fourfold.common import immutable

SRC=base.SOURCE
RUN=base.ASSETS/'eth_direct_k20_teacher_ablation_v1'
DOC=SRC/'docs/research/continuous_joint_flow/eth_direct_k20_teacher_ablation_v1'
ORIGINAL=base.RUN/'eth'
EARLY=base.RUN
FULL=EARLY/'eth/test'
ARCHIVE='docs/research/continuous_joint_flow/direct_k20_joint_20261126'
ARCHIVE_SHA='03849f58392865ccad823e4cb0b58e3ef0778132'
MODELS=('A-only','B-only','Full')
GROUPS=('all','single','multi','N_ge_9')
COUNTS={'all':(253,364),'single':(183,183),'multi':(70,181),'N_ge_9':(0,0)}
FULL_SHA='40375f4e25e2aec1b61951e1f86ea9a25cb5e974baa61c51546b17c081988a13'
SEEDS=base.SEEDS
BRANCH='experiment/eth-direct-k20-dual-teacher-ablation'


def archive(name):
    return subprocess.check_output(['git','show',f'{ARCHIVE_SHA}:{ARCHIVE}/{name}'],cwd=SRC)


def csvwrite(name,rows):
    DOC.mkdir(parents=True,exist_ok=True)
    path=DOC/name
    tmp=path.with_suffix('.tmp')
    with tmp.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def reference():
    return _discover_fold('eth',read(FORMAL/'FROZEN_MODELS.json'))


def full_rows(ref):
    official=json.loads(archive('SCORE_RECEIPT.json'))
    frozen=read(EARLY/'FROZEN_STUDENTS.json')['folds']['eth']
    require(official['global_prediction_seal_sha256']==digest(EARLY/'ALL_PREDICTIONS_SEALED.json')
            and digest(EARLY/'FROZEN_STUDENTS.json')==read(EARLY/'ALL_PREDICTIONS_SEALED.json')['freeze_barrier_sha256'],
            'historical seal changed')
    require(official['output_sha256']['PER_SEED.csv']==digest(EARLY/'PER_SEED.csv'),'archived score mismatch')
    require(frozen['selected_epoch']==24 and digest(frozen['selected_checkpoint'])==frozen['selected_sha256']==FULL_SHA,
            'historical Full checkpoint mismatch')
    rows,proof=verify_export('eth',ref,FULL,EARLY/'FROZEN_STUDENTS.json',frozen)
    require(proof['sha256']==read(EARLY/'ALL_PREDICTIONS_SEALED.json')['folds']['eth']['sha256'],'Full seal mismatch')
    return rows,proof


def cache(assets):
    folder=ORIGINAL/'cache/teacher_cache'
    old=read(ORIGINAL/'training/TRAIN_IDENTITY.json')
    obj=TeacherCache(folder,read(folder/'MANIFEST.json'),read(folder/'TRAIN_B_SCALES.json'))
    require(old['upstream']==assets.identity and old['cache']==obj.identity and old['recipe']==RECIPE,
            'teacher or original schedule mismatch')
    require(tuple(assets.split['train_indices'])==obj.indices and
            all(r['member_sha256']==canonical_hash(assets.split['members'][i]) and
                r['record_sha256']==assets.split['records'][i]['sha256']
                for i,r in obj.rows.items()),'teacher membership mismatch')
    return obj


def config():
    DOC.mkdir(parents=True,exist_ok=True)
    RUN.mkdir(parents=True,exist_ok=True)
    upstream=read(ORIGINAL/'training/TRAIN_IDENTITY.json')
    result=dict(fold='eth',standard_commit='03849f58392865ccad823e4cb0b58e3ef0778132',
        implementation_commit='553e191e3aff32728b5747977a7c1fc6e122b7fd',
        full_archive_commit=ARCHIVE_SHA,full_checkpoint_sha256=read(EARLY/'FROZEN_STUDENTS.json')['folds']['eth']['selected_sha256'],
        teacher_cache=upstream['cache']['teachers_manifest_sha256'],upstream=upstream['upstream'],
        standard_recipe=RECIPE,teacher_coefficients={'A-only':[.25,0], 'B-only':[0,.25], 'Full':[.25,.25]},
        normalization='unchanged: TA / (20 * people * train B minFDE); TB / (20 * multi windows * train B JFDE)',
        singletons='TB absent; truth endpoint and sampled trajectory losses retained',train_seed=3201,
        dev_seed=2035,test_seeds=list(SEEDS),K=20,shuffle_repetitions=32,
        shuffle_rng='PCG64 from SHA256 of [eth-full-permute-v1,seed,window,kind]; independent permutations of complete person paths',
        retention='Keep all 24 completed resumable epoch files, best, last, final. TOP5 ranks only the four prescribed dev epochs; no fifth evaluated epoch exists and no extra evaluation is introduced.',
        gpu_policy=dict(protect_sdd=True,max_eth_workers_while_sdd=1,max_eth_workers_without_sdd=2,
                        allocator_fraction=.24,allocator_fraction_after_sdd=.40,
                        start_min_free_MiB=6500,yield_free_MiB=3000,
                        repeated_oom_while_sdd='wait for SDD completion after two attempts'),
        selection='minimum (maximum dev ratio, mean dev ratio, completed epoch); compare only epochs 12/16/20/24',
        weights_locations='training host',training_runs_allowed=2)
    immutable(DOC/'CONFIG.json',result)


def freeze_source():
    """Freeze source once; subsequent runs validate bytes, including after results commits."""
    target=DOC/'CODE_IDENTITY.json'
    if target.exists():
        record=read(target)
        require(all(digest(SRC/p)==h for p,h in record['files'].items()),'frozen source changed')
        return record
    paths=sorted((SRC/'direct_k20/eth_teacher_ablation').glob('*.py'))
    paths+=sorted((SRC/'direct_k20/eth_teacher_ablation').glob('*.sh'))
    paths+=[SRC/p for p in ('direct_k20/model.py','direct_k20/train.py','direct_k20/assets.py',
                           'direct_k20/evaluate.py','ebjd/metrics.py')]
    record=dict(source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=SRC,text=True).strip(),
                files={str(p.relative_to(SRC)):digest(p) for p in paths},
                config_sha256=digest(DOC/'CONFIG.json'))
    immutable(target,record)
    return record


if __name__=='__main__':
    config()
    freeze_source()
