"""Identities of the original ZARA1 student, teachers, test export and cache."""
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
RUN=base.ASSETS/'zara1_direct_k20_teacher_ablation_v1'
DOC=SRC/'docs/research/continuous_joint_flow/zara1_direct_k20_teacher_ablation_v1'
ORIGINAL=base.RUN/'zara1'
EARLY=base.ASSETS/'direct_k20_zara1_test_20261126'
FULL=EARLY/'zara1/test'
ARCHIVE='docs/research/continuous_joint_flow/direct_k20_zara1_test_20261126'
ARCHIVE_SHA='fbf61d84ab4442db0224e919c5ea6d1ce737db14'
MODELS=('A-only','B-only','Full')
GROUPS=('all','multi','N_ge_9')
SEEDS=base.SEEDS
BRANCH='experiment/zara1-direct-k20-dual-teacher-ablation'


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
    return _discover_fold('zara1',read(FORMAL/'FROZEN_MODELS.json'))


def full_rows(ref):
    official=json.loads(archive('SCORE_RECEIPT.json'))
    frozen=read(EARLY/'FROZEN_STUDENTS.json')['folds']['zara1']
    require(official['global_prediction_seal_sha256']==digest(EARLY/'ALL_PREDICTIONS_SEALED.json')
            and digest(EARLY/'FROZEN_STUDENTS.json')==read(EARLY/'ALL_PREDICTIONS_SEALED.json')['freeze_barrier_sha256'],
            'historical seal changed')
    require(official['output_sha256']['PER_SEED.csv']==digest(EARLY/'PER_SEED.csv'),'archived score mismatch')
    require(frozen['selected_epoch']==24 and digest(frozen['selected_checkpoint'])==frozen['selected_sha256'],
            'historical Full checkpoint mismatch')
    rows,proof=verify_export('zara1',ref,FULL,EARLY/'FROZEN_STUDENTS.json',frozen)
    require(proof['sha256']==read(EARLY/'ALL_PREDICTIONS_SEALED.json')['folds']['zara1']['sha256'],'Full seal mismatch')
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
    result=dict(fold='zara1',standard_commit='03849f58392865ccad823e4cb0b58e3ef0778132',
        full_archive_commit=ARCHIVE_SHA,full_checkpoint_sha256=read(EARLY/'FROZEN_STUDENTS.json')['folds']['zara1']['selected_sha256'],
        teacher_cache=upstream['cache']['teachers_manifest_sha256'],upstream=upstream['upstream'],
        standard_recipe=RECIPE,teacher_coefficients={'A-only':[.25,0], 'B-only':[0,.25], 'Full':[.25,.25]},
        normalization='unchanged: TA / (20 * people * train B minFDE); TB / (20 * multi windows * train B JFDE)',
        singletons='TB absent; truth endpoint and sampled trajectory losses retained',train_seed=3201,
        dev_seed=2035,test_seeds=list(SEEDS),K=20,shuffle_repetitions=32,
        shuffle_rng='PCG64 from SHA256 of [zara1-full-permute-v1,seed,window,kind]; independent permutations of complete person paths',
        retention='Keep all 24 completed resumable epoch files, best, last, final, selector ranking of all four evaluated epochs.',
        selection='minimum (maximum dev ratio, mean dev ratio, completed epoch); compare only epochs 12/16/20/24',
        weights_locations='training host',training_runs_allowed=2)
    immutable(DOC/'CONFIG.json',result)
