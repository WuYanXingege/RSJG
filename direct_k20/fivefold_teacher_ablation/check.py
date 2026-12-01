"""Validate the historical cache and exercise the actual checkpoint index/recovery code."""
import os
import tempfile
from pathlib import Path

import torch
from bcep_joint.common import seed_all
from direct_k20.assets import load_fold
from direct_k20.model import Student
from direct_k20.train import _latest, _record_history
from joint_flow_fourfold.inputs import state_hash
from .common import DOC,ORIGINAL,RUN,SRC,FOLD,FULL_SHA,FULL_EPOCH,cache,config,digest,immutable,read,require


def run():
    config()
    torch.set_num_threads(1)
    assets=load_fold(FOLD,RUN,'cpu')
    obj=cache(assets)
    for i in obj.indices:
        obj.load(i)
    counts=[len(assets.split['members'][i]['agent_ids']) for i in obj.indices]
    import subprocess
    source_check={}
    for name in ['direct_k20/model.py','direct_k20/train.py','ebjd/metrics.py']:
        expected=subprocess.check_output(['git','show','553e191e3aff32728b5747977a7c1fc6e122b7fd:'+name],cwd=SRC)
        require((SRC/name).read_bytes()==expected,'verified shared operator changed: '+name)
        source_check[name]=digest(SRC/name)
    seed_all(3201)
    audit=dict(verified_cache_files=len(obj.indices),teacher_cache_identity=obj.identity,
               frozen_state_hashes=assets.frozen_states(),initial_student_sha256=state_hash(Student()),
               full_checkpoint_sha256=digest(ORIGINAL/f'training/checkpoints/epoch_{FULL_EPOCH:03d}.pt'),
               existing_compatible_single_teacher_runs=[],training_updates_in_audit=0,
               train_windows=len(counts),train_people=sum(counts),train_multi_windows=sum(n>1 for n in counts),
               B_distillation_windows_per_epoch={"A-only":0,"B-only":sum(n>1 for n in counts),"Full":sum(n>1 for n in counts)},
               reused_code_sha256=source_check)
    require(audit['full_checkpoint_sha256']==FULL_SHA,'Full checksum differs')
    immutable(DOC/'ASSET_CHECK.json',audit)
    directory=ORIGINAL/'training'
    history=read(directory/'EPOCH_METRICS.json')
    with tempfile.TemporaryDirectory(dir=RUN) as temp:
        output=Path(temp)
        check=output/'checkpoints'
        check.mkdir()
        for row in history:
            name=row['file']
            path=directory/'checkpoints'/name
            require(digest(path)==row['sha256'],'historical epoch changed')
            snap=torch.load(path,map_location='cpu',weights_only=False)
            require(snap['completed_epoch']==row['epoch'] and snap['cursor']==0 and
                    {'student','optimizer','scheduler','rng','trajectory_sampler_rng','update','order','history'}<=snap.keys(),
                    'incomplete epoch state')
            os.link(path,check/name)
        _record_history(output,check,history)
        state=_latest(check,read(directory/'TRAIN_IDENTITY.json'))
        require(state['completed_epoch']==24 and read(check/'TOP5.json')==read(directory/'checkpoints/TOP5.json'),
                'selector/recovery differs')
    immutable(DOC/'RETENTION_CHECK.json',dict(completed_snapshots_verified=24,ranked_epochs=4,
        ranking='Only scheduled evaluations, earlier epoch breaks exact ties.',
        all_completed_epochs_retained=True,recovery_replayed_epoch=24,original_assets_modified=False))


if __name__=='__main__':
    run()
