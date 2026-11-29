"""SDD adapter for native v2 density, candidate head, H0 bridge and dependency teacher."""
import math
from types import SimpleNamespace
import torch
import yaml
from bcep.contracts import canonical_hash, digest, require
from bcep_formal.control import install
from bcep_joint.common import read, write
from bcep_v2 import workflow, stages
from bcep_formal.optimizations import provider_loss_batched
from bcep.motion_frame import frame, to_local
from bcep_v2.bank import Bank
from direct_k20.common import SOURCE
from joint_flow_fourfold.common import immutable
from .data import DOC, LOCK, RUN, prepare


def density_loss(model, observed, maps, valid, future):
    result=provider_loss_batched(model,observed,maps,valid,future)
    if torch.is_grad_enabled() and not result['loss_total'].requires_grad:
        # The spline is exactly the identity in both linear tails. A whole
        # window can have zero parameter derivatives at all supervised horizons.
        for h in (4,8,12):
            origin,rotation,scale=frame(observed[valid],h,model.dt,model.scales[h-1])
            local=to_local(future[valid,h-1],origin,rotation,scale)
            require(bool((local.abs()>5.).all()),'unexpected disconnected density loss inside spline support')
        result['loss_total']=result['loss_total'].detach().requires_grad_()
    return result


def run():
    stages.provider_loss_batched=density_loss
    split=prepare()
    torch.set_num_threads(1)
    install()
    root=RUN/'upstream'
    root.mkdir(parents=True, exist_ok=True)
    base=yaml.safe_load(workflow.CONFIG.read_text())
    cfg={key:base[key] for key in ('schema','provider','joint','provider_seed','head_seed')}
    cfg.update(fold='sdd',data_protocol=read(DOC/'SPLIT.json')['manifest_sha256'],
               selection_split='selection_dev',retention='All completed epoch states, selector Top5, best and last.')
    immutable(RUN/'FORMAL_RUN.json',dict(schema='sdd-direct-k20-v1',student_source='03849f58392865ccad823e4cb0b58e3ef0778132',
              epochs=24,student_eval_epochs=[12,16,20,24],seed=3201,teacher_seed=2035,test_seeds=list(range(2035,2040)),
              retention='Keep every completed epoch. Rank evaluated epochs only. Store optimizer, RNG, counters and iteration state.'))
    geometry=dict(layout=workflow.GEOMETRY,split=digest(LOCK),crop_sources=cfg['data_protocol'],
                  records=canonical_hash([r['sha256'] for r in split['records']]))
    source_hashes={str(p.relative_to(SOURCE)):digest(p) for package in
        ('bcep','bcep_joint','bcep_v2','bcep_formal','ebjd','selector_control')
        for p in sorted((SOURCE/package).glob('*.py'))}
    identity=dict(fold='sdd',schema=cfg['schema'],split=digest(LOCK),config=canonical_hash(cfg),
                  sources=canonical_hash(source_hashes),geometry=canonical_hash(geometry),members=canonical_hash(split['members']))
    for stage in ('density','base-cache','head','banks','joint'):
        training=stage in workflow.METRIC
        if training:
            recipe=workflow.recipe(cfg,stage)
            cap=math.ceil(len(split['train_indices'])/recipe['logical_scenes'])*recipe['max_epochs']
        else:
            cap=None
        print('SDD_UPSTREAM',stage,flush=True)
        args=SimpleNamespace(stage=stage,device='cuda',until_update=cap,resume=(root/stage/'last.pt').is_file())
        result=workflow.execute(args,cfg,split,root,geometry,identity)
        if training:
            require(result['status']=='COMPLETE',f'{stage} paused: {result}')
    frozen={}
    for stage in workflow.METRIC:
        selected=read(root/stage/'FROZEN.json')
        path=root/stage/f"epoch_{selected['epoch']:03d}.pt"
        require(digest(path)==selected['weights_sha256'],'selector differs from checkpoint')
        frozen[stage]=dict(checkpoint=str(path),sha256=digest(path),frozen=selected)
    banks={}
    for purpose in ('train','selection_dev'):
        path=root/'refined_banks'/f'{purpose}_2035'
        ident=read(path/'IDENTITY.json')
        banks[purpose]=dict(path=str(path),sha256=Bank(path,ident,split).hash,identity=ident)
    manifest=dict(fold='sdd',split_path=str(LOCK),split_sha256=digest(LOCK),config_path=str(root/'CONFIG.json'),
                  config_sha256=digest(root/'CONFIG.json'),geometry=geometry,identity=identity,banks=banks,**frozen)
    immutable(RUN/'UPSTREAM_FROZEN.json',manifest)
    from joint_flow_fourfold.train import run_training
    return run_training(manifest,RUN/'dependency','cuda')


if __name__=='__main__':
    run()
