"""Warm frozen A/B, verify metric units, train the standard 24-epoch student."""
import numpy as np
import torch
from bcep.contracts import digest, require
from bcep_joint.common import read
from bcep_v2.runtime import configure_cuda
from direct_k20.assets import FoldAssets, prepare_training
from direct_k20.train import METRICS, train_fold
from ebjd.metrics import MetricAccumulator
from joint_flow_dependency.inference import generate
from joint_flow_dependency.model import EdgeDependence
from joint_flow_fourfold.common import immutable
from joint_flow_fourfold.inputs import Inputs
from .data import RUN, DOC, manifests


def load():
    torch.set_num_threads(1)
    configure_cuda()
    up=RUN/'UPSTREAM_FROZEN.json'
    record=RUN/'dependency/TRAINING_RESULT.json'
    b=read(record)
    native=Inputs(up,RUN/'student','cuda')
    model,provider=native.load_frozen()
    require(digest(b['rank1_checkpoint'])==b['rank1_sha256'] and b['identity']['split_sha256']==native.identity['split_sha256'],
            'dependency freeze differs')
    state=torch.load(b['rank1_checkpoint'],map_location='cpu',weights_only=False)
    require(state['identity']==b['identity'] and state['completed_epoch']==b['rank1_epoch'],'dependency selection differs')
    dep=EdgeDependence()
    dep.load_state_dict(state['model'],strict=True)
    dep.cuda().eval().requires_grad_(False)
    identity=dict(fold='sdd',upstream_sha256=digest(up),B_result_sha256=digest(record),
                  A_sha256=native.stages['joint']['sha256'],B_sha256=b['rank1_sha256'],
                  A_epoch=native.stages['joint']['frozen']['epoch'],B_epoch=b['rank1_epoch'],
                  provider=native.provider_identity)
    assets=FoldAssets('sdd',native.split,native.data,native.banks['train'],model,provider,dep,
                      identity,{},None,torch.device('cuda'),native.geometry)
    assets.frozen_states()
    return assets


def verify_pixel_units(split):
    i=next(i for i in split['train_indices'] if len(split['members'][i]['agent_ids'])>1)
    m=split['members'][i]
    source=next(r for r in manifests()['train']['source_files'] if r['sequence']==m['sequence'])
    require(digest(source['path'])==source['sha256'],'raw pixel coordinates changed')
    table=np.loadtxt(source['path'])
    xy={(int(frame),str(int(a))):p for frame,a,*p in table}
    truth=torch.tensor([[xy[f,a] for f in m['frame_ids'][8:]] for a in m['agent_ids']],dtype=torch.float32)
    with np.load(split['records'][i]['path']) as z:
        metric=torch.from_numpy(z['future'])
    scale=m['scale_m_per_px']
    torch.testing.assert_close(metric/scale,truth,atol=2e-4,rtol=1e-6)
    offset=torch.tensor([3.,4.])*scale
    pred=(metric+offset).expand(1,20,-1,-1,-1)
    acc=MetricAccumulator()
    acc.update(pred/scale,metric[None]/scale,torch.ones((1,len(truth)),dtype=torch.bool))
    result={k:acc.as_dict()[k] for k in METRICS}
    require(all(abs(v-5)<2e-4 for v in result.values()),'3/4 pixel displacement replay failed')
    immutable(DOC/'PIXEL_CHECK.json',dict(purpose='train',video=m['sequence'],n=len(truth),
              scale_m_per_px=scale,expected_px=5,measured_px=result,source_sha256=source['sha256']))


@torch.no_grad()
def baseline(assets):
    path=RUN/'student/B_DEVELOPMENT_PX.json'
    if not path.exists():
        acc=MetricAccumulator()
        for i in assets.split['selection_dev_indices']:
            obs=assets.batch(i,'selection_dev',False)
            pred,_,_=generate(assets.model,assets.provider,assets.dependence,obs,seed=2035)
            truth=assets.batch(i,'selection_dev',True).future
            scale=assets.split['members'][i]['scale_m_per_px']
            acc.update(pred/scale,truth/scale,obs.valid)
        immutable(path,dict(identity=assets.identity,seed=2035,unit='px',metrics=acc.as_dict()))
    record=read(path)
    require(record['identity']==assets.identity and record['metrics']['scene_count']==558,'incorrect B reference')
    return {k:record['metrics'][k] for k in METRICS}


def run():
    assets=load()
    verify_pixel_units(assets.split)
    assets.dev_B=baseline(assets)
    cache=prepare_training(assets,RUN/'student')
    return train_fold(assets,None,cache,RUN/'student',device='cuda')


if __name__=='__main__':
    run()
