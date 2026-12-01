"""CPU identity, key invariance, retention and existing-Full scoring checks."""
import os
import subprocess
import tempfile
import types
import numpy as np
import torch
from bcep_joint.common import seed_all
from direct_k20.model import Student, query_permutation
from direct_k20.train import _record_history, _latest
from .common import *


def run():
    identity=setup();torch.set_num_threads(1)
    original=types.ModuleType('original_student_for_audit')
    exec(subprocess.check_output(['git','show',BASE+':direct_k20/model.py'],cwd=SOURCE,text=True),original.__dict__)
    seed_all(3201);old=original.Student()
    states={}
    for label in ('Full','S1','S2'):
        seed_all(3201);new=Student(component=label)
        require(all(torch.equal(v,new.state_dict()[k]) for k,v in old.state_dict().items()),'initial state differs from Full')
        states[label]=new
    split=read(data.LOCK)
    index=next(i for i in split['train_indices'] if 2<=len(split['members'][i]['agent_ids'])<=8)
    member=split['members'][index]
    with np.load(split['records'][index]['path']) as z:obs=torch.from_numpy(z['observed'].copy())
    h=torch.randn(len(obs),128)
    torch.testing.assert_close(states['Full'](obs,h),old(obs,h),atol=0,rtol=0)
    ids=member['agent_ids'];scene=member['scene_id'];p=query_permutation(scene,ids)
    require(torch.equal(p.sort(0).values,torch.arange(20)[:,None].expand_as(p)),'not bijective')
    order=torch.arange(len(ids)-1,-1,-1)
    reordered=[ids[j] for j in order]
    require(torch.equal(query_permutation(scene,reordered),p[:,order]),'query key follows array order')
    require(torch.equal(query_permutation(scene,ids),p),'key replay differs')
    require(torch.equal(query_permutation(scene,[ids[0]]),torch.arange(20)[:,None]),'singleton permutation')
    output=states['S2'](obs,h,scene_id=scene,agent_ids=ids)
    again=states['S2'](obs[order],h[order],scene_id=scene,agent_ids=reordered)
    torch.testing.assert_close(again,output[:,order],rtol=1e-6,atol=1e-6)
    edges=[]
    handle=states['S1'].edge.register_forward_hook(lambda *args:edges.append(1))
    interaction=[]
    h2=states['S1'].latent.register_forward_pre_hook(lambda module,args:interaction.append(args[0][...,64:].detach()))
    states['S1'](obs,h).square().sum().backward();handle.remove();h2.remove()
    require(not edges and not interaction[0].count_nonzero(),'S1 still executes/uses messages')
    require(all(x.grad is None for x in states['S1'].edge.parameters()),'S1 edge gradient')
    require(all(x.grad is not None and torch.isfinite(x.grad).all() for n,x in states['S1'].named_parameters() if not n.startswith('edge.')),'S1 active derivative missing')
    history=read(FULL/'EPOCH_METRICS.json')
    with tempfile.TemporaryDirectory(dir=RUN) as tmp:
        ck=Path(tmp)/'checkpoints';ck.mkdir()
        for row in history:
            src=FULL/'checkpoints'/row['file'];require(digest(src)==row['sha256'],'epoch hash differs')
            state=torch.load(src,weights_only=False,map_location='cpu')
            require(state['completed_epoch']==row['epoch'] and state['cursor']==0 and
                    {'student','optimizer','scheduler','rng','order','trajectory_sampler_rng','update','history'}<=state.keys(),'missing recovery state')
            os.link(src,ck/row['file'])
        _record_history(Path(tmp),ck,history)
        require(read(ck/'TOP5.json')==read(FULL/'checkpoints/TOP5.json'),'selector writer changed')
        require(_latest(ck,identity)['completed_epoch']==24,'recovery writer failed')
    immutable(DOC/'CPU_CHECKS.json',dict(passed=True,initial_states_identical=True,Full_forward_exact=True,
        query_bijection=True,query_agent_reorder_exact=True,query_replay_exact=True,singleton_identity=True,
        S2_output_reorder_max_abs=float((again-output[:,order]).abs().max()),S1_edge_calls=0,
        retained_complete_epochs=len(history),ranked_prescribed_epochs=4,recovered_epoch=24,
        checkpoint_policy='All completed epochs retained; only four prespecified selector scores exist',training_updates=0))
    source_identity()


def replay_full():
    setup();torch.set_num_threads(1)
    folder=RUN/'full_replay';folder.mkdir(exist_ok=True)
    def arrays(path,row):
        a=evaluation.validate(path,row)['Direct-K20'];return dict(Full=a,Replay=a)
    table=evaluation.score(read(data.LOCK),full_rows(),directory=FTEST,doc=folder,
                           models=('Full','Replay'),read_arrays=arrays)
    reference={(r['group'],r['seed']):r for r in records(data.DOC/'PER_SEED.csv')}
    maximum=0.
    for row in records(folder/'PER_SEED.csv'):
        ref=reference[row['group'],row['seed']]
        for metric in METRICS:
            diff=abs(float(row['Full_'+metric])-float(ref['Direct-K20_'+metric]));maximum=max(maximum,diff)
            require(diff<=1e-8,'Full original scoring mismatch')
    immutable(DOC/'FULL_REPLAY.json',dict(passed=True,predictions=9995,unique_windows=1999,
        maximum_metric_difference_px=maximum,DDIM_calls=0,training_updates=0,
        summary=[r for r in table if r['model']=='Full'],score_receipt_sha256=digest(folder/'SCORE_RECEIPT.json')))
    progress('FULL_REPLAY_COMPLETE',max_difference_px=maximum)

if __name__=='__main__':
    import sys
    {'audit':run,'replay':replay_full}[sys.argv[1]]()
