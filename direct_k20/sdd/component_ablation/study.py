"""Train the two fixed students and seal all five component variants."""
import fcntl
import signal
import sys
import uuid
from direct_k20.assets import TeacherCache
from direct_k20.model import Student, student_endpoints, student_noise, decode_student, encode_observed
from direct_k20.sdd import student as sdd_student
from direct_k20.train import train_fold
from bcep_formal.data import FormalData
from .common import *


def accounting(label):
    import direct_k20.model as m
    logfile=RUN/label/'DDIM_CALLS.jsonl';logfile.parent.mkdir(parents=True,exist_ok=True)
    for name in ('decode','differentiable_sample'):
        func=getattr(m,name)
        def wrapped(*args,_func=func,_name=name,**kw):
            cid=uuid.uuid4().hex
            with logfile.open('a') as f:f.write(json.dumps(dict(id=cid,phase='start',kind=_name,unix=time.time(),pid=os.getpid()))+'\n')
            result=_func(*args,**kw)
            with logfile.open('a') as f:f.write(json.dumps(dict(id=cid,phase='complete',kind=_name,unix=time.time(),pid=os.getpid()))+'\n')
            return result
        setattr(m,name,wrapped)


def load_student(label,device='cuda'):
    frozen=freeze(label)
    state=torch.load(frozen['checkpoint'],map_location='cpu',weights_only=False)
    s=Student(component=label if label in ('S1','S2') else 'Full').to(device).eval().requires_grad_(False)
    s.load_state_dict(state['student'],strict=True)
    return s


def train(label):
    require(label in ('S1','S2'),'only two trained students allowed')
    require(read(DOC/'CPU_CHECKS.json')['passed'] and read(DOC/'FULL_REPLAY.json')['passed'],'prechecks incomplete')
    identity=setup();accounting(label)
    assets=sdd_student.load();assets.dev_B=sdd_student.baseline(assets)
    folder=FULL/'teacher_cache';cache=TeacherCache(folder,read(folder/'MANIFEST.json'),read(folder/'TRAIN_B_SCALES.json'))
    require(cache.identity==identity['cache'] and assets.identity==identity['upstream'] and
            assets.dev_B==identity['development_B_px'],'upstream/cache/reference mismatch')
    res=train_fold(assets,None,cache,RUN/label,component=label,should_yield=should_yield)
    if res is None:return 75
    freeze(label)
    for name in ('EPOCH_METRICS.json','DEV_SELECTION.csv','PREFLIGHT.json'):
        import shutil
        shutil.copy2(RUN/label/name,DOC/label/name)
    return 0


def switches(model,label):
    den=model.bridge.denoiser
    den.physical_feedback_enabled=label!='B1'
    den.future_geometry_enabled=label!='B2'
    require(len(den.blocks)==6,'six-block bridge required')


@torch.no_grad()
def bridge_check(assets,label):
    dest=DOC/label/'BRIDGE_CHECK.json'
    if dest.exists():
        require(read(dest)['passed'],'invalid prior bridge check');return
    s=load_student('B1')
    split=assets.split;rows=full_rows();bykey={(r['seed'],r['window']):r for r in rows}
    choices=[]
    for pred in (lambda n:n==1,lambda n:2<=n<=8,lambda n:n>=9):
        choices.append(next(r['window'] for r in rows if r['seed']==2035 and pred(r['n'])))
    reader=FormalData(split,'export',verify=False);results=[]
    switches(assets.model,'Full')
    for ordinal in choices:
        idx=split[evaluation.TEST+'_indices'][ordinal];key=window_key(split,idx)
        obs=reader.batch([idx],evaluation.TEST,truth=False).to('cuda');full=full_array(bykey[2035,ordinal])
        context,features=encode_observed(assets.provider,obs)
        goals=student_endpoints(s,assets.provider,obs.observed[0],obs.semantic_maps[0],obs.valid[0],context,features)
        archived=torch.from_numpy(full[:,:,-1].copy()).cuda()
        torch.testing.assert_close(goals,archived,atol=ATOL,rtol=RTOL)
        bc=assets.model.encode_context(obs.observed,obs.semantic_maps,obs.valid)
        noise=student_noise(key,obs.agent_ids[0],2035,'cuda')
        native=decode_student(assets.model,bc,archived,noise)[0]
        reference=torch.from_numpy(full).cuda()
        torch.testing.assert_close(native,reference,atol=ATOL,rtol=RTOL)
        switches(assets.model,label)
        calls=[];handle=assets.model.bridge.denoiser.register_forward_hook(lambda *a:calls.append(1))
        modified=decode_student(assets.model,bc,archived,noise)[0];handle.remove()
        require(len(calls)==20,'not 20 reverse steps')
        require(torch.equal(modified[:,:,-1],archived),'intervention moved ordered endpoint')
        results.append(dict(window=ordinal,n=full.shape[1],full_replay_max_abs_m=float((native-reference).abs().max()),
                            endpoint_max_abs_m=float((modified[:,:,-1]-archived).abs().max()),denoiser_calls=len(calls)))
        switches(assets.model,'Full')
    switches(assets.model,label)
    immutable(dest,dict(passed=True,label=label,atol_m=ATOL,rtol=RTOL,rows=results,
                        Full_replay_DDIM=3,intervention_DDIM=3,training_updates=0))


@torch.no_grad()
def export(label):
    require(label in LABELS,'unknown export')
    frozen=freeze(label);accounting(label)
    root=RUN/label/'test';root.mkdir(parents=True,exist_ok=True)
    if (root/'SEALED.json').exists():return 0
    isline=label=='Line'
    assets=None if isline else sdd_student.load()
    split=read(data.LOCK) if isline else assets.split
    reader=FormalData(split,'export',verify=False)
    model=load_student(label) if label in ('S1','S2') else None
    if label in ('B1','B2'):
        bridge_check(assets,label)
        switches(assets.model,label)  # Also required when resuming a verified check.
    rows=full_rows();lookup={(r['seed'],r['window']):r for r in rows};sealed=[]
    frozen_sha=digest(RUN/label/'FROZEN.json')
    start=time.time();calls=0
    for ordinal,idx in enumerate(split[evaluation.TEST+'_indices']):
        metadata=[];need=[]
        for seed in SEEDS:
            reference=lookup[seed,ordinal];key=window_key(split,idx)
            path=root/f'{seed}/{ordinal:04d}.npz';side=path.with_suffix('.json')
            row=dict(seed=seed,window=ordinal,n=reference['n'],member_sha256=key,
                file=str(path.relative_to(root)),full_sha256=reference['sha256'],freeze_sha256=frozen_sha)
            if side.exists():
                prior=read(side);require(all(prior[k]==v for k,v in row.items()),'partial source differs')
                variant_array(label,prior);metadata.append(prior)
            else:need.append((seed,path,row))
        if need:
            obs=reader.batch([idx],evaluation.TEST,truth=False).to('cpu' if isline else 'cuda')
            require(obs.valid.all() and not obs.future.count_nonzero() and
                    list(obs.agent_ids[0])==split['members'][idx]['agent_ids'],'observed-only alignment differs')
            if model is not None:
                context,features=encode_observed(assets.provider,obs)
                goals=student_endpoints(model,assets.provider,obs.observed[0],obs.semantic_maps[0],obs.valid[0],context,features,
                                       scene_id=obs.scene_ids[0],agent_ids=obs.agent_ids[0])
            if not isline:bc=assets.model.encode_context(obs.observed,obs.semantic_maps,obs.valid)
            for seed,path,row in need:
                reference=lookup[seed,ordinal]
                if model is None:
                    full=full_array(reference);goals=torch.from_numpy(full[:,:,-1].copy()).to(obs.observed.device)
                if isline:
                    ratio=torch.arange(1,13,dtype=torch.float32).view(1,1,12,1)/12
                    first=obs.observed[0,:,-1][None,:,None,:]
                    pred=first+ratio*(goals[:,:,None,:]-first)
                    pred[:,:,-1]=goals
                else:
                    noise=student_noise(key,obs.agent_ids[0],seed,'cuda')
                    pred=decode_student(assets.model,bc,goals,noise)[0];calls+=1
                if model is None:require(torch.equal(pred[:,:,-1],goals),'ordered fixed endpoints changed')
                values=pred.cpu().numpy();path.parent.mkdir(parents=True,exist_ok=True)
                temp=path.with_suffix('.tmp.npz');np.savez_compressed(temp,paths=values);temp.replace(path)
                row['sha256']=digest(path);write(path.with_suffix('.json'),row);metadata.append(row)
                if should_yield():return 75
        sealed.extend(metadata)
        if ordinal%50==0 or ordinal==1998:
            progress('EXPORT',variant=label,windows=ordinal+1,total=1999,predictions=len(sealed),new_DDIM=calls,seconds=time.time()-start)
        if should_yield():return 75
    sealed.sort(key=lambda r:(r['seed'],r['window']))
    require(len(sealed)==len({(r['seed'],r['window']) for r in sealed})==9995,'incomplete variant')
    for row in sealed:variant_array(label,row)
    immutable(root/'SEALED.json',dict(rows=sealed,freeze_sha256=frozen_sha,full_seal_sha256=digest(FTEST/'SEALED.json')))
    immutable(DOC/label/'EXPORT_RECEIPT.json',dict(predictions=9995,seal_sha256=digest(root/'SEALED.json'),
              endpoint_policy='fixed Full ordered endpoints' if model is None else 'new trained endpoints',
              runtime_this_process_seconds=time.time()-start,peak_allocated_bytes=0 if isline else torch.cuda.max_memory_allocated()))
    return 0


def main():
    mode,label=sys.argv[1:3];os.environ['SDD_COMPONENT_TASK']=label
    folder=RUN/label;folder.mkdir(parents=True,exist_ok=True)
    with (folder/'worker.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if label!='Line':
            torch.cuda.set_per_process_memory_fraction(float(os.environ.get('SDD_GPU_FRACTION','.27')))
        signal.signal(signal.SIGTERM,lambda *args:(folder/'YIELD_GPU').touch())
        try:return train(label) if mode=='train' else export(label)
        except torch.cuda.OutOfMemoryError:
            progress('OOM_ROLLBACK',variant=label,stage=mode,recovery='last atomic complete update / verified export shards')
            return 75

if __name__=='__main__':sys.exit(main())
