"""Post-hoc CPU evaluation of complete sealed S24 paths; no candidate mixing across repetitions."""
import csv
import statistics
from collections import defaultdict

import numpy as np
import torch
from ebjd.metrics import hard_metric_statistics
from direct_k20.evaluate import _read_prediction
from .common import (DOC,EARLY,FULL,GROUPS,COUNTS,METRICS,SEEDS,canonical_hash,config,csvwrite,digest,
                     full_rows,read,reference,require,write,FOLD,in_group,RUN)

def values(stats):
    return torch.stack((stats.scene_jade,stats.scene_jfde,
                        stats.agent_minade.double().mean(1),stats.agent_minfde.double().mean(1)),1).double()


def run():
    torch.set_num_threads(1)
    config()
    import time
    started=time.monotonic()
    ref=reference()
    rows,proof=full_rows(ref)
    split=ref['split']
    output=[]
    max_error=defaultdict(float)
    for index in ref['indices']:
        rec=split['records'][index]
        require(digest(rec['path'])==rec['sha256'],'target hash mismatch')
        with np.load(rec['path']) as z:
            truth=torch.from_numpy(z['future'])[None]
        n=truth.shape[1]
        valid=torch.ones(1,n,dtype=torch.bool)
        for seed in SEEDS:
            row=rows[seed,index]
            x=torch.from_numpy(_read_prediction(FULL/row['file'],n))
            original=hard_metric_statistics(x[None],truth,valid)
            base=values(original)[0]
            item=dict(window=row['window'],seed=seed,n=n)
            for metric,v in zip(METRICS,base.tolist()):
                item['Full_'+metric]=v
            for kind,reps in [('shared',1),('independent',32)]:
                key=canonical_hash([FOLD+'-full-permute-v1',seed,row['window'],kind])
                rng=np.random.Generator(np.random.PCG64(int(key,16)))
                cols=1 if kind=='shared' else n
                shape=(reps,cols,20)
                p=rng.permuted(np.broadcast_to(np.arange(20),shape),axis=2).transpose(0,2,1)
                paths=x[torch.from_numpy(p),torch.arange(n)]
                st=hard_metric_statistics(paths,truth.expand(reps,-1,-1,-1),valid.expand(reps,-1))
                measures=values(st)
                for name in ('agent_minade','agent_minfde'):
                    error=float((getattr(st,name)-getattr(original,name)).abs().max())
                    max_error[name]=max(error,max_error[name])
                    require(error==0,'per-person path-set metric changed')
                if n==1 or kind=='shared':
                    error=float((measures-base).abs().max())
                    max_error[kind if kind=='shared' else 'singleton']=max(error,max_error[kind if kind=='shared' else 'singleton'])
                    require(error==0,'joint relabel or singleton metric changed')
                for metric,v in zip(METRICS,measures.mean(0).tolist()):
                    item[kind+'_'+metric]=v
            output.append(item)
    csvwrite('SHUFFLE_PER_WINDOW.csv',output)
    official={(int(r['seed']),r['group']):r for r in csv.DictReader((EARLY/'PER_SEED.csv').open()) if r['fold']==FOLD}
    perseed=[]
    for seed in SEEDS:
        for group in GROUPS:
            subset=[r for r in output if r['seed']==seed and in_group(r['n'],group)]
            z=dict(seed=seed,group=group,windows=len(subset),people=sum(r['n'] for r in subset))
            require((z['windows'],z['people'])==COUNTS[group],'incorrect shuffle population')
            for m in METRICS:
                w=[r['n'] if m.startswith('min') else 1 for r in subset]
                for kind in ('Full','shared','independent'):
                    z[kind+'_'+m]=float(np.average([r[kind+'_'+m] for r in subset],weights=w)) if subset else None
                err=abs(z['Full_'+m]-float(official[seed,group]['new_'+m])) if subset and group!='N_2_8' else 0.
                require(err<1e-6,'Full score differs from archival seed/group')
                max_error['archive_replay_m']=max(max_error['archive_replay_m'],err)
                z['independent_minus_Full_'+m+'_cm']=100*(z['independent_'+m]-z['Full_'+m]) if subset else None
            perseed.append(z)
    csvwrite('SHUFFLE_PER_SEED.csv',perseed)
    summary=[]
    for group in GROUPS:
        subset=[r for r in perseed if r['group']==group]
        z=dict(group=group,windows=subset[0]['windows'],people=subset[0]['people'])
        for k in METRICS:
            for kind in ('Full','shared','independent'):
                z[kind+'_'+k]=statistics.mean(r[kind+'_'+k] for r in subset) if COUNTS[group][0] else None
            name='independent_minus_Full_'+k+'_cm'
            z[name]=statistics.mean(r[name] for r in subset) if COUNTS[group][0] else None
            z[name+'_seed_sd']=statistics.stdev(r[name] for r in subset) if COUNTS[group][0] else None
        summary.append(z)
    csvwrite('SHUFFLE.csv',summary)
    write(DOC/'SHUFFLE_RECEIPT.json',dict(Full_seal=proof,unit='m',new_DDIM=0,training_updates=0,
        independent_window_seed_repetitions=32*len(output),max_errors=dict(max_error),cpu_wall_seconds=time.monotonic()-started))


if __name__=='__main__':
    import fcntl
    (RUN/'shuffle').mkdir(parents=True,exist_ok=True)
    with (RUN/'shuffle/worker.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run()
