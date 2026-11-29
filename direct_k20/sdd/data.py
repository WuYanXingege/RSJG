"""Prepare verified SDD windows. The heldout records contain only observations and maps."""
import hashlib
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from bcep.contracts import digest, require
from bcep.motion_frame import frame, to_local
from bcep_joint.common import read, write
from direct_k20.common import ASSETS, SOURCE
from ebjd.representation import EndpointBridgeDecomposition, cv_baseline

RUN = ASSETS/'sdd_direct_k20_v1'
DOC = SOURCE/'docs/research/sdd_direct_k20_v1'
DATA = ASSETS.parent/'data/sdd_trajnet_jmm/manifests'
LOCK = RUN/'SPLIT_LOCK.json'
MANIFEST = {'train': '232e51f7089249fc83bdd055a1f279b7535ad6373e7cb95eae31030ea5d8e384',
            'validation': '7f2501aec2bc66d97e3511ef9aad94c8eb5afe385cd7f8fec982598ffdaa3c28',
            'test': '3792bfb1cc2b1693407a91bcab81427d342470ecc40d4e18ab4e9c76df1a9c1c'}


def manifests():
    result = {}
    for name, expected in MANIFEST.items():
        path = DATA/name/f'{name}_manifest.json'
        require(digest(path) == expected, f'{name} manifest changed')
        result[name] = read(path)
    val, test = result['validation'], result['test']
    require(val['window_keys'] == test['window_keys'] and
            [s['sha256'] for s in val['shards']] == [s['sha256'] for s in test['shards']],
            'validation/test mirror changed')
    return result


def fit_scales(split):
    moments = torch.zeros((12,2), dtype=torch.float64)
    squared = np.zeros(2)
    counts = np.zeros(2)
    people = 0
    representation = EndpointBridgeDecomposition()
    for i in split['train_indices']:
        with np.load(split['records'][i]['path']) as z:
            obs, future = [torch.from_numpy(z[k]).double() for k in ('observed','future')]
        for t in range(12):
            baseline, rotation, sigma = frame(obs, t+1, .4, torch.ones(2,dtype=torch.float64))
            moments[t] += to_local(future[:,t],baseline,rotation,sigma).square().sum(0)
        people += len(obs)
        baseline, _ = cv_baseline(obs[None])
        latent = representation._encode_unscaled(future[None],baseline)
        for j, sub in enumerate((latent[...,11:,:],latent[...,:11,:])):
            squared[j] += sub.square().sum().item()
            counts[j] += sub.numel()
    goal, bridge = np.sqrt(squared/counts)
    split.update(scales=(moments/people).sqrt().clamp_min(.1).tolist(),
                 bridge_scales=dict(goal=max(goal,.5),bridge=max(bridge,.1)),scale_agent_count=people)


def prepare():
    src = manifests()
    if LOCK.exists():
        split=read(LOCK)
        require(read(DOC/'SPLIT.json')['split_sha256']==digest(LOCK),'split changed')
        return split
    videos = sorted(src['train']['map_sources'], key=lambda v:
                    hashlib.sha256(('sdd-direct-k20-v1/'+v).encode()).digest())
    assert len(videos)==30 and not set(videos)&set(src['test']['map_sources'])
    dev=set(videos[:3])
    stats=defaultdict(Counter)
    split=dict(schema='bcep-jmm-official-fold-v1',fold='sdd',members=[],records=[],unit='m',
               dt=.4,pred_length=12,train_indices=[],selection_dev_indices=[],heldout_confirmation_indices=[])
    directory=RUN/'records'
    directory.mkdir(parents=True,exist_ok=True)
    for name in ('train','test'):
        m=src[name]
        assert all(digest(r['path'])==r['sha256'] for r in m['map_sources'].values())
        observed_keys=[]
        for shard in m['shards']:
            path=DATA/name/shard['path']
            require(digest(path)==shard['sha256'],'SDD shard changed')
            with np.load(path,allow_pickle=True) as z:
                fields=['observed','semantic_maps','source_sequences','scene_ids','agent_ids','frame_ids','scale_m_per_px','window_keys']
                arrays={f:z[f] for f in fields}
                if name=='train':
                    arrays['future']=z['future']
            for offset in range(shard['scenes']):
                seq=str(arrays['source_sequences'][offset])
                purpose='heldout_confirmation' if name=='test' else ('selection_dev' if seq in dev else 'train')
                i=len(split['members'])
                agents=arrays['agent_ids'][offset].astype(str).tolist()
                frames=arrays['frame_ids'][offset].astype(int).tolist()
                scale=float(arrays['scale_m_per_px'][offset])
                assert scale==m['map_sources'][seq]['scale_m_per_px']>0 and np.all(np.diff(frames)==12)
                w=str(arrays['window_keys'][offset])
                assert w==f'{seq}:{frames[0]}-{frames[-1]}' and len(agents)==len(set(agents))
                observed_keys.append(w)
                member=dict(index=i,sequence=seq,scene_id=str(arrays['scene_ids'][offset]),
                            official_frame_ids=[v//12 for v in frames],frame_ids=frames,agent_ids=agents,
                            scale_m_per_px=scale,source_shard=shard['path'],shard_offset=offset)
                obs=arrays['observed'][offset]
                maps=arrays['semantic_maps'][offset]
                require(maps.shape==(len(agents),6,256,256) and obs.shape==(len(agents),8,2),'invalid observation')
                codes=np.where(maps.any(1),maps.argmax(1)+1,0).astype(np.uint8)
                if offset==0:
                    assert np.array_equal(maps,codes[:,None]==np.arange(1,7)[None,:,None,None])
                payload=dict(observed=obs,map_codes=codes)
                if name=='train':
                    payload['future']=arrays['future'][offset]
                    assert payload['future'].shape==(len(agents),12,2)
                target=directory/f'{i:05d}.npz'
                tmp=target.with_suffix('.tmp.npz')
                np.savez_compressed(tmp,**payload)
                tmp.replace(target)
                split['members'].append(member)
                split['records'].append(dict(path=str(target),sha256=digest(target)))
                split[purpose+'_indices'].append(i)
                stats[purpose][seq,'windows']+=1
                stats[purpose][seq,'people']+=len(agents)
        require(observed_keys==m['window_keys'],'window ordering changed')
    fit_scales(split)
    DOC.mkdir(parents=True,exist_ok=True)
    public={}
    for purpose,counts in stats.items():
        rows={seq:{k:counts[seq,k] for k in ('windows','people')} for seq in sorted({s for s,k in counts})}
        public[purpose]=dict(videos=rows,windows=sum(r['windows'] for r in rows.values()),
                             people=sum(r['people'] for r in rows.values()))
    assert [public[p]['windows'] for p in ('train','selection_dev','heldout_confirmation')]==[5162,558,1999]
    assert public['train']['people']+public['selection_dev']['people']==8940 and public['heldout_confirmation']['people']==2829
    write(LOCK,split)
    write(DOC/'SPLIT.json',dict(schema='sdd-direct-k20-v1',manifest_sha256=MANIFEST,split_sha256=digest(LOCK),
        dev_video_rule='first 3 SHA256(sdd-direct-k20-v1/<video_id>), ascending',groups=public,
        train_only_scales=split['scales'],train_only_bridge_scales=split['bridge_scales']))
    return split


if __name__=='__main__':
    prepare()
