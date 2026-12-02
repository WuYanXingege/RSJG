"""One auxiliary worker; export every new seed before scoring any new target."""
import os,sys,time,json,subprocess,fcntl,shutil,statistics
from pathlib import Path
from collections import defaultdict
from bcep.contracts import digest,require
from bcep_joint.common import read,write
from joint_flow_fourfold.common import immutable
from direct_k20.ddim5_five_seed import worker as w

SOURCE=w.SOURCE;RUN=w.ASSETS/'direct_k20_ddim5_five_seed_20261202'
DOC=SOURCE/'docs/research/direct_k20_ddim5_five_seed_20261202'
OLD=w.ASSETS/'direct_k20_ddim_efficiency_20261202'
BRANCH='experiment/direct-k20-ddim5-five-seed-20261202'
SEEDS=tuple(range(2035,2040));MODULE='direct_k20.ddim5_five_seed.worker'


def bind(seed):
    w.SEED=seed;w.RUN=RUN/f'seed_{seed}';w.DOC=DOC/f'seed_{seed}';w.setup()


def setup():
    RUN.mkdir(parents=True,exist_ok=True);DOC.mkdir(parents=True,exist_ok=True)
    frozen={}
    for fold in w.FOLDS:
        train,_,seal=w.full_paths(fold);r=read(train/'TRAINING_RESULT.json')
        require(digest(r['selected_checkpoint'])==r['selected_sha256'],'changed Full checkpoint')
        frozen[fold]=dict(epoch=r['selected_epoch'],sha256=r['selected_sha256'],
            native_prediction_seal_sha256=digest(seal),training_identity_sha256=w.canonical_hash(r['identity']))
    immutable(DOC/'CONFIG.json',dict(base='6b30527e7059ab002f8c35687f8f2588486a09ab',
        fixed_model='native Direct-K20 Full; no 19+1, routing, calibration or swap',frozen=frozen,
        K=20,steps=5,comparison_steps=20,eta=0,precision='FP32',seeds=list(SEEDS),training_updates=0,
        expected_populations={k:list(v) for k,v in w.EXPECTED.items()},new_predict_pairs=21388,reused_5step_pairs=5347,total_5step_pairs=26735,
        selection_history='Requested after viewing the seed2035 DDIM step test results; no new model selection.',
        manuscript='Keep original 20-step main table while this comparison runs.',
        future_barrier='All six datasets and five seeds sealed before new scoring',
        aggregation='Per-seed K20; joint equal-window, marginal agent-weighted; equal-fold ETH/UCY per seed, then mean/sample SD ddof=1. SDD px separate.',
        memory='One inference worker; allocator cap30%; start free>=6000MiB and fewer than3 GPU processes; yield self if free<1800MiB.',
        counts='5 inference seeds are fixed-weight inference variation; distinct scenes are not multiplied by five.'))
    immutable(DOC/'CODE_IDENTITY.json',{str(p.relative_to(SOURCE)):digest(p) for p in
        [Path(__file__),Path(w.__file__),SOURCE/'direct_k20/model.py',SOURCE/'ebjd/sampling.py',SOURCE/'ebjd/metrics.py']})


def reuse2035():
    bind(2035)
    for fold in w.FOLDS:
        target=w.RUN/fold
        if (target/'SEALED.json').exists():continue
        target.mkdir(parents=True,exist_ok=True)
        identity=read(OLD/fold/'IDENTITY.json');identity['config_sha256']=digest(w.DOC/'CONFIG.json')
        immutable(target/'IDENTITY.json',identity)
        for name in ['SPLIT.json','SOURCE_ROWS.json']:immutable(target/name,read(OLD/fold/name))
        public={k:v for k,v in identity.items() if k!='upstream'}
        public['upstream_identity_sha256']=w.canonical_hash(identity['upstream'])
        immutable(w.DOC/fold/'IDENTITY.json',public)
        oldseal=read(OLD/fold/'SEALED.json');rows=[]
        base={r['index']:r for r in read(target/'SOURCE_ROWS.json')['rows']}
        for r in oldseal['rows']:
            if r['steps']!=5:continue
            arr=w.check_array(OLD/fold/r['file'],r)
            require((arr[:,:,-1]==w.baseline_array(fold,base[r['index']])[:,:,-1]).all(),'reused endpoint mismatch')
            path=target/r['file'];path.parent.mkdir(parents=True,exist_ok=True)
            if not path.exists():os.link(OLD/fold/r['file'],path)
            new=dict(r,config_sha256=digest(w.DOC/'CONFIG.json'),reused_source_seal_sha256=digest(OLD/fold/'SEALED.json'))
            immutable(path.with_suffix('.json'),new);rows.append(new)
        require(len(rows)==w.EXPECTED[fold][0],'incomplete seed2035 reuse')
        immutable(target/'SEALED.json',dict(fold=fold,rows=rows,baseline_seal_sha256=oldseal['baseline_seal_sha256'],
            config_sha256=digest(w.DOC/'CONFIG.json'),future_reads=0,origin_seal_sha256=digest(OLD/fold/'SEALED.json')))
        immutable(w.DOC/fold/'EXPORT_RECEIPT.json',dict(predictions=len(rows),new_ddim_calls=0,
            reused_5step_predictions=len(rows),seal_sha256=digest(target/'SEALED.json'),ordered_endpoint_max_abs_m=0.))
    write(RUN/'REUSE2035.json',dict(status='COMPLETE',pairs=5347,new_ddim_calls=0))


def sealed(seed):return all((RUN/f'seed_{seed}'/fold/'SEALED.json').exists() for fold in w.FOLDS)


def aggregate():
    per=[];windows=[];replay=[]
    for seed in SEEDS:
        d=DOC/f'seed_{seed}'
        per+=w.records(d/'SUMMARY.csv');windows+=w.records(d/'PER_WINDOW.csv')
        replay+=[dict(seed=seed,**r) for r in w.records(d/'BASELINE_REPLAY.csv')]
    # Add subgroup equal-fold summaries with empty groups excluded explicitly.
    for seed in SEEDS:
        for group in ['N=1','N=2-8','N>=9']:
            for steps in [5,20]:
                rs=[r for r in per if r['fold'] not in ('sdd','ETHUCY_equal_fold') and r['group']==group and int(r['seed'])==seed and int(r['steps'])==steps]
                if not rs:continue
                per.append(dict(fold='ETHUCY_equal_fold',group=group,seed=seed,steps=steps,windows=sum(int(r['windows']) for r in rs),
                    people=sum(int(r['people']) for r in rs),unit='m',**{k:statistics.mean(float(r[k]) for r in rs) for k in w.METRICS},
                    **{'delta_'+k:statistics.mean(float(r['delta_'+k]) for r in rs) for k in w.METRICS}))
    w.csvwrite(DOC/'PER_SEED.csv',per);w.csvwrite(DOC/'PER_WINDOW.csv',windows);w.csvwrite(DOC/'BASELINE_REPLAY.csv',replay)
    buckets=defaultdict(list)
    for r in per:buckets[r['fold'],r['group'],int(r['steps'])].append(r)
    summary=[]
    for (fold,group,steps),rs in buckets.items():
        require(len(rs)==5 and {int(r['seed']) for r in rs}==set(SEEDS),'wrong seeds')
        row=dict(fold=fold,group=group,steps=steps,unit=rs[0]['unit'],windows=int(rs[0]['windows']),people=int(rs[0]['people']),
            fold_count=(sum(any(t['fold']==f and t['group']==group for t in per) for f in w.FOLDS if f!='sdd') if fold=='ETHUCY_equal_fold' else 1))
        for k in w.METRICS:
            v=[float(r[k]) for r in rs];d=[float(r['delta_'+k]) for r in rs]
            row[k]=statistics.mean(v);row[k+'_sd']=statistics.stdev(v)
            row['delta_'+k]=statistics.mean(d);row['delta_'+k+'_sd']=statistics.stdev(d)
            row[k+'_improve_seeds']=sum(x<0 for x in d);row[k+'_worse_seeds']=sum(x>0 for x in d)
        summary.append(row)
    w.csvwrite(DOC/'SUMMARY.csv',summary)
    lines=['# 六数据集 DDIM5 五种子冻结复核','',
        '在看到 seed 2035 的步数对照后追加的冻结推理复核。使用原生 Full 入选权重，每个种子独立 K20；训练更新为零。',
        'ETH/UCY 先按同一种子对折等权，再汇总五种子。SDD 单独报告像素。均值 ± 样本标准差，ddof=1。','',
        '| 数据集 | 步数 | 单位 | JADE | JFDE | minADE | minFDE |','|---|---:|---|---:|---:|---:|---:|']
    for fold in ['eth','hotel','univ','zara1','zara2','ETHUCY_equal_fold','sdd']:
        for steps in [20,5]:
            r=next(x for x in summary if x['fold']==fold and x['group']=='all' and x['steps']==steps)
            lines.append('| '+' | '.join([fold,str(steps),r['unit']]+[f"{r[k]:.6f} ± {r[k+'_sd']:.6f}" for k in w.METRICS])+' |')
    lines+=['','5 步减同种子 20 步的配对差见 SUMMARY.csv；所有人数分组见 PER_SEED.csv，空组不参与折平均。',
        '原论文 20 步主表保持独立。本复核不重新选择权重，也不将五种子拼成 K100。',
        '复现：`bash direct_k20/ddim5_five_seed/run.sh`。']
    (DOC/'README.md').write_text('\n'.join(lines)+'\n')
    write(DOC/'SCORE_RECEIPT.json',dict(status='COMPLETE',window_seed_pairs=26735,unique_windows=5347,
        barrier_sha256=digest(RUN/'ALL_SEALED.json'),training_updates=0,
        endpoint_difference_max=max(abs(float(r['delta_'+k])) for r in windows for k in ['JFDE','minFDE']),
        outputs={p:digest(DOC/p) for p in ['SUMMARY.csv','PER_SEED.csv','PER_WINDOW.csv','BASELINE_REPLAY.csv']}))


def publish():
    subprocess.run(['git','add',str(DOC.relative_to(SOURCE))],cwd=SOURCE,check=True)
    if subprocess.run(['git','diff','--cached','--quiet'],cwd=SOURCE).returncode:
        subprocess.run(['git','commit','-m','Archive six-dataset five-seed DDIM5 confirmation'],cwd=SOURCE,check=True)
    env=dict(os.environ,GIT_SSH_COMMAND='ssh -p 443 -o Hostname=ssh.github.com -o HostKeyAlias=github.com -o BatchMode=yes -o ConnectTimeout=20')
    subprocess.run(['git','push','origin','HEAD:refs/heads/'+BRANCH],cwd=SOURCE,env=env,check=True,timeout=180)
    sha=subprocess.check_output(['git','rev-parse','HEAD'],cwd=SOURCE,text=True).strip()
    remote=subprocess.check_output(['git','ls-remote','git@github.com:WuYanXingege/RSJG.git','refs/heads/'+BRANCH],cwd=SOURCE,env=env,text=True,timeout=60).split()[0]
    require(sha==remote,'remote SHA mismatch');return sha


def main():
    setup()
    with (RUN/'CONTROL.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);start=time.time()
        if not (RUN/'REUSE2035.json').exists():reuse2035()
        for seed in SEEDS[1:]:
            attempts=0
            while not sealed(seed):
                free=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).splitlines()[0])
                pids=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True).splitlines()
                if free<6000 or len(pids)>=3:
                    write(RUN/'STATUS.json',dict(phase='WAIT_GPU',seed=seed,free_MiB=free,unix=time.time()));time.sleep(20);continue
                env=dict(os.environ,DDIM5_SEED=str(seed),CUBLAS_WORKSPACE_CONFIG=':4096:8',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
                with (RUN/f'seed_{seed}.log').open('a') as log:
                    p=subprocess.Popen([sys.executable,'-u','-m',MODULE,'--mode','export'],cwd=SOURCE,env=env,stdout=log,stderr=log)
                    write(RUN/'STATUS.json',dict(phase='EXPORT',seed=seed,pid=p.pid,controller_pid=os.getpid(),unix=time.time()))
                    rc=p.wait()
                if rc==75:time.sleep(30);continue
                if rc!=0:
                    text=(RUN/f'seed_{seed}.log').read_text()[-4000:]
                    if 'out of memory' not in text.lower():attempts+=1
                    require(attempts<2,'worker failed twice; inspect seed log');time.sleep(30)
        barrier={}
        for seed in SEEDS:
            for fold in w.FOLDS:
                path=RUN/f'seed_{seed}'/fold/'SEALED.json';seal=read(path)
                for row in seal['rows']:w.check_array(path.parent/row['file'],row)
                barrier[f'{fold}/{seed}']=digest(path)
        immutable(RUN/'ALL_SEALED.json',dict(seals=barrier,window_seed_pairs=26735,truth_reads_before_seal=0))
        write(RUN/'STATUS.json',dict(phase='SCORING',unix=time.time()))
        for seed in SEEDS:
            bind(seed)
            if not (w.DOC/'SCORE_RECEIPT.json').exists():w.score()
        aggregate()
        write(DOC/'RUN_RECEIPT.json',dict(wall_seconds=time.time()-start,training_updates=0,
            attempted_new_ddim_calls=sum(sum(1 for _ in p.open()) for p in RUN.glob('seed_*/DDIM_CALLS.jsonl')),
            new_predictions=21388,reused_5step_predictions=5347))
        sha=publish();write(RUN/'STATUS.json',dict(phase='COMPLETE',verified_remote_sha=sha,unix=time.time()))

if __name__=='__main__':main()
