"""Persistent bounded-concurrency scheduler for six independent native students."""
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from .common import (SRC,ROOT_RUN,ROOT_DOC,FOLDS,BRANCH,freeze_source,read,write,immutable,digest,require)

MODULE='direct_k20.fivefold_teacher_ablation'


def git(*args):
    return subprocess.check_output(['git',*args],cwd=SRC,text=True).strip()


def cards():
    data=subprocess.check_output(['nvidia-smi','--query-gpu=uuid,memory.free','--format=csv,noheader,nounits'],text=True)
    return {a.strip():int(b) for a,b in (line.split(',') for line in data.splitlines())}


def event(event_type,**kw):
    with (ROOT_RUN/'EVENTS.jsonl').open('a') as f:f.write(json.dumps(dict(event=event_type,unix=time.time(),**kw))+'\n')


def task_file(fold,kind):
    if kind.startswith('train:'):return ROOT_RUN/fold/kind.split(':')[1]/'training/TRAINING_RESULT.json'
    if kind=='export':return ROOT_RUN/fold/'B-only/test/PREDICTIONS_FROZEN.json'
    return ROOT_DOC/fold/('SHUFFLE_RECEIPT.json' if kind=='shuffle' else 'REPORT_COMPLETE.json')


def lock_path(fold,kind):
    return ROOT_RUN/fold/(kind.split(':')[1] if kind.startswith('train:') else kind)/'worker.lock'


def locked(fold,kind):
    p=lock_path(fold,kind);p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('a') as f:
        try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return True
        fcntl.flock(f,fcntl.LOCK_UN)
    return False


def spawn(fold,kind,card=None,fraction=0.):
    env=dict(os.environ,DK20_ABLATION_FOLD=fold,CUDA_VISIBLE_DEVICES=card or '',
        DK20_GPU_FRACTION=str(fraction),CUBLAS_WORKSPACE_CONFIG=':4096:8',
        OMP_NUM_THREADS='2' if card else '1',MKL_NUM_THREADS='2' if card else '1',OPENBLAS_NUM_THREADS='1')
    if kind.startswith('train:'):
        label=kind.split(':')[1];(ROOT_RUN/fold/label/'YIELD_GPU').unlink(missing_ok=True)
        command=[sys.executable,'-u','-m',MODULE+'.study','train',label];logname=label
    else:
        command=[sys.executable,'-u','-m',MODULE+('.shuffle' if kind=='shuffle' else '.study')]
        if kind!='shuffle':command.append(kind)
        logname=kind
    with (ROOT_RUN/fold/(logname+'.log')).open('a') as log:
        p=subprocess.Popen(command,cwd=SRC,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    event('worker_started',fold=fold,kind=kind,pid=p.pid,gpu_uuid=card,allocator_fraction=fraction)
    return dict(proc=p,fold=fold,kind=kind,card=card,fraction=fraction)


def yield_worker(job):
    if job['kind'].startswith('train:'):
        (ROOT_RUN/job['fold']/job['kind'].split(':')[1]/'YIELD_GPU').touch()
    else:job['proc'].terminate()


def verify_result(fold,kind):
    p=task_file(fold,kind)
    if not p.exists():return False
    if kind.startswith('train:'):
        r=read(p)
        require(r['completed_epochs']==24 and r['identity']['fold']==fold and
                r['identity']['teacher_supervision']==kind.split(':')[1] and digest(r['selected_checkpoint'])==r['selected_sha256'],'incompatible completed student')
    elif kind=='export':
        require((ROOT_RUN/fold/'A-only/test/PREDICTIONS_FROZEN.json').exists(),'partial pair export')
    return True


def publish():
    git('add','--',str(ROOT_DOC.relative_to(SRC)))
    if git('diff','--cached','--name-only'):git('commit','-m','Archive native five-fold Direct-K20 teacher ablation')
    env=dict(os.environ,GIT_SSH_COMMAND='ssh -p 443 -o Hostname=ssh.github.com -o HostKeyAlias=github.com -o BatchMode=yes -o ConnectTimeout=20')
    url='git@github.com:WuYanXingege/RSJG.git'
    for attempt in range(4):
        try:
            subprocess.run(['git','push','origin','HEAD:refs/heads/'+BRANCH],cwd=SRC,env=env,check=True,timeout=180)
            remote=subprocess.check_output(['git','ls-remote','--exit-code',url,'refs/heads/'+BRANCH],cwd=SRC,env=env,text=True,timeout=60).split()[0]
            require(remote==git('rev-parse','HEAD'),'remote commit mismatch')
            write(ROOT_RUN/'PUBLICATION.json',dict(status='complete',remote_sha=remote,verified_unix=time.time()))
            return remote
        except (subprocess.CalledProcessError,subprocess.TimeoutExpired):
            if attempt==3:raise
            time.sleep(30)


def main():
    ROOT_RUN.mkdir(parents=True,exist_ok=True);ROOT_DOC.mkdir(parents=True,exist_ok=True)
    with (ROOT_RUN/'controller.lock').open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        require(git('branch','--show-current')==BRANCH,'wrong branch')
        code=freeze_source()
        for fold in FOLDS:
            for name in ['CONFIG.json','ASSET_CHECK.json','RETENTION_CHECK.json']:
                require((ROOT_DOC/fold/name).is_file(),'missing audit '+fold+'/'+name)
        configs={fold:digest(ROOT_DOC/fold/'CONFIG.json') for fold in FOLDS}
        immutable(ROOT_RUN/'RUN_IDENTITY.json',dict(code=code,config_hashes=configs,fold_order=list(FOLDS),max_new_training_runs=6))
        if not (ROOT_RUN/'START.json').exists():immutable(ROOT_RUN/'START.json',dict(unix=time.time()))
        active={};cooldown={};failed={};limits={gpu:3 for gpu in cards()};attempts={};stopped=False
        def stop(sig,frame):
            nonlocal stopped
            stopped=True
        signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
        def status(phase,**kw):
            write(ROOT_RUN/'CONTROLLER.json',dict(phase=phase,pid=os.getpid(),unix=time.time(),
                active={k:dict(pid=v['proc'].pid,fold=v['fold'],kind=v['kind'],gpu_uuid=v['card']) for k,v in active.items()},
                gpu_concurrency_limits=limits,failed=failed,**kw))
        try:
            while not all(task_file(f,'score').exists() for f in FOLDS):
                for key,job in list(active.items()):
                    rc=job['proc'].poll()
                    if rc is None:continue
                    del active[key];event('worker_exit',fold=job['fold'],kind=job['kind'],pid=job['proc'].pid,returncode=rc)
                    if rc==0:
                        require(verify_result(job['fold'],job['kind']),'worker exited without completed stage')
                    elif rc in (75,-signal.SIGTERM):
                        cooldown[key]=time.time()+60
                        if job['card'] and rc==75:
                            limits[job['card']]=max(1,limits[job['card']]-1)
                            event('concurrency_reduced',gpu_uuid=job['card'],limit=limits[job['card']])
                    else:
                        attempts[key]=attempts.get(key,0)+1
                        if attempts[key]>=2:failed[key]=f'exit {rc}; inspect {ROOT_RUN/job["fold"]}'
                        else:cooldown[key]=time.time()+60
                if stopped:
                    for job in active.values():yield_worker(job)
                    status('stopping_at_recovery_boundary')
                    if not active:return
                    time.sleep(5);continue
                free=cards()
                for gpu,available in free.items():
                    resident=[j for j in active.values() if j['card']==gpu]
                    if (available<1500 or len(resident)>limits[gpu]) and resident:
                        yield_worker(resident[-1]);event('yield_requested',fold=resident[-1]['fold'],kind=resident[-1]['kind'],free_MiB=available)
                # One CPU worker can shuffle/score while the GPU jobs continue.
                if not any(j['card'] is None for j in active.values()):
                    for fold in FOLDS:
                        kind='shuffle' if not task_file(fold,'shuffle').exists() else 'score'
                        key=fold+'/'+kind
                        if task_file(fold,kind).exists() or key in failed or time.time()<cooldown.get(key,0) or locked(fold,kind):continue
                        if kind=='score' and not task_file(fold,'export').exists():continue
                        active[key]=spawn(fold,kind);break
                jobs=[]
                for fold in FOLDS:
                    both=all(verify_result(fold,'train:'+label) for label in ('A-only','B-only'))
                    if both and not task_file(fold,'export').exists():jobs.append((fold,'export'))
                jobs += [(f,'train:'+label) for f in FOLDS for label in ('A-only','B-only') if not task_file(f,'train:'+label).exists()]
                for fold,kind in jobs:
                    key=fold+'/'+kind
                    if key in active or key in failed or time.time()<cooldown.get(key,0) or locked(fold,kind):continue
                    options=[gpu for gpu,available in cards().items() if available>=4500 and sum(j['card']==gpu for j in active.values())<limits[gpu]]
                    if not options:break
                    gpu=max(options,key=lambda g:cards()[g]);fraction=.27 if limits[gpu]==3 else .40 if limits[gpu]==2 else .80
                    active[key]=spawn(fold,kind,gpu,fraction);time.sleep(3)
                status('running' if active else 'waiting_for_resources')
                if not active and failed:raise RuntimeError('stages failed: '+str(failed))
                time.sleep(15)
            status('aggregating')
            subprocess.run([sys.executable,'-m',MODULE+'.aggregate'],cwd=SRC,check=True)
            import shutil
            shutil.copy2(ROOT_RUN/'EVENTS.jsonl',ROOT_DOC/'RESOURCE_EVENTS.jsonl')
            write(ROOT_DOC/'COMPLETION.json',dict(status='scored',training_runs=6,completed_unix=time.time(),
                wall_seconds=time.time()-read(ROOT_RUN/'START.json')['unix'],source_commit=code['source_commit'],gpu_concurrency_limits=limits))
            status('publishing');remote=publish();status('complete',verified_remote_sha=remote)
        except Exception as exc:
            for job in active.values():
                if job['proc'].poll() is None:yield_worker(job)
            status('failed',error=str(exc));raise


if __name__=='__main__':main()
