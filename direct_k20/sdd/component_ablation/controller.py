"""Independent resumable scheduler, yielding its own workers to existing jobs."""
import fcntl
import signal
import sys
from .common import *

MODULE='direct_k20.sdd.component_ablation'


def gpu_status():
    cards=subprocess.check_output(['nvidia-smi','--query-gpu=uuid,memory.free','--format=csv,noheader,nounits'],text=True)
    free={a.strip():int(b) for a,b in (line.split(',') for line in cards.splitlines())}
    processes=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,gpu_uuid','--format=csv,noheader,nounits'],text=True)
    active=defaultdict(set)
    for line in processes.splitlines():
        if line.strip():
            pid,gpu=line.split(',');active[gpu.strip()].add(int(pid))
    return free,active


def event(kind,**kw):
    with (RUN/'EVENTS.jsonl').open('a') as f:f.write(json.dumps(dict(event=kind,unix=time.time(),**kw))+'\n')


def complete(task):
    mode,label=task
    if mode=='train':return (RUN/label/'TRAINING_RESULT.json').exists()
    return (RUN/label/'test/SEALED.json').exists()


def publish():
    subprocess.run(['git','add','--',str(DOC.relative_to(SOURCE))],cwd=SOURCE,check=True)
    changed=subprocess.check_output(['git','diff','--cached','--name-only'],cwd=SOURCE,text=True).strip()
    if changed:subprocess.run(['git','commit','-m','Archive fixed SDD student and bridge component ablations'],cwd=SOURCE,check=True)
    env=dict(os.environ,GIT_SSH_COMMAND='ssh -p 443 -o Hostname=ssh.github.com -o HostKeyAlias=github.com -o BatchMode=yes -o ConnectTimeout=20')
    for attempt in range(6):
        try:
            subprocess.run(['git','push','origin','HEAD:refs/heads/'+BRANCH],cwd=SOURCE,env=env,check=True,timeout=180)
            sha=subprocess.check_output(['git','rev-parse','HEAD'],cwd=SOURCE,text=True).strip()
            remote=subprocess.check_output(['git','ls-remote','--exit-code','git@github.com:WuYanXingege/RSJG.git','refs/heads/'+BRANCH],cwd=SOURCE,env=env,text=True,timeout=60).split()[0]
            require(sha==remote,'remote SHA mismatch')
            write(RUN/'PUBLICATION.json',dict(status='complete',verified_remote_sha=remote,unix=time.time()))
            return remote
        except (subprocess.CalledProcessError,subprocess.TimeoutExpired):
            if attempt==5:raise
            time.sleep(30)


def main():
    RUN.mkdir(parents=True,exist_ok=True)
    with (RUN/'controller.lock').open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        require(subprocess.check_output(['git','branch','--show-current'],cwd=SOURCE,text=True).strip()==BRANCH,'wrong worktree branch')
        if not (RUN/'START.json').exists():immutable(RUN/'START.json',dict(unix=time.time(),source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=SOURCE,text=True).strip()))
        if not (DOC/'CPU_CHECKS.json').exists():subprocess.run([sys.executable,'-m',MODULE+'.audit','audit'],cwd=SOURCE,check=True)
        if not (DOC/'FULL_REPLAY.json').exists():subprocess.run([sys.executable,'-m',MODULE+'.audit','replay'],cwd=SOURCE,check=True)
        setup();source_identity()
        active={};failed={};cooldown={};attempts={};limit=2;stopping=False
        if (RUN/'EFFECTIVE_GPU_LIMIT.json').exists():limit=read(RUN/'EFFECTIVE_GPU_LIMIT.json')['max_own_workers']
        def stop(*args):
            nonlocal stopping
            stopping=True
        signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
        def status(phase,**kw):
            write(RUN/'CONTROLLER.json',dict(phase=phase,pid=os.getpid(),unix=time.time(),max_own_gpu_workers=limit,
                active={k:{a:v[a] for a in ('pid','mode','label','gpu')} for k,v in active.items()},failed=failed,**kw))
        def spawn(task,gpu=None):
            mode,label=task;folder=RUN/label;folder.mkdir(parents=True,exist_ok=True)
            (folder/'YIELD_GPU').unlink(missing_ok=True)
            fraction=.27 if limit==2 else .4
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu or '',SDD_COMPONENT_TASK=label,
                SDD_GPU_FRACTION=str(fraction),CUBLAS_WORKSPACE_CONFIG=':4096:8',
                OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
            source_identity()
            with (RUN/(label+'_'+mode+'.log')).open('a') as log:
                p=subprocess.Popen([sys.executable,'-u','-m',MODULE+'.study',mode,label],cwd=SOURCE,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            job=dict(proc=p,pid=p.pid,mode=mode,label=label,gpu=gpu)
            active[mode+':'+label]=job;event('worker_start',pid=p.pid,mode=mode,label=label,gpu=gpu,fraction=fraction)
        def request_yield(job,reason):
            p=RUN/job['label']/'YIELD_GPU'
            if not p.exists():p.touch();event('yield_own_worker',pid=job['pid'],label=job['label'],reason=reason)
        try:
            tasks=[('train','S1'),('train','S2')]+[('export',l) for l in LABELS]
            while not all(complete(t) for t in tasks):
                for key,job in list(active.items()):
                    rc=job['proc'].poll()
                    if rc is None:continue
                    del active[key];event('worker_exit',pid=job['pid'],label=job['label'],mode=job['mode'],returncode=rc)
                    if rc==0:require(complete((job['mode'],job['label'])),'worker exited without sealed result')
                    elif rc==75:
                        cooldown[key]=time.time()+60
                        if job['gpu']:
                            limit=1;write(RUN/'EFFECTIVE_GPU_LIMIT.json',dict(max_own_workers=limit))
                    else:
                        attempts[key]=attempts.get(key,0)+1
                        if attempts[key]>=2:failed[key]=f'exit {rc}; see {job["label"]}_{job["mode"]}.log'
                        else:cooldown[key]=time.time()+60
                if stopping:
                    for job in active.values():request_yield(job,'controller stop')
                    status('stopping_at_recovery_boundary')
                    if not active:return
                    time.sleep(5);continue
                free,resident=gpu_status()
                own=[j for j in active.values() if j['gpu']]
                for gpu,available in free.items():
                    jobs=[j for j in own if j['gpu']==gpu]
                    if jobs and (available<2000 or len(resident[gpu])>3 or len(own)>limit):request_yield(jobs[-1],'preserve existing workers / memory pressure')
                # CPU interpolation does not consume a GPU slot or start a model.
                key='export:Line'
                if not complete(('export','Line')) and key not in active and key not in failed and time.time()>=cooldown.get(key,0):spawn(('export','Line'))
                jobs=[('train','S1'),('train','S2'),('export','B1'),('export','B2'),('export','S1'),('export','S2')]
                for task in jobs:
                    mode,label=task;key=mode+':'+label
                    if complete(task) or key in active or key in failed or time.time()<cooldown.get(key,0):continue
                    if mode=='export' and label in ('S1','S2') and not all(complete(('train',l)) for l in ('S1','S2')):continue
                    if sum(j['gpu'] is not None for j in active.values())>=limit:break
                    free,resident=gpu_status()
                    choices=[g for g,a in free.items() if a>=5000 and len(resident[g])<3]
                    if not choices:break
                    spawn(task,max(choices,key=free.get));time.sleep(5)
                status('running' if active else 'waiting_for_resources')
                if not active and failed:raise RuntimeError(str(failed))
                time.sleep(10)
            status('scoring_all_sealed_variants')
            if not (DOC/'COMPLETE.json').exists():subprocess.run([sys.executable,'-u','-m',MODULE+'.score'],cwd=SOURCE,check=True)
            import shutil
            shutil.copy2(RUN/'EVENTS.jsonl',DOC/'RESOURCE_EVENTS.jsonl')
            status('publishing');remote=publish();status('complete',verified_remote_sha=remote)
        except Exception as exc:
            for job in active.values():request_yield(job,'controller error')
            status('failed',error=repr(exc));raise

from collections import defaultdict
if __name__=='__main__':main()
