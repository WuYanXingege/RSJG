"""Resume one ETH study, preserving SDD priority and publishing verified results."""
import fcntl
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from .common import BRANCH,DOC,RUN,SRC,config,digest,immutable,read,require,write


def git(*args):
    return subprocess.check_output(['git',*args],cwd=SRC,text=True).strip()


def available_cards():
    rows=subprocess.check_output(['nvidia-smi','--query-gpu=uuid,memory.free',
                                  '--format=csv,noheader,nounits'],text=True)
    return {uuid.strip():int(free) for uuid,free in (line.split(',') for line in rows.splitlines())}


def sdd_active():
    path=RUN.parent/'sdd_teacher_ablation_v1/controller.lock'
    if not path.exists(): return False
    with path.open('a') as f:
        try:
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        fcntl.flock(f,fcntl.LOCK_UN)
    return False


def event(kind,**fields):
    row=dict(event=kind,unix=time.time(),**fields)
    import json
    with (RUN/'EVENTS.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')


def start_worker(card,label,fraction):
    folder=RUN/label
    folder.mkdir(parents=True,exist_ok=True)
    (folder/'YIELD_GPU').unlink(missing_ok=True)
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=card,CUBLAS_WORKSPACE_CONFIG=':4096:8',
             ETH_GPU_FRACTION=str(fraction),OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1')
    command=[sys.executable,'-u','-m','direct_k20.eth_teacher_ablation.study']
    command+=['export'] if label=='export' else ['train',label]
    with (RUN/(label+'.log')).open('a') as log:
        child=subprocess.Popen(command,cwd=SRC,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    event('worker_started',variant=label,pid=child.pid,gpu_uuid=card,allocator_fraction=fraction,sdd_active=sdd_active())
    return child


def main():
    config()
    with (RUN/'controller.lock').open('a') as fp:
        fcntl.flock(fp,fcntl.LOCK_EX|fcntl.LOCK_NB)
        require(git('branch','--show-current')==BRANCH,'wrong output branch')
        for name in ['ASSET_CHECK.json','RETENTION_CHECK.json','SHUFFLE_RECEIPT.json','CODE_IDENTITY.json']:
            require((DOC/name).is_file(),'missing CPU receipt: '+name)
        code=read(DOC/'CODE_IDENTITY.json')
        require(all(digest(SRC/n)==h for n,h in code['files'].items()),'frozen source changed')
        require(code['config_sha256']==digest(DOC/'CONFIG.json'),'frozen configuration changed')
        clock=RUN/'START.json'
        if not clock.exists():immutable(clock,dict(unix=time.time()))
        start=read(clock)['unix'];active={};retry={};completed=set();failures={}
        def status(phase,**extra):
            write(RUN/'CONTROLLER.json',dict(phase=phase,pid=os.getpid(),unix=time.time(),
                start_unix=start,active={k:p.pid for k,p in active.items()},completed=sorted(completed),**extra))
        try:
            for label in ('A-only','B-only'):
                result=RUN/label/'training/TRAINING_RESULT.json'
                if result.exists():
                    r=read(result)
                    require(r['completed_epochs']==24 and r['identity']['teacher_supervision']==label and
                            digest(r['selected_checkpoint'])==r['selected_sha256'],'existing incompatible student')
                    completed.add(label)
            cards=available_cards();card=max(cards,key=cards.get)
            while len(completed)<2:
                protected=sdd_active();free=available_cards()[card]
                for label,proc in list(active.items()):
                    rc=proc.poll()
                    if rc is not None:
                        event('worker_exit',variant=label,pid=proc.pid,returncode=rc)
                        del active[label]
                        if rc==0:
                            require((RUN/label/'training/TRAINING_RESULT.json').exists(),'missing training result')
                            completed.add(label)
                        elif rc==75:
                            retry[label]=time.time()+60
                            failures[label]=failures.get(label,0)+1
                        else:
                            raise RuntimeError(f'{label} exited {rc}; see {RUN/(label+".log")}')
                if free<3000 and active:
                    label=list(active)[-1]
                    signal_file=RUN/label/'YIELD_GPU'
                    if not signal_file.exists():
                        signal_file.touch();event('yield_requested',variant=label,free_MiB=free,sdd_active=protected)
                limit=1 if protected else 2
                for label in ('A-only','B-only'):
                    if len(active)>=limit:break
                    if label in completed or label in active or time.time()<retry.get(label,0):continue
                    if protected and failures.get(label,0)>=2:continue
                    if available_cards()[card]<6500:break
                    fraction=.24 if protected else .40
                    active[label]=start_worker(card,label,fraction)
                    time.sleep(3)
                status('training' if active else 'waiting_for_gpu',gpu_uuid=card,free_MiB=free,sdd_active=protected)
                if len(completed)<2:time.sleep(20)
            while not (DOC/'SCORE_RECEIPT.json').exists():
                if available_cards()[card]<6500:
                    status('waiting_for_test_gpu',gpu_uuid=card);time.sleep(30);continue
                proc=start_worker(card,'export',.24 if sdd_active() else .40)
                active['export']=proc;status('frozen_test_export',gpu_uuid=card)
                while proc.poll() is None:
                    if available_cards()[card]<3000:
                        event('export_yield',pid=proc.pid);proc.terminate()
                    time.sleep(20)
                active.clear()
                if proc.returncode in (75,-signal.SIGTERM):time.sleep(30);continue
                require(proc.returncode==0,'export failed')
                status('scoring')
                subprocess.run([sys.executable,'-m','direct_k20.eth_teacher_ablation.study','score'],cwd=SRC,check=True)
            receipt=read(DOC/'SCORE_RECEIPT.json')
            require(all(digest(DOC/k)==v for k,v in receipt['files'].items()),'result archive mismatch')
            if not all((DOC/n).exists() for n in ('README.md','SELECTION.csv','TRAINING_LOG.csv','RUNTIME.json')):
                import csv
                from .report import report
                def table(name):
                    return [{k:(v if k in ('model','group','contrast') else float(v) if v else None)
                             for k,v in row.items()} for row in csv.DictReader((DOC/name).open())]
                report(table('RESULTS.csv'),table('PAIRED.csv'))
            require((DOC/'README.md').is_file() and (DOC/'SELECTION.csv').is_file(),'incomplete report')
            import shutil
            shutil.copy2(RUN/'EVENTS.jsonl',DOC/'RESOURCE_EVENTS.jsonl')
            write(DOC/'COMPLETION.json',dict(status='complete',wall_seconds=time.time()-start,
                  controller_start_unix=start,completed_unix=time.time(),source_commit=code['source_commit'],
                  gpu_uuid=card,training_runs=2,SDD_modified=False))
            status('publishing')
            git('add','--',str(DOC.relative_to(SRC)))
            if git('diff','--cached','--name-only'):git('commit','-m','Archive ETH Direct-K20 dual-teacher ablation')
            for attempt in range(3):
                try:
                    git('push','origin',f'HEAD:refs/heads/{BRANCH}')
                    remote=git('ls-remote','--exit-code','origin',f'refs/heads/{BRANCH}').split()[0]
                    require(remote==git('rev-parse','HEAD'),'remote SHA mismatch')
                    status('complete',verified_remote_sha=remote);return
                except subprocess.CalledProcessError:
                    if attempt==2:raise
                    time.sleep(30)
        except Exception as exc:
            for label,proc in active.items():
                if proc.poll() is None:
                    if label=='export':proc.terminate()
                    else:(RUN/label/'YIELD_GPU').touch()
            status('failed',error=str(exc))
            raise


if __name__=='__main__':main()
