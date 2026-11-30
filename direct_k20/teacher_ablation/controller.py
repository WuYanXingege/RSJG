"""Queue one isolated ZARA1 worker and publish only the verified study directory."""
from concurrent.futures import ThreadPoolExecutor
import fcntl
import os
import subprocess
import sys
import time
from .common import BRANCH,DOC,RUN,SRC,config,digest,read,require,write


def git(*args):
    return subprocess.check_output(['git',*args],cwd=SRC,text=True).strip()


def available_cards():
    rows=subprocess.check_output(['nvidia-smi','--query-gpu=uuid,memory.free',
                                  '--format=csv,noheader,nounits'],text=True)
    return {uuid.strip():int(free) for uuid,free in (line.split(',') for line in rows.splitlines())}


def worker(card, label, fraction):
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=card,CUBLAS_WORKSPACE_CONFIG=':4096:8',
             ZARA1_GPU_FRACTION=str(fraction),OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1')
    command=[sys.executable,'-u','-m','direct_k20.teacher_ablation.study']
    command+=['export'] if label=='export' else ['train',label]
    with (RUN/(label+'.log')).open('a') as log:
        return subprocess.run(command,cwd=SRC,env=env,stdout=log,stderr=subprocess.STDOUT).returncode


def checked_worker(card,label,fraction):
    code=worker(card,label,fraction)
    require(code==0,f'{label} failed with exit code {code}')


def main():
    config()
    with (RUN/'controller.lock').open('a') as fp:
        fcntl.flock(fp,fcntl.LOCK_EX|fcntl.LOCK_NB)
        require(git('branch','--show-current')==BRANCH,'wrong output branch')
        def status(phase,**extra):
            write(RUN/'CONTROLLER.json',dict(phase=phase,pid=os.getpid(),unix=time.time(),**extra))
        try:
            require((DOC/'RETENTION_CHECK.json').is_file() and (DOC/'SHUFFLE_RECEIPT.json').is_file(),'missing CPU receipts')
            if not (DOC/'SCORE_RECEIPT.json').exists() or not (DOC/'SELECTION.csv').exists():
                cards=available_cards()
                card=max(cards,key=cards.get)
                labels=('A-only','B-only')
                status('parallel_training',gpu_uuid=card,variants=labels,allocator_fraction_per_student=.24)
                with ThreadPoolExecutor(max_workers=2) as pool:
                    results=list(pool.map(lambda label: worker(card,label,.24),labels))
                for label,code in zip(labels,results):
                    if code==75:
                        status('resume_after_cuda_oom',variant=label,gpu_uuid=card)
                        while available_cards()[card]<9500:
                            time.sleep(30)
                        checked_worker(card,label,.46)
                    else:
                        require(code==0,f'{label} failed with exit code {code}')
                status('frozen_test_export',gpu_uuid=card)
                checked_worker(card,'export',.38)
                status('scoring')
                subprocess.run([sys.executable,'-m','direct_k20.teacher_ablation.study','score'],cwd=SRC,check=True)
            receipt=read(DOC/'SCORE_RECEIPT.json')
            require(all(digest(DOC/k)==v for k,v in receipt['files'].items()),'result archive mismatch')
            require((DOC/'README.md').is_file() and (DOC/'SELECTION.csv').is_file(),'incomplete study report')
            status('publishing')
            git('add','--',str(DOC.relative_to(SRC)))
            if git('diff','--cached','--name-only'):
                git('commit','-m','Archive ZARA1 dual-teacher ablation test results')
            git('push','origin',f'HEAD:refs/heads/{BRANCH}')
            remote=git('ls-remote','--exit-code','origin',f'refs/heads/{BRANCH}').split()[0]
            require(remote==git('rev-parse','HEAD'),'remote SHA mismatch')
            status('complete',verified_remote_sha=remote)
        except Exception as exc:
            status('failed',error=str(exc))
            raise


if __name__=='__main__':
    main()
