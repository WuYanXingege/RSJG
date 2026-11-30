"""Queue one isolated ZARA1 worker and publish only the verified study directory."""
import fcntl
import os
import subprocess
import sys
import time
from .common import BRANCH,DOC,RUN,SRC,config,digest,read,require,write


def git(*args):
    return subprocess.check_output(['git',*args],cwd=SRC,text=True).strip()


def idle_card():
    gpus=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.free',
                                  '--format=csv,noheader,nounits'],text=True)
    apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid','--format=csv,noheader'],text=True)
    for row in gpus.splitlines():
        index,uuid,free=(s.strip() for s in row.split(','))
        if uuid not in apps.splitlines() and int(free)>=12500:
            return uuid
    return None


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
                status('waiting_for_idle_gpu')
                while (card:=idle_card()) is None:
                    time.sleep(45)
                status('training_and_export',gpu_uuid=card)
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=card,CUBLAS_WORKSPACE_CONFIG=':4096:8',
                         OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1')
                with (RUN/'training.log').open('a') as log:
                    subprocess.run([sys.executable,'-u','-m','direct_k20.teacher_ablation.study','gpu'],
                                   cwd=SRC,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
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
