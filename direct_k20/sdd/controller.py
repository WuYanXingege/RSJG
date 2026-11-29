"""Continue an existing upstream run, finish scoring, commit only public results."""
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import time

from bcep.contracts import digest, require
from bcep_joint.common import read, write
from direct_k20.common import SOURCE
from .data import DOC, RUN

BRANCH='experiment/sdd-direct-k20-v1'


def git(*args):
    return subprocess.check_output(['git',*args],cwd=SOURCE,text=True).strip()


def worker(module,log):
    with (RUN/log).open('a') as handle:
        subprocess.run([sys.executable,'-u','-m',module],cwd=SOURCE,stdout=handle,
                       stderr=subprocess.STDOUT,check=True)


def active(pid):
    proc=Path('/proc')/str(pid)
    try:
        return (proc/'cwd').resolve()==SOURCE and b'direct_k20.sdd.upstream' in (proc/'cmdline').read_bytes().split(b'\x00')
    except (FileNotFoundError,ProcessLookupError):
        return False


def main():
    require(git('branch','--show-current')==BRANCH,'unexpected branch')
    with (RUN/'controller.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        head=git('rev-parse','HEAD')
        startup=RUN/'upstream/density/PROGRESS.json'
        pid=read(startup)['pid'] if startup.exists() else 0
        def status(stage,**extra):
            write(RUN/'CONTROLLER.json',dict(stage=stage,controller_pid=os.getpid(),
                  source_commit=head,unix=time.time(),**extra))
        try:
            if pid and active(pid):
                status('attached_upstream',upstream_pid=pid)
                while active(pid):
                    time.sleep(30)
            if not (RUN/'dependency/TRAINING_RESULT.json').exists():
                status('resume_upstream')
                worker('direct_k20.sdd.upstream','upstream.log')
            require(git('rev-parse','HEAD')==head,'checkout changed before student training')
            if not (DOC/'ARTIFACT_SHA256.json').exists():
                status('student_and_frozen_test')
                worker('direct_k20.sdd.finish','student_test.log')
            receipt=read(DOC/'ARTIFACT_SHA256.json')
            require(all(digest(DOC/name)==h for name,h in receipt.items()),'archive mismatch')
            require(read(DOC/'SCORE_RECEIPT.json')['pairs']==9995,'incomplete test archive')
            status('publishing_results')
            git('add','--',str(DOC.relative_to(SOURCE)))
            if git('diff','--cached','--name-only'):
                git('commit','-m','Archive SDD Direct-K20 frozen five-seed test results')
            git('push','origin',f'HEAD:refs/heads/{BRANCH}')
            remote=git('ls-remote','--exit-code','origin',f'refs/heads/{BRANCH}').split()[0]
            require(remote==git('rev-parse','HEAD'),'remote SHA mismatch')
            status('complete',remote_sha=remote)
        except Exception as exc:
            status('failed',error=str(exc))
            raise


if __name__=='__main__':
    main()
