"""Run the selected student's training, sealed test and archival after teachers finish."""
import fcntl
import time
import torch
from bcep.contracts import digest
from bcep_joint.common import read,write
from . import student,evaluation,report
from .data import RUN,DOC


def run():
    with (RUN/'downstream.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        timing={}
        for name,func in [('student',student.run),('test',evaluation.run)]:
            torch.cuda.reset_peak_memory_stats()
            start=time.time()
            func()
            timing[name]=dict(wall_seconds=time.time()-start,
                              peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                              peak_reserved_bytes=torch.cuda.max_memory_reserved())
        timing['device']=torch.cuda.get_device_name()
        timing['experiment_wall_seconds']=time.time()-(RUN/'upstream/density/FIRST_UPDATE.json').stat().st_mtime
        timing['experiment_wall_origin']='first persisted density update'
        timing['upstream_training_and_validation_seconds']={}
        for stage in ('density','head','joint'):
            log=read(RUN/'upstream'/stage/'EPOCH_METRICS.json')
            timing['upstream_training_and_validation_seconds'][stage]=sum(
                obs.get('train_seconds',0)+obs.get('validation_seconds',0) for obs in log)
        write(DOC/'TIMING.json',timing)
        report.archive()
        files={p.name:digest(p) for p in DOC.iterdir() if p.is_file() and p.name!='ARTIFACT_SHA256.json'}
        write(DOC/'ARTIFACT_SHA256.json',files)


if __name__=='__main__':
    run()
