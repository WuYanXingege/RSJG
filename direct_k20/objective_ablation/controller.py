"""Background resource queue for the ten fixed ETH/UCY objective controls."""
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
from types import SimpleNamespace

from .common import (SRC, ROOT_RUN, ROOT_DOC, FOLDS, MODELS, OPTIONS, BRANCH,
                     freeze_source, read, write, immutable, digest, require)

MODULE = 'direct_k20.objective_ablation'


def git(*args):
    return subprocess.check_output(['git', *args], cwd=SRC, text=True).strip()


def cards():
    data = subprocess.check_output(['nvidia-smi', '--query-gpu=uuid,memory.free',
                                   '--format=csv,noheader,nounits'], text=True)
    return {a.strip(): int(b) for a, b in (line.split(',') for line in data.splitlines())}


def residents():
    data = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid,gpu_uuid',
                                   '--format=csv,noheader,nounits'], text=True)
    result = {}
    for line in data.splitlines():
        if line.strip():
            pid, gpu = line.split(',')
            result.setdefault(gpu.strip(), set()).add(int(pid))
    return result


def event(event_type, **kw):
    with (ROOT_RUN / 'EVENTS.jsonl').open('a') as stream:
        stream.write(json.dumps(dict(event=event_type, unix=time.time(), **kw)) + '\n')


def folder(fold, kind):
    return ROOT_RUN / fold / (kind.split(':')[1] if kind.startswith('train:') else kind)


def task_file(fold, kind):
    if kind.startswith('train:'):
        return folder(fold, kind) / 'training/TRAINING_RESULT.json'
    if kind == 'export':
        return ROOT_RUN / fold / MODELS[1] / 'test/PREDICTIONS_FROZEN.json'
    return ROOT_DOC / fold / 'REPORT_COMPLETE.json'


def done(fold, kind):
    path = task_file(fold, kind)
    if not path.exists():
        return False
    if kind.startswith('train:'):
        label = kind.split(':')[1]
        parity_path = folder(fold, kind) / 'TRAINING_PARITY.json'
        if not parity_path.exists():
            return False
        record = read(path)
        ident = record['identity']
        require(record['completed_epochs'] == 24 and ident['fold'] == fold,
                'incompatible completed training')
        require(ident.get('teacher_supervision', 'Full') == OPTIONS[label]['teachers']
                and ident.get('trajectory_supervision', True) == OPTIONS[label]['trajectory_supervision'],
                'completed objective identity differs')
        require(digest(record['selected_checkpoint']) == record['selected_sha256'], 'selected weight changed')
        require(read(parity_path)['control_history_sha256'] == digest(path.parent / 'EPOCH_METRICS.json'),
                'training parity receipt differs')
    elif kind == 'export':
        require(all((ROOT_RUN / fold / name / 'test/PREDICTIONS_FROZEN.json').exists()
                    for name in MODELS[:2]), 'incomplete paired export')
    return True


def is_locked(fold, kind):
    path = folder(fold, kind) / 'worker.lock'
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        fcntl.flock(lock, fcntl.LOCK_UN)
    return False


def request_yield(job, reason):
    if job['kind'] == 'score':
        return
    path = folder(job['fold'], job['kind']) / 'YIELD_GPU'
    if not path.exists():
        path.touch()
        event('yield_requested', fold=job['fold'], kind=job['kind'], pid=job['proc'].pid, reason=reason)


def spawn(fold, kind, gpu=None, fraction=0.):
    freeze_source()
    work = folder(fold, kind)
    work.mkdir(parents=True, exist_ok=True)
    (work / 'YIELD_GPU').unlink(missing_ok=True)
    env = dict(os.environ, DK20_OBJECTIVE_FOLD=fold, CUDA_VISIBLE_DEVICES=gpu or '',
               DK20_GPU_FRACTION=str(fraction), CUBLAS_WORKSPACE_CONFIG=':4096:8',
               OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    args = ['train', kind.split(':')[1]] if kind.startswith('train:') else [kind]
    command = [sys.executable, '-u', '-m', MODULE + '.study', *args]
    logpath = ROOT_RUN / fold / (kind.replace(':', '_') + '.log')
    with logpath.open('a') as stream:
        proc = subprocess.Popen(command, cwd=SRC, env=env, stdout=stream,
                                stderr=subprocess.STDOUT, start_new_session=True)
    record = dict(pid=proc.pid, fold=fold, kind=kind, gpu_uuid=gpu,
                  fraction=fraction, command=command, log=str(logpath), started_unix=time.time())
    write(work / 'WORKER.json', record)
    event('worker_started', **record)
    return dict(proc=proc, fold=fold, kind=kind, gpu=gpu, start=record['started_unix'])


def publish():
    git('add', '--', str(ROOT_DOC.relative_to(SRC)))
    if git('diff', '--cached', '--name-only'):
        git('commit', '-m', 'Archive five-fold no-distillation and no-trajectory controls')
    env = dict(os.environ, GIT_SSH_COMMAND='ssh -p 443 -o Hostname=ssh.github.com -o HostKeyAlias=github.com -o BatchMode=yes -o ConnectTimeout=20')
    for attempt in range(6):
        try:
            subprocess.run(['git', 'push', 'origin', 'HEAD:refs/heads/' + BRANCH], cwd=SRC,
                           env=env, check=True, timeout=180)
            remote = subprocess.check_output(['git', 'ls-remote', '--exit-code',
                'git@github.com:WuYanXingege/RSJG.git', 'refs/heads/' + BRANCH], cwd=SRC,
                env=env, text=True, timeout=60).split()[0]
            require(remote == git('rev-parse', 'HEAD'), 'remote SHA mismatch')
            write(ROOT_RUN / 'PUBLICATION.json', dict(status='complete', remote_sha=remote, unix=time.time()))
            return remote
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
            if attempt == 5:
                raise
            time.sleep(30)


def main():
    ROOT_RUN.mkdir(parents=True, exist_ok=True)
    ROOT_DOC.mkdir(parents=True, exist_ok=True)
    with (ROOT_RUN / 'controller.lock').open('a') as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        require(git('branch', '--show-current') == BRANCH, 'wrong experiment branch')
        code = freeze_source()
        if not (ROOT_RUN / 'START.json').exists():
            immutable(ROOT_RUN / 'START.json', dict(unix=time.time(), source_commit=code['source_commit']))
        # Read-only CPU preparation is restartable and cannot access a GPU.
        for fold in FOLDS:
            if not (ROOT_DOC / fold / 'CPU_CHECKS.json').exists():
                write(ROOT_RUN / 'CONTROLLER.json', dict(phase='cpu_asset_checks', fold=fold, pid=os.getpid(), unix=time.time()))
                env = dict(os.environ, DK20_OBJECTIVE_FOLD=fold, CUDA_VISIBLE_DEVICES='',
                           OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
                subprocess.run([sys.executable, '-u', '-m', MODULE + '.check'], cwd=SRC, env=env, check=True)
        immutable(ROOT_RUN / 'RUN_IDENTITY.json', dict(code=code,
            configs={f: digest(ROOT_DOC / f / 'CONFIG.json') for f in FOLDS},
            folds=list(FOLDS), variants=list(MODELS[:2]), max_training_runs=10))
        limits = {gpu: 2 for gpu in cards()}
        if (ROOT_RUN / 'GPU_LIMITS.json').exists():
            limits.update(read(ROOT_RUN / 'GPU_LIMITS.json'))
        active, failed, attempts, cooldown, oom_attempts = {}, {}, {}, {}, {}
        stopping = False
        def stop(*_):
            nonlocal stopping
            stopping = True
        signal.signal(signal.SIGTERM, stop)
        signal.signal(signal.SIGINT, stop)
        def status(phase, **kwargs):
            write(ROOT_RUN / 'CONTROLLER.json', dict(phase=phase, pid=os.getpid(), unix=time.time(),
                active={k: dict(pid=v['proc'].pid, fold=v['fold'], kind=v['kind'], gpu_uuid=v['gpu'])
                        for k, v in active.items()}, limits=limits, failed=failed, **kwargs))
        try:
            while not all(done(f, 'score') for f in FOLDS):
                for key, job in list(active.items()):
                    rc = job['proc'].poll()
                    if rc is None:
                        continue
                    del active[key]
                    event('worker_exit', fold=job['fold'], kind=job['kind'], pid=job['proc'].pid, returncode=rc)
                    if rc == 0:
                        require(done(job['fold'], job['kind']), 'worker exited without completion')
                    elif rc == 75:
                        cooldown[key] = time.time() + 60
                        oom = ROOT_RUN / job['fold'] / 'OOM.json'
                        if oom.exists() and read(oom).get('unix', 0) >= job['start']:
                            oom_attempts[key] = oom_attempts.get(key, 0) + 1
                            limits[job['gpu']] = 1
                            write(ROOT_RUN / 'GPU_LIMITS.json', limits)
                            event('concurrency_reduced_after_oom', gpu=job['gpu'])
                            if oom_attempts[key] >= 3:
                                failed[key] = dict(returncode=75, reason='OOM persists at single-worker budget',
                                    log=str(ROOT_RUN / job['fold'] / (job['kind'].replace(':','_') + '.log')))
                    else:
                        attempts[key] = attempts.get(key, 0) + 1
                        if attempts[key] >= 2:
                            failed[key] = dict(returncode=rc, log=str(ROOT_RUN / job['fold'] / (job['kind'].replace(':','_') + '.log')))
                        else:
                            cooldown[key] = time.time() + 60
                if stopping:
                    for job in active.values():
                        request_yield(job, 'controller stop')
                    status('stopping_at_recovery_boundary')
                    if not active:
                        return
                    time.sleep(5)
                    continue
                free, resident = cards(), residents()
                own_pids = {j['proc'].pid for j in active.values()}
                surviving_jobs = []
                # Locks also protect children surviving an interrupted controller.
                for fold in FOLDS:
                    for kind in [*('train:' + x for x in MODELS[:2]), 'export']:
                        record = folder(fold, kind) / 'WORKER.json'
                        if record.exists() and is_locked(fold, kind):
                            saved = read(record)
                            if saved['pid'] not in own_pids:
                                surviving_jobs.append(dict(proc=SimpleNamespace(pid=saved['pid']),
                                    fold=fold, kind=kind, gpu=saved['gpu_uuid']))
                                own_pids.add(saved['pid'])
                foreign = {g: pids - own_pids for g, pids in resident.items()}
                disk_free = shutil.disk_usage(ROOT_RUN).free
                for gpu, available in free.items():
                    jobs = [j for j in [*active.values(), *surviving_jobs] if j['gpu'] == gpu]
                    if foreign.get(gpu):
                        for job in jobs:
                            request_yield(job, 'preserve external GPU task')
                    elif jobs and (available < 1800 or len(jobs) > limits[gpu] or disk_free < 3 * 1024**3):
                        request_yield(jobs[-1], 'memory/disk pressure')
                if not any(j['gpu'] is None for j in active.values()):
                    for fold in FOLDS:
                        key = fold + '/score'
                        if done(fold, 'export') and not done(fold, 'score') and key not in failed and time.time() >= cooldown.get(key, 0) and not is_locked(fold, 'score'):
                            active[key] = spawn(fold, 'score')
                            break
                jobs = [(f, 'export') for f in FOLDS if all(done(f, 'train:' + x) for x in MODELS[:2]) and not done(f, 'export')]
                jobs += [(f, 'train:' + x) for f in FOLDS for x in MODELS[:2] if not done(f, 'train:' + x)]
                for fold, kind in jobs:
                    key = fold + '/' + kind
                    if key in active or key in failed or time.time() < cooldown.get(key, 0) or is_locked(fold, kind):
                        continue
                    free = cards()
                    options = [g for g, available in free.items() if available >= 6500 and not foreign.get(g)
                        and sum(j['gpu'] == g for j in [*active.values(), *surviving_jobs]) < limits[g] and disk_free >= 3 * 1024**3]
                    if not options:
                        break
                    gpu = max(options, key=free.get)
                    active[key] = spawn(fold, kind, gpu, .40 if limits[gpu] == 2 else .80)
                    time.sleep(5)
                status('running' if active or surviving_jobs else 'waiting_for_resources',
                       surviving_workers=[dict(pid=j['proc'].pid,fold=j['fold'],kind=j['kind'],gpu_uuid=j['gpu'])
                                          for j in surviving_jobs], disk_free_GiB=disk_free / 1024**3)
                if not active and failed:
                    raise RuntimeError('task failures: ' + str(failed))
                time.sleep(15)
            status('aggregating')
            subprocess.run([sys.executable, '-u', '-m', MODULE + '.aggregate'], cwd=SRC, check=True)
            shutil.copy2(ROOT_RUN / 'EVENTS.jsonl', ROOT_DOC / 'RESOURCE_EVENTS.jsonl')
            write(ROOT_DOC / 'COMPLETION.json', dict(status='scored', training_runs=10,
                source_commit=code['source_commit'], completed_unix=time.time(),
                wall_seconds=time.time() - read(ROOT_RUN / 'START.json')['unix']))
            status('publishing')
            remote = publish()
            status('complete', verified_remote_sha=remote)
        except Exception as exc:
            for job in active.values():
                if job['proc'].poll() is None:
                    request_yield(job, 'controller error')
            status('failed', error=repr(exc))
            raise


if __name__ == '__main__':
    main()
