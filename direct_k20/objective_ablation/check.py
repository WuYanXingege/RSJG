"""CPU audits of loss controls, native assets, atomic retention and recovery."""
from contextlib import ExitStack
import os
from pathlib import Path
import random
import subprocess
import tempfile
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from bcep_joint.common import save, seed_all
from direct_k20.assets import load_fold
from direct_k20.model import Student
from direct_k20 import train as native
from joint_flow_fourfold.inputs import state_hash
from .common import (DOC, ORIGINAL, RUN, SRC, FOLD, FULL_SHA, FULL_EPOCH, OPTIONS,
                     cache, config, digest, immutable, read, require)


def _equal(left, right):
    if isinstance(left, torch.Tensor):
        require(torch.equal(left, right), 'recovery tensor differs')
    elif isinstance(left, np.ndarray):
        require(np.array_equal(left, right), 'recovery numpy state differs')
    elif isinstance(left, dict):
        require(left.keys() == right.keys(), 'recovery state keys differ')
        for key in left:
            _equal(left[key], right[key])
    elif isinstance(left, (tuple, list)):
        require(type(left) is type(right) and len(left) == len(right), 'recovery sequence differs')
        for a, b in zip(left, right):
            _equal(a, b)
    else:
        require(left == right, 'recovery value differs')


def objective_checks():
    scales = dict(minFDE=2., JFDE=3., minADE=4., JADE=5.)
    records = []
    for nw, na, nm, probability in ((16, 34, 10, 2/16), (1, 2, 1, 1.),
                                     (16, 16, 0, 2/16), (16, 34, 10, 0.)):
        args = (scales, na, nw, nm, probability)
        expected = dict(MF=1/(na*2.), JF=1/(nw*3.), TA=.25/(20*na*2.),
                        TB=.25/(20*nm*3.) if nm else 0.,
                        MA=.5/(probability*na*4.) if probability else 0.,
                        JA=.5/(probability*nw*5.) if probability else 0.)
        require(native._objective_weights(*args) == expected, 'native Full denominators changed')
        for label, options in OPTIONS.items():
            weights = native._objective_weights(*args, **options)
            wanted = dict(expected)
            wanted.update(dict(TA=0., TB=0.) if label == 'No-distillation' else dict(MA=0., JA=0.))
            require(weights == wanted, 'unrelated objective coefficient changed')
            terms = torch.tensor([.8, .9, 1.1, 1.3, .7, .6], requires_grad=True)
            gradient = torch.autograd.grad(sum(w*v for w, v in zip(weights.values(), terms)), terms)[0]
            torch.testing.assert_close(gradient, torch.tensor(list(wanted.values())), rtol=0, atol=0)
            records.append(dict(variant=label, windows=nw, people=na, multi=nm,
                                probability=probability, weights=weights))
    return records


def atomic_writer_check(directory):
    path = directory/'atomic.pt'
    save(dict(completed_epoch=3), path)
    original = digest(path)
    def interrupted(value, temporary):
        Path(temporary).write_bytes(b'incomplete checkpoint')
        raise OSError('intentional interrupted write')
    with patch.object(torch, 'save', interrupted):
        try:
            save(dict(completed_epoch=4), path)
        except OSError:
            pass
        else:
            raise AssertionError('injected interruption did not occur')
    require(digest(path) == original and torch.load(path, weights_only=False)['completed_epoch'] == 3,
            'partial atomic write replaced a valid checkpoint')
    save(dict(completed_epoch=4), path)
    require(torch.load(path, weights_only=False)['completed_epoch'] == 4 and
            not path.with_suffix('.tmp').exists(), 'atomic writer failed to recover')


def recovery_checks(directory):
    """Actual train_fold/AdamW/writer/dev-resume, with synthetic CPU predictions.

    Expensive gradient/prediction probes alone are substituted. Research models
    and data are never trained here; all synthetic snapshots are temporary.
    """
    indices = tuple(range(17))
    members = {i: dict(agent_ids=list(range(1 + i % 2))) for i in range(20)}
    assets = SimpleNamespace(fold='synthetic-recovery-audit', identity={'synthetic': True},
        provider=torch.nn.Linear(1, 1), model=torch.nn.Linear(1, 1),
        split=dict(train_indices=list(indices), selection_dev_indices=[17, 18, 19], members=members),
        dev_B={metric: 1. for metric in native.METRICS})
    def batch(index, purpose, truth):
        require(truth and purpose == 'selection_dev', 'unexpected synthetic data read')
        n = len(members[index]['agent_ids'])
        return SimpleNamespace(future=torch.full((1, n, 12, 2), .1*index),
                               valid=torch.ones((1, n), dtype=torch.bool))
    assets.batch = batch
    supervision = SimpleNamespace(indices=indices, identity={'synthetic_cache': True},
                                   scales={metric: 1. for metric in native.METRICS})
    counters = dict(micro=0, dev=0)
    def microbatch(a, student, c, index, selected, weights):
        counters['micro'] += 1
        noise = random.random() + float(np.random.random()) + float(torch.rand(()))
        base = sum(p.square().mean() for p in student.parameters()) + .001*(index + noise)
        terms = [base * factor for factor in (1., .9, .8, .7, .6, .5)]
        if not selected:
            terms[4] = terms[5] = base.new_zeros(())
        end = sum(weights[k]*terms[i] for i, k in enumerate(('MF', 'JF', 'TA', 'TB')))
        loss = end + weights['MA']*terms[4] + weights['JA']*terms[5]
        loss.backward()
        return torch.stack([v.detach() for v in (*terms, end, loss)]).double()
    def goals(a, student, index, item, input_grad):
        return student.queries.mean().detach(), index
    def trajectory(a, item, value, key, seed, input_grad):
        counters['dev'] += 1
        return (value + .01*key).expand(1, 20, item.future.shape[1], 12, 2)
    def preflight(a, student, c, output, identity_hash):
        return dict(passed=True, identity_sha256=identity_hash, synthetic=True, optimizer_updates=0)
    results, final_sampler = {}, []
    with ExitStack() as stack:
        for name, replacement in (('_train_microbatch', microbatch), ('_window_goals', goals),
                                  ('_trajectory', trajectory), ('_preflight', preflight),
                                  ('_progress', lambda *args, **kw: None)):
            stack.enter_context(patch.object(native, name, replacement))
        for label, options in dict(Full={}, **OPTIONS).items():
            reference = None
            for pause in ('none', 'update', 'development'):
                output = directory/label/pause
                counters.update(micro=0, dev=0)
                should_yield = None
                if pause == 'update':
                    should_yield = lambda: counters['micro'] >= 12*len(indices)+16
                elif pause == 'development':
                    should_yield = lambda: counters['dev'] >= 1
                result = native.train_fold(assets, None, supervision, output, device='cpu',
                                           should_yield=should_yield, **options)
                if pause != 'none':
                    require(result is None, 'synthetic interruption was ignored')
                    interrupted = torch.load(output/'checkpoints/last.pt', map_location='cpu', weights_only=False)
                    if pause == 'update':
                        require(interrupted['completed_epoch'] == 12 and interrupted['cursor'] == 16 and
                                interrupted['order'] is not None and interrupted['status'] == 'update_complete',
                                'partial epoch was marked complete')
                    else:
                        require(interrupted['completed_epoch'] == 11 and interrupted['cursor'] == 17 and
                                interrupted['status'] == 'awaiting_dev_score' and
                                read(output/'DEV_EPOCH_012_PARTIAL.json')['cursor'] == 1,
                                'partial development recovery cursor differs')
                    result = native.train_fold(assets, None, supervision, output, device='cpu', **options)
                checkpoints = output/'checkpoints'
                final = torch.load(checkpoints/'last.pt', map_location='cpu', weights_only=False)
                exact = {key: final[key] for key in ('student', 'optimizer', 'scheduler', 'rng',
                         'trajectory_sampler_rng', 'completed_epoch', 'update', 'order', 'cursor', 'sums', 'status')}
                metrics = [{key: row[key] for key in ('epoch', 'update', 'windows', 'agents',
                    'multi_windows', 'train_ddim_calls', 'sampled_agents', 'mean_total_objective_per_update')}
                    | dict(dev_metrics=row['dev']['metrics'] if row['dev'] else None)
                    for row in final['history']]
                if reference is None:
                    reference = (exact, metrics, result['selected_epoch'])
                    final_sampler.append(final['trajectory_sampler_rng'])
                else:
                    _equal(reference, (exact, metrics, result['selected_epoch']))
                index = read(checkpoints/'TOP5.json')
                require(result['completed_epochs'] == 24 and result['retained_epochs'] == list(range(1, 25)) and
                        len(list(checkpoints.glob('epoch_*.pt'))) == 24 and index['ranked_epoch_count'] == 4 and
                        {e['epoch'] for e in index['entries']} == set(native.EVAL_EPOCHS),
                        'native writer retention or official candidate set changed')
                for alias in ('selected', 'best', 'final', 'last'):
                    require((checkpoints/(alias+'.pt')).is_file(), 'required checkpoint alias absent')
                if label == 'No-trajectory':
                    require(result['train_ddim_calls'] == 0, 'No-trajectory executed a sampled training loss')
                native._record_history(output, checkpoints, final['history'][:5])
                require(len(list(checkpoints.glob('epoch_*.pt'))) == 24, 'retention index deleted snapshots')
            results[label] = dict(exact_update_resume=True, exact_partial_development_resume=True,
                                  completed_epochs=24, updates=48, ranked_epochs=4)
    require(all(torch.equal(final_sampler[0], rng) for rng in final_sampler[1:]),
            'disabled loss changed the native trajectory sampler RNG stream')
    return results


def run():
    config()
    torch.set_num_threads(1)
    assets = load_fold(FOLD, RUN, 'cpu')
    obj = cache(assets)
    for index in obj.indices:
        obj.load(index)
    counts = [len(assets.split['members'][i]['agent_ids']) for i in obj.indices]
    source_check = {}
    for name in ('direct_k20/model.py', 'direct_k20/assets.py', 'direct_k20/evaluate.py', 'ebjd/metrics.py'):
        original = subprocess.check_output(['git', 'show', 'caf2c72:'+name], cwd=SRC)
        require((SRC/name).read_bytes() == original, 'native model/operator changed: '+name)
        source_check[name] = digest(SRC/name)
    original_model = ModuleType('native_full_student')
    exec(subprocess.check_output(['git', 'show', '03849f58392865ccad823e4cb0b58e3ef0778132:direct_k20/model.py'],
                                 cwd=SRC, text=True), original_model.__dict__)
    seed_all(3201)
    original_student = original_model.Student()
    initialization = {}
    for label in ('Full', *OPTIONS):
        seed_all(3201)
        student = Student()
        _equal(original_student.state_dict(), student.state_dict())
        initialization[label] = state_hash(student)
    weights = objective_checks()
    audit = dict(verified_cache_files=len(obj.indices), teacher_cache_identity=obj.identity,
        frozen_state_hashes=assets.frozen_states(), initial_student_sha256=initialization['Full'],
        full_checkpoint_sha256=digest(ORIGINAL/f'training/checkpoints/epoch_{FULL_EPOCH:03d}.pt'),
        training_updates_in_audit=0, synthetic_updates_in_temporary_files_only=True,
        train_windows=len(counts), train_people=sum(counts), train_multi_windows=sum(n>1 for n in counts),
        reused_code_sha256=source_check, initialization_sha256=initialization)
    require(audit['full_checkpoint_sha256'] == FULL_SHA, 'Full checksum differs')
    history = read(ORIGINAL/'training/EPOCH_METRICS.json')
    required_state = {'student', 'optimizer', 'scheduler', 'rng', 'trajectory_sampler_rng',
                      'completed_epoch', 'update', 'cursor', 'order', 'sums', 'history', 'status'}
    with tempfile.TemporaryDirectory(dir=RUN) as temporary:
        output = Path(temporary)
        checkpoints = output/'checkpoints'
        checkpoints.mkdir()
        require(len(history) == 24, 'historical epochs unavailable; do not invent recovery weights')
        for row in history:
            path = ORIGINAL/'training/checkpoints'/row['file']
            require(digest(path) == row['sha256'], 'historical epoch changed')
            snap = torch.load(path, map_location='cpu', weights_only=False)
            require(snap['completed_epoch'] == row['epoch'] and snap['cursor'] == 0 and
                    required_state <= snap.keys(), 'historical epoch lacks complete recovery state')
            os.link(path, checkpoints/row['file'])
        native._record_history(output, checkpoints, history)
        state = native._latest(checkpoints, read(ORIGINAL/'training/TRAIN_IDENTITY.json'))
        require(state['completed_epoch'] == 24 and read(checkpoints/'TOP5.json') ==
                read(ORIGINAL/'training/checkpoints/TOP5.json'), 'native selector/recovery differs')
        tie = [dict(epoch=e, dev=dict(max_ratio=1., mean_ratio=.8)) for e in (24, 12, 20, 16)]
        require([r['epoch'] for r in sorted(tie, key=native._rank)] == [12, 16, 20, 24],
                'earlier epoch tie rule changed')
        atomic_writer_check(output)
        synthetic = recovery_checks(output/'synthetic')
    immutable(DOC/'ASSET_CHECK.json', audit)
    immutable(DOC/'RETENTION_CHECK.json', dict(completed_snapshots_verified=24, ranked_epochs=4,
        ranking='Only prescribed dev epochs 12/16/20/24; max ratio, mean ratio, earlier epoch.',
        all_completed_epochs_retained=True, atomic_interrupted_write_preserves_previous=True,
        exact_update_and_partial_dev_resume=True, no_snapshot_deletion=True,
        recovery_replayed_epoch=24, original_assets_modified=False,
        limitation='Four officially evaluated epochs exist; no fifth validation score is invented.'))
    immutable(DOC/'CPU_CHECKS.json', dict(passed=True, objective_weights=weights,
        identical_native_initialization=initialization, unchanged_full_normalization=True,
        disabled_term_gradient_exact_zero=True, native_trajectory_sampler_rng_preserved=True,
        synthetic_native_train_fold_recovery=synthetic, research_training_updates=0))
    print(dict(fold=FOLD, passed=True, checked_native_epochs=24, ranked_official_epochs=4), flush=True)


if __name__ == '__main__':
    run()
