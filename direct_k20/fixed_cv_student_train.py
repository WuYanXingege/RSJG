"""Optimize the fixed-CV K20 student on the original packed train split."""

import math
from pathlib import Path
import time

import torch

from bcep.contracts import canonical_hash, digest, require
from bcep_joint.common import read, restore_rng, rng_state, save, seed_all, write
from joint_flow_fourfold.common import immutable
from joint_flow_fourfold.inputs import state_hash

from .fixed_cv_student import FixedCVStudent, sliced_trajectory, window_goals, window_paths
from .interaction_train import _gpu_peaks, record_r12_metrics as record_final_metrics
from .model import NATIVE_ATOL, NATIVE_RTOL, trajectory_terms
from .train import METRICS, RECIPE as NATIVE_RECIPE
from .train import _atomic_alias, _epoch_sample_count, _progress, _should_pause


RECIPE = {
    key: NATIVE_RECIPE[key] for key in (
        'seed', 'train_bridge_seed', 'development_seed', 'logical_windows', 'weight_decay',
        'clip_grad_norm', 'trajectory_sample_fraction', 'trajectory_sample_count', 'trajectory_weight',
        'normalization_floor', 'K', 'DDIM_steps', 'proposal_eta', 'checkpoint_steps', 'precision',
    )
} | dict(
    epochs=12, lr=1e-4, optimizer='AdamW', trajectory_sample_seed=3202, coverage_weight=.25,
    evaluation_epochs=[12], ranking='only the complete final epoch 12 receives a development score',
    retention='all twelve completed epochs and atomic last; rank the sole evaluated final candidate',
    recovery='atomic last after every complete logical update with data order and RNG states',
)
VALUES = ('MF', 'JF', 'coverage', 'MA', 'JA', 'loss')


def _weights(people, windows, draws, scales):
    probability = draws / windows
    return dict(
        MF=1/(people*scales['minFDE']), JF=1/(windows*scales['JFDE']),
        coverage=RECIPE['coverage_weight']/(people*scales['minFDE']),
        MA=RECIPE['trajectory_weight']/(probability*people*scales['minADE']),
        JA=RECIPE['trajectory_weight']/(probability*windows*scales['JADE']),
    )


def _endpoint_terms(goals, baseline, target):
    """Compute the final K20 minima and the per-person cost of lost coverage."""
    require(goals.shape == baseline.shape and goals.shape[1:] == target.shape,
            'baseline and final endpoints must share the original packed people')
    errors = (goals - target[None]).norm(dim=-1)
    individual = errors.min(dim=0).values
    with torch.no_grad():
        reference = (baseline - target[None]).norm(dim=-1).min(dim=0).values
    return individual.sum(), (errors.sum(dim=1) / target.shape[0]).min(), (individual-reference).relu().sum()


def _microbatch(assets, student, batch, index, baseline, sampled, weights, slot_chunk):
    goals20, goals, cv, key = window_goals(assets, student, index, batch, input_grad=True)
    mf, jf, coverage = _endpoint_terms(goals, baseline, batch.future[0, :, -1])
    end_loss = weights['MF']*mf + weights['JF']*jf + weights['coverage']*coverage
    loss = end_loss
    ma = ja = goals.new_zeros(())
    replay_drift = None
    calls = 0
    if sampled and slot_chunk:
        path_loss, ma, ja, gradient, replay_drift, calls = sliced_trajectory(
            assets, batch, goals20, cv, student.slot, key, weights, slot_chunk, seed=RECIPE['train_bridge_seed'],
        )
        torch.autograd.backward((end_loss, goals20), (None, gradient))
        loss = end_loss.detach() + path_loss
    else:
        if sampled:
            _, paths = window_paths(assets, student, batch, goals20, cv, key,
                                   seed=RECIPE['train_bridge_seed'], input_grad=True)
            ma, ja = trajectory_terms(paths, batch.future, batch.valid)
            loss = end_loss + weights['MA']*ma + weights['JA']*ja
            calls = 1
        loss.backward()
    values = torch.stack([value.detach() for value in (mf, jf, coverage, ma, ja, loss)]).double()
    return values, replay_drift, calls


def _check_frozen(assets, student, identity):
    require(assets.frozen_states() == identity['frozen_sha256']
            and canonical_hash(student.cv_query.detach().cpu().tolist()) == identity['cv_query_sha256'],
            'a frozen weight or fixed CV query changed')
    for module in (assets.provider, assets.model):
        require(not any(part.training for part in module.modules())
                and all(not param.requires_grad and param.grad is None for param in module.parameters()),
                'a frozen inference module accumulated gradients or left eval mode')
    require(not student.cv_query.requires_grad and student.cv_query.grad is None,
            'the fixed CV query participated in gradient accumulation')


def _preflight(assets, student, cache, counts, output, identity):
    path = output / 'PREFLIGHT.json'
    identity_hash = canonical_hash(identity)
    if path.is_file():
        receipt = read(path)
        require(receipt['passed'] and receipt['identity_sha256'] == identity_hash,
                'preflight does not match this train run')
        return receipt
    generator = torch.Generator().manual_seed(RECIPE['seed'])
    first = torch.randperm(len(cache.indices), generator=generator)[:RECIPE['logical_windows']].tolist()
    candidates = [cache.indices[i] for i in first if counts[cache.indices[i]] > 1]
    require(bool(candidates), 'the first batch has no interacting scene')
    index = min(candidates, key=lambda i: (counts[i], i))
    batch = assets.batch(index, 'train', truth=True)
    reference = torch.as_tensor(cache.load(index)['g0'], device=batch.observed.device)
    initial_student = state_hash(student)
    with torch.no_grad():
        g0, y0, cv, key = window_goals(assets, student, index, batch, input_grad=False)
        native, combined = window_paths(assets, student, batch, g0, cv, key,
                                        seed=RECIPE['train_bridge_seed'], input_grad=False)
    torch.testing.assert_close(g0, reference, rtol=NATIVE_RTOL, atol=NATIVE_ATOL)
    require(torch.equal(y0[student.slot], cv[:, -1])
            and torch.equal(combined[:, student.slot], cv[None])
            and torch.equal(combined[:, :student.slot], native[:, :student.slot])
            and torch.equal(combined[:, student.slot+1:], native[:, student.slot+1:]),
            'the fixed CV slot failed full-trajectory replacement')
    g1, y1, cv, key = window_goals(assets, student, index, batch, input_grad=True)
    torch.testing.assert_close(y1.detach(), y0, rtol=NATIVE_RTOL, atol=NATIVE_ATOL)
    _, trained_path = window_paths(assets, student, batch, g1, cv, key,
                                   seed=RECIPE['train_bridge_seed'], input_grad=True)
    torch.testing.assert_close(trained_path.detach(), combined, rtol=NATIVE_RTOL, atol=NATIVE_ATOL)
    retained_path = torch.cat((trained_path[:, :student.slot], trained_path[:, student.slot+1:]), dim=1)
    interior = (retained_path[..., :-1, :] - batch.future[:, None, :, :-1, :]).norm(dim=-1).mean()
    parameters = dict(student.named_parameters())
    grads = torch.autograd.grad(interior, tuple(parameters.values()), allow_unused=True)
    max_grad = {}
    for name, grad in zip(parameters, grads):
        if grad is not None:
            require(bool(grad.isfinite().all()), 'nonfinite trajectory gradient')
            prefix = name.split('.')[0]
            max_grad[prefix] = max(max_grad.get(prefix, 0.), float(grad.abs().max()))
    require(max_grad.get('trainable_queries', 0.) > 0 and max_grad.get('personal', 0.) > 0
            and max_grad.get('latent', 0.) > 0, 'trajectory gradient does not reach the student')
    require(state_hash(student) == initial_student and all(p.grad is None for p in parameters.values()),
            'preflight changed model state or retained accumulating gradients')
    _check_frozen(assets, student, identity)
    receipt = dict(
        passed=True, identity_sha256=identity_hash, window_sha256=key, people=counts[index],
        optimizer_updates=0, actual_ddim_calls=2, retained_slots_bitwise_preserved=True,
        original_endpoint_max_abs_m=float((g0-reference).abs().max()),
        training_path_max_abs_m=float((trained_path.detach()-combined).abs().max()),
        trajectory_gradient_max=max_grad,
    )
    immutable(path, receipt)
    _progress(output, 'PREFLIGHT_PASSED', fold=assets.fold, **receipt)
    return receipt


def _inventory(output, history):
    write(output / 'EPOCH_METRICS.json', history)
    write(output / 'checkpoints' / 'TOP5.json', dict(
        selector=RECIPE['ranking'], ranked_epoch_count=0, entries=[],
        snapshots=[{key: row[key] for key in ('epoch', 'file', 'sha256')} for row in history],
    ))


def _resume(checkpoints, identity):
    last = checkpoints / 'last.pt'
    epochs = sorted(checkpoints.glob('epoch_*.pt'))
    if not epochs and not last.is_file():
        return None
    state = torch.load(last if last.is_file() else epochs[-1], weights_only=False, map_location='cpu')
    if epochs and int(epochs[-1].stem.split('_')[-1]) > state['completed_epoch']:
        state = torch.load(epochs[-1], weights_only=False, map_location='cpu')
    require(state['identity'] == identity and state['recipe'] == RECIPE
            and len(epochs) == len(state['history']) == state['completed_epoch'],
            'checkpoint does not belong to this run or ended at a partial epoch')
    for row in state['history']:
        sha = digest(checkpoints / row['file'])
        require(row.get('sha256', sha) == sha, 'a completed epoch snapshot changed')
        row['sha256'] = sha
    return state


def _epoch_row(epoch, state, windows, agents):
    sums = state['sums']
    require((sums['windows'], sums['agents']) == (windows, agents), 'cannot save a partial epoch')
    return dict(
        epoch=epoch, file=f'epoch_{epoch:03d}.pt', update=state['update'], windows=windows, agents=agents,
        minFDE_m=sums['MF']/agents, JFDE_m=sums['JF']/windows, coverage_penalty_m=sums['coverage']/agents,
        sampled_minADE_HT_m=sums['weighted_ma']/agents, sampled_JADE_HT_m=sums['weighted_ja']/windows,
        mean_loss=sums['loss']/sums['updates'], train_seconds=sums['train_seconds'],
        sampled_windows=sums['sampled_windows'], train_ddim_calls=sums['ddim_calls'],
        dense_replays=sums['dense_replays'], dense_max_replay_diff_m=sums['dense_max_replay_diff_m'],
        max_gradient_norm=sums['max_gradient_norm'],
    )


def train(assets, student, cache, output, config, *, device='cuda', slot_chunk=5, dense_agents=24,
          should_yield=None):
    """Run the sole twelve-epoch round, keeping every complete epoch and recovery last."""
    started = time.time()
    require(isinstance(student, FixedCVStudent) and student.slot == config['j_drop'],
            'student must be the locked fixed-slot wrapper')
    require(assets.fold in ('hotel', 'univ') and dense_agents > 0 and slot_chunk in (0, 1, 2, 4, 5, 10),
            'unexpected fold or memory profile')
    device = torch.device(device)
    output = Path(output)
    checkpoints = output / 'checkpoints'
    checkpoints.mkdir(parents=True, exist_ok=True)
    indices = tuple(cache.indices)
    require(indices == tuple(assets.split['train_indices']) and len(indices) == len(set(indices)) > 0,
            'the reference endpoints must cover the full original train set in order')
    counts = {index: len(assets.split['members'][index]['agent_ids']) for index in indices}
    require(min(counts.values()) > 0, 'empty train member')
    scales = {m: float(config['scales_m'][m]) for m in METRICS}
    require(all(math.isfinite(v) and v >= RECIPE['normalization_floor'] for v in scales.values()),
            'invalid original normalization scales')
    baseline = Path(config['S0_checkpoint'])
    require(digest(baseline) == config['S0_sha256'], 'frozen initial student changed')
    saved = torch.load(baseline, map_location='cpu', weights_only=False)
    original = saved['student']
    require(saved['completed_epoch'] == config['S0_epoch'] and saved['identity']['scales_m'] == scales
            and torch.equal(student.queries.detach().cpu(), original['queries'])
            and all(torch.equal(value.detach().cpu(), original[name])
                    for name, value in student.state_dict().items()
                    if name not in ('trainable_queries', 'cv_query')),
            'fixed-CV student was not initialized from the complete archived original')
    student.to(device=device, dtype=torch.float32).train()
    trainable = dict(student.named_parameters())
    require({name.split('.')[0] for name in trainable} == {'trainable_queries', 'personal', 'edge', 'latent'}
            and student.trainable_queries.shape == (19, 32)
            and all(p.dtype == torch.float32 and p.requires_grad for p in trainable.values()),
            'only the 19 retained queries and three student MLPs may be optimized')
    identity = dict(
        fold=assets.fold, config_sha256=canonical_hash(config), recipe=RECIPE, scales_m=scales,
        frozen_sha256=assets.frozen_states(), initial_student_sha256=state_hash(student),
        cv_query_sha256=canonical_hash(student.cv_query.detach().cpu().tolist()),
        S0_sha256=config['S0_sha256'], cache=cache.identity, slot=student.slot,
        trainable_parameters={name: p.numel() for name, p in trainable.items()},
    )
    _check_frozen(assets, student, identity)
    immutable(output / 'TRAIN_IDENTITY.json', identity)
    result_path = output / 'TRAINING_RESULT.json'
    if result_path.is_file():
        result = read(result_path)
        require(result['identity'] == identity and result['completed_epochs'] == RECIPE['epochs']
                and digest(result['final_checkpoint']) == result['final_sha256'], 'final checkpoint changed')
        return result
    seed_all(RECIPE['seed'])
    loader = torch.Generator().manual_seed(RECIPE['seed'])
    sampler = torch.Generator().manual_seed(RECIPE['trajectory_sample_seed'])
    optimizer = torch.optim.AdamW(list(trainable.values()), lr=RECIPE['lr'], weight_decay=RECIPE['weight_decay'])
    state = _resume(checkpoints, identity)
    preflight = _preflight(assets, student, cache, counts, output, identity)
    if state is None:
        seed_all(RECIPE['seed'])
        state = dict(identity=identity, recipe=RECIPE, completed_epoch=0, update=0, cursor=0, order=None,
                     sums={}, history=[], scheduler=None, fixed_candidate=RECIPE['epochs'],
                     first_update=None, started_unix=started, **_gpu_peaks(device))
    else:
        student.load_state_dict(state['student'], strict=True)
        optimizer.load_state_dict(state['optimizer'])
        restore_rng(state['rng'], loader)
        sampler.set_state(state['trajectory_sampler_rng'])
        _check_frozen(assets, student, identity)
        _inventory(output, state['history'])
        if state['first_update'] is not None:
            immutable(output / 'FIRST_UPDATE.json', state['first_update'])

    def persist(path):
        state.update(student=student.state_dict(), optimizer=optimizer.state_dict(), rng=rng_state(loader),
                     trajectory_sampler_rng=sampler.get_state())
        save(state, path)

    profiles = state.setdefault('trajectory_memory_profiles', [])
    profile = dict(slot_chunk=slot_chunk, dense_agents=dense_agents)
    if not profiles or any(profiles[-1].get(k) != v for k, v in profile.items()):
        profiles.append(profile | dict(after_update=state['update']))
    if not (checkpoints / 'last.pt').is_file():
        persist(checkpoints / 'last.pt')

    references = {}
    original_agent_count = sum(counts.values())
    while state['completed_epoch'] < RECIPE['epochs']:
        epoch = state['completed_epoch'] + 1
        if state['order'] is None:
            state.update(order=torch.randperm(len(indices), generator=loader).tolist(),
                         sums=dict.fromkeys(VALUES, 0.) | dict(
                             windows=0, agents=0, updates=0, sampled_windows=0, ddim_calls=0,
                             weighted_ma=0., weighted_ja=0., train_seconds=0., max_gradient_norm=0.,
                             dense_replays=0, dense_max_replay_diff_m=0.))
        while state['cursor'] < len(indices):
            tick = time.monotonic()
            cursor = state['cursor']
            batch_indices = [indices[i] for i in state['order'][cursor:cursor+RECIPE['logical_windows']]]
            people = sum(counts[i] for i in batch_indices)
            windows = len(batch_indices)
            draws = _epoch_sample_count(windows)
            sampled = set(torch.randperm(windows, generator=sampler)[:draws].tolist())
            weights = _weights(people, windows, draws, scales)
            optimizer.zero_grad(set_to_none=True)
            if device.type == 'cuda':
                torch.cuda.reset_peak_memory_stats(device)
            values = torch.zeros(len(VALUES), dtype=torch.float64, device=device)
            drifts, calls = [], 0
            try:
                for position, index in enumerate(batch_indices):
                    if _should_pause(should_yield):
                        _progress(output, 'YIELD_TO_COMPLETE_BATCH', fold=assets.fold, epoch=epoch,
                                  update=state['update'], windows=cursor, total=len(indices))
                        return None
                    n = counts[index]
                    batch = assets.batch(index, 'train', truth=True)
                    require(batch.valid.shape == (1, n) and bool(batch.valid.all()),
                            'train agent mask differs from the native cache')
                    if index not in references:
                        references[index] = torch.as_tensor(cache.load(index)['g0'])
                    terms, drift, actual_calls = _microbatch(
                        assets, student, batch, index, references[index].to(device), position in sampled, weights,
                        slot_chunk if n >= dense_agents else 0,
                    )
                    values += terms
                    calls += actual_calls
                    if drift is not None:
                        drifts.append(drift)
                values = values.tolist()
                require(all(math.isfinite(x) for x in values), 'nonfinite fixed-slot training losses')
                gradient = float(torch.nn.utils.clip_grad_norm_(
                    trainable.values(), RECIPE['clip_grad_norm'], error_if_nonfinite=True))
                optimizer.step()
            except torch.cuda.OutOfMemoryError:
                _progress(output, 'ROLLBACK_CUDA_OOM', fold=assets.fold, epoch=epoch, update=state['update'],
                          windows=cursor, total=len(indices), agents=n, sampled=position in sampled, **profile)
                raise
            state['cursor'] += windows
            state['update'] += 1
            sums = state['sums']
            for key, value in zip(VALUES, values):
                sums[key] += value
            metrics = dict(windows=windows, agents=people, updates=1, sampled_windows=draws, ddim_calls=calls,
                           weighted_ma=values[3]*windows/draws, weighted_ja=values[4]*windows/draws,
                           train_seconds=time.monotonic()-tick, dense_replays=len(drifts))
            for key, value in metrics.items():
                sums[key] += value
            sums['max_gradient_norm'] = max(sums['max_gradient_norm'], gradient)
            sums['dense_max_replay_diff_m'] = max(sums['dense_max_replay_diff_m'], max(drifts, default=0.))
            gpu = _gpu_peaks(device)
            for key, value in gpu.items():
                state[key] = max(state[key], value)
            info = dict(fold=assets.fold, epoch=epoch, update=state['update'], windows=state['cursor'],
                        total=len(indices), grad_norm=gradient, last_batch_DDIM_calls=calls, last_batch_draws=draws,
                        epoch_train_seconds=sums['train_seconds'], epoch_ddim_calls=sums['ddim_calls'], **profile, **gpu)
            if state['update'] == 1:
                state['first_update'] = info
            persist(checkpoints / 'last.pt')
            if state['update'] == 1:
                immutable(output / 'FIRST_UPDATE.json', info)
            if state['update'] == 1 or state['update'] % 10 == 0:
                _progress(output, 'TRAIN_UPDATE', **info)
        _check_frozen(assets, student, identity)
        row = _epoch_row(epoch, state, len(indices), original_agent_count)
        state['history'].append(row)
        state.update(completed_epoch=epoch, cursor=0, order=None, sums={})
        target = checkpoints / row['file']
        persist(target)
        row['sha256'] = digest(target)
        _atomic_alias(checkpoints / 'last.pt', target)
        _inventory(output, state['history'])
        _progress(output, 'TRAIN_EPOCH_COMPLETE', fold=assets.fold, **row)

    history = state['history']
    require([row['epoch'] for row in history] == list(range(1, RECIPE['epochs']+1))
            and all(digest(checkpoints / row['file']) == row['sha256'] for row in history),
            'completed epoch retention changed')
    final = checkpoints / history[-1]['file']
    for alias in ('final.pt', 'selected.pt'):
        _atomic_alias(checkpoints / alias, final)
    result = dict(
        status='COMPLETE', identity=identity, recipe=RECIPE, fold=assets.fold, completed_epochs=RECIPE['epochs'],
        parameter_updates=state['update'], final_checkpoint=str(final.resolve()), final_sha256=digest(final),
        history=history, retained_epochs=[row['epoch'] for row in history], first_update=state['first_update'],
        preflight=preflight, frozen_unchanged=True, train_seconds=math.fsum(row['train_seconds'] for row in history),
        train_wall_seconds=time.time()-state['started_unix'], trajectory_memory_profiles=profiles,
        train_ddim_calls=sum(row['train_ddim_calls'] for row in history),
        sampled_windows=sum(row['sampled_windows'] for row in history),
        **{key: state[key] for key in _gpu_peaks(device)},
    )
    immutable(result_path, result)
    return result
