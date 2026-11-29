"""Paired K20 evaluation, independent per-fold holdout admission, and seals."""

from __future__ import annotations

from dataclasses import dataclass
import math
import statistics
import time
from pathlib import Path

import numpy as np
import torch

from bcep.contracts import require
from bcep_formal.data import FormalData
from ebjd.metrics import MetricAccumulator, hard_metric_statistics
from joint_flow_fourfold.report import csvwrite, read_csv
from joint_flow_frozen_test.run import forbid_heldout_truth

from .common import ASSETS, ATOL, DOC as DIRECT_DOC, METRICS, RTOL, SEEDS, SOURCE
from .common import canonical_hash, digest, immutable, read, window_key, write
from .fixed_k20_center import constant_velocity
from .fixed_k20_eval import _array_sha, _group, _locked_dev_receipt
from .fixed_k20_eval import _read_shard as _read_cv_shard
from .fixed_k20_eval import _source as _cv_source
from .interaction_diagnosis.assets import read_arrays, save_npz
from .interaction_eval import _row_metrics


FOLDS = ('hotel', 'univ')
DEV = 'selection_dev'
TEST = 'heldout_confirmation'
PHASE = {DEV: 'dev', TEST: 'test'}
SLOT = {'hotel': 7, 'univ': 3}
EPOCH = {'hotel': 24, 'univ': 16}
FOCUS = {'hotel': 'N2_8', 'univ': 'N9plus'}
WINDOWS = {DEV: {'hotel': 688, 'univ': 622}, TEST: {'hotel': 445, 'univ': 947}}
GROUPS = ('all', 'N1', 'N2_8', 'N9plus')
GROUP_LABELS = dict(zip(GROUPS, ('全体', '单人', '2–8 人', 'N≥9')))
MAIN = {'hotel': 'S24', 'univ': 'fixed19plus1'}
MODELS = {'hotel': ('S24', 'new'), 'univ': ('S16', 'fixed19plus1', 'new')}
OLD_DEV_RUN = ASSETS / 'fixed_k20_cv_20261128'
OLD_DEV_DOC = DIRECT_DOC.parent / 'fixed_k20_cv_20261128'
OLD_TEST_RUN = ASSETS / 'fixed_k20_cv_followup_20261128' / 'univ_exploratory'
OLD_TEST_DOC = DIRECT_DOC.parent / 'fixed_k20_cv_followup_20261128'
REPLAY_RTOL = REPLAY_ATOL = 1e-5
TOL = 1e-6
PROTOCOL = dict(K=20, frames=12, ddim_steps=20, eta=0., bridge_slots=20)
REVIEW_SCOPE = 'exploratory_frozen_paired_review'
HOTEL_AFTER_FAIL = 'hotel_exploratory_after_development_fail'


def _path(run, purpose, fold):
    return Path(run) / PHASE[purpose] / fold


@dataclass(frozen=True)
class HistoricalCV:
    directory: Path
    rows: dict
    export_sha: str
    seal_sha: str

    def get(self, ref, index, ordinal, seed, base):
        _, expected = _cv_source(ref, lambda i, s: base, index, ordinal, seed, self.export_sha)
        row, paths = _read_cv_shard(self.directory, expected, base, SLOT[ref.fold])
        require(row == self.rows[expected['window'], seed], 'historical CV shard differs from its seal')
        return paths


def _historical_cv(ref):
    if ref.purpose == DEV:
        run, phase = OLD_DEV_RUN, 'cv_development'
        _, score = _locked_dev_receipt(run, phase)
        key = phase + '/ALL_PREDICTIONS_SEALED.json'
        expected = read(OLD_DEV_DOC / 'ARTIFACT_SHA256.json')[key]
        require(digest(OLD_DEV_DOC / key) == digest(run / key) == expected,
                'historical development CV seal changed')
    else:
        require(ref.fold == 'univ', 'only UNIV has a historical heldout CV baseline')
        run, phase = OLD_TEST_RUN, 'test'
        score_path = run / phase / 'SCORE_RECEIPT.json'
        ledger = read(OLD_TEST_DOC / 'ARTIFACT_SHA256.json')
        require(digest(score_path) == ledger['univ_test/SCORE_RECEIPT.json']['source_sha256'],
                'historical UNIV CV test score changed')
        score = read(score_path)
    reference = score['identities'][ref.fold]
    require(reference['S0_sha256'] == ref.identity['S0_sha256']
            and reference['j_drop'] == SLOT[ref.fold] and reference['method'] == 'cv',
            'historical CV does not match the immutable slot or native student')
    phase_dir = run / phase
    global_path = phase_dir / 'ALL_PREDICTIONS_SEALED.json'
    require(digest(global_path) == score['prediction_seal_sha256'],
            'historic CV global seal differs from score')
    directory = phase_dir / ref.fold
    manifest = directory / 'PREDICTIONS_FROZEN.json'
    sha = digest(manifest)
    require(sha == read(global_path)['folds'][ref.fold]['seal_sha256'],
            'historic CV per-fold prediction manifest changed')
    seal = read(manifest)
    export_sha = digest(directory / 'EXPORT_CONFIG.json')
    require(seal['export_sha256'] == export_sha and seal['protocol']['seeds'] == list(ref.seeds)
            and seal['truth_reads'] == 0 and seal['windows'] == len(ref.indices)
            and seal['protocol']['ordered_members_sha256'] == canonical_hash(
                [ref.split['members'][index] for index in ref.indices]),
            'historic CV comparison uses a different seed, membership or export')
    rows = {(row['window'], row['seed']): row for row in seal['rows']}
    require(len(rows) == len(seal['rows']) == len(ref.indices)*len(ref.seeds),
            'historic CV window/seed manifest is incomplete')
    return HistoricalCV(directory, rows, export_sha, sha)


def _check_reference(ref, identity):
    fold = ref.fold
    require(fold in FOLDS and identity['fold'] == fold and ref.split['fold'] == fold
            and identity['S0_epoch'] == EPOCH[fold] and identity['j_drop'] == SLOT[fold]
            and identity['S0_sha256'] == ref.identity['S0_sha256']
            and ref.purpose in PHASE and list(ref.indices) == ref.split[ref.purpose + '_indices']
            and len(set(ref.indices)) == WINDOWS[ref.purpose][fold]
            and list(ref.seeds) == ([SEEDS[0]] if ref.purpose == DEV else list(SEEDS)),
            'fixed CV evaluation must preserve the archived fold, windows and seeds')
    require(ref.split['dt'] == .4 and ref.split['pred_length'] == 12, 'unexpected observation geometry')


def _reference(ref, read_base, old_cv, index, ordinal, seed):
    base, expected = _cv_source(ref, read_base, index, ordinal, seed, None)
    archived = {MODELS[ref.fold][0]: base}
    expected.pop('export_sha256')
    if old_cv is not None:
        hybrid = old_cv.get(ref, index, ordinal, seed, base)
        archived['fixed19plus1'] = hybrid
        expected['fixed19plus1_sha256'] = _array_sha(hybrid)
    return expected, archived


def _observed(reader, ref, index, device, expected):
    batch = reader.batch([index], ref.purpose, truth=False).to(device)
    require(batch.valid.shape == (1, expected['n']) and bool(batch.valid.all())
            and not bool(batch.future.count_nonzero())
            and tuple(batch.agent_ids[0]) == tuple(ref.split['members'][index]['agent_ids']),
            'evaluation must receive packed original observations with no truth')
    return batch


@torch.no_grad()
def verify_epoch0(assets, student, run, identity, ref, read_base, *, should_yield=None):
    """Check every cached replacement and replay three native bridge samples."""
    from .fixed_cv_student import window_goals, window_paths

    _check_reference(ref, identity)
    require(ref.purpose == DEV and assets.fold == ref.fold, 'epoch zero replay uses development only')
    old_cv = _historical_cv(ref)
    out = Path(run) / 'epoch0' / ref.fold / 'REPLAY.json'
    expected = dict(fold=ref.fold, purpose=DEV, S0_sha256=identity['S0_sha256'],
                    j_drop=SLOT[ref.fold], seed=SEEDS[0], cached_windows=len(ref.indices),
                    source_seal_sha256=old_cv.seal_sha, config_sha256=digest(Path(run) / 'RUN_CONFIG.json'))
    if out.exists():
        previous = read(out)
        require(all(previous[key] == value for key, value in expected.items())
                and previous['passed'], 'epoch zero receipt changed')
        return previous

    reader = FormalData(ref.split, phase='export', verify=False)
    slot = SLOT[ref.fold]
    ranges = (slice(None, slot), slice(slot+1, None))
    earliest = {}
    for index in ref.indices:
        n = len(ref.split['members'][index]['agent_ids'])
        earliest.setdefault(_group(n), index)
    samples = set(earliest.values())
    max_cv = max_native = max_final = 0.
    start = time.monotonic()
    for ordinal, index in enumerate(ref.indices, 1):
        if should_yield is not None and should_yield():
            return None
        record = ref.split['records'][index]
        require(digest(record['path']) == record['sha256'], 'epoch zero development record changed')
        row, paths = _reference(ref, read_base, old_cv, index, ordinal, SEEDS[0])
        old_base, old_replaced = paths[MODELS[ref.fold][0]], paths['fixed19plus1']
        cpu_batch = _observed(reader, ref, index, 'cpu', row)
        cached_cv = constant_velocity(cpu_batch.observed[0], float(ref.split['dt'])).numpy()
        require(np.array_equal(cached_cv, old_replaced[slot]),
                'sealed CV slot is not the exact observation-only constant-velocity path')
        if index not in samples:
            continue
        batch = cpu_batch.to(assets.device)
        goals20, _, cv, key = window_goals(assets, student, index, batch, input_grad=False)
        require(key == row['member_sha256'], 'epoch zero bridge noise key changed')
        native, final = window_paths(assets, student, batch, goals20, cv, key,
                                     seed=SEEDS[0], input_grad=False)
        native, final = native[0].cpu().numpy(), final[0].cpu().numpy()
        for portion in ranges:
            require(np.array_equal(native[portion], final[portion]), 'replacement changed a retained slot')
        for array, reference in ((native, old_base), (final, old_replaced)):
            np.testing.assert_allclose(array, reference, atol=REPLAY_ATOL, rtol=REPLAY_RTOL)
        max_cv = max(max_cv, float(np.abs(final[slot] - cached_cv).max()))
        max_native = max(max_native, float(np.abs(native - old_base).max()))
        max_final = max(max_final, float(np.abs(final - old_replaced).max()))
    receipt = expected | dict(passed=True, replayed_windows=len(samples), new_ddim_calls=len(samples),
        retained_slots=19, retained_slots_exact_within_same_forward=True,
        cache_cv_exact=True, archive_rtol=REPLAY_RTOL, archive_atol_m=REPLAY_ATOL,
        cv_max_abs_m=max_cv, native_archive_max_abs_m=max_native,
        replaced_archive_max_abs_m=max_final, truth_reads=0, seconds=time.monotonic()-start)
    out.parent.mkdir(parents=True, exist_ok=True)
    immutable(out, receipt)
    return receipt


def _check_weights(identity):
    require(identity['final_epoch'] == 12
            and digest(identity['final_checkpoint']) == identity['final_sha256'],
            'paired evaluation requires the fixed completed epoch 12 checkpoint')


def _verified_dev(run, fold, config_path=None):
    path = _path(run, DEV, fold)
    receipt = read(path / 'SCORE_RECEIPT.json')
    seal_path = path / 'PREDICTIONS_FROZEN.json'
    require(receipt['purpose'] == DEV and receipt['fold'] == fold and receipt['status'] == 'COMPLETE'
            and receipt['decision'] == development_decision(fold, receipt['groups'])
            and receipt['prediction_seal_sha256'] == digest(seal_path)
            and receipt['first_truth_read_unix'] >= read(seal_path)['seal_unix']
            and receipt['protocol']['config_sha256'] == digest(
                config_path or Path(run) / 'RUN_CONFIG.json')
            and all(digest(path / name) == sha for name, sha in receipt['output_sha256'].items()),
            'development score or prediction seal changed')
    return path / 'SCORE_RECEIPT.json', receipt


def _freeze_body(run, fold, identity):
    _check_weights(identity)
    config_path = Path(run) / 'RUN_CONFIG.json'
    config_sha = digest(config_path)
    scope = identity.get('test_scope', REVIEW_SCOPE)
    require(identity['fold'] == fold and identity['phase'] == 'test'
            and identity['config_sha256'] == config_sha,
            'test identity has a different fold, phase or frozen configuration')
    fields = ('S0_sha256', 'S0_epoch', 'j_drop', 'final_checkpoint', 'final_sha256', 'final_epoch')
    extra = {}
    if scope == HOTEL_AFTER_FAIL:
        require(fold == 'hotel', 'post-development exploratory authorization is HOTEL-only')
        original_config = Path(run) / 'DEV_RUN_CONFIG.json'
        path, dev = _verified_dev(run, fold, original_config)
        config = read(config_path)
        sources = config['source_sha256']
        require(dev['decision']['passed'] is False and config['test_scope'] == HOTEL_AFTER_FAIL
                and config['final_sha256'] == identity['final_sha256']
                and config['development_score_sha256'] == digest(path)
                and config['original_development_config_sha256'] == digest(original_config)
                and {'direct_k20/fixed_cv_student_eval.py', 'direct_k20/fixed_cv_student.py',
                     'ebjd/metrics.py'} <= set(sources)
                and all(digest(SOURCE / name) == expected for name, expected in sources.items()),
                'post-development exploratory authorization is limited to the locked HOTEL run')
        extra = dict(original_development_passed=False,
                     original_development_config_sha256=digest(original_config))
    else:
        path, dev = _verified_dev(run, fold)
        require(scope == REVIEW_SCOPE and dev['decision']['passed'],
                'heldout requires an independently passed development fold')
        fields += ('config_sha256',)
    executed = dev['protocol']['identity']
    require(all(identity[key] == executed[key] for key in fields),
            'heldout candidate differs from the development candidate')
    return dict(fold=fold, purpose=TEST, phase='test', seeds=list(SEEDS), identity=identity,
                dev_score_sha256=digest(path), config_sha256=config_sha,
                test_scope=scope, **PROTOCOL, **extra)


def freeze_test(run, fold, identity):
    """Record the authorized final-epoch admission before any heldout reads."""
    out = _path(run, TEST, fold) / 'FROZEN_TEST.json'
    value = _freeze_body(run, fold, identity)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        require(all(read(out)[key] == item for key, item in value.items()), 'test freeze changed')
    else:
        immutable(out, value | dict(frozen_unix=time.time()))
    return read(out)


def _test_gate(run, fold, identity):
    path = _path(run, TEST, fold) / 'FROZEN_TEST.json'
    body = _freeze_body(run, fold, identity)
    frozen = read(path)
    require(all(frozen[key] == item for key, item in body.items()), 'heldout freeze is inconsistent')
    return digest(path)


def _evaluation_protocol(run, identity, ref, old_cv):
    _check_reference(ref, identity)
    _check_weights(identity)
    config_sha = digest(Path(run) / 'RUN_CONFIG.json')
    require(identity['phase'] == PHASE[ref.purpose] and identity['config_sha256'] == config_sha,
            'phase or frozen experiment config changed')
    barrier = _test_gate(run, ref.fold, identity) if ref.purpose == TEST else None
    return dict(fold=ref.fold, purpose=ref.purpose, seeds=list(ref.seeds), identity=identity,
                ordered_members_sha256=canonical_hash([ref.split['members'][index] for index in ref.indices]),
                config_sha256=config_sha, freeze_sha256=barrier, original_sources=ref.source_hashes,
                archived_fixed_cv_sha256=None if old_cv is None else old_cv.seal_sha, **PROTOCOL)


def _read_shard(directory, expected):
    path = directory / expected['file']
    receipt = read(path.with_suffix('.json'))
    require(all(receipt[key] == value for key, value in expected.items())
            and receipt['sha256'] == digest(path)
            and math.isfinite(receipt['inference_seconds']) and receipt['inference_seconds'] >= 0,
            'paired sealed trajectory identity or hash changed')
    n = expected['n']
    arrays = read_arrays(path, {'paths': (20, n, 12, 2), 'goals': (20, n, 2)})
    require(np.allclose(arrays['paths'][..., -1, :], arrays['goals'], atol=ATOL, rtol=RTOL),
            'trajectory endpoint and scoring endpoint differ')
    return receipt, arrays['paths']


def _sync(device):
    if torch.device(device).type == 'cuda':
        torch.cuda.synchronize(device)


@torch.no_grad()
def export_fold(assets, student, run, identity, ref, read_base, *, should_yield=None):
    """Generate and seal the actual final K20 with zero target reads."""
    from .fixed_cv_student import window_goals, window_paths

    if ref.purpose == TEST:
        _test_gate(run, ref.fold, identity)
    require(assets.fold == ref.fold and assets.split == ref.split and student.slot == SLOT[ref.fold],
            'student, slot, feature assets or split changed')
    old_cv = _historical_cv(ref) if ref.fold == 'univ' else None
    protocol = _evaluation_protocol(run, identity, ref, old_cv)
    directory = _path(run, ref.purpose, ref.fold)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / 'EXPORT_CONFIG.json'
    immutable(path, protocol)
    export_sha = digest(path)
    reader = FormalData(ref.split, phase='export', verify=False)
    student.eval().requires_grad_(False)
    device = torch.device(assets.device)
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    rows, start = [], time.monotonic()

    with forbid_heldout_truth():
        for ordinal, index in enumerate(ref.indices, 1):
            if should_yield is not None and should_yield():
                return None
            record = ref.split['records'][index]
            require(digest(record['path']) == record['sha256'], 'immutable observation input changed')
            prepared = None
            for seed in ref.seeds:
                expected, archived = _reference(ref, read_base, old_cv, index, ordinal, seed)
                expected['export_sha256'] = export_sha
                file = directory / expected['file']
                side = file.with_suffix('.json')
                if side.exists():
                    row, paths = _read_shard(directory, expected)
                else:
                    _sync(device)
                    tick = time.perf_counter()
                    if prepared is None:
                        batch = _observed(reader, ref, index, assets.device, expected)
                        goals20, final_goals, cv, key = window_goals(assets, student, index, batch, input_grad=False)
                        require(key == expected['member_sha256'], 'native bridge noise identity changed')
                        prepared = (batch, goals20, final_goals, cv, key)
                    batch, goals20, final_goals, cv, key = prepared
                    native, final = window_paths(assets, student, batch, goals20, cv, key,
                                                 seed=seed, input_grad=False)
                    slot = SLOT[ref.fold]
                    require(torch.equal(native[:, :slot], final[:, :slot])
                            and torch.equal(native[:, slot+1:], final[:, slot+1:])
                            and torch.equal(final[0, slot], cv),
                            'new evaluation failed to retain native 19 paths and one full CV path')
                    _sync(device)
                    elapsed = time.perf_counter() - tick
                    paths, goals = final[0].cpu().numpy(), final_goals.cpu().numpy()
                    if file.exists():
                        previous = read_arrays(file, {'paths': paths.shape, 'goals': goals.shape})
                        require(np.array_equal(paths, previous['paths']) and np.array_equal(goals, previous['goals']),
                                'orphan prediction differs on deterministic replay')
                    else:
                        save_npz(file, paths=paths, goals=goals)
                    row = expected | dict(sha256=digest(file), inference_seconds=elapsed,
                                           peak_cuda_allocated_bytes=(
                                               int(torch.cuda.max_memory_allocated(device))
                                               if device.type == 'cuda' else 0),
                                           peak_cuda_reserved_bytes=(
                                               int(torch.cuda.max_memory_reserved(device))
                                               if device.type == 'cuda' else 0))
                    immutable(side, row)
                    _read_shard(directory, expected)
                if old_cv is not None:
                    np.testing.assert_allclose(paths[SLOT[ref.fold]], archived['fixed19plus1'][SLOT[ref.fold]],
                                               atol=ATOL, rtol=RTOL)
                rows.append(row)
            if ordinal % 25 == 0 or ordinal == len(ref.indices):
                progress = dict(fold=ref.fold, purpose=ref.purpose, windows=ordinal,
                                total=len(ref.indices), seconds=time.monotonic()-start, unix=time.time())
                write(directory / 'PROGRESS.json', progress)
                print(progress, flush=True)
    core = dict(protocol=protocol, windows=len(ref.indices), pairs=len(rows), rows=rows, truth_reads=0,
                new_ddim_calls=len(rows), bridge_slots_per_call=20,
                inference_seconds=math.fsum(row['inference_seconds'] for row in rows),
                peak_cuda_allocated_bytes=max(row['peak_cuda_allocated_bytes'] for row in rows),
                peak_cuda_reserved_bytes=max(row['peak_cuda_reserved_bytes'] for row in rows))
    seal_path = directory / 'PREDICTIONS_FROZEN.json'
    if seal_path.exists():
        seal = read(seal_path)
        require(all(seal[key] == value for key, value in core.items()), 'paired prediction seal changed')
    else:
        seal = core | dict(seal_unix=time.time(), wall_seconds=time.monotonic()-start)
        immutable(seal_path, seal)
    return {key: value for key, value in seal.items() if key != 'rows'} | dict(seal_sha256=digest(seal_path))


def development_decision(fold, groups):
    """Apply the nine predeclared metric tests to the unrounded paired results."""
    require(groups['all']['windows'] == WINDOWS[DEV][fold]
            and groups[FOCUS[fold]]['windows'] == {'hotel': 440, 'univ': 61}[fold],
            'development gate has a different population')
    main = MAIN[fold]
    checks = []
    for group in ('all', FOCUS[fold]):
        row = groups[group]
        for metric in METRICS:
            delta = row[f'new_{metric}_m'] - row[f'{main}_{metric}_m']
            improve = metric == 'JFDE' or (metric == 'minFDE' and group == 'all')
            upper = -TOL if improve else TOL
            passed = delta < upper if improve else delta <= upper
            checks.append(dict(group=group, metric=metric, delta_m=delta, threshold_m=upper,
                               predicate='<' if improve else '<=', passed=passed))
    return dict(passed=all(row['passed'] for row in checks), focus=FOCUS[fold],
                main_baseline=main, checks=checks)


def _score_reference(ref):
    if ref.purpose == DEV:
        root, key, window, fields = OLD_DEV_DOC, 'cv_development/PER_WINDOW.csv', 'window_', True
    elif ref.fold == 'univ':
        root, key, window, fields = OLD_TEST_DOC, 'univ_test/PER_WINDOW.csv', 'window_', True
    else:
        root, key, window, fields = DIRECT_DOC, 'PER_WINDOW.csv', 'test_', False
    if fields:
        reference_hash = read(root / 'ARTIFACT_SHA256.json')[key]
        require(digest(root / key) == (reference_hash['public_sha256']
                if isinstance(reference_hash, dict) else reference_hash), 'archived baseline metric CSV changed')
    data = {(row['window'], int(row['seed'])): row for row in read_csv(root / key)
            if row['fold'] == ref.fold}
    require(len(data) == len(ref.indices)*len(ref.seeds), 'archived baseline has a different sample count')
    return data, window, fields


def _verify_complete_fold(run, identity, ref, read_base):
    if ref.purpose == TEST:
        _test_gate(run, ref.fold, identity)
    old_cv = _historical_cv(ref) if ref.fold == 'univ' else None
    protocol = _evaluation_protocol(run, identity, ref, old_cv)
    directory = _path(run, ref.purpose, ref.fold)
    config_path = directory / 'EXPORT_CONFIG.json'
    seal_path = directory / 'PREDICTIONS_FROZEN.json'
    config_sha, seal = digest(config_path), read(seal_path)
    pairs = len(ref.indices)*len(ref.seeds)
    require(read(config_path) == protocol == seal['protocol']
            and seal['windows'] == len(ref.indices) and seal['truth_reads'] == 0
            and seal['pairs'] == seal['new_ddim_calls'] == len(seal['rows']) == pairs,
            'scoring requires every seed and window to be sealed before truth')
    verified = iter(seal['rows'])
    slot = SLOT[ref.fold]
    for ordinal, index in enumerate(ref.indices, 1):
        record = ref.split['records'][index]
        require(digest(record['path']) == record['sha256'], 'scoring input differs from sealed observation')
        first_endpoint = first_cv = None
        for seed in ref.seeds:
            expected, archived = _reference(ref, read_base, old_cv, index, ordinal, seed)
            row, final = _read_shard(directory, expected | dict(export_sha256=config_sha))
            require(row == next(verified), 'window receipt differs from sealed manifest')
            if ref.fold == 'univ':
                np.testing.assert_allclose(final[slot], archived['fixed19plus1'][slot], atol=ATOL, rtol=RTOL)
            if first_endpoint is None:
                first_endpoint, first_cv = final[..., -1, :].copy(), final[slot].copy()
            np.testing.assert_allclose(final[..., -1, :], first_endpoint, atol=ATOL, rtol=RTOL)
            require(np.array_equal(final[slot], first_cv), 'deterministic observed CV depends on seed')
    return protocol, old_cv, seal, config_sha, digest(seal_path)


def _merge_seeds(fold, purpose, per_seed):
    result = {}
    for group in GROUPS:
        rows = [row for row in per_seed if row['group'] == group]
        require(len(set((row['windows'], row['agents']) for row in rows)) == 1,
                'group population depends on its seed')
        first = rows[0]
        summary = dict(fold=fold, purpose=purpose, group=group, windows=first['windows'],
                       agents=first['agents'], seeds=len(rows))
        for key in first:
            if not key.endswith(('_m', '_cm')):
                continue
            values = [row[key] for row in rows]
            summary[key] = statistics.fmean(values) if values[0] is not None else None
            if key.endswith('_cm'):
                summary[key[:-3]+'_sample_sd_cm'] = (
                    statistics.stdev(values) if len(rows) > 1 and values[0] is not None else None)
        result[group] = summary
    return result


@torch.no_grad()
def score_fold(run, identity, ref, read_base):
    """Score full K20 independently for each seed after a complete prediction seal."""
    protocol, old_cv, seal, config_sha, seal_sha = _verify_complete_fold(run, identity, ref, read_base)
    fold, purpose = ref.fold, ref.purpose
    directory = _path(run, purpose, fold)
    score_path = directory / 'SCORE_RECEIPT.json'
    if score_path.exists():
        saved = read(score_path)
        require(saved['protocol'] == protocol and saved['prediction_seal_sha256'] == seal_sha
                and saved['first_truth_read_unix'] >= seal['seal_unix']
                and all(digest(directory / name) == sha for name, sha in saved['output_sha256'].items()),
                'cached score has different protocol, seal or tables')
        return saved
    cached, archive_window, fixed_fields = _score_reference(ref)
    reader = FormalData(ref.split, phase='scoring', verify=False)
    first_truth = time.time()
    require(first_truth >= seal['seal_unix'], 'score starts before prediction freeze')
    start = time.monotonic()
    main = MAIN[fold]
    accumulators = {(seed, group, model): MetricAccumulator()
                    for seed in ref.seeds for group in GROUPS for model in MODELS[fold]}
    per_window, replay = [], 0.
    for ordinal, index in enumerate(ref.indices, 1):
        batch = reader.batch([index], purpose, truth=True)
        require(bool(batch.valid.all()) and bool(torch.isfinite(batch.future).all())
                and tuple(batch.agent_ids[0]) == tuple(ref.split['members'][index]['agent_ids']),
                'scoring person order, mask or label changed')
        for seed in ref.seeds:
            expected, archived = _reference(ref, read_base, old_cv, index, ordinal, seed)
            _, final = _read_shard(directory, expected | dict(export_sha256=config_sha))
            n, group = expected['n'], _group(expected['n'])
            historical = cached[f'{archive_window}{ordinal:04d}', seed]
            require(int(historical['n']) == n, 'archived replay membership changed')
            row = dict(fold=fold, purpose=purpose, seed=seed, window=expected['window'], n=n, group=group)
            for model, paths in (archived | {'new': final}).items():
                stats = hard_metric_statistics(torch.from_numpy(paths)[None], batch.future, batch.valid)
                values = _row_metrics(stats)
                for name in METRICS:
                    row[f'{model}_{name}_m'] = values[name]
                    if model != 'new':
                        key = (f"{'final' if model == 'fixed19plus1' else 'base'}_{name}_m"
                               if fixed_fields else f'new_{name}')
                        replay = max(replay, abs(values[name]-float(historical[key])))
                for subset in ('all', group):
                    accumulators[seed, subset, model].update_statistics(stats)
            for metric in METRICS:
                row[f'delta_{metric}_cm'] = 100*(row[f'new_{metric}_m']-row[f'{main}_{metric}_m'])
            per_window.append(row)
    require(replay <= TOL, 'historical per-window model score is not reproducible')

    per_seed = []
    for seed in ref.seeds:
        for group in GROUPS:
            base = accumulators[seed, group, main]
            n, agents = base.scene_count, base.agent_count
            row = dict(fold=fold, purpose=purpose, seed=seed, group=group, windows=n, agents=agents)
            for model in MODELS[fold]:
                acc = accumulators[seed, group, model]
                require((n, agents) == (acc.scene_count, acc.agent_count), 'unequal metric populations')
                native = acc.as_dict() if n else dict.fromkeys(METRICS)
                row.update({f'{model}_{metric}_m': native[metric] for metric in METRICS})
            for metric in METRICS:
                row[f'delta_{metric}_cm'] = 100*(row[f'new_{metric}_m']-row[f'{main}_{metric}_m']) if n else None
            per_seed.append(row)
    groups = _merge_seeds(fold, purpose, per_seed)
    decision = development_decision(fold, groups) if purpose == DEV else None
    tables = {'PER_WINDOW.csv': per_window, 'PER_SEED.csv': per_seed, 'SUMMARY.csv': list(groups.values())}
    for name, rows in tables.items():
        csvwrite(directory / name, rows)
    receipt = dict(status='COMPLETE', fold=fold, purpose=purpose, protocol=protocol, groups=groups,
                   decision=decision, prediction_seal_sha256=seal_sha, prediction_seal_unix=seal['seal_unix'],
                   first_truth_read_unix=first_truth, scoring_seconds=time.monotonic()-start,
                   historical_metric_max_abs_m=replay,
                   output_sha256={name: digest(directory / name) for name in tables},
                   new_ddim_calls=seal['new_ddim_calls'], bridge_slots_per_call=seal['bridge_slots_per_call'],
                   inference_seconds=seal['inference_seconds'], inference_wall_seconds=seal['wall_seconds'],
                   peak_cuda_allocated_bytes=seal['peak_cuda_allocated_bytes'],
                   peak_cuda_reserved_bytes=seal['peak_cuda_reserved_bytes'])
    immutable(score_path, receipt)
    return receipt
