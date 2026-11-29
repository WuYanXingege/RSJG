"""Score complete sealed UNIV density-route predictions with native metrics."""

import hashlib
import math
from pathlib import Path
import statistics
import time

import numpy as np
import torch

from bcep.contracts import require
from bcep_formal.data import FormalData
from ebjd.metrics import MetricAccumulator, hard_metric_statistics
from joint_flow_fourfold.report import csvwrite, read_csv

from .common import ATOL, DOC, METRICS, RTOL, SEEDS, digest, immutable, read
from .interaction_eval import _row_metrics


PURPOSES = {'dev': 'selection_dev', 'test': 'heldout_confirmation'}
POPULATIONS = {
    'dev': {'all': (622, 2800), 'Nle8': (561, 2199), 'N9plus': (61, 601)},
    'test': {'all': (947, 24334), 'Nle8': (40, 235), 'N9plus': (907, 24099)},
}
GROUPS = ('all', 'Nle8', 'N9plus')
MODELS = ('base', 'new')


def _array_sha(paths):
    return hashlib.sha256(paths.tobytes(order='C')).hexdigest()


def _group(n):
    return 'Nle8' if n <= 8 else 'N9plus'


def _checked_pair(read_pair, index, seed, expected):
    baseline, routed, meta = read_pair(index, seed)
    n = expected['n']
    require(meta == expected, 'prediction sidecar differs from sealed row')
    for paths, key in ((baseline, 'baseline_sha256'), (routed, 'routed_sha256')):
        require(paths.dtype == np.float32 and paths.shape == (20, n, 12, 2)
                and np.isfinite(paths).all() and _array_sha(paths) == expected[key],
                'prediction differs from frozen K20 shape or identity')
    if n <= 8:
        require(expected['baseline_sha256'] == expected['routed_sha256'],
                'N<=8 predictions must be byte-identical to the baseline')
    return baseline, routed


def _verify_seal(run, phase, ref, read_pair, seal):
    directory = run / phase
    seal_path = directory / 'PREDICTIONS_FROZEN.json'
    seeds = (SEEDS[0],) if phase == 'dev' else SEEDS
    purpose = PURPOSES[phase]
    indices = tuple(ref.indices)
    require(seal == read(seal_path) and math.isfinite(seal['seal_unix'])
            and 0 < seal['seal_unix'] <= time.time() and seal.get('truth_reads', 0) == 0
            and ref.purpose == purpose and ref.split['fold'] == 'univ'
            and tuple(ref.seeds) == tuple(seeds)
            and indices == tuple(ref.split[purpose + '_indices'])
            and len(set(indices)) == POPULATIONS[phase]['all'][0],
            'invalid frozen UNIV population, seed list or prediction seal')
    if 'config_sha256' in seal:
        require(digest(run / 'RUN_CONFIG.json') == seal['config_sha256'],
                'prediction seal no longer matches the frozen configuration')
    rows = seal['rows']
    require(len(rows) == len(indices) * len(seeds), 'incomplete prediction seal before scoring')
    cursor = iter(rows)
    same_endpoints = dict.fromkeys(MODELS, True)
    endpoint_error = dict.fromkeys(MODELS, 0.)
    counts = {key: [0, 0] for key in GROUPS}
    for ordinal, index in enumerate(indices, 1):
        member = ref.split['members'][index]
        n = len(member['agent_ids'])
        require(n > 0, 'empty observed membership')
        for group in ('all', _group(n)):
            counts[group][0] += 1
            counts[group][1] += n
        record = ref.split['records'][index]
        require(digest(record['path']) == record['sha256'], 'the sealed observation record changed')
        first = None
        for seed in seeds:
            expected = next(cursor)
            require((expected['window'], expected['seed'], expected['n'], expected['source'])
                    == (f'window_{ordinal:04d}', seed, n, 'fixed19plus1' if n <= 8 else 'epoch12'),
                    'sealed routing differs from observed membership or seed order')
            endpoints = {model: arr[:, :, -1, :].copy() for model, arr in
                         zip(MODELS, _checked_pair(read_pair, index, seed, expected))}
            if first is None:
                first = endpoints
            for model in MODELS:
                current, initial = endpoints[model], first[model]
                require(np.allclose(current, initial, rtol=RTOL, atol=ATOL),
                        'a frozen model endpoint changed beyond native tolerance across seeds')
                same_endpoints[model] &= _array_sha(current) == _array_sha(initial)
                endpoint_error[model] = max(endpoint_error[model], float(np.max(np.abs(current-initial))))
    require({group: tuple(count) for group, count in counts.items()} == POPULATIONS[phase],
            'sealed window or person counts changed')
    return digest(seal_path), same_endpoints, endpoint_error


def _archived_tables(phase):
    if phase == 'dev':
        folder = DOC.parent / 'fixed_cv_student_20261129'
        paths = ('dev/univ/PER_WINDOW.csv', 'dev/univ/SUMMARY.csv')
    else:
        folder = DOC.parent / 'fixed_k20_cv_followup_20261128'
        paths = ('univ_test/PER_WINDOW.csv',)
    ledger = read(folder / 'ARTIFACT_SHA256.json')
    tables = []
    for path in paths:
        entry = ledger[path]
        require(digest(folder / path) == (entry['public_sha256'] if isinstance(entry, dict) else entry),
                'the archived comparison score changed')
        tables.append([row for row in read_csv(folder / path) if row['fold'] == 'univ'])
    windows = {(row['window'], int(row['seed'])): row for row in tables[0]}
    expected = POPULATIONS[phase]['all'][0] * (1 if phase == 'dev' else len(SEEDS))
    require(len(windows) == len(tables[0]) == expected, 'archived comparison population changed')
    summary = {row['group']: row for row in tables[1]} if phase == 'dev' else None
    return windows, summary


def _seed_rows(accumulators, seeds, phase):
    rows = []
    for seed in seeds:
        for group in GROUPS:
            windows, agents = POPULATIONS[phase][group]
            row = dict(fold='univ', purpose=PURPOSES[phase], seed=seed,
                       group=group, windows=windows, agents=agents)
            for model in MODELS:
                summary = accumulators[seed, group, model].summary()
                require((summary.scene_count, summary.agent_count) == (windows, agents),
                        'native accumulator was assigned a different population')
                row.update({f'{model}_{metric}_m': getattr(summary, metric) for metric in METRICS})
            row.update({f'delta_{m}_cm': 100 * (row[f'new_{m}_m'] - row[f'base_{m}_m']) for m in METRICS})
            if group == 'Nle8':
                require(all(row[f'delta_{m}_cm'] == 0. for m in METRICS),
                        'N<=8 native metrics must have exactly zero paired difference')
            rows.append(row)
    return rows


def _summaries(per_seed, phase):
    groups = {}
    for group in GROUPS:
        windows, agents = POPULATIONS[phase][group]
        rows = [row for row in per_seed if row['group'] == group]
        combined = dict(fold='univ', purpose=PURPOSES[phase], group=group, windows=windows,
                        agents=agents, seeds=len(rows))
        prefixes = (*MODELS, 'delta')
        for prefix in prefixes:
            units = 'cm' if prefix == 'delta' else 'm'
            for metric in METRICS:
                key = f'{prefix}_{metric}'
                values = [row[f'{key}_{units}'] for row in rows]
                combined[f'{key}_{units}'] = statistics.fmean(values)
                combined[f'{key}_sample_sd_{units}'] = statistics.stdev(values) if len(rows) > 1 else None
        groups[group] = combined
    return groups


def _algebra(per_seed, archived_dev):
    """Verify weighting from subset scores and, on dev, the archived dense delta."""
    error = 0.
    expected = {}
    for seed in sorted({row['seed'] for row in per_seed}):
        rows = {row['group']: row for row in per_seed if row['seed'] == seed}
        for metric in METRICS:
            denominator = 'windows' if metric in ('JADE', 'JFDE') else 'agents'
            n = rows['all'][denominator]
            for model in MODELS:
                name = f'{model}_{metric}_m'
                from_groups = math.fsum(rows[group][name]*rows[group][denominator]
                                        for group in ('Nle8', 'N9plus')) / n
                error = max(error, abs(rows['all'][name] - from_groups))
            if archived_dev is not None:
                dense = archived_dev['N9plus']
                archived_weight = int(dense[denominator]) / int(archived_dev['all'][denominator])
                expected[metric] = float(dense[f'delta_{metric}_cm']) * archived_weight
                error = max(error,
                            abs(rows['all'][f'delta_{metric}_cm'] - expected[metric])/100,
                            abs(rows['N9plus'][f'new_{metric}_m'] - float(dense[f'new_{metric}_m'])),
                            abs(rows['all'][f'base_{metric}_m']
                                - float(archived_dev['all'][f'fixed19plus1_{metric}_m'])))
    require(error <= ATOL, 'direct native scores differ from the fixed group-weighted algebra')
    return expected, error


@torch.no_grad()
def score_phase(run, phase, ref, read_pair, seal):
    """Verify all paired hashes before opening any truth and score each seed separately."""
    run = Path(run)
    directory = run / phase
    new_ddim_calls = seal['new_ddim_calls'] if 'new_ddim_calls' in seal else seal['new_DDIM_calls']
    require(type(new_ddim_calls) is int and new_ddim_calls >= 0
            and (phase != 'dev' or new_ddim_calls == 0), 'incorrect prediction DDIM count')
    start = time.monotonic()
    seal_sha, endpoint_exact, endpoint_error = _verify_seal(run, phase, ref, read_pair, seal)
    verification_seconds = time.monotonic()-start
    target = directory / 'SCORE_RECEIPT.json'
    if target.exists():
        saved = read(target)
        require(saved['status'] == 'COMPLETE' and saved['prediction_seal_sha256'] == seal_sha
                and saved['first_truth_read_unix'] >= seal['seal_unix']
                and all(digest(directory / name) == sha for name, sha in saved['output_sha256'].items()),
                'saved score differs from the sealed predictions')
        return saved
    cached, archived_dev = _archived_tables(phase)
    purpose = PURPOSES[phase]
    seeds = tuple(ref.seeds)
    reader = FormalData(ref.split, phase='scoring', verify=False)
    first_truth = time.time()
    require(first_truth >= seal['seal_unix'], 'scoring cannot start before all predictions are sealed')
    start = time.monotonic()
    accumulators = {(seed, group, model): MetricAccumulator()
                    for seed in seeds for group in GROUPS for model in MODELS}
    per_window, replay = [], 0.
    checked = iter(seal['rows'])
    for index in ref.indices:
        batch = reader.batch([index], purpose, truth=True)
        require(bool(batch.valid.all()) and bool(batch.future.isfinite().all())
                and tuple(batch.agent_ids[0]) == tuple(ref.split['members'][index]['agent_ids']),
                'the scoring mask, people order or target differs from the sealed observation')
        for seed in seeds:
            expected = next(checked)
            paths = _checked_pair(read_pair, index, seed, expected)
            window, n = expected['window'], expected['n']
            require(n == int(batch.valid.sum()), 'the scoring mask differs from the observed member set')
            group = _group(n)
            previous = cached[window, seed]
            require(int(previous['n']) == n, 'archived window member count changed')
            row = dict(fold='univ', purpose=purpose, seed=seed, window=window, n=n,
                       group=group, source=expected['source'])
            for model, array in zip(MODELS, paths):
                stats = hard_metric_statistics(torch.from_numpy(array)[None], batch.future, batch.valid)
                values = _row_metrics(stats)
                reference = ('fixed19plus1' if phase == 'dev' else 'final') if (
                    model == 'base' or n <= 8) else ('new' if phase == 'dev' else None)
                for metric in METRICS:
                    row[f'{model}_{metric}_m'] = values[metric]
                    if reference is not None:
                        replay = max(replay, abs(values[metric]-float(previous[f'{reference}_{metric}_m'])))
                for subset in ('all', group):
                    accumulators[seed, subset, model].update_statistics(stats)
            row.update({f'delta_{m}_cm': 100 * (row[f'new_{m}_m'] - row[f'base_{m}_m']) for m in METRICS})
            if group == 'Nle8':
                require(all(row[f'delta_{m}_cm'] == 0. for m in METRICS), 'N<=8 window score drifted')
            per_window.append(row)
    require(replay <= ATOL, 'the cached source prediction scores no longer replay the archive')
    per_seed = _seed_rows(accumulators, seeds, phase)
    groups = _summaries(per_seed, phase)
    expected_dev, algebra_error = _algebra(per_seed, archived_dev)
    tables = {'PER_WINDOW.csv': per_window, 'PER_SEED.csv': per_seed,
              'SUMMARY.csv': list(groups.values())}
    for name, rows in tables.items():
        csvwrite(directory / name, rows)
    receipt = dict(
        status='COMPLETE', phase=phase, fold='univ', purpose=purpose, groups=groups,
        seeds=list(seeds), unique_windows=len(ref.indices), prediction_pairs=len(per_window),
        all_four_improved=all(groups['all'][f'delta_{metric}_cm'] < -100*ATOL for metric in METRICS),
        low_density_exact=True, endpoint_bitwise_equal=endpoint_exact, endpoint_difference_max_m=endpoint_error,
        native_tolerance_m=ATOL, historical_metric_max_abs_m=replay,
        weighted_algebraic_max_abs_m=algebra_error,
        dev_algebraic_max_abs_m=algebra_error if phase == 'dev' else None,
        dev_expected_delta_cm=expected_dev,
        prediction_seal_sha256=seal_sha, prediction_seal_unix=seal['seal_unix'],
        first_truth_read_unix=first_truth, verification_seconds=verification_seconds,
        scoring_seconds=time.monotonic()-start, training_updates=0,
        new_ddim_calls=new_ddim_calls,
        output_sha256={name: digest(directory / name) for name in tables},
    )
    immutable(target, receipt)
    return receipt
