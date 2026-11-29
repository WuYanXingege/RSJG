"""Score and attribute the existing UNIV predictions without inference."""

import argparse
import fcntl
import math
from pathlib import Path
import statistics
import time

import numpy as np
import torch

from bcep.contracts import require
from bcep_formal.data import FormalData
from ebjd.metrics import MetricAccumulator, hard_metric_statistics, per_world_errors
from joint_flow_fourfold.report import csvwrite, read_csv

from .common import ASSETS, DOC as ORIGINAL_DOC, METRICS, SEEDS, SOURCE, digest, read, write


BASE = '8f40189270ac40bf112422ea674486fdfb7d5e96'
NAME = 'univ_cv_attribution_20261129'
RUN = ASSETS / NAME
DOC = ORIGINAL_DOC.parent / NAME
PRIOR = ORIGINAL_DOC.parent / 'fixed_k20_cv_followup_20261128'
DROP = 3
GROUPS = {'all': (947, 24334), 'N9plus': (907, 24099)}
MODEL_K = {'cv': 1, 'S16': 20, 'hybrid': 20}
ARCHIVED_MODELS = {'S16': 'base', 'hybrid': 'final'}


def _joint_fde_slots(predictions, future, valid):
    _, fde = per_world_errors(predictions, future, valid)
    counts = valid.sum(1).clamp_min(1).float()
    return ((fde * valid[..., None]).sum(1) / counts[:, None])[0]


def _attribution(base, hybrid, future, valid, native):
    old = _joint_fde_slots(base, future, valid)
    combined = _joint_fde_slots(hybrid, future, valid)
    cv = float(combined[DROP])
    s16 = float(old.min())
    retained = float(torch.cat((old[:DROP], old[DROP+1:])).min())
    hybrid_jfde = float(native['hybrid'].scene_jfde[0])
    require(s16 == float(native['S16'].scene_jfde[0]) and hybrid_jfde == float(combined.min()),
            'per-slot reduction differs from native K20 JFDE')
    require(torch.equal(old[:DROP], combined[:DROP]) and torch.equal(old[DROP+1:], combined[DROP+1:]),
            'retained slots changed scoring')
    require(hybrid_jfde == min(cv, retained), 'H is not the minimum of C and R')
    cv_layout_difference = abs(cv - float(native['cv'].scene_jfde[0]))
    require(cv_layout_difference <= 1e-6, 'K1 scoring disagrees with the shared-slot CV value')
    return dict(C_m=cv, S_m=s16, R_m=retained, H_m=hybrid_jfde), cv_layout_difference


def _row_metrics(native):
    return dict(JADE=float(native.scene_jade[0]), JFDE=float(native.scene_jfde[0]),
                minADE=float(native.agent_minade[native.agent_valid].double().mean()),
                minFDE=float(native.agent_minfde[native.agent_valid].double().mean()))


def _verified_prior_tables():
    ledger = read(PRIOR / 'ARTIFACT_SHA256.json')
    tables = []
    for name in ('PER_WINDOW.csv', 'PER_SEED.csv'):
        key = 'univ_test/' + name
        path = PRIOR / key
        require(digest(path) == ledger[key]['public_sha256'], f'prior {name} hash mismatch')
        tables.append(read_csv(path))
    windows, seeds = tables
    return ({(int(row['seed']), row['window']): row for row in windows},
            {(int(row['seed']), row['group']): row for row in seeds})


def _archived_difference(native, row, prefix):
    return max(abs(value - float(row[f'{prefix}_{metric}_m']))
               for metric, value in native.items())


def _score_windows(cache, archived):
    ref = cache.ref
    require(list(ref.seeds) == list(SEEDS) and len(ref.indices) == GROUPS['all'][0],
            'the frozen prediction cohort or seeds changed')
    reader = FormalData(ref.split, phase='scoring', verify=False)
    accumulators = {(seed, group, model): MetricAccumulator()
                    for seed in SEEDS for group in GROUPS for model in MODEL_K}
    rows = []
    max_archived = max_layout = 0.
    for ordinal, index in enumerate(ref.indices, 1):
        window = f'window_{ordinal:04d}'
        pairs = cache.read_window(ordinal, index)
        require([seed for seed, _, _ in pairs] == list(SEEDS), 'window prediction seed order changed')
        batch = reader.batch([index], ref.purpose, truth=True)
        n = int(batch.valid.sum())
        groups = ('all', 'N9plus') if n >= 9 else ('all',)
        require(batch.valid.shape == (1, n) and bool(batch.valid.all())
                and batch.future.shape == (1, n, 12, 2) and bool(batch.future.isfinite().all())
                and tuple(batch.agent_ids[0]) == tuple(ref.split['members'][index]['agent_ids']),
                'truth, mask, or original agent order differs from the seal')
        row = None
        endpoint_reference = None
        for seed, base_array, hybrid_array in pairs:
            base = torch.from_numpy(base_array)[None]
            hybrid = torch.from_numpy(hybrid_array)[None]
            endpoints = tuple(paths[:, :, -1].tobytes(order='C') for paths in (base_array, hybrid_array))
            if endpoint_reference is None:
                endpoint_reference = endpoints
            require(endpoints == endpoint_reference, 'S16 or hybrid endpoints differ across seeds')
            native = {
                model: hard_metric_statistics(paths, batch.future, batch.valid)
                for model, paths in (('cv', hybrid[:, DROP:DROP+1]), ('S16', base), ('hybrid', hybrid))
            }
            values, layout_difference = _attribution(base, hybrid, batch.future, batch.valid, native)
            max_layout = max(max_layout, layout_difference)
            if row is None:
                row = values
            require(row == values, 'attribution endpoint values changed across seeds')
            prior = archived[seed, window]
            require(int(prior['n']) == n, 'archived metric row has a different agent count')
            for model, prefix in ARCHIVED_MODELS.items():
                max_archived = max(max_archived, _archived_difference(_row_metrics(native[model]), prior, prefix))
            for model, stats in native.items():
                for group in groups:
                    accumulators[seed, group, model].update_statistics(stats)
        cv, s16, retained, hybrid = (row[name] for name in ('C_m', 'S_m', 'R_m', 'H_m'))
        winner = 'cv' if cv < s16 else 'S16' if s16 < cv else 'tie'
        rows.append(dict(window=window, n=n, dense=n >= 9, **row, C_vs_S=winner,
                         R_lt_C=retained < cv, C_minus_H_cm=100*(cv-hybrid)))
        if ordinal % 200 == 0 or ordinal == len(ref.indices):
            print(f'UNIV cached windows scored {ordinal}/{len(ref.indices)}', flush=True)
    return rows, accumulators, max_archived, max_layout


def _accuracy(accumulators, archived):
    per_seed = []
    max_difference = 0.
    for (seed, group, model), accumulator in accumulators.items():
        summary = accumulator.summary()
        require((summary.scene_count, summary.agent_count) == GROUPS[group], 'scoring population changed')
        measured = {name: getattr(summary, name) for name in METRICS}
        per_seed.append(dict(seed=seed, group=group, model=model, K=MODEL_K[model],
                             windows=summary.scene_count, agents=summary.agent_count,
                             **{f'{name}_m': value for name, value in measured.items()}))
        if model in ARCHIVED_MODELS:
            prior = archived[seed, group]
            require((int(prior['windows']), int(prior['agents'])) == GROUPS[group],
                    'archived per-seed denominator differs')
            max_difference = max(max_difference, _archived_difference(measured, prior, ARCHIVED_MODELS[model]))
    accuracy = []
    for group, (windows, agents) in GROUPS.items():
        for model, k in MODEL_K.items():
            pairs = [row for row in per_seed if row['group'] == group and row['model'] == model]
            means, sds = {}, {}
            for metric in METRICS:
                values = [row[f'{metric}_m'] for row in pairs]
                means[f'{metric}_m'] = statistics.fmean(values)
                sds[f'{metric}_sample_sd_m'] = statistics.stdev(values)
            accuracy.append(dict(group=group, model=model, K=k, windows=windows, agents=agents, **means, **sds))
    return accuracy, per_seed, max_difference


def _avg_cm(values):
    return 100 * statistics.fmean(values) if values else None


def _attribution_summary(rows):
    summary = []
    for group, (windows, agents) in GROUPS.items():
        selected = [row for row in rows if group == 'all' or row['dense']]
        require((len(selected), sum(row['n'] for row in selected)) == (windows, agents),
                'attribution must count each real window once')
        cv_wins = [row['S_m']-row['C_m'] for row in selected if row['C_vs_S'] == 'cv']
        s16_wins = [row['C_m']-row['S_m'] for row in selected if row['C_vs_S'] == 'S16']
        ties = sum(row['C_vs_S'] == 'tie' for row in selected)
        saved = [row['C_m']-row['H_m'] for row in selected if row['R_lt_C']]
        require(len(cv_wins) + len(s16_wins) + ties == windows and all(value > 0 for value in saved),
                'invalid outcome partition')
        summary.append(dict(group=group, windows=windows, agents=agents, cv_wins=len(cv_wins),
                            ties=ties, s16_wins=len(s16_wins),
                            cv_win_mean_margin_cm=_avg_cm(cv_wins), s16_win_mean_margin_cm=_avg_cm(s16_wins),
                            retained_wins=len(saved), retained_win_mean_salvage_cm=_avg_cm(saved),
                            retained_all_mean_salvage_cm=100*math.fsum(saved)/windows,
                            hybrid_vs_S16_ties=sum(row['H_m'] == row['S_m'] for row in selected)))
    return summary


@torch.no_grad()
def _run(started, run, doc):
    from .univ_cv_attribution_cache import open_cache
    from .univ_cv_attribution_report import write_report

    cache = open_cache()
    old_windows, old_seeds = _verified_prior_tables()
    rows, accumulators, max_window, max_layout = _score_windows(cache, old_windows)
    accuracy, per_seed, max_seed = _accuracy(accumulators, old_seeds)
    attribution = _attribution_summary(rows)
    max_group = max(
        _archived_difference({metric: row[f'{metric}_m'] for metric in METRICS},
                             cache.prior['groups']['univ'][row['group']], ARCHIVED_MODELS[row['model']])
        for row in accuracy if row['model'] in ARCHIVED_MODELS
    )
    max_replay = max(max_window, max_seed, max_group)
    require(max_replay <= 1e-6 and attribution[1]['cv_wins'] == 662,
            'frozen K20 metrics or dense CV win count differ from the archive')
    files = dict(ACCURACY=accuracy, ATTRIBUTION=attribution, PER_SEED=per_seed, PER_WINDOW=rows)
    for name, table in files.items():
        csvwrite(run / f'{name}.csv', table)
    outputs = {f'{name}.csv': digest(run / f'{name}.csv') for name in files}
    config = dict(base_commit=BASE, purpose='heldout_confirmation', fold='univ', S0_epoch=16,
                  j_drop=DROP, seeds=list(SEEDS), K=MODEL_K, frames=12,
                  fixed_population={key: list(value) for key, value in GROUPS.items()},
                  command='python -m direct_k20.univ_cv_attribution', sources={
                      name: digest(SOURCE / name) for name in (
                          'direct_k20/univ_cv_attribution.py', 'direct_k20/univ_cv_attribution_cache.py',
                          'direct_k20/univ_cv_attribution_report.py', 'ebjd/metrics.py')})
    receipt = dict(status='COMPLETE', training_updates=0, new_model_inference_calls=0, new_DDIM_calls=0,
                   prediction_pairs=len(rows)*len(SEEDS), unique_windows=len(rows),
                   endpoint_bitwise_equal=True, max_h_identity_error_m=0.,
                   max_archived_metric_difference_m=max_replay, max_archived_window_difference_m=max_window,
                   max_archived_per_seed_difference_m=max_seed, max_archived_group_difference_m=max_group,
                   max_cv_k1_attribution_difference_m=max_layout, elapsed_seconds=time.monotonic()-started,
                   source=cache.provenance, output_sha256=outputs)
    write(run / 'RUN_CONFIG.json', config)
    write(run / 'SCORE_RECEIPT.json', receipt)
    write_report(run / 'README.md', accuracy, attribution, receipt)
    doc.mkdir(parents=True, exist_ok=True)
    for name in (*outputs, 'RUN_CONFIG.json', 'SCORE_RECEIPT.json', 'README.md'):
        (doc / name).write_bytes((run / name).read_bytes())
    write(doc / 'ARTIFACT_SHA256.json', {p.name: digest(p) for p in sorted(doc.iterdir())
          if p.is_file() and p.name != 'ARTIFACT_SHA256.json'})
    print(doc, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=RUN)
    parser.add_argument('--archive', type=Path, default=DOC)
    args = parser.parse_args()
    torch.set_num_threads(1)
    started = time.monotonic()
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / 'analysis.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            _run(started, args.output, args.archive)
        except FileNotFoundError as error:
            write(args.output / 'MISSING_ASSET.json', dict(status='BLOCKED_MISSING_SEALED_ASSET',
                  asset=str(error.filename or error), training_updates=0, new_model_inference_calls=0, new_DDIM_calls=0))
            raise


if __name__ == '__main__':
    main()
