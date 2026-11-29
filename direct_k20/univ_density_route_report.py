"""Archive the frozen UNIV comparison and its exploratory five-fold arithmetic."""

import csv
from hashlib import sha256
import io
import json
import math
from pathlib import Path
import statistics
import subprocess

from bcep.contracts import require
from joint_flow_fourfold.report import csvwrite, public_metadata, read_csv

from .common import METRICS, SEEDS, SOURCE, digest, read, write


DIRECT = '03849f58392865ccad823e4cb0b58e3ef0778132'
HOTEL = 'e03125670815535862320e70d735689dff53ff5f'
OLD_UNIV = '8f40189270ac40bf112422ea674486fdfb7d5e96'
DOCS = 'docs/research/continuous_joint_flow'
DIRECT_PATH = f'{DOCS}/direct_k20_joint_20261126'
HOTEL_PATH = f'{DOCS}/fixed_cv_hotel_exploratory_20261129'
UNIV_PATH = f'{DOCS}/fixed_k20_cv_followup_20261128'
GITHUB = 'https://github.com/WuYanXingege/RSJG/blob'
GROUP_LABELS = {'all': '全体', 'Nle8': 'N≤8', 'N9plus': 'N≥9'}
SCORE_TABLES = ('PER_WINDOW.csv', 'PER_SEED.csv', 'SUMMARY.csv')
MIX_LABEL = '按折采用不同版本的探索性汇总'


def _git_blob(commit, path):
    return subprocess.check_output(['git', 'show', f'{commit}:{path}'], cwd=SOURCE)


def _archived_rows(commit, path, csv_name, receipt_name):
    """Read seed results only from the specified immutable Git objects."""
    ledger = json.loads(_git_blob(commit, f'{path}/ARTIFACT_SHA256.json'))
    expected = {}
    contents = {}
    for name in (csv_name, receipt_name):
        payload = _git_blob(commit, f'{path}/{name}')
        entry = ledger[name]
        if isinstance(entry, dict):
            entry = entry['public_sha256']
        require(sha256(payload).hexdigest() == entry, f'frozen report artifact hash differs: {name}')
        expected[name] = entry
        contents[name] = payload
    receipt = json.loads(contents[receipt_name])
    require(receipt['status'] == 'COMPLETE'
            and receipt['output_sha256']['PER_SEED.csv'] == expected[csv_name],
            'other-fold seed scores are not bound by the archived scoring receipt')
    rows = list(csv.DictReader(io.StringIO(contents[csv_name].decode('utf-8'))))
    provenance = dict(commit=commit, root=path, per_seed_file=csv_name,
                      per_seed_sha256=expected[csv_name], scoring_receipt_file=receipt_name,
                      scoring_receipt_sha256=expected[receipt_name])
    return rows, provenance


def _indexed_all(rows, fold, metric_keys, windows_key, agents_key, windows):
    selected = [row for row in rows if row.get('fold', fold) == fold and row['group'] == 'all']
    indexed = {}
    people = set()
    for row in selected:
        seed = int(row['seed'])
        require(seed not in indexed and int(row[windows_key]) == windows,
                f'{fold} all-seed population or identity differs')
        people.add(int(row[agents_key]))
        values = {metric: float(row[key]) for metric, key in zip(METRICS, metric_keys, strict=True)}
        require(all(math.isfinite(value) and value >= 0. for value in values.values()),
                f'nonfinite or negative archived metric for {fold}')
        indexed[seed] = values
    require(set(indexed) == set(SEEDS) and len(people) == 1 and min(people) > 0,
            f'{fold} must have all five inference seeds and a stable agent population')
    return indexed, people.pop()


def _fivefold(test_dir, doc, test):
    direct_rows, direct_source = _archived_rows(DIRECT, DIRECT_PATH, 'PER_SEED.csv', 'SCORE_RECEIPT.json')
    hotel_rows, hotel_source = _archived_rows(
        HOTEL, HOTEL_PATH, 'test/hotel/PER_SEED.csv', 'test/hotel/SCORE_RECEIPT.json')
    univ_old_rows, univ_old_source = _archived_rows(
        OLD_UNIV, UNIV_PATH, 'univ_test/PER_SEED.csv', 'univ_test/SCORE_RECEIPT.json')
    univ_rows = read_csv(test_dir / 'PER_SEED.csv')
    fixed = {}
    sources = {}
    for fold, windows in (('eth', 253), ('zara1', 705), ('zara2', 998)):
        fixed[fold], people = _indexed_all(direct_rows, fold, [f'new_{m}' for m in METRICS],
                                          'scene_count', 'agent_count', windows)
        sources[fold] = direct_source | dict(variant='original Direct-K20', windows=windows, agents=people)
    fixed['hotel'], people = _indexed_all(hotel_rows, 'hotel', [f'new_{m}_m' for m in METRICS],
                                         'windows', 'agents', 445)
    sources['hotel'] = hotel_source | dict(variant='frozen epoch 12', windows=445, agents=people)
    baseline, old_people = _indexed_all(univ_old_rows, 'univ', [f'final_{m}_m' for m in METRICS],
                                        'windows', 'agents', 947)
    validated_baseline, people = _indexed_all(univ_rows, 'univ', [f'base_{m}_m' for m in METRICS],
                                             'windows', 'agents', 947)
    routed, new_people = _indexed_all(univ_rows, 'univ', [f'new_{m}_m' for m in METRICS],
                                      'windows', 'agents', 947)
    tol = test['native_tolerance_m']
    replay = max(abs(validated_baseline[s][m] - baseline[s][m]) for s in SEEDS for m in METRICS)
    require(old_people == people == new_people == 24334 and replay <= tol,
            'frozen UNIV baseline differs from its archived same-seed comparison')
    sources['univ'] = dict(baseline=univ_old_source | dict(variant='fixed 19+1'),
                           routed=dict(variant='frozen density route', per_seed_file='test/PER_SEED.csv',
                                       per_seed_sha256=digest(test_dir / 'PER_SEED.csv'),
                                       scoring_receipt_sha256=digest(test_dir / 'SCORE_RECEIPT.json')),
                           windows=947, agents=people, max_same_seed_baseline_difference_m=replay)

    seeds = []
    for seed in SEEDS:
        row = dict(seed=seed, folds=5)
        for metric in METRICS:
            fixed_values = [values[seed][metric] for values in fixed.values()]
            old = math.fsum([*fixed_values, baseline[seed][metric]]) / 5
            new = math.fsum([*fixed_values, routed[seed][metric]]) / 5
            row.update({f'base_{metric}_m': old, f'new_{metric}_m': new,
                        f'delta_{metric}_cm': 100 * (new - old)})
        seeds.append(row)
    summary = dict(group='all', folds=5, seeds=len(seeds), scope=MIX_LABEL)
    for metric in METRICS:
        for version, unit in (('base', 'm'), ('new', 'm'), ('delta', 'cm')):
            series = [row[f'{version}_{metric}_{unit}'] for row in seeds]
            summary[f'{version}_{metric}_{unit}'] = statistics.fmean(series)
            summary[f'{version}_{metric}_sample_sd_{unit}'] = statistics.stdev(series)
    csvwrite(doc / 'MIXED_FIVEFOLD_PER_SEED.csv', seeds)
    csvwrite(doc / 'MIXED_FIVEFOLD_SUMMARY.csv', [summary])
    write(doc / 'MIXED_FIVEFOLD_SOURCES.json', dict(scope=MIX_LABEL, folding='equal-weight mean per seed',
                                                  seed_sd='sample SD, ddof=1', sources=sources))
    return summary


def _checked_phase(run, doc, phase):
    origin, dest = run / phase, doc / phase
    score_path = origin / 'SCORE_RECEIPT.json'
    score = read(score_path)
    seal_path = origin / 'PREDICTIONS_FROZEN.json'
    seal = read(seal_path)
    require(score['status'] == 'COMPLETE'
            and score['prediction_seal_sha256'] == digest(seal_path)
            and score['prediction_seal_unix'] == seal['seal_unix']
            and score['first_truth_read_unix'] >= seal['seal_unix'],
            'scoring receipt does not authenticate a previously completed prediction seal')
    dest.mkdir(parents=True, exist_ok=True)
    hashes = score['output_sha256']
    require(set(hashes) >= set(SCORE_TABLES), 'score receipt does not bind all required CSVs')
    for name in SCORE_TABLES:
        source = origin / name
        require(digest(source) == hashes[name], 'scoring output has changed since the receipt')
        (dest / name).write_bytes(source.read_bytes())
    for name in ('SCORE_RECEIPT.json', 'EXPORT_CONFIG.json', 'PREFLIGHT.json'):
        path = origin / name
        if path.is_file():
            write(dest / name, public_metadata(read(path)))
    compact = {k: v for k, v in seal.items() if k != 'rows'}
    write(dest / 'PREDICTION_SEAL_RECEIPT.json', public_metadata(
        compact | dict(source_sha256=digest(seal_path))))
    return score


def _fmt(value, digits, sign=False):
    if value is None:
        return '—'
    return f"{value:{'+' if sign else ''}.{digits}f}"


def _plus_sd(value, sd, digits, sign=False):
    mean = _fmt(value, digits, sign)
    return mean if sd is None else f'{mean} ± {_fmt(sd, digits)}'


def _metric_table(groups, order, base_label, new_label, *, include_sd):
    lines = ['| 分组 | 方案 | JADE | JFDE | minADE | minFDE |',
             '|---|---|---:|---:|---:|---:|']
    for group in order:
        row = groups[group]
        label = GROUP_LABELS.get(group, group)
        if 'windows' in row:
            label += f"（{row['windows']:,} 窗／{row['agents']:,} 人次）"
        for version, unit, label_variant, digits in (
            ('base', 'm', f'{base_label}（m）', 6),
            ('new', 'm', f'{new_label}（m）', 6),
            ('delta', 'cm', '配对差（cm）', 4),
        ):
            values = [
                _plus_sd(row[f'{version}_{m}_{unit}'],
                         row.get(f'{version}_{m}_sample_sd_{unit}') if include_sd else None,
                         digits, version == 'delta') for m in METRICS
            ]
            lines.append('| ' + ' | '.join((label, label_variant, *values)) + ' |')
    return '\n'.join(lines)


def _headline(test):
    all_ = test['groups']['all']
    tol_cm = 100 * test['native_tolerance_m']
    improves = {m for m in METRICS if all_[f'delta_{m}_cm'] < -tol_cm}
    require((len(improves) == len(METRICS)) == test['all_four_improved'],
            'test conclusion disagrees with the fixed numerical tolerance')
    verdict = ('UNIV 冻结人数规则超过旧固定 19＋1，四项同时提升。'
               if test['all_four_improved'] else
               'UNIV 冻结人数规则未达到相对旧固定 19＋1 的全体四项改善条件。')
    movements = []
    for metric in METRICS:
        delta = all_[f'delta_{metric}_cm']
        if abs(delta) <= tol_cm:
            movements.append(f'{metric} 差 {delta:+.4f} cm（容差内）')
        else:
            direction = '下降' if metric in improves else '上升'
            movements.append(f'{metric} {direction} {abs(delta):.4f} cm')
    return verdict + '全体 ' + '，'.join(movements) + '。'


def _archive_root(run, doc):
    for name in ('RUN_CONFIG.json', 'FROZEN_TEST.json', 'WEIGHTS.json', 'WEIGHT_IDENTITY.json',
                 'ASSET_IDENTITY.json', 'START.json', 'WALL_TIME.json', 'DEV_REPLAY.json'):
        source = run / name
        if source.is_file():
            write(doc / name, public_metadata(read(source)))


def build_report(run, archive):
    """Verify sealed outputs and publish a Chinese, anonymous, frozen comparison."""
    run, doc = Path(run), Path(archive)
    doc.mkdir(parents=True, exist_ok=True)
    development = _checked_phase(run, doc, 'dev')
    test = _checked_phase(run, doc, 'test')
    _archive_root(run, doc)
    mixed = _fivefold(run / 'test', doc, test)
    end = test['endpoint_bitwise_equal']
    end_drift = test['endpoint_difference_max_m']
    point_text = (
        '同窗逐槽端点在五个种子上逐位相同。测试集有 947 个独立窗口，密集组有 907 个。'
        if end['base'] and end['new'] else
        f"跨种子端点最大绝对差为旧版 {end_drift['base']:.6g} m、新版 {end_drift['new']:.6g} m。"
        '各种子沿用同一批测试窗口。'
    )
    small = test['groups']['Nle8']
    require(all(small[f'delta_{m}_cm'] == 0. for m in METRICS), 'small-group cache replay differs')
    tol = test['native_tolerance_m']
    dev_all = development['groups']['all']
    dur = test['scoring_seconds']
    verify = test['verification_seconds']
    lines = [
        '# UNIV 冻结人数规则',
        _headline(test),
        '规则按观测有效行人列表选择整窗模型。N≤8 使用 S16 固定 19＋1，N≥9 使用 UNIV 第 12 轮 19＋1。'
        '两个分支均使用零基槽 3 和原完整 12 帧匀速计算，输出 K20。'
        '实验由既有开发与测试观察启发，属于一次探索性冻结复核。原开发验收仍记为未通过，训练更新为 0。',
        '## 冻结测试主表',
        f'绝对值和同种子配对差报告五种子均值 ± 样本标准差。改善要求差值小于 −{tol:.6g} m。'
        '联合指标按窗口等权，minADE 和 minFDE 按有效人次加权。',
        _metric_table(test['groups'], ('all', 'N9plus'), '全窗旧固定 19＋1', '冻结人数规则', include_sd=True),
        f"N≤8 共 {small['windows']} 窗、{small['agents']} 人次，四项配对差均为 0。"
        + point_text,
        _metric_table(test['groups'], ('Nle8',), '全窗旧固定 19＋1', '冻结人数规则', include_sd=True),
        '[测试汇总 CSV](test/SUMMARY.csv) · [测试逐种子 CSV](test/PER_SEED.csv) · '
        '[测试匿名逐窗 CSV](test/PER_WINDOW.csv) · [测试评分收据](test/SCORE_RECEIPT.json)',
        '## 开发集实现核对',
        '622 个原开发窗使用种子 2035。全体变化按 JADE、JFDE、minADE、minFDE 顺序依次为 '
        + '、'.join(f"{dev_all[f'delta_{m}_cm']:+.4f}" for m in METRICS)
        + f" cm，与原生分组加权的最大绝对差为 {development['dev_algebraic_max_abs_m']:.6g} m。",
        '[开发汇总 CSV](dev/SUMMARY.csv) · [开发匿名逐窗 CSV](dev/PER_WINDOW.csv) · '
        '[开发评分收据](dev/SCORE_RECEIPT.json)',
        f'## {MIX_LABEL}',
        '两组均固定采用 HOTEL 第 12 轮、ETH、ZARA1、ZARA2 的原 Direct-K20 归档。'
        '旧组的 UNIV 使用全窗旧固定 19＋1，新组使用本次冻结人数规则。'
        '先按同一种子计算五折等权均值，再汇总五种子均值 ± 样本标准差。',
        _metric_table({'五折等权': mixed}, ('五折等权',), '旧 UNIV 混合版本', '新 UNIV 混合版本', include_sd=True),
        '[混合五折汇总](MIXED_FIVEFOLD_SUMMARY.csv) · [混合五折逐种子](MIXED_FIVEFOLD_PER_SEED.csv) · '
        '[冻结来源](MIXED_FIVEFOLD_SOURCES.json) · '
        f'[原 Direct-K20 统一五折主表]({GITHUB}/{DIRECT}/{DIRECT_PATH}/FIVE_FOLD_EQUAL.csv)',
        '## 封存与计算',
        f"开发新增 DDIM {development['new_ddim_calls']:,} 次，测试新增 DDIM {test['new_ddim_calls']:,} 次。"
        f'全部 4,735 个测试窗种子对及哈希先完成封存，再读取测试真值。'
        f'测试封存核验用时 {verify:.2f} 秒，评分用时 {dur:.2f} 秒。'
        '其他四折均从既有冻结归档读取。',
    ]
    envelope = read(run / 'test' / 'PREDICTIONS_FROZEN.json')
    for key, label in (('inference_seconds', '测试推理累计'),
                       ('inference_wall_seconds', '测试推理墙钟'),
                       ('export_seconds', '测试封存墙钟')):
        if key in envelope:
            lines.append(f'{label} {envelope[key]:.2f} 秒。')
    if 'peak_GPU_allocated_mib' in envelope and 'peak_GPU_reserved_mib' in envelope:
        lines.append(f"GPU 分配峰值 {envelope['peak_GPU_allocated_mib']:.1f} MiB，"
                     f"保留峰值 {envelope['peak_GPU_reserved_mib']:.1f} MiB。")
    wall = run / 'WALL_TIME.json'
    if wall.is_file():
        wall_seconds = read(wall).get('seconds')
        if wall_seconds is not None:
            lines.append(f'总墙钟 {wall_seconds:.2f} 秒。')
    lines.extend(['[冻结配置](RUN_CONFIG.json) · [测试封存收据](test/PREDICTION_SEAL_RECEIPT.json) · '
                  '[归档校验](ARTIFACT_SHA256.json)'])
    (doc / 'README.md').write_text('\n\n'.join(lines) + '\n', encoding='utf-8')
    return dict(dev=development, test=test, mixed=mixed)
