"""Archive anonymized metrics and provenance for the two fixed-CV student folds."""

from pathlib import Path

from bcep.contracts import require
from joint_flow_fourfold.report import public_metadata

from .common import METRICS, digest, read, write
from .fixed_cv_student_eval import DEV, FOCUS, FOLDS, GROUP_LABELS, MAIN, MODELS, TEST


MODEL_LABELS = {'S24': '原 S24', 'S16': '原 S16', 'fixed19plus1': '旧 19＋1', 'new': '新模型'}
PHASE_LABELS = {DEV: '开发集', TEST: '五种子探索性冻结测试集'}


def _section(root, archive, phase, fold):
    folder = root / phase / fold
    path = folder / 'SCORE_RECEIPT.json'
    if not path.is_file():
        return None
    result = read(path)
    seal_path = folder / 'PREDICTIONS_FROZEN.json'
    seal = read(seal_path)
    require(result['status'] == 'COMPLETE' and result['fold'] == fold
            and result['prediction_seal_sha256'] == digest(seal_path)
            and result['first_truth_read_unix'] >= seal['seal_unix']
            and result['purpose'] == (DEV if phase == 'dev' else TEST),
            'published score does not match the prediction seal')
    target = archive / phase / fold
    target.mkdir(parents=True, exist_ok=True)
    for name, expected in result['output_sha256'].items():
        source = folder / name
        require(digest(source) == expected, 'published metric file hash changed')
        (target / name).write_bytes(source.read_bytes())
    for name in ('SCORE_RECEIPT.json', 'EXPORT_CONFIG.json', 'FROZEN_TEST.json', 'S0_REPLAY.json'):
        source = folder / name
        if source.is_file():
            write(target / name, public_metadata(read(source)))
    public_seal = {key: val for key, val in seal.items() if key != 'rows'}
    write(target / 'PREDICTION_SEAL_RECEIPT.json', public_metadata(
        public_seal | dict(source_sha256=digest(seal_path))))
    return result


def _number(value, digits=6, *, sign=False):
    if value is None:
        return '—'
    return f'{value:+.{digits}f}' if sign else f'{value:.{digits}f}'


def _changes(row, metric):
    value = row[f'delta_{metric}_cm']
    sd = row[f'delta_{metric}_sample_sd_cm']
    shown = _number(value, 4, sign=True)
    return shown if sd is None else f'{shown} ± {_number(sd, 4)}'


def _metrics_table(fold, result):
    lines = [
        '| 分组（窗／人次） | 方案 | JADE（m） | JFDE（m） | minADE（m） | minFDE（m） |',
        '|---|---|---:|---:|---:|---:|',
    ]
    for group in ('all', FOCUS[fold]):
        row = result['groups'][group]
        name = f"{GROUP_LABELS[group]}（{row['windows']:,}／{row['agents']:,}）"
        for model in MODELS[fold]:
            values = [_number(row[f'{model}_{metric}_m']) for metric in METRICS]
            lines.append('| ' + ' | '.join([name, MODEL_LABELS[model], *values]) + ' |')
        changes = [_changes(row, metric) for metric in METRICS]
        lines.append('| ' + ' | '.join([name, '新模型 − ' + MODEL_LABELS[MAIN[fold]] + '（cm）',
                                        *changes]) + ' |')
    return '\n'.join(lines)


def _gate_table(decision):
    lines = [
        '| 分组 | 指标 | 差（cm） | 米制判据 | 判定 |',
        '|---|---|---:|---:|---|',
    ]
    for check in decision['checks']:
        passed = '通过' if check['passed'] else '未通过'
        threshold = f"`Δ {check['predicate']} {check['threshold_m']:+.0e}`"
        lines.append(f"| {GROUP_LABELS[check['group']]} | {check['metric']} | "
                     f"{check['delta_m']*100:+.6f} | {threshold} | {passed} |")
    return '\n'.join(lines)


def _joint_and_marginal_descriptions(fold, result):
    rows = result['groups']
    all_rows, focus = rows['all'], rows[FOCUS[fold]]
    changes = (f"全体／重点组 JFDE 分别变化 {all_rows['delta_JFDE_cm']:+.4f}／"
               f"{focus['delta_JFDE_cm']:+.4f} cm，全体 minFDE 变化 {all_rows['delta_minFDE_cm']:+.4f} cm")
    paired = (
        all_rows['delta_JFDE_cm'] < -.0001 and focus['delta_JFDE_cm'] < -.0001
        and all_rows['delta_minFDE_cm'] < -.0001
        and all(row[f'delta_{metric}_cm'] <= .0001
                for row in (all_rows, focus) for metric in ('JADE', 'minADE'))
        and focus['delta_minFDE_cm'] <= .0001
    )
    if fold == 'univ':
        conclusion = '超过已有 19＋1，四项满足规定方向与容差' if paired else '未达到对已有 19＋1 的全部比较条件'
    else:
        conclusion = '联合误差改善并守住个人覆盖' if paired else '联合误差与个人覆盖未同时满足规定条件'
    return f"{fold.upper()} 在{PHASE_LABELS[result['purpose']]}{conclusion}，{changes}。"


def _resource_lines(root, fold, development, test):
    items = []
    training = root / fold / 'TRAINING_COMPLETE.json'
    replay_path = root / 'epoch0' / fold / 'REPLAY.json'
    if replay_path.is_file():
        replay = read(replay_path)
        items.append(f"第 0 轮核验 {replay['cached_windows']} 个缓存窗，重放 {replay['replayed_windows']} 窗，"
                     f"新增 {replay['new_ddim_calls']} 次 DDIM。重放与旧替换版最大绝对差 "
                     f"{replay['replaced_archive_max_abs_m']:.6g} m。")
    if training.is_file():
        rec = read(training)
        preflight_calls = rec['preflight']['actual_ddim_calls']
        items.append(f"训练完成 {rec['completed_epochs']} 轮、{rec['parameter_updates']:,} 次更新，"
                     f"累计抽中 {rec['sampled_windows']:,} 个轨迹损失窗，实际训练 DDIM "
                     f"{rec['train_ddim_calls']:,} 次，另有训练首批核验 {preflight_calls} 次。"
                     f"训练更新累计耗时 {rec['train_seconds']:.2f} s，训练墙钟 "
                     f"{rec['train_wall_seconds']:.2f} s。GPU 分配峰值 "
                     f"{rec['peak_gpu_allocated_mib']:.1f} MiB，保留峰值 {rec['peak_gpu_reserved_mib']:.1f} MiB。")
    for rec in (development, test):
        if rec is None:
            continue
        text = PHASE_LABELS[rec['purpose']]
        items.append(f"{text}新增 {rec['new_ddim_calls']:,} 次 DDIM，"
                     f"推理累计 {rec['inference_seconds']:.2f} s，封存阶段墙钟 "
                     f"{rec['inference_wall_seconds']:.2f} s，封存核验后的评分 "
                     f"{rec['scoring_seconds']:.2f} s。GPU 分配峰值 "
                     f"{rec['peak_cuda_allocated_bytes']/2**20:.1f} MiB，保留峰值 "
                     f"{rec['peak_cuda_reserved_bytes']/2**20:.1f} MiB。历史对照逐窗回放最大指标差 "
                     f"{rec['historical_metric_max_abs_m']:.3g} m。")
    return items


def _hotel_followup(root, development):
    if development is None or development['decision']['passed']:
        return None
    followup = root.parent / 'fixed_cv_hotel_exploratory_20261129'
    delivery = followup / 'DELIVERY.json'
    if not delivery.is_file():
        return None
    record = read(delivery)
    sha = record['verified_remote_sha']
    path = followup / 'test' / 'hotel'
    score = read(path / 'SCORE_RECEIPT.json')
    frozen = read(path / 'FROZEN_TEST.json')
    require(record['sha'] == sha
            and digest(root / 'dev' / 'hotel' / 'SCORE_RECEIPT.json') == frozen['dev_score_sha256']
            and frozen['test_scope'] == 'hotel_exploratory_after_development_fail'
            and frozen['original_development_passed'] is False
            and score['protocol']['identity'] == frozen['identity']
            and score['prediction_seal_sha256'] == digest(path / 'PREDICTIONS_FROZEN.json'),
            'the separately authorized HOTEL test differs from the failed development candidate')
    base = ('https://github.com/WuYanXingege/RSJG/blob/' + sha
            + '/docs/research/continuous_joint_flow/fixed_cv_hotel_exploratory_20261129')
    return score, base


def build_report(run, archive):
    """Copy only anonymous results and generate a Chinese report from receipts."""
    root, doc = Path(run), Path(archive)
    doc.mkdir(parents=True, exist_ok=True)
    development = {fold: _section(root, doc, 'dev', fold) for fold in FOLDS}
    tests = {fold: _section(root, doc, 'test', fold) for fold in FOLDS}
    hotel_followup = _hotel_followup(root, development['hotel'])
    headline = []
    for fold in ('univ', 'hotel'):
        dev, tested = development[fold], tests[fold]
        require(not tested or (dev and dev['decision']['passed']), 'test lacks passed development receipt')
        if dev:
            headline.append(_joint_and_marginal_descriptions(fold, tested or dev))
        else:
            headline.append(f'{fold.upper()} 尚未完成第 12 轮开发评分。')
    if hotel_followup:
        score, _ = hotel_followup
        row = score['groups']['all']
        headline.append(f"HOTEL 追加探索性测试的全体 JFDE 和 minFDE 分别变化 "
                        f"{row['delta_JFDE_cm']:+.4f} 和 {row['delta_minFDE_cm']:+.4f} cm。")
    lines = [
        '# HOTEL 与 UNIV 固定匀速槽 K20 实验',
        ''.join(headline),
        'HOTEL 使用 S24 和零基槽 7，对照为原 S24。UNIV 使用 S16 和零基槽 3，'
        '对照为已封存的旧 19＋1，同时列出原 S16。联合指标按窗等权，逐人指标按有效人次等权。',
        '训练时先用 20 个查询完成原端点和修正头计算，再将指定槽替换为历史观测匀速轨迹。'
        '抽中轨迹损失的训练窗和评估均使用真实 20 步 DDIM。原桥完整计算的 20 槽中保留 19 条，'
        '匀速候选提供完整 12 帧。训练覆盖惩罚使用同一训练窗的原生学生端点作为逐人参考。',
        '开发验收只使用完整第 12 轮、原开发集和种子 2035。'
        '每折独立执行门槛，通过后才生成 2035–2039 的测试预测并在封存后评分。'
        '本方案受历史测试观察启发，测试属于探索性复核。测试差值为五个同种子差的均值与样本标准差。',
    ]
    for fold in FOLDS:
        dev, tested = development[fold], tests[fold]
        lines.append(f'## {fold.upper()}')
        if dev:
            lines.extend(['### 开发集独立验收', _metrics_table(fold, dev),
                          '通过开发验收。' if dev['decision']['passed'] else '原方案的开发验收未通过。',
                          _gate_table(dev['decision']),
                          f'[开发汇总](dev/{fold}/SUMMARY.csv) · [开发匿名逐窗](dev/{fold}/PER_WINDOW.csv) · '
                          f'[开发评分收据](dev/{fold}/SCORE_RECEIPT.json)'])
        if tested:
            lines.extend(['### 五种子探索性冻结测试', _metrics_table(fold, tested),
                          f'[测试汇总](test/{fold}/SUMMARY.csv) · [测试逐种子](test/{fold}/PER_SEED.csv) · '
                          f'[测试匿名逐窗](test/{fold}/PER_WINDOW.csv) · [测试冻结](test/{fold}/FROZEN_TEST.json)'])
        if fold == 'hotel' and hotel_followup:
            score, base = hotel_followup
            lines.extend(['### 追加授权的五种子探索性测试',
                          '按用户追加指令，使用同一第 12 轮完成独立 HOTEL 测试。原开发判定为未通过。',
                          _metrics_table(fold, score),
                          f'[独立报告]({base}/README.md) · [逐种子 CSV]({base}/test/hotel/PER_SEED.csv) · '
                          f'[匿名逐窗 CSV]({base}/test/hotel/PER_WINDOW.csv)'])
        resources = _resource_lines(root, fold, dev, tested)
        if resources:
            lines.extend(['### 实际计算', *resources])
    wall = root / 'WALL_TIME.json'
    if wall.is_file():
        lines.append(f"从启动到归档前累计墙钟 {read(wall)['seconds']:.2f} s。")
    lines.append('[固定运行配置](RUN_CONFIG.json) · [归档校验](ARTIFACT_SHA256.json)')
    (doc / 'README.md').write_text('\n\n'.join(lines)+'\n', encoding='utf-8')
    return dict(folds={fold: dict(development_scored=development[fold] is not None,
                                  test_scored=tests[fold] is not None) for fold in FOLDS})
