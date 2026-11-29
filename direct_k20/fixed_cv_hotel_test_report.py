"""Archive the separately authorized HOTEL-only exploratory frozen test."""

from pathlib import Path

from bcep.contracts import require
from joint_flow_fourfold.report import public_metadata

from .common import digest, read, write
from .fixed_cv_student_eval import HOTEL_AFTER_FAIL
from .fixed_cv_student_report import _gate_table, _metrics_table, _resource_lines, _section


def build_report(run, archive):
    """Publish only anonymized HOTEL frozen-test and original development receipts."""
    root, doc = Path(run), Path(archive)
    frozen_path = root / 'test' / 'hotel' / 'FROZEN_TEST.json'
    frozen = read(frozen_path)
    require(frozen['test_scope'] == HOTEL_AFTER_FAIL
            and frozen['original_development_passed'] is False
            and frozen['original_development_config_sha256'] == digest(root / 'DEV_RUN_CONFIG.json')
            and frozen['config_sha256'] == digest(root / 'RUN_CONFIG.json')
            and frozen['dev_score_sha256'] == digest(root / 'dev' / 'hotel' / 'SCORE_RECEIPT.json'),
            'HOTEL exploratory report requires the locked failed-development provenance')
    dev = _section(root, doc, 'dev', 'hotel')
    test = _section(root, doc, 'test', 'hotel')
    require(dev and test and dev['decision']['passed'] is False
            and test['protocol']['freeze_sha256'] == digest(frozen_path)
            and test['protocol']['identity'] == frozen['identity']
            and test['protocol']['seeds'] == frozen['seeds']
            and test['protocol']['identity']['final_sha256'] == dev['protocol']['identity']['final_sha256'],
            'HOTEL test and original development must use the same final checkpoint')

    all_rows, focus = (test['groups'][group] for group in ('all', 'N2_8'))
    headline = (
        f"HOTEL 第 12 轮在五种子冻结测试上，相对原 S24 的全体 JADE、JFDE、minADE、minFDE "
        f"分别变化 {all_rows['delta_JADE_cm']:+.4f}、{all_rows['delta_JFDE_cm']:+.4f}、"
        f"{all_rows['delta_minADE_cm']:+.4f}、{all_rows['delta_minFDE_cm']:+.4f} cm。"
        f"2–8 人组 JFDE 变化 {focus['delta_JFDE_cm']:+.4f} cm。"
        "原开发验收结论为未通过，本次按追加授权进行探索性复核。"
    )
    lines = [
        '# HOTEL 固定匀速槽 K20 五种子探索性冻结测试',
        headline,
        '使用同一份已完成第 12 轮权重、零基槽 7、原封存 S24 对照和原 heldout_confirmation 划分。'
        '每个种子独立输出 K20，并在全部预测封存后读取真值。'
        '本次新增训练更新数为 0。',
        '测试表中误差为五种子均值，差值为五个同种子配对差的均值和样本标准差。'
        '负差表示误差下降。联合指标按窗口等权，逐人指标按有效人次等权。',
        '## 探索性冻结测试结果',
        _metrics_table('hotel', test),
        '[测试汇总 CSV](test/hotel/SUMMARY.csv) · [测试逐种子 CSV](test/hotel/PER_SEED.csv) · '
        '[测试匿名逐窗 CSV](test/hotel/PER_WINDOW.csv) · [测试冻结](test/hotel/FROZEN_TEST.json) · '
        '[评分收据](test/hotel/SCORE_RECEIPT.json)',
        '## 原开发验收',
        _metrics_table('hotel', dev),
        _gate_table(dev['decision']),
        '[原开发汇总 CSV](dev/hotel/SUMMARY.csv) · [原开发评分收据](dev/hotel/SCORE_RECEIPT.json)',
        '## 实际计算',
        *_resource_lines(root, 'hotel', None, test),
    ]
    replay_path = root / 'test' / 'hotel' / 'S0_REPLAY.json'
    if replay_path.is_file():
        calls = read(replay_path)['new_DDIM_calls']
        lines.append(f'原 S24 对照额外 DDIM 调用 {calls:,} 次。')
    wall = root / 'WALL_TIME.json'
    if wall.is_file():
        lines.append(f"从启动到归档前累计墙钟 {read(wall)['seconds']:.2f} s。")
    lines.append('[本次固定配置](RUN_CONFIG.json) · [原开发配置](DEV_RUN_CONFIG.json)')
    for name in ('RUN_CONFIG.json', 'DEV_RUN_CONFIG.json', 'WALL_TIME.json'):
        path = root / name
        if path.is_file():
            write(doc / name, public_metadata(read(path)))
    (doc / 'README.md').write_text('\n\n'.join(lines)+'\n', encoding='utf-8')
    return test
