"""Chinese fold report for the two newly trained objective controls."""
import csv
from .common import (DOC,METRICS,MODELS,GROUPS,COUNTS,ORIGINAL,RUN,FOLD,FULL_EPOCH,SEEDS,
                     csvwrite,read,write,digest,require)


def number(value, digits=6):
    return 'N/A' if value is None or value == '' else f'{float(value):.{digits}f}'


def mean_sd(row, metric, mean_suffix='_mean_cm', sd_suffix='_sample_sd_cm', digits=4):
    if row[metric+mean_suffix] in (None, ''):
        return 'N/A'
    return f"{float(row[metric+mean_suffix]):.{digits}f} ± {float(row[metric+sd_suffix]):.{digits}f}"


def report(main, contrasts):
    ranks, history_rows, runtime = [], [], {}
    for name in MODELS:
        folder = (ORIGINAL if name == 'Full' else RUN/name)/'training'
        for row in csv.DictReader((folder/'DEV_SELECTION.csv').open()):
            ranks.append(dict(model=name, **row))
        result = read(folder/'TRAINING_RESULT.json')
        for h in read(folder/'EPOCH_METRICS.json'):
            row = dict(model=name, **{k:v for k,v in h.items() if k != 'dev'})
            row['dev_max_ratio'] = h['dev']['max_ratio'] if h['dev'] else None
            row['dev_mean_ratio'] = h['dev']['mean_ratio'] if h['dev'] else None
            history_rows.append(row)
        runtime[name] = {k:result[k] for k in ['updates','completed_epochs','train_seconds',
            'development_seconds','train_ddim_calls','development_ddim_calls','selected_epoch','selected_sha256']}
        runtime[name]['reused'] = name == 'Full'
        if name != 'Full':
            runtime[name]['GPU_memory'] = read(RUN/name/'GPU_MEMORY.json')
            runtime[name]['test_export_wall_seconds'] = read(RUN/name/'test/PREDICTIONS_FROZEN.json')['export_wall_seconds']
            runtime[name]['export_attempts'] = read(RUN/name/'EXPORT_RUNTIME.json')
            runtime[name]['training_parity'] = read(RUN/name/'TRAINING_PARITY.json')
            retention = read(folder/'checkpoints/TOP5.json')
            runtime[name]['retention'] = retention
            runtime[name]['native_gradient_preflight'] = read(folder/'PREFLIGHT.json')
    runtime['new_training_runs'] = 2
    runtime['new_test_DDIM_calls'] = {label:(0 if label == 'Full' else COUNTS['all'][0]*len(SEEDS)) for label in MODELS}
    csvwrite('SELECTION.csv', ranks)
    csvwrite('TRAINING_LOG.csv', history_rows)
    write(DOC/'RUNTIME.json', runtime)
    audit = read(DOC/'ASSET_CHECK.json')
    lines = [f'# {FOLD.upper()} 原生 Direct-K20 训练目标消融', '',
        'No-distillation 同时将 A、B 蒸馏系数置零，保留终点与采样轨迹真值监督；No-trajectory 保留 A、B 蒸馏与终点真值监督，关闭轨迹损失和对应训练 DDIM 调用。模型结构、推理算子、归一化分母、初始化、训练窗口及优化器更新规则沿用原生 Full。', '',
        f'两个新学生各独立训练 24 轮，训练种子 3201。只在开发集第 12、16、20、24 轮按原规则选轮：最小化四项 B 归一化指标的最大比值，再比较平均比值，精确同分取更早轮。Full 复用本折原生 S{FULL_EPOCH}。测试使用种子 2035–2039，每个种子独立 K20、20 步 DDIM；标准差为固定权重下的推理波动。']
    for group in GROUPS:
        lines += ['', f'## {group}', '',
            '| 学生 | 窗数 | 人次 | JADE (m) | JFDE (m) | minADE (m) | minFDE (m) |',
            '|---|---:|---:|---:|---:|---:|---:|']
        for row in main:
            if row['group'] == group:
                cells = [row['model'], str(int(row['windows'])), str(int(row['people']))]
                cells += [mean_sd(row,m,'_m','_sample_sd_m',6) for m in METRICS]
                lines.append('| '+' | '.join(cells)+' |')
    lines += ['', '各项为五种子均值 ± 样本标准差（ddof=1）。JADE/JFDE 按窗等权，minADE/minFDE 按有效人次加权；空组记 N/A。', '',
        '## 配对变化', '',
        '同一折、窗口和推理种子配对，报告 Full−对照（cm）。负值表示 Full 误差更低。Full−No-distillation 对应两种教师蒸馏的联合增量，Full−No-trajectory 对应采样轨迹真值监督的增量。', '',
        '| 比较 | 分组 | JADE | JFDE | minADE | minFDE |', '|---|---|---:|---:|---:|---:|']
    for row in contrasts:
        lines.append('| '+' | '.join([row['contrast'],row['group']]+[mean_sd(row,m) for m in METRICS])+' |')
    lines += ['', '## 个人覆盖与共享槽位分解', '',
        '逐窗计算 L（每个人的最小终点误差在窗内取均值）与 G=JFDE−L，随后均按窗等权汇总。L 与主表按人次加权的 minFDE 权重不同。逐窗、逐组和配对结果均核验 ΔJFDE=ΔL+ΔG。G 仅描述槽位共享引入的误差差额。', '',
        '| 比较 | 分组 | 窗数 | ΔJFDE (cm) | ΔL (cm) | ΔG (cm) |', '|---|---|---:|---:|---:|---:|']
    for row in csv.DictReader((DOC/'LG_PAIRED.csv').open()):
        lines.append('| '+' | '.join([row['contrast'],row['group'],row['windows']]+
                                     [mean_sd(row,m) for m in ('JFDE','L','G')])+' |')
    lines += ['', '## 训练成本、选轮与复现', '',
        f"原训练集为 {audit['train_windows']} 窗、{audit['train_people']} 人次，其中多人窗 {audit['train_multi_windows']} 个。每轮 epoch/windows/agents/multi_windows/update 与原生 Full 核对；No-distillation 的实际轨迹调用及采样人次与 Full 相同，No-trajectory 的实际训练轨迹调用及采样人次为零。开发评估和测试推理仍执行统一原生 DDIM，原生梯度预检单独记录于 PREFLIGHT.json。", '',
        '| 学生 | 选中轮 | 优化器更新 | 训练 DDIM | 开发 DDIM | 本轮测试 DDIM |', '|---|---:|---:|---:|---:|---:|']
    for name in MODELS:
        row = runtime[name]
        lines.append('| '+' | '.join([name]+[str(row[k]) for k in
            ('selected_epoch','updates','train_ddim_calls','development_ddim_calls')]+
            [str(runtime['new_test_DDIM_calls'][name])])+' |')
    lines += ['',
        '两个新学生保留全部 24 个已完成轮的完整可恢复快照，以及 selected/best/final/last。TOP5.json 仅对四个预定开发评估轮排序；原协议只有四个有选模指标的轮次，因此没有虚构第五个已验证名次，也未新增开发评估。断点包含优化器、计数器、RNG、数据顺序、轨迹抽样 RNG 与恢复游标。', '',
        '本折两个学生的选中权重均先冻结，再导出测试轨迹；两组新轨迹全部封存后才读取该折测试真值。Full 的权重、轨迹及原评分均核对历史哈希。', '',
        'SELECTION.csv 给出各候选轮的开发选轮值；TRAINING_LOG.csv 给出逐轮训练及开发记录；FROZEN.json 给出选中权重哈希。RUNTIME.json 记录训练/开发时间、导出各次尝试耗时、实际 DDIM 成本和显存峰值；首次真实轨迹反传包含梯度有限性及非零核验。No-trajectory 不产生此类训练反传，其字段为 null。', '',
        'PER_WINDOW.csv 保留逐窗、逐种子的四项指标、L/G 与 Full−对照差；PER_SEED.csv 和 LG_PER_SEED.csv 保留种子级结果。CONFIG.json、SCORE_RECEIPT.json、REPORT_COMPLETE.json 记录协议和产物哈希。', '',
        f'复现入口：`DK20_OBJECTIVE_FOLD={FOLD} python -m direct_k20.objective_ablation.study train No-distillation`（另一变体为 `No-trajectory`）；随后执行 `export`、`score`。控制器负责 GPU 资源与安全让出。权重和原始轨迹保存在训练主机。']
    (DOC/'README.md').write_text('\n'.join(lines)+'\n')
