"""Five fresh objective-control folds; fold-equal within each seed, then five seeds."""
import csv
import statistics
from .common import (ROOT_DOC,FOLDS,MODELS,GROUPS,SEEDS,METRICS,EARLY,
                     csvwrite,read,write,digest,require,in_group)
from .report import mean_sd

LG_METRICS = ('JFDE','L','G')


def rows(path):
    with path.open() as handle:
        return list(csv.DictReader(handle))


def reduce_folds(data, metrics):
    """Exclude a fold only when the requested population is empty."""
    averaged, summary, paired, paired_seed = [], [], [], []
    for group in GROUPS:
        counts = set()
        for seed in SEEDS:
            for model in MODELS:
                subset = [r for r in data if r['seed'] == seed and r['group'] == group
                          and r['model'] == model and r['windows']]
                counts.add(len(subset))
                require(len({r['fold'] for r in subset}) == len(subset), 'duplicate fold in reduction')
                row = dict(group=group,seed=seed,model=model,fold_count=len(subset))
                row.update({m:statistics.mean(r[m] for r in subset) if subset else None for m in metrics})
                averaged.append(row)
        require(len(counts) == 1, 'fold populations differ across models or seeds')
        fold_count = counts.pop()
        for model in MODELS:
            subset = [r for r in averaged if r['group'] == group and r['model'] == model]
            row = dict(group=group,model=model,fold_count=fold_count)
            for metric in metrics:
                values = [r[metric] for r in subset if r[metric] is not None]
                row[metric+'_mean_m'] = statistics.mean(values) if values else None
                row[metric+'_sample_sd_m'] = statistics.stdev(values) if values else None
            summary.append(row)
        for model in MODELS[:2]:
            per_seed = []
            for seed in SEEDS:
                lookup = {r['model']:r for r in averaged if r['group'] == group and r['seed'] == seed}
                row = dict(group=group,contrast='Full - '+model,seed=seed,fold_count=fold_count)
                row.update({m+'_cm':100*(lookup['Full'][m]-lookup[model][m]) if fold_count else None
                            for m in metrics})
                per_seed.append(row)
                paired_seed.append(row)
            row = dict(group=group,contrast='Full - '+model,fold_count=fold_count)
            for metric in metrics:
                values = [r[metric+'_cm'] for r in per_seed if r[metric+'_cm'] is not None]
                row[metric+'_mean_cm'] = statistics.mean(values) if values else None
                row[metric+'_sample_sd_cm'] = statistics.stdev(values) if values else None
            paired.append(row)
    return averaged, summary, paired, paired_seed


def collect():
    provenance, combined, selections, lg = {}, [], [], []
    native = {(r['fold'],int(r['seed']),r['group']):r for r in rows(EARLY/'PER_SEED.csv')}
    for fold in FOLDS:
        folder = ROOT_DOC/fold
        complete = read(folder/'REPORT_COMPLETE.json')
        require(complete['status'] == 'complete' and
                complete['score_receipt_sha256'] == digest(folder/'SCORE_RECEIPT.json') and
                complete['report_sha256'] == digest(folder/'README.md'), 'fold report incomplete or changed')
        receipt = read(folder/'SCORE_RECEIPT.json')
        for name, sha in receipt['files'].items():
            require(digest(folder/name) == sha, 'score table changed: '+fold+'/'+name)
        for name, sha in complete.get('files', {}).items():
            require(digest(folder/name) == sha, 'report artifact changed: '+fold+'/'+name)
        raw = rows(folder/'PER_WINDOW.csv')
        for row in raw:
            row['seed'], row['people'] = int(row['seed']), int(row['people'])
        keys = {(r['seed'],r['window']) for r in raw}
        require(len(keys) == len(raw) and {r['seed'] for r in raw} == set(SEEDS), 'window-seed grid differs')
        official_rows = rows(folder/'PER_SEED.csv')
        official = {(int(r['seed']),r['group'],r['model']):r for r in official_rows}
        require(len(official) == len(SEEDS)*len(GROUPS)*len(MODELS) == len(official_rows), 'per-seed table incomplete')
        lg_rows = rows(folder/'LG_PER_SEED.csv')
        lg_official = {(int(r['seed']),r['group'],r['model']):r for r in lg_rows}
        require(lg_official.keys() == official.keys(), 'L/G per-seed grid differs')
        expected_windows = None
        for seed in SEEDS:
            member_windows = {(r['window'],r['people']) for r in raw if r['seed'] == seed}
            if expected_windows is None:
                expected_windows = member_windows
            require(member_windows == expected_windows, 'seed membership differs')
            for group in GROUPS:
                subset = [r for r in raw if r['seed'] == seed and in_group(r['people'],group)]
                for model in MODELS:
                    item = dict(fold=fold,model=model,seed=seed,group=group,
                                windows=len(subset),people=sum(r['people'] for r in subset))
                    reference = official[seed,group,model]
                    require((item['windows'],item['people']) == (int(reference['windows']),int(reference['people'])),
                            'window population differs from score receipt')
                    for metric in METRICS:
                        weights = [r['people'] if metric.startswith('min') else 1 for r in subset]
                        item[metric] = sum(float(r[model+'_'+metric])*w for r,w in zip(subset,weights))/sum(weights) if weights else None
                        if subset:
                            require(abs(item[metric]-float(reference[metric])) < 1e-12,
                                    'window reduction differs from native accumulator')
                    combined.append(item)
                    if model == 'Full' and subset and group != 'N_2_8':
                        historical = native[fold,seed,group]
                        require(all(abs(item[m]-float(historical['new_'+m])) < 1e-6 for m in METRICS),
                                'native five-fold Full replay differs')
                    decomposed = {k:item[k] for k in ('fold','model','seed','group','windows','people')}
                    for metric in LG_METRICS:
                        decomposed[metric] = statistics.mean(float(r[model+'_'+metric]) for r in subset) if subset else None
                        if subset:
                            require(abs(decomposed[metric]-float(lg_official[seed,group,model][metric+'_m'])) < 1e-12,
                                    'window L/G differs from fold report')
                    if subset:
                        require(abs(decomposed['JFDE']-decomposed['L']-decomposed['G']) < 1e-12, 'fold J=L+G differs')
                    lg.append(decomposed)
        selections.extend(dict(fold=fold,**r) for r in rows(folder/'SELECTION.csv'))
        provenance[fold] = dict(score_receipt_sha256=digest(folder/'SCORE_RECEIPT.json'),
            report_complete_sha256=digest(folder/'REPORT_COMPLETE.json'),
            config_sha256=digest(folder/'CONFIG.json'),weights=read(folder/'FROZEN.json'),
            result_source='two newly trained objective controls; native Full reused')
    return provenance, combined, selections, lg


def main():
    provenance, combined, selections, lg = collect()
    averaged, summary, paired, paired_seed = reduce_folds(combined,METRICS)
    lg_averaged, lg_summary, lg_paired, lg_paired_seed = reduce_folds(lg,LG_METRICS)
    for row in lg_averaged:
        if row['fold_count']:
            require(abs(row['JFDE']-row['L']-row['G']) < 1e-12, 'five-fold J=L+G differs')
    for row in lg_paired_seed:
        if row['fold_count']:
            require(abs(row['JFDE_cm']-row['L_cm']-row['G_cm']) < 1e-10, 'five-fold paired decomposition differs')
    outputs = {'ALL_FOLDS_PER_SEED.csv':combined,'ALL_FOLDS_SELECTION.csv':selections,
        'ALL_FOLDS_LG_PER_SEED.csv':lg,'FIVEFOLD_PER_SEED.csv':averaged,
        'FIVEFOLD_SUMMARY.csv':summary,'FIVEFOLD_PAIRED.csv':paired,'FIVEFOLD_PAIRED_PER_SEED.csv':paired_seed,
        'FIVEFOLD_LG_PER_SEED.csv':lg_averaged,'FIVEFOLD_LG_SUMMARY.csv':lg_summary,
        'FIVEFOLD_LG_PAIRED.csv':lg_paired,'FIVEFOLD_LG_PAIRED_PER_SEED.csv':lg_paired_seed}
    for name, data in outputs.items():
        csvwrite(name,data,ROOT_DOC)
    lines = ['# ETH/UCY 五折原生 Direct-K20 训练目标消融', '',
        'ETH、HOTEL、UNIV、ZARA1、ZARA2 各新训练 No-distillation 与 No-trajectory 两个学生，共十次训练。每次 24 轮，训练种子 3201，只在开发集第 12、16、20、24 轮按原始 minimax 比值规则选轮。Full 复用原生学习 K20：UNIV 为 S16，其余四折为 S24。', '',
        'No-distillation 将两种教师蒸馏系数均置零；No-trajectory 关闭采样轨迹真值损失及对应训练 DDIM。两者保留终点真值监督、原模型结构、归一化分母、优化器和同一训练窗口顺序。测试统一使用五个种子 2035–2039，每个种子独立 K20、20 步 DDIM。']
    for group in GROUPS:
        lines += ['', f'## {group}：折等权结果', '',
            '| 学生 | 参与折数 | JADE (m) | JFDE (m) | minADE (m) | minFDE (m) |',
            '|---|---:|---:|---:|---:|---:|']
        for row in summary:
            if row['group'] == group:
                lines.append('| '+' | '.join([row['model'],str(row['fold_count'])]+
                    [mean_sd(row,m,'_mean_m','_sample_sd_m',6) for m in METRICS])+' |')
        lines += ['', '| Full−对照 (cm) | JADE | JFDE | minADE | minFDE |', '|---|---:|---:|---:|---:|']
        for row in paired:
            if row['group'] == group:
                lines.append('| '+' | '.join([row['contrast']]+[mean_sd(row,m) for m in METRICS])+' |')
    lines += ['', '先在每个推理种子内对折等权平均，再对五个种子求均值和样本标准差（ddof=1）。各折内部 JADE/JFDE 按窗等权，minADE/minFDE 按人次加权。某折的空分组记 N/A，并从该分组折均值排除；参与折数见表。标准差仅描述固定权重下的推理波动。Full−对照为同折同种子配对差，负值表示 Full 更好。', '',
        '## 个人覆盖与共享槽位分解', '',
        'L 为逐窗的每人最小终点误差均值，G=JFDE−L；先在各折按窗等权，再按同一种子折等权，最后对五种子汇总。L 与主表按人次加权的 minFDE 不是同一加权口径。', '',
        '| Full−对照 | 分组 | 参与折数 | ΔJFDE (cm) | ΔL (cm) | ΔG (cm) |', '|---|---|---:|---:|---:|---:|']
    for row in lg_paired:
        lines.append('| '+' | '.join([row['contrast'],row['group'],str(row['fold_count'])]+
                                      [mean_sd(row,m) for m in LG_METRICS])+' |')
    lines += ['', '逐窗、逐组、逐折及五折配对分解均核验 ΔJFDE=ΔL+ΔG。', '', '## 逐折结果与归档', '']
    lines.extend(f'- [{fold.upper()} 报告]({fold}/README.md)' for fold in FOLDS)
    lines += ['', '各折报告包含选轮表、全部 24 轮训练记录、权重哈希、逐窗评分、DDIM 成本、显存及首个真实轨迹反传梯度检查。每折两种控制的选中权重均先冻结；全部新预测封存后才读取本折测试真值。', '',
        '全部 24 个完整可恢复轮次均保留。TOP5 仅排名四个原定开发评估轮，明确记录不足五个有验证指标的轮次；不增加选模次数。', '',
        '来源及产物哈希见 AGGREGATE_RECEIPT.json；运行 `python -m direct_k20.objective_ablation.aggregate` 可从逐折封存结果重建聚合。实验于十个新学生和五折报告完成后结束。']
    (ROOT_DOC/'README.md').write_text('\n'.join(lines)+'\n')
    write(ROOT_DOC/'AGGREGATE_RECEIPT.json',dict(status='complete',sources=provenance,
        seed_order=list(SEEDS),fold_order=list(FOLDS),new_training_runs=10,
        reduction='fold-equal within each seed, then mean and sample SD (ddof=1); empty fold-group omitted',
        files={name:digest(ROOT_DOC/name) for name in [*outputs,'README.md']}))


if __name__ == '__main__':
    main()
