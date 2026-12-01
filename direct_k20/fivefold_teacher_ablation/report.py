"""Chinese fold report from native, paired five-seed scores."""
import csv
from .common import (DOC,METRICS,MODELS,GROUPS,COUNTS,ORIGINAL,RUN,FOLD,FULL_EPOCH,SEEDS,
                     csvwrite,read,write,digest)


def number(x,digits=6):
    return 'N/A' if x is None or x=='' else f'{float(x):.{digits}f}'


def report(main,contrasts):
    lines=[f'# {FOLD.upper()} 原生 Direct-K20 双教师消融','',
        'A-only 与 B-only 各独立训练 24 轮，从第 12、16、20、24 轮按开发规则选中唯一权重。Full 复用本折原生学习 K20。全部结果为同五个推理种子分别评 K20 后的均值。']
    for g in GROUPS:
        lines += ['',f'## {g}','', '| 学生 | 窗数 | 人次 | JADE (m) | JFDE (m) | minADE (m) | minFDE (m) |',
            '|---|---:|---:|---:|---:|---:|---:|']
        for r in main:
            if r['group']==g:
                lines.append('| '+' | '.join([r['model'],str(int(r['windows'])),str(int(r['people']))]+[number(r[m+'_m']) for m in METRICS])+' |')
    lines += ['', 'JADE/JFDE 按窗等权，minADE/minFDE 按有效人次加权。空组记 N/A。',
        '', '## 两位教师的配对影响','','Full−A-only 表示加入整场教师 B，Full−B-only 表示加入逐人教师 A；负值表示误差下降。单位 cm，均值 ± 样本标准差（ddof=1）。',
        '', '| 比较 | 分组 | JADE | JFDE | minADE | minFDE |','|---|---|---:|---:|---:|---:|']
    for r in contrasts:
        cells=[r['contrast'],r['group']]
        cells += ['N/A' if r[m+'_mean_cm'] is None else f"{r[m+'_mean_cm']:+.4f} ± {r[m+'_sample_sd_cm']:.4f}" for m in METRICS]
        lines.append('| '+' | '.join(cells)+' |')
    lg=list(csv.DictReader((DOC/'LG_PAIRED.csv').open()))
    lines += ['', '## 个人覆盖与共享槽位分解','',
        '先逐窗计算 L（每人最优终点的窗内均值）、G=JFDE−L，再按窗等权汇总。L 与主表按人次加权的 minFDE 分开报告。下表为 Full−对照，单位 cm；逐窗及分组核验 ΔJFDE=ΔL+ΔG。',
        '', '| 比较 | 分组 | 窗数 | ΔJFDE | ΔL | ΔG |','|---|---|---:|---:|---:|---:|']
    for r in lg:
        lines.append('| '+' | '.join([r['contrast'],r['group'],r['windows']]+[number(r[m+'_mean_cm'],4) for m in ('JFDE','L','G')])+' |')
    focus={'univ':['N_ge_9'],'hotel':['N_2_8'],'zara2':['multi','N_ge_9']}[FOLD]
    for r in lg:
        if r['group'] in focus:
            vals={m:float(r[m+'_mean_cm']) for m in ('JFDE','L','G')}
            lines += ['',f"{r['group']} 的 {r['windows']} 个窗口中，{r['contrast']} 的 JFDE 变化 {vals['JFDE']:+.4f} cm，分解为个人覆盖 ΔL={vals['L']:+.4f} cm、共享槽位代价 ΔG={vals['G']:+.4f} cm。该分解描述误差来源，不把 G 当作可部署的择槽成绩。"]
    sh=next(r for r in csv.DictReader((DOC/'SHUFFLE.csv').open()) if r['group']=='multi')
    lines += ['', '## 固定每个人候选后的槽位检验','',
        f"Full 的 {COUNTS['multi'][0]} 个多人窗在逐人独立重排完整轨迹后，JADE 变化 {float(sh['independent_minus_Full_JADE_cm']):+.4f} cm，JFDE 变化 {float(sh['independent_minus_Full_JFDE_cm']):+.4f} cm。每窗每种子独立置乱 32 次，每次仍为 K20。逐人 minADE/minFDE 与共同置换的四项保持，原始最大数值差记录于 SHUFFLE_RECEIPT.json；单人组为空时没有单人检验样本。该检查新增 DDIM 为 0。"]
    audit=read(DOC/'ASSET_CHECK.json')
    lines += ['', '## 身份、训练与复现','',
        f"Full 使用原生 S{FULL_EPOCH}；本折原训练集 {audit['train_windows']} 窗、{audit['train_people']} 人次，多人 {audit['train_multi_windows']} 窗。B-only 每轮 B 蒸馏生效于这些多人窗，A-only 对应系数为零，单人窗按原实现保留真值监督。",'',
        '两个新学生各保留 24 个完整可恢复 epoch、selected/best/final 和 last。TOP5 仅排名四个预定开发评估轮，不额外打开第五次选模评估。优化器、RNG、样本顺序、轨迹抽样状态及游标随断点保存。', '',
        '选轮表见 SELECTION.csv，权重哈希见 FROZEN.json。训练日志、显存和 DDIM 成本见 TRAINING_LOG.csv、RUNTIME.json。五种子标准差只表示固定权重的推理波动。', '',
        f'复现：`DK20_ABLATION_FOLD={FOLD} bash direct_k20/fivefold_teacher_ablation/run.sh`；总控制器负责三个折，每卡按资源上限调度。权重和轨迹保存在训练主机。']
    ranks=[];history_rows=[];runtime={}
    for name in MODELS:
        folder=(ORIGINAL if name=='Full' else RUN/name)/'training'
        for row in csv.DictReader((folder/'DEV_SELECTION.csv').open()):ranks.append(dict(model=name,**row))
        result=read(folder/'TRAINING_RESULT.json')
        for h in read(folder/'EPOCH_METRICS.json'):
            row=dict(model=name,**{k:v for k,v in h.items() if k!='dev'})
            row['dev_max_ratio']=h['dev']['max_ratio'] if h['dev'] else None
            history_rows.append(row)
        runtime[name]={k:result[k] for k in ['updates','completed_epochs','train_seconds','development_seconds','train_ddim_calls','development_ddim_calls','selected_epoch','selected_sha256']}
        runtime[name]['reused']=name=='Full'
        if name!='Full':
            runtime[name]['GPU_memory']=read(RUN/name/'GPU_MEMORY.json')
            runtime[name]['test_export_wall_seconds']=read(RUN/name/'test/PREDICTIONS_FROZEN.json')['export_wall_seconds']
    runtime['shuffle']=read(DOC/'SHUFFLE_RECEIPT.json');runtime['new_training_runs']=2
    runtime['test_DDIM_calls']={label:(0 if label=='Full' else COUNTS['all'][0]*len(SEEDS)) for label in MODELS}
    csvwrite('SELECTION.csv',ranks);csvwrite('TRAINING_LOG.csv',history_rows);write(DOC/'RUNTIME.json',runtime)
    (DOC/'README.md').write_text('\n'.join(lines)+'\n')
