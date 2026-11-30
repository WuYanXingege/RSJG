import csv
import json
from .common import DOC, METRICS, MODELS, ORIGINAL, RUN, SRC, csvwrite, read, write, digest


def report(main,contrasts):
    def group_table(rows):
        out=['| 学生 | 窗数 | 人次 | JADE | JFDE | minADE | minFDE |',
             '|---|---:|---:|---:|---:|---:|---:|']
        for r in rows:
            cells=[r['model'],str(r['windows']),str(r['people'])]+[(f"{r[m+'_m']:.6f}" if r[m+'_m'] is not None else "N/A") for m in METRICS]
            out.append('| '+' | '.join(cells)+' |')
        return out
    lines=['# ETH Direct-K20 双教师消融','','## 全体测试窗','',*group_table(main[:3]),'',
           '各项单位为米。五个种子分别生成 K=20 再取均值，JADE、JFDE 按窗等权，minADE、minFDE 按有效人次加权。']
    for g,title in [('single','单人窗'),('multi','多人窗（全部为 2–8 人）'),('N_ge_9','至少九人窗（空组）')]:
        lines+=['',f'## {title}','',*group_table([r for r in main if r['group']==g])]
    lines+=['','## 教师的边际作用','','表中为 Full 减相应单教师学生的五种子配对差均值 ± 样本标准差，单位为厘米。负值表示 Full 改善。','',
            '| 比较 | 子组 | JADE | JFDE | minADE | minFDE |','|---|---|---:|---:|---:|---:|']
    for r in contrasts:
        cols=[(f"{r[m+'_mean_cm']:+.3f} ± {r[m+'_sample_sd_cm']:.3f}" if r[m+'_mean_cm'] is not None else "N/A") for m in METRICS]
        lines.append('| '+' | '.join([r['contrast'],r['group'],*cols])+' |')
    for label,group,teacher in [('A-only','multi','整场教师 B'),('B-only','all','逐人教师 A')]:
        r=next(x for x in contrasts if x['contrast']=='Full - '+label and x['group']==group)
        text=[]
        for m in METRICS:
            d=r[m+'_mean_cm']
            text.append(f"{m} "+('下降' if d<0 else '上升' if d>0 else '持平')+f" {abs(d):.3f} cm")
        lines+=['',f"加入{teacher}后，"+('多人窗' if group=='multi' else '全体窗')+'的'+'，'.join(text)+'。']
    shuffle=next(r for r in csv.DictReader((DOC/'SHUFFLE.csv').open()) if r['group']=='multi')
    lines+=['','## 槽位置乱','',
            f"每人独立重排完整路径后，70 个多人窗 JADE 变化 {float(shuffle['independent_minus_Full_JADE_cm']):+.3f} cm，JFDE 变化 {float(shuffle['independent_minus_Full_JFDE_cm']):+.3f} cm（置乱减原配对）。共同置换的四项差值、每人独立置换的逐人边缘差值、单人窗的四项差值均为零。每窗每种子分开评估 32 次 K20。",'',
            '## 复现','','复用 S24 的原五种子封存轨迹、原上游及训练教师缓存。A-only、B-only 各从同一初始化独立训练一次，实际新增两次学生训练。轮次和哈希见 FROZEN.json，开发选择表见 SELECTION.csv。五种子配对标准差描述固定权重的推理波动。','',
            '在实验工作树运行 bash direct_k20/eth_teacher_ablation/run.sh。']
    lines+=['','## 训练人口与资源记录','','原训练集 3,283 窗、30,307 人次，其中多人 2,785 窗、单人 498 窗。B-only 每轮 B 蒸馏生效 2,785 窗，A-only 为 0；单人窗保留真值监督。','', '所有 24 个完整 epoch 断点、best/selected/final 和 last 保留在训练主机。TOP5 仅排名四个预定开发评估轮，未增加第五次开发评估。','', '训练日志、峰值显存和 DDIM 成本见 TRAINING_LOG.csv 与 RUNTIME.json。当前实验从 ZARA1 实现适配，未修改或重启 SDD 工作树与进程。']
    (DOC/'README.md').write_text('\n'.join(lines)+'\n')
    ranks=[]
    for name in MODELS:
        folder=(ORIGINAL if name=='Full' else RUN/name)/'training'
        for row in csv.DictReader((folder/'DEV_SELECTION.csv').open()):
            ranks.append({'model':name,**row})
    csvwrite('SELECTION.csv',ranks)

    history_rows=[]
    runtime={}
    for name in MODELS:
        folder=(ORIGINAL if name=='Full' else RUN/name)/'training'
        result=read(folder/'TRAINING_RESULT.json')
        for h in read(folder/'EPOCH_METRICS.json'):
            row=dict(model=name,**{k:v for k,v in h.items() if k!='dev'})
            row['dev_max_ratio']=h['dev']['max_ratio'] if h['dev'] else None
            history_rows.append(row)
        runtime[name]={k:result[k] for k in ['updates','completed_epochs','train_seconds','development_seconds','train_ddim_calls','development_ddim_calls','selected_epoch','selected_sha256']}
        runtime[name]['reused']=name=='Full'
        if name!='Full':runtime[name]['GPU_memory']=read(RUN/name/'GPU_MEMORY.json')
    runtime['shuffle']=read(DOC/'SHUFFLE_RECEIPT.json')
    runtime['new_training_runs']=2
    runtime['test_DDIM_calls']={'A-only':1265,'B-only':1265,'Full':0}
    write(DOC/'RUNTIME.json',runtime)
    csvwrite('TRAINING_LOG.csv',history_rows)
