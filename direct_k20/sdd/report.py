"""Publish anonymous summaries derived from the completed scoring receipt."""
import csv
from bcep.contracts import digest
from bcep_joint.common import read, write
from .data import DOC, RUN
from .evaluation import GROUPS, METRICS, MODELS, csvwrite


def archive():
    receipt=read(DOC/'SCORE_RECEIPT.json')
    for f,h in receipt['outputs'].items():
        assert digest(DOC/f)==h
    model=read(RUN/'student/TRAINING_RESULT.json')
    b=read(RUN/'dependency/TRAINING_RESULT.json')
    upstream=read(RUN/'UPSTREAM_FROZEN.json')
    assert model['status']=='COMPLETE' and model['completed_epochs']==24
    epochs=read(RUN/'student/EPOCH_METRICS.json')
    csvwrite(DOC/'SELECTION.csv',[dict(epoch=r['epoch'],selected=r['epoch']==model['selected_epoch'],
        max_ratio=r['dev']['max_ratio'],mean_ratio=r['dev']['mean_ratio'],sha256=r['sha256'],
        **{k+'_px':r['dev']['metrics'][k] for k in METRICS},
        **{k+'_ratio':r['dev']['ratios'][k] for k in METRICS}) for r in epochs if r['dev']])
    weights={}
    for stage in ('density','head','joint'):
        weights[stage]=dict(epoch=upstream[stage]['frozen']['epoch'],sha256=upstream[stage]['sha256'])
    weights['B']=dict(epoch=b['rank1_epoch'],sha256=b['rank1_sha256'])
    weights['student']=dict(epoch=model['selected_epoch'],sha256=model['selected_sha256'])
    write(DOC/'WEIGHTS.json',weights)
    write(DOC/'STUDENT_EPOCHS.json',[
        dict(epoch=r['epoch'],sha256=r['sha256'],update=r.get('update'),training_seconds=r['train_seconds'],
             validation_seconds=r['dev']['seconds'] if r['dev'] else 0) for r in epochs])
    baseline=read(RUN/'student/B_DEVELOPMENT_PX.json')
    write(DOC/'DEV_B.json',dict(unit='px',metrics=baseline['metrics'],seed=2035))
    rows=list(csv.DictReader((DOC/'SUMMARY.csv').open()))
    lookup={(r['group'],r['model']):r for r in rows}
    def fmt(row):
        return ' / '.join(f"{float(row[k+'_px']):.4f}" for k in METRICS)
    lines=['# SDD Direct-K20 冻结测试','',
        f"全体 Direct-K20 的 JADE / JFDE / minADE / minFDE 分别为 {fmt(lookup['all','Direct-K20'])} px。相对同协议 B 的配对变化分别为 {fmt(lookup['all','delta'])} px，负值表示改善。",'',
        '每个推理种子各自评 K=20，表内为五种子均值 ± 样本标准差，单位为原视频像素。联合指标按窗等权，边缘指标按人次加权。','',
        '| 分组 | 窗 | 人次 | 模型 | JADE | JFDE | minADE | minFDE |',
        '|---|---:|---:|---|---:|---:|---:|---:|']
    for group in GROUPS:
        for name in (*MODELS,'delta'):
            r=lookup[group,name]
            cols=[f"{float(r[k+'_px']):.4f} ± {float(r[k+'_sd_px']):.4f}" for k in METRICS]
            lines.append('| '+' | '.join([group,r['windows'],r['people'],name if name!='delta' else '学生减 B',*cols])+' |')
    lines+=['','## 数据和选模','',
        f"模型在 27 个训练视频上拟合。内部开发集为 gates_1、gates_6、bookstore_2，共 558 窗、711 人次。学生第 {model['selected_epoch']} 轮按四个开发集像素误差比值选出。最终评测覆盖独立的 17 个视频、1,999 窗、2,829 人次。validation 与 test 的镜像成员只计一次。",
        '', '封存 9,995 份窗口与种子配对分片，每份含 A、B 与学生三套完整轨迹，封存后读取最终评测真值。SPLIT.json 记录视频和来源哈希，SELECTION.csv 给出四个候选轮次的选择依据。各视频单独从米换算到像素。','',
        '## 复现','', '在实验工作树按 RUN.sh 执行，详细训练配置和性能记录见 CONFIG.json、TIMING.json。']
    (DOC/'README.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    archive()
