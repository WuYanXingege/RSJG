"""Five native folds: average folds within each seed, then average five seeds."""
import csv
import io
import statistics
import subprocess
from .common import (SRC,ROOT_DOC,FOLDS,ALL_FOLDS,MODELS,GROUPS,SEEDS,METRICS,
                     csvwrite,read,write,digest,require,in_group,EARLY)

IMPORTS={
 'eth':('6c0bb6d72ceac43ab8e1a774bc0afeb67ae5ff34','docs/research/continuous_joint_flow/eth_direct_k20_teacher_ablation_v1'),
 'zara1':('553e191e3aff32728b5747977a7c1fc6e122b7fd','docs/research/continuous_joint_flow/zara1_direct_k20_teacher_ablation_v1'),
 'sdd':('4e2a828afc0a5b48af337f8ea56c807b3768b5f0','docs/research/sdd_teacher_ablation_v1')}


def import_prior():
    proof={}
    for fold,(sha,path) in IMPORTS.items():
        out=ROOT_DOC/'imported'/fold;out.mkdir(parents=True,exist_ok=True)
        names=['PER_SEED.csv','PER_WINDOW.csv','PAIRED.csv','FROZEN.json','SELECTION.csv','README.md','SCORE_RECEIPT.json']
        names+=['SUMMARY.csv'] if fold=='sdd' else ['RESULTS.csv','SHUFFLE.csv','SHUFFLE_RECEIPT.json']
        for name in names:
            value=subprocess.check_output(['git','show',f'{sha}:{path}/{name}'],cwd=SRC)
            target=out/name
            if target.exists():require(target.read_bytes()==value,'prior import changed')
            else:target.write_bytes(value)
        receipt=read(out/'SCORE_RECEIPT.json');hashes=receipt.get('files',receipt.get('outputs',{}))
        for name,h in hashes.items():
            if (out/name).exists():require(digest(out/name)==h,'prior score hash mismatch')
        proof[fold]=dict(commit=sha,source_path=path,files={n:digest(out/n) for n in names})
    write(ROOT_DOC/'PRIOR_RESULTS.json',proof)
    return proof


def rows(path):
    return list(csv.DictReader(path.open()))


def main():
    provenance=import_prior();combined=[];selections=[];lg=[]
    for fold in ALL_FOLDS:
        folder=ROOT_DOC/fold if fold in FOLDS else ROOT_DOC/'imported'/fold
        receipt=read(folder/'SCORE_RECEIPT.json')
        for name,h in receipt['files'].items():
            if (folder/name).exists():require(digest(folder/name)==h,'score table changed')
        raw=rows(folder/'PER_WINDOW.csv')
        for r in raw:
            r['seed']=int(r['seed']);r['people']=int(r.get('people',r.get('n',0)))
        per_seed=rows(folder/'PER_SEED.csv')
        official={(int(r['seed']),r['group'],r['model']):r for r in per_seed}
        for seed in SEEDS:
            for group in GROUPS:
                subset=[r for r in raw if r['seed']==seed and in_group(r['people'],group)]
                for model in MODELS:
                    item=dict(fold=fold,model=model,seed=seed,group=group,windows=len(subset),people=sum(r['people'] for r in subset))
                    for m in METRICS:
                        weights=[r['people'] if m.startswith('min') else 1 for r in subset]
                        item[m]=sum(float(r[model+'_'+m])*w for r,w in zip(subset,weights))/sum(weights) if weights else None
                        if (seed,group,model) in official and subset:
                            require(abs(item[m]-float(official[seed,group,model][m]))<1e-12,'window reduction differs from native accumulator')
                    combined.append(item)
                    l=dict(fold=fold,model=model,seed=seed,group=group,windows=len(subset),people=item['people'])
                    l['L']=statistics.mean(float(r[model+'_minFDE']) for r in subset) if subset else None
                    l['JFDE']=item['JFDE'];l['G']=l['JFDE']-l['L'] if subset else None;lg.append(l)
        for r in rows(folder/'SELECTION.csv'):selections.append(dict(fold=fold,**r))
        provenance[fold]=dict(provenance.get(fold,{}),score_receipt_sha256=digest(folder/'SCORE_RECEIPT.json'),weights=read(folder/'FROZEN.json'))
    csvwrite('ALL_FOLDS_PER_SEED.csv',combined,ROOT_DOC)
    csvwrite('ALL_FOLDS_SELECTION.csv',selections,ROOT_DOC)
    csvwrite('ALL_FOLDS_LG_PER_SEED.csv',lg,ROOT_DOC)
    native={(r['fold'],int(r['seed']),r['group']):r for r in rows(EARLY/'PER_SEED.csv')}
    for r in combined:
        if r['model']=='Full' and r['windows'] and r['group']!='N_2_8':
            ref=native[r['fold'],r['seed'],r['group']]
            require(all(abs(r[m]-float(ref['new_'+m]))<1e-6 for m in METRICS),'five-fold Full differs from original learned K20')
    averaged=[];summary=[];paired=[]
    for group in GROUPS:
        for seed in SEEDS:
            for model in MODELS:
                subset=[r for r in combined if r['seed']==seed and r['group']==group and r['model']==model and r['windows']]
                row=dict(group=group,seed=seed,model=model,fold_count=len(subset))
                row.update({m:statistics.mean(r[m] for r in subset) if subset else None for m in METRICS});averaged.append(row)
        for model in MODELS:
            subset=[r for r in averaged if r['group']==group and r['model']==model]
            row=dict(group=group,model=model,fold_count=subset[0]['fold_count'])
            for m in METRICS:
                vals=[r[m] for r in subset if r[m] is not None]
                row[m+'_mean_m']=statistics.mean(vals) if vals else None;row[m+'_sample_sd_m']=statistics.stdev(vals) if vals else None
            summary.append(row)
        for model in MODELS[:2]:
            row=dict(group=group,contrast='Full - '+model,fold_count=next(r['fold_count'] for r in averaged if r['group']==group))
            for m in METRICS:
                values=[]
                for seed in SEEDS:
                    lookup={r['model']:r for r in averaged if r['group']==group and r['seed']==seed}
                    values.append(100*(lookup['Full'][m]-lookup[model][m]))
                row[m+'_mean_cm']=statistics.mean(values);row[m+'_sample_sd_cm']=statistics.stdev(values)
            paired.append(row)
    csvwrite('FIVEFOLD_PER_SEED.csv',averaged,ROOT_DOC);csvwrite('FIVEFOLD_SUMMARY.csv',summary,ROOT_DOC);csvwrite('FIVEFOLD_PAIRED.csv',paired,ROOT_DOC)
    sdd=[r for r in rows(ROOT_DOC/'imported/sdd/SUMMARY.csv') if r['model'] in MODELS]
    csvwrite('SDD_SEPARATE_PX.csv',sdd,ROOT_DOC)
    lines=['# 原生 ETH/UCY 五折 Direct-K20 双教师消融','',
        '五折全部使用原生学习得到的 K20；各折 Full 按原开发规则选中。UNIV Full 为 S16，其他折为 S24。三个新折各新增 A-only、B-only 一次训练，ETH/ZARA1 复用已完成消融。',
        '', '## 五折等权主表','', '| 学生 | JADE (m) | JFDE (m) | minADE (m) | minFDE (m) |','|---|---:|---:|---:|---:|']
    for r in summary:
        if r['group']=='all':lines.append('| '+' | '.join([r['model']]+[f"{r[m+'_mean_m']:.6f} ± {r[m+'_sample_sd_m']:.6f}" for m in METRICS])+' |')
    lines += ['', '先在每个推理种子内对五折等权平均，再对五个种子求均值和样本标准差（ddof=1）。每个种子独立 K20，标准差描述固定权重的推理波动。',
        '', '## 配对差（Full−对照，cm）','', '| 比较 | JADE | JFDE | minADE | minFDE |','|---|---:|---:|---:|---:|']
    for r in paired:
        if r['group']=='all':lines.append('| '+' | '.join([r['contrast']]+[f"{r[m+'_mean_cm']:+.4f} ± {r[m+'_sample_sd_cm']:.4f}" for m in METRICS])+' |')
    lines += ['', '## 逐折结果与机制','']
    for fold in ALL_FOLDS:
        folder=ROOT_DOC/fold if fold in FOLDS else ROOT_DOC/'imported'/fold
        lines += [f"- [{fold.upper()} 报告]({folder.relative_to(ROOT_DOC)}/README.md)"]
    for fold in FOLDS:
        focus={'univ':['N_ge_9'],'hotel':['N_2_8'],'zara2':['multi','N_ge_9']}[fold]
        for r in rows(ROOT_DOC/fold/'LG_PAIRED.csv'):
            if r['group'] in focus:
                lines += ['',f"{fold.upper()} {r['group']}（{r['windows']} 窗），{r['contrast']}：ΔJFDE={float(r['JFDE_mean_cm']):+.4f} cm，ΔL={float(r['L_mean_cm']):+.4f} cm，ΔG={float(r['G_mean_cm']):+.4f} cm。"]
    lines += ['', 'L/G 按窗等权；正式 minFDE 按人次加权，两者不可互换。各折完整人数分组、置乱检验与最大浮点差见逐折报告。空组不进入该组折均值，参与折数记录于 CSV。',
        '', '## SDD 单列（px）','', '| 学生 | JADE | JFDE | minADE | minFDE |','|---|---:|---:|---:|---:|']
    for r in sdd:
        if r['group']=='all':lines.append('| '+' | '.join([r['model']]+[f"{float(r[m+'_px']):.4f}" for m in METRICS])+' |')
    lines += ['', 'SDD 为独立像素协议，未并入 ETH/UCY 米制均值。其两位教师的作用见 imported/sdd/README.md。',
        '', '## 归档与复现','', '固定配置及权重来源见各折 CONFIG.json/FROZEN.json，来源核验见 PRIOR_RESULTS.json、AGGREGATE_RECEIPT.json。运行 `bash direct_k20/fivefold_teacher_ablation/run.sh`。权重与原始轨迹留在训练主机；本轮到六个学生和五折汇总归档结束。']
    (ROOT_DOC/'README.md').write_text('\n'.join(lines)+'\n')
    write(ROOT_DOC/'AGGREGATE_RECEIPT.json',dict(status='complete',sources=provenance,seed_order=list(SEEDS),fold_order=list(ALL_FOLDS),
        reduction='fold-equal within each seed; then mean and sample sd; empty group omitted',
        files={n:digest(ROOT_DOC/n) for n in ['ALL_FOLDS_PER_SEED.csv','ALL_FOLDS_SELECTION.csv','ALL_FOLDS_LG_PER_SEED.csv','FIVEFOLD_PER_SEED.csv','FIVEFOLD_SUMMARY.csv','FIVEFOLD_PAIRED.csv','SDD_SEPARATE_PX.csv']}))


if __name__=='__main__':main()
