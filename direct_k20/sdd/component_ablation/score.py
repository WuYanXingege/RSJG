"""Seal every variant before opening final targets, then paired native-pixel scoring."""
from collections import defaultdict
from statistics import mean,stdev
from ebjd.metrics import MetricAccumulator,hard_metric_statistics
from .common import *


def seal():
    setup();source_identity()
    original=full_rows();look={(r['seed'],r['window']):r for r in original}
    streams={}
    for label in LABELS:
        freeze(label)
        source=RUN/label/'test/SEALED.json';rows=read(source)['rows']
        require(len(rows)==9995 and len({(r['seed'],r['window']) for r in rows})==9995,'incomplete component seal')
        streams[label]={(r['seed'],r['window']):r for r in rows}
    maximum={l:0. for l in ('B1','B2','Line')};seed_max={l:0. for l in MODELS};first={}
    for key,fr in look.items():
        full=full_array(fr)
        for label in MODELS:
            if label=='Full':arr=full
            else:
                r=streams[label][key]
                require(r['member_sha256']==fr['member_sha256'] and r['full_sha256']==fr['sha256'] and r['n']==fr['n'],'population/order mismatch')
                arr=variant_array(label,r)
            end=arr[:,:,-1]
            if label in maximum:
                diff=float(np.max(np.abs(end-full[:,:,-1])));maximum[label]=max(maximum[label],diff)
                np.testing.assert_allclose(end,full[:,:,-1],atol=ATOL,rtol=RTOL)
            ident=label,key[1]
            if key[0]==2035:first[ident]=end.copy()
            else:
                seed_max[label]=max(seed_max[label],float(np.max(np.abs(end-first[ident]))))
                np.testing.assert_allclose(end,first[ident],atol=ATOL,rtol=RTOL)
    barrier=dict(full_seal_sha256=digest(FTEST/'SEALED.json'),variants={l:digest(RUN/l/'test/SEALED.json') for l in LABELS},
        config_sha256=digest(DOC/'CONFIG.json'),code_identity_sha256=digest(DOC/'CODE_IDENTITY.json'),
        predictions_per_variant=9995,total_new_prediction_files=49975,unique_windows=1999,
        ordered_endpoint_max_abs_m=maximum,cross_seed_endpoint_max_abs_m=seed_max)
    immutable(RUN/'ALL_PREDICTIONS_SEALED.json',barrier)
    immutable(DOC/'PREDICTION_SEAL.json',barrier)
    return original,streams,barrier


def run():
    torch.set_num_threads(1);started=time.time()
    original,streams,barrier=seal()
    full_lookup={(r['seed'],r['window']):r for r in original}
    split=read(data.LOCK);indices=split[evaluation.TEST+'_indices']
    accum=defaultdict(MetricAccumulator);lg=defaultdict(list);window_rows=[]
    endpoint_metric_max={l:{m:0. for m in ('JFDE','minFDE')} for l in ('B1','B2','Line')}
    window_ref={(int(r['seed']),int(r['window'])):r for r in records(data.DOC/'PER_WINDOW.csv')}
    ordinal=0;full_max=0.
    for shard in data.manifests()['test']['shards']:
        path=data.DATA/'test'/shard['path'];require(digest(path)==shard['sha256'],'truth shard changed')
        with np.load(path,allow_pickle=True) as z:
            futures,agents,windows=z['future'],z['agent_ids'],z['window_keys']
        for future,identities,window in zip(futures,agents,windows,strict=True):
            m=split['members'][indices[ordinal]];n=len(m['agent_ids']);scale=m['scale_m_per_px']
            require(identities.astype(str).tolist()==m['agent_ids'] and str(window)==f"{m['sequence']}:{m['frame_ids'][0]}-{m['frame_ids'][-1]}",'truth order differs')
            truth=torch.from_numpy(future.copy())[None]/scale;valid=torch.ones((1,n),dtype=torch.bool)
            group='N=1' if n==1 else 'N=2-8' if n<=8 else 'N>=9'
            for seed in SEEDS:
                key=seed,ordinal;fr=full_lookup[key]
                require(fr['member_sha256']==window_key(split,indices[ordinal]),'window identity changed')
                row=dict(window=ordinal,seed=seed,n=n,group=group)
                for label in MODELS:
                    arr=full_array(fr) if label=='Full' else variant_array(label,streams[label][key])
                    pred=torch.from_numpy(arr)[None]/scale
                    stats=hard_metric_statistics(pred,truth,valid)
                    local=MetricAccumulator();local.update_statistics(stats);vals=local.as_dict()
                    L=float(stats.agent_minfde[stats.agent_valid].mean());J=float(stats.scene_jfde[0]);G=J-L
                    require(G>=-1e-5,'joint error below person-wise relaxation')
                    for g in ('all',group):
                        accum[label,seed,g].update_statistics(stats);lg[label,seed,g].append((L,G,J))
                    for metric in METRICS:row[label+'_'+metric]=vals[metric]
                    row[label+'_L']=L;row[label+'_G']=G
                    if label=='Full':
                        ref=window_ref[key]
                        for metric in METRICS:
                            diff=abs(vals[metric]-float(ref['Direct-K20_'+metric]));full_max=max(full_max,diff)
                            require(diff<=1e-7,'Full native per-window replay differs')
                    elif label in endpoint_metric_max:
                        for metric in ('JFDE','minFDE'):
                            diff=abs(vals[metric]-row['Full_'+metric]);endpoint_metric_max[label][metric]=max(endpoint_metric_max[label][metric],diff)
                            require(np.isclose(vals[metric],row['Full_'+metric],atol=ATOL,rtol=RTOL),'fixed-endpoint metric mismatch')
                for label in LABELS:
                    for metric in (*METRICS,'L','G'):row[label+'_minus_Full_'+metric]=row[label+'_'+metric]-row['Full_'+metric]
                    require(abs(row[label+'_minus_Full_JFDE']-row[label+'_minus_Full_L']-row[label+'_minus_Full_G'])<1e-7,'LG decomposition mismatch')
                window_rows.append(row)
            ordinal+=1
            if ordinal%200==0:progress('SCORING',windows=ordinal,total=1999)
    require(ordinal==1999 and len(window_rows)==9995,'incomplete scoring')
    per=[]
    for g in evaluation.GROUPS:
        for seed in SEEDS:
            for label in MODELS:
                vals=accum[label,seed,g].as_dict();require((vals['scene_count'],vals['agent_count'])==COUNTS[g],'wrong group counts')
                L,G,J=[mean(v[i] for v in lg[label,seed,g]) for i in range(3)]
                require(abs(vals['JFDE']-L-G)<1e-6,'aggregated LG differs')
                per.append(dict(group=g,seed=seed,model=label,windows=vals['scene_count'],people=vals['agent_count'],
                    **{m:vals[m] for m in METRICS},L=L,G=G))
    evaluation.csvwrite(DOC/'PER_WINDOW.csv',window_rows);evaluation.csvwrite(DOC/'PER_SEED.csv',per)
    lookup={(r['model'],r['seed'],r['group']):r for r in per};paired=[];summary=[]
    for group in evaluation.GROUPS:
        for label in MODELS:
            vals=[lookup[label,seed,group] for seed in SEEDS]
            row=dict(group=group,model=label,windows=COUNTS[group][0],people=COUNTS[group][1])
            for m in (*METRICS,'L','G'):
                row[m+'_px']=mean(v[m] for v in vals);row[m+'_sd_px']=stdev(v[m] for v in vals)
            summary.append(row)
            if label!='Full':
                for seed in SEEDS:
                    paired.append(dict(group=group,seed=seed,variant=label,comparison=label+' minus Full',
                        **{m:lookup[label,seed,group][m]-lookup['Full',seed,group][m] for m in (*METRICS,'L','G')}))
    pairs=[]
    for group in evaluation.GROUPS:
        for label in LABELS:
            vals=[r for r in paired if r['group']==group and r['variant']==label]
            r=dict(group=group,variant=label,windows=COUNTS[group][0],people=COUNTS[group][1])
            for m in (*METRICS,'L','G'):
                ds=[v[m] for v in vals];r[m+'_delta_px']=mean(ds);r[m+'_delta_sd_px']=stdev(ds)
                r[m+'_improved_seeds']=sum(d<0 for d in ds);r[m+'_equal_seeds']=sum(d==0 for d in ds);r[m+'_worse_seeds']=sum(d>0 for d in ds)
            pairs.append(r)
    for name,rows in [('SUMMARY.csv',summary),('PAIRED_PER_SEED.csv',paired),('PAIRED_SUMMARY.csv',pairs),
                      ('TABLE1_STUDENT.csv',[r for r in summary if r['model'] in ('Full','S1','S2')]),
                      ('TABLE2_BRIDGE.csv',[r for r in summary if r['model'] in ('Full','B1','B2','Line')])]:evaluation.csvwrite(DOC/name,rows)
    selection=[];training={};cost={}
    for label in LABELS:
        events=[json.loads(s) for s in (RUN/label/'DDIM_CALLS.jsonl').read_text().splitlines()] if (RUN/label/'DDIM_CALLS.jsonl').exists() else []
        cost[label]=dict(attempted=sum(e['phase']=='start' for e in events),completed=sum(e['phase']=='complete' for e in events))
        if label in ('S1','S2'):
            tr=read(RUN/label/'TRAINING_RESULT.json');training[label]={k:tr[k] for k in ['completed_epochs','updates','selected_epoch','selected_sha256','train_ddim_calls','development_ddim_calls','train_seconds','development_seconds','retained_epochs']}
            for e in read(RUN/label/'EPOCH_METRICS.json'):
                if e['dev']:
                    selection.append(dict(model=label,epoch=e['epoch'],selected=e['epoch']==tr['selected_epoch'],sha256=e['sha256'],
                        max_ratio=e['dev']['max_ratio'],mean_ratio=e['dev']['mean_ratio'],**e['dev']['metrics']))
    evaluation.csvwrite(DOC/'SELECTION.csv',selection)
    write(DOC/'RUNTIME.json',dict(training=training,DDIM=cost,scoring_seconds=time.time()-started,
        total_wall_seconds=time.time()-read(RUN/'START.json')['unix'],
        DDIM_definition='One complete 20-step sampler call; activation-checkpoint backward recomputation is not an additional prediction. Attempted calls include interrupted/OOM retries.'))
    write(DOC/'ENDPOINT_INVARIANCE.json',dict(ordered_coordinates_max_abs_m=barrier['ordered_endpoint_max_abs_m'],
        metric_max_abs_px=endpoint_metric_max,cross_seed_max_abs_m=barrier['cross_seed_endpoint_max_abs_m'],
        atol_m=ATOL,rtol=RTOL,metric_atol_px=ATOL,passed=True))
    write(DOC/'SCORE_RECEIPT.json',dict(global_seal_sha256=digest(RUN/'ALL_PREDICTIONS_SEALED.json'),
        unique_windows=1999,window_seed_pairs=9995,Full_max_replay_difference_px=full_max,additional_training_runs=2,
        training_updates_B1_B2_Line=0,DDIM=cost,
        outputs={p.name:digest(p) for p in DOC.glob('*.csv')}))
    report(summary,pairs,training,cost)
    write(DOC/'COMPLETE.json',dict(status='scored',unix=time.time(),README_sha256=digest(DOC/'README.md'),score_receipt_sha256=digest(DOC/'SCORE_RECEIPT.json')))
    progress('SCORED',DDIM=cost)


def report(summary,pairs,training,cost):
    lookup={(r['model'],r['group']):r for r in summary};pair={(r['variant'],r['group']):r for r in pairs}
    lines=['# SDD 原生 Direct-K20 组件消融','',
        '两个学生结构消融分别训练一次；桥内开关是冻结 S24 的推理干预。所有差值均为“变体−Full”，单位为原图像素，正值表示移除组件后误差增大。每个推理种子独立评 K20。','']
    for title,labels in [('表 1：学生联合终点构造',('Full','S1','S2')),('表 2：固定终点的轨迹生成',('Full','B1','B2','Line'))]:
        lines+=['## '+title,'']
        for group in ('all','N=2-8','N=1','N>=9'):
            lines += [f'### {group}：{COUNTS[group][0]} 窗 / {COUNTS[group][1]} 人次','',
                '| 变体 | JADE (px) | JFDE (px) | minADE (px) | minFDE (px) |','|---|---:|---:|---:|---:|']
            for label in labels:
                r=lookup[label,group];lines.append('| '+' | '.join([label]+[f"{r[m+'_px']:.4f} ± {r[m+'_sd_px']:.4f}" for m in METRICS])+' |')
            lines+=['']
    lines+=['## 同种子配对变化','', '| 分组 | 变体−Full | ΔJADE | ΔJFDE | ΔminADE | ΔminFDE |','|---|---|---:|---:|---:|---:|']
    for r in pairs:
        lines.append('| '+' | '.join([r['group'],r['variant']]+[f"{r[m+'_delta_px']:+.4f} ± {r[m+'_delta_sd_px']:.4f}" for m in METRICS])+' |')
    lines+=['','## 组件的实测作用','']
    for label,title in [('S1','关闭槽内邻居消息'),('S2','解除跨人查询对齐')]:
        r=pair[label,'N=2-8']
        lines.append(f"- {title}：523 个 2–8 人窗的 ΔJFDE={r['JFDE_delta_px']:+.4f} px，ΔminFDE={r['minFDE_delta_px']:+.4f} px；ΔL={r['L_delta_px']:+.4f} px，ΔG={r['G_delta_px']:+.4f} px。L/G 按窗等权，minFDE 按有效人次加权。")
    for label,g,title in [('B1','all','关闭运动与地图反馈（全体）'),('B1','N=1','关闭运动与地图反馈（单人）'),('B2','N=2-8','关闭未来成对几何偏置（2–8 人）'),('Line','all','固定终点直线参照（全体）')]:
        r=pair[label,g];lines.append(f"- {title}：ΔJADE={r['JADE_delta_px']:+.4f} px，ΔminADE={r['minADE_delta_px']:+.4f} px。")
    inv=read(DOC/'ENDPOINT_INVARIANCE.json')
    lines+=['','## 终点与协议核验','',f"有序末帧最大坐标差（m）：`{inv['ordered_coordinates_max_abs_m']}`。JFDE/minFDE 最大逐窗差（px）：`{inv['metric_max_abs_px']}`。全部通过原生 atol=rtol=1e−6 检查。",'',
        'JADE/JFDE 先在同一槽内对有效行人求均值，再分别选最优槽，按窗等权；minADE/minFDE 逐人分别择槽，按人次加权。像素换算使用每个视频自己的尺度。五种子标准差（ddof=1）只反映固定权重的推理波动；未将五次 K20 合并成 K100。N≥9 只有 4 窗，仅作描述。',
        '', 'S2 的查询排列只依赖实验盐、观测窗口起点及稳定行人 ID，单人恒等。它作用在 personal 编码之前，与事后输出轨迹置乱不同。桥内干预保留原有槽位及噪声键，Full 的 9,995 份预测直接复用。',
        '', '## 成本、恢复与归档','',f'实际新增学生训练：2 次，S1 选第 {training["S1"]["selected_epoch"]} 轮，S2 选第 {training["S2"]["selected_epoch"]} 轮。均完成 24 轮，仅在预定四轮开发评估选模。',
        '',f'实际 DDIM 调用（attempted/completed）：`{cost}`。Line 新增 DDIM 为 0。中断重试计入调用日志；单次可导 DDIM 的反向重算另属于训练计算。',
        '', '全部完成轮次、optimizer、RNG、数据顺序、轨迹抽样状态、游标及 last 均留在主机。TOP5 索引只排列四个预定开发评估轮，全部 24 轮权重均保留，没有虚构第五个已验证轮次。',
        '', '运行：`bash direct_k20/sdd/component_ablation/run.sh`。独立控制器自动处理训练、预测封存、统一评分及 GitHub 推送。配置、选轮、哈希、像素配对表、运行日志及收据附于本目录；原始轨迹与权重留在主机。']
    (DOC/'README.md').write_text('\n'.join(lines)+'\n')

if __name__=='__main__':run()
