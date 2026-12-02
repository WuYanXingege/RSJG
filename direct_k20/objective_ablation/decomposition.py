"""Window-equal endpoint decomposition; never substitute person-weighted minFDE."""
import statistics
from .common import GROUPS,COUNTS,MODELS,SEEDS,METRICS,csvwrite,in_group,require


def summarize(windows):
    perseed=[];summary=[];paired=[];maximum=0.
    for g in GROUPS:
        for seed in SEEDS:
            rows=[r for r in windows if r['seed']==seed and in_group(r['people'],g)]
            for label in MODELS:
                v=dict(model=label,seed=seed,group=g,windows=len(rows),people=sum(r['people'] for r in rows))
                for m in ('JFDE','L','G'):
                    v[m+'_m']=statistics.mean(r[label+'_'+m] for r in rows) if rows else None
                if rows:
                    error=abs(v['JFDE_m']-v['L_m']-v['G_m']);maximum=max(maximum,error)
                    require(error<1e-12,'group J=L+G mismatch')
                perseed.append(v)
        for label in MODELS:
            rows=[r for r in perseed if r['group']==g and r['model']==label]
            v=dict(model=label,group=g,windows=COUNTS[g][0],people=COUNTS[g][1])
            for m in ('JFDE','L','G'):
                a=[r[m+'_m'] for r in rows if r[m+'_m'] is not None]
                v[m+'_mean_m']=statistics.mean(a) if a else None
                v[m+'_sample_sd_m']=statistics.stdev(a) if a else None
            summary.append(v)
        for label in MODELS[:2]:
            v=dict(contrast='Full - '+label,group=g,windows=COUNTS[g][0],people=COUNTS[g][1])
            for m in ('JFDE','L','G'):
                vals=[]
                if COUNTS[g][0]:
                    for seed in SEEDS:
                        match={r['model']:r for r in perseed if r['seed']==seed and r['group']==g}
                        vals.append(100*(match['Full'][m+'_m']-match[label][m+'_m']))
                v[m+'_mean_cm']=statistics.mean(vals) if vals else None
                v[m+'_sample_sd_cm']=statistics.stdev(vals) if vals else None
            if COUNTS[g][0]:require(abs(v['JFDE_mean_cm']-v['L_mean_cm']-v['G_mean_cm'])<1e-10,'paired group identity differs')
            paired.append(v)
    csvwrite('LG_PER_SEED.csv',perseed);csvwrite('LG_SUMMARY.csv',summary);csvwrite('LG_PAIRED.csv',paired)
    return dict(max_J_minus_LG_abs_m=maximum,group_weight='window-equal',marginal_minFDE_weight='people; see main table')
