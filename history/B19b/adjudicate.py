"""Preregistered, seed-level decisions. All errors smaller is better."""
import numpy as np,pandas as pd
from scipy import stats
from evaluate import SEEDS,STRICT
MARGIN=.05
def digest(a,b,family,name,margin=0):
    assert list(a.index)==list(b.index)==list(SEEDS)
    d=(a-b).to_numpy();n=len(d);assert np.isfinite(d).all()
    def ci(x):
        h=stats.t.ppf(.975,n-1)*np.std(x,ddof=1)/np.sqrt(n)
        return x.mean()-h,x.mean()+h
    lo,hi=ci(d);l1,h1=ci(a);l2,h2=ci(b)
    if np.std(d)>1e-14:
        p=stats.ttest_1samp(d,margin,alternative='less' if margin else 'two-sided').pvalue
    else:p=1.
    return dict(family=family,name=name,n=n,mean=a.mean(),lo=l1,hi=h1,ref=b.mean(),ref_lo=l2,ref_hi=h2,
                difference=d.mean(),ci_lo=lo,ci_hi=hi,margin=margin,p=p,
                wilcoxon_p=stats.wilcoxon(d-margin).pvalue if np.any(d!=margin) else 1.,
                wins=int(sum(d<0)),below_margin=int(sum(d<margin)))
def adjudicate(ops,probes,co,bridge,meta):
    def vec(frame,g,m):
        v=frame[frame.group==g].groupby('seed')[m].mean()
        assert tuple(v.index)==SEEDS and np.isfinite(v.values).all()
        return v
    main=ops[(ops.tier==2)&(((ops.group.isin(['A3','A0','A2','A6']))&(ops.method=='Op3'))|
               ((ops.group.isin(['A4','A5']))&(ops.method=='physical'))|((ops.group=='A1')&(ops.method=='Op0')))]
    assert len(main)==len(SEEDS)*7*7
    t=main[main.test.isin(STRICT)]
    u=probes[probes.test.isin(STRICT)]
    rows=[]
    def pair(df,x,y,m,f,k,b=0):rows.append(digest(vec(df,x,m),vec(df,y,m),f,k,b))
    for y in ('A0','A4','A5'):pair(t,'A3',y,'relation','H1','NI_'+y,MARGIN)
    for g in ['A1','A2']:
        for y in ['A5','A6']:
            for m in ['single','relation']:pair(u,g,y,m,'H2',g+'_'+y+'_'+m)
    for letter,ref,m in [('A','Init','law_mse'),('B','C0','law_mse'),('C','Init','encoder_mse'),('D','C4','encoder_mse')]:
        pair(co,'C3',ref,m,'H3',letter)
    for y in ['SSL','SUP','ANALYTIC']:pair(bridge,'RSL',y,'rmse','bridge',y)
    for y in ['A0','A2','A4','A5','A6']:
        pair(t,'A3',y,'relation','secondary','ops_'+y)
        pair(u,'A1',y,'relation','secondary','probe_'+y)
    for m in ['add','mul','add4','mul4']:
        pair(t,'A3','A1',m,'secondary','op3_'+m)
    for y in ['C0','C1','C2','C4']:pair(co,'C3',y,'system_mse','secondary','system_'+y)
    for y in ['Rand','Weak']:
        for m in ['law_mse','common_first_step','common_pre_axis_mse','common_post_axis_mse']:
            pair(co,'Later',y,m,'secondary',m+'_'+y)
    for y in ['Rand','Weak','Later']:
        for m in ['common_post_mse','common_soft_mse','common_post_axis_mse']:
            before='common_pre_axis_mse' if 'axis' in m else 'common_pre_mse'
            rows.append(digest(vec(co,y,m),vec(co,y,before),'secondary',y+'_'+m))
    a=pd.DataFrame(rows)
    for fam,df in a.groupby('family'):
        o=df.sort_values('p')
        a.loc[o.index,'holm']=np.minimum(1,np.maximum.accumulate(o.p.to_numpy()*np.arange(len(o),0,-1)))
    a['meets']=(a.holm<.05)&(a.difference<a.margin)&(a.below_margin>=4)
    def success(f):return dict(zip(a.name[a.family==f],a.meets[a.family==f].map(bool)))
    t1=success('H1');score=main[main.group=='A3']
    reg=score[score.test=='gap_right'];new=score[score.test=='double']
    check=score[score.test.isin((*STRICT,'gap_right'))]
    t1.update(gap_add=bool(reg['add'].mean()<=.30),gap_mul=bool(reg['mul'].mean()<=.30),
        double_add=bool(new['add'].mean()<=.35),double_mul=bool(new['mul'].mean()<=.35),
        stable=bool(not check.collapse.any() and check.filter(regex='^illegal_').max().max()<.01 and check.filter(regex='^nonfinite_').max().max()==0),
        cost=bool(meta.deploy_params.max()<=1.01*meta.deploy_params.min() and meta.enc_samples.nunique()==1 and meta.gflops_total.max()<=1.10*meta.gflops_total.min()))
    t2=success('H2');t3=success('H3')
    def verdict(q,partial):return 'PASS' if all(q.values()) else ('PARTIAL' if partial else 'FAIL')
    dec=dict(H1=verdict(t1,t1['stable'] and (t1['double_add'] or t1['double_mul'] or sum(list(t1.values())[:3])>=2)),
             H2=verdict(t2,any(all(v for k,v in t2.items() if k.startswith(g+'_'+ref)) for g in ['A1','A2'] for ref in ['A5','A6'])),
             H3=verdict(t3,any(t3.values())))
    return a,dict(verdict=dec,conditions=dict(H1=t1,H2=t2,H3={**t3,'E':all(t3.values())})),main

