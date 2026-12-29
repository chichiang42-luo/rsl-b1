from pathlib import Path
from itertools import product
import numpy as np,pandas as pd,json
R=Path('B14')
def csv(n):return pd.read_csv(R/(n+'.csv'))
def export(n,rows):pd.DataFrame(rows).to_csv(R/(n+'.csv'),index=False)
df=csv('metrics');sub=csv('strata');comp=csv('composition');eq=csv('equiv')
profiles=csv('profiles');cost=csv('complexity');trace=csv('trajectory');reps=csv('representations')
checks=json.loads((R/'checks.json').read_text())
assert checks['verified']==len(df)
def status(items):
    x=pd.Series(items).dropna()
    return 'NA' if not len(x) else 'PASS' if x.all() else 'PARTIAL' if x.any() else 'FAIL'
def one(d):
    assert len(d)==1,d
    return d.iloc[0]
def good(r):return r.rmse<=.30 and r.mrr>=.80
def valid(r):return good(r) and r.train_var>1e-6 and r.invalid<=.01 and min(r.zero,r.random,r.shuffle)>=1.10*r.rmse
fixed=one(df.query("method=='AC' and test=='fresh'"))
gates=[];paired=[];abl=[];details=[];failures=[]
for a,s in product(['cnn','vit'],[42,43,44]):
    g=df.query('arch==@a and seed==@s')
    def row(n='Dense64',t='id',test='fresh',k=6400):
        return one(g.query('method==@n and tag==@t and test==@test and step==@k'))
    b=dict(arch=a,seed=s);p=row();five=row('Scale');pos=row('PositiveFree')
    for n in ['Scale','Dense32','Medium16','Random','Rand64','Free49','PositiveFree','Correlation','Soft10','Log','Shape']:
        v=row(n)
        paired.append(dict(**b,reference=n,rmse64_minus_ref=p.rmse-v.rmse,mrr64_minus_ref=p.mrr-v.mrr,ref_minus_five=v.rmse-five.rmse,ref_mrr_minus_five=v.mrr-five.mrr,passes=valid(v)))
    for less,more in [('Scale','Shape'),('PositiveFree','Soft10'),('Free49','PositiveFree'),('PositiveFree','Scale'),('Scale','Soft10'),('Log','Scale'),('Scale','Log'),('Scale','Dense64'),('Dense32','Dense64')]:
        u,v=row(less),row(more)
        abl.append(dict(**b,alternative=less,reference=more,delta=u.rmse-v.rmse,delta_mrr=u.mrr-v.mrr,valid=valid(u),noninferior=valid(u) and u.rmse-v.rmse<=.03 and u.mrr-v.mrr>=-.02))
    sel=sub.query('arch==@a and seed==@s and step==6400 and method=="Dense64"')
    amps=sel.query("tag=='id' and test=='fresh' and subset in ['small','medium','large','positive','negative','edge']")
    path=comp.query("arch==@a and seed==@s and method=='Dense64' and tag=='id' and step==6400 and cohort=='all'")
    assert len(amps)==6 and len(path)==5
    mix=sel.query("tag in ['FullGap','DownstreamGap'] and ((test=='gap' and subset=='deep') or (test=='fresh' and subset in ['C_only','D_only','cross']))")
    assert len(mix)==8
    dist=[row(t=t) for t in ['Uniform','HighRadius','LowRadius','Bimodal','DownstreamGap']]
    drift=max(abs(r.rmse-dist[0].rmse) for r in dist)
    points=dist+[row(test='shift'),row(t='DownstreamGap',test='gap'),row(t='FullGap',test='gap')]
    vis=['background','foreground','contrast']
    ratios=[row(t='E2',test=k).rmse/row(test=k).rmse for k in vis]
    z=eq.query("arch==@a and seed==@s and method=='Dense64'")
    assert len(z)==2
    G9=None
    if s==42:
        def pilot(n,k='fresh'):return row(n,'pilot',k,512)
        candidates=[];gr=[]
        for n in ['F1','F2','F3']:
            f=pilot(n);r=one(reps.query("arch==@a and method==@n and space=='z_fresh'"))
            grad=trace.query('arch==@a and method==@n').grad
            gr.append(len(grad)==512 and np.isfinite(grad).all() and grad.max()>0)
            candidates.append(good(f) and good(pilot(n,'gap')) and f.rmse<pilot('F0').rmse and min(r.variance,f.train_var)>1e-6)
        G9=all(gr) and any(candidates)
    values=dict(**b,G0=True,G1=five.rmse<=.9*pos.rmse and five.mrr>=pos.mrr,
        G2=p.rmse<=.30 and p.rmse<row(k=400).rmse,G3=valid(p),
        G4=max(p.reverse,amps.rmse.max())<=.45 and (path.rmse<=.30*np.sqrt(path.length)).all(),
        G5=all(good(v) for v in points) and drift<=.15 and mix.rmse.max()<=.45,
        G6=max(ratios)<=.8 and row(t='E2').rmse<=.30,G7=valid(p) and z.max_delta.max()<1e-9 and z.invalid.max()==0,
        G8=p.rmse<=fixed.rmse+.02,G9=G9,G10=False)
    gates.append(values)
    details.append(dict(**b,standard=p.rmse,mrr=p.mrr,max_amp=amps.rmse.max(),max_scaled=(path.rmse/np.sqrt(path.length)).max(),
        max_drift=drift,max_mixed=mix.rmse.max(),max_dist=max(v.rmse for v in points),min_mrr=min(v.mrr for v in points),worst_E2_ratio=max(ratios),
        absolute_E2=max(row(t='E2',test=k).rmse for k in vis)<=.30,simple=valid(p) and row(test='shift').rmse<=.30,
        independent_log=valid(row('Log')),better5=p.rmse<five.rmse,better32=p.rmse<row('Dense32').rmse,all_core=all(values['G'+str(i)] for i in range(8))))
    for t,k in [('id','fresh'),('FullGap','gap'),('id','background'),('E2','background')]:
        with np.load(R/f'eval/{t}_{a}_{s}_Dense64_6400_{k}.npz') as d:
            q=d['q'];y=d['r'];e=d['pred']-y[q[:,3]]
            for i in abs(e).argsort()[-3:]:
                failures.append(dict(**b,tag=t,test=k,trial=i,**dict(zip('ABCD',y[q[i]])),pred=d['pred'][i],error=e[i],rank=d['rank'][i]))
export('paired',paired);export('noninferiority',abl);export('gate_detail',details);export('failures',failures)
by=pd.DataFrame(gates)
for k in by.columns[2:]:by[k]=by[k].map(lambda x:'NA' if x is None else 'PASS' if x else 'FAIL')
export('by_seed',by)
summary=[]
for a in ['cnn','vit','joint']:
    part=pd.DataFrame([g for g in gates if g['arch']==a or a=='joint'])
    for k in part.columns[2:]:
        v=part[k].dropna()
        summary.append(dict(arch=a,gate=k,passed=int(v.sum()),tested=len(v),result=status(v)))
export('gates',summary)
verdict='PASS' if by.G10.eq('PASS').all() else 'PARTIAL' if by.G0.eq('PASS').all() and by.G3.eq('PASS').sum()>=3 else 'FAIL'
print(by.to_string(index=False));print(verdict)
keys=['tag','arch','seed','method','step']
wide=df.pivot(index=keys,columns='test',values='rmse').reset_index()
p=cost.merge(wide,on=keys)
p['params']=p.encoder+p['head'];p['MAC']=p.enc_MAC+p.head_MAC
p=p.dropna(subset=['fresh','shift']).copy()
for name,frame in [('front',p),('neural',p[p.arch!='pixels'])]:
    q=frame[['fresh','shift','params','us']].values
    p.loc[frame.index,name]=[not ((q<=v).all(1)&(q<v).any(1)).any() for v in q]
export('pareto',p)
export('summary',df.groupby(['tag','arch','method','step','test'])[['rmse','mae','mrr','recall1','recall5','failure','reverse','single']].agg(['mean','std']).reset_index())
(R/'verdict.json').write_text(json.dumps(dict(result=verdict,stage_B2=False,full_runs=114,pilot=10,worker_s=cost.seconds.sum(),prep_s=cost.prep.sum(),scored=len(df),strata=len(sub),compositions=len(comp)),indent=2))
