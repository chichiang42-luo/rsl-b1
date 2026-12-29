from .design import *
import pandas as pd
def export(df,name):
    p=O/(name+'.csv');p.parent.mkdir(exist_ok=True,parents=True)
    df.to_csv(p,index=False,encoding='utf-8-sig')
def aligned(r):
    return np.load(E/key((r.tag,r.arch,r.seed))/f'{r.test}_{r.method}_{r.steps}_{r.coord}.npz')['aligned']
def pareto(z):
    q=z[['fresh','shift','deploy_params','total_us']].values
    assert np.isfinite(q).all()
    return [not ((q<=x).all(1)&(q<x).any(1)).any() for x in q]
def result(n,k):return 'PASS' if n==k else 'PARTIAL' if n else 'FAIL'
def valid(r):
    return bool(r.transfer_rmse<=.3 and r.mrr>=.8 and r.train_var>1e-6 and min(r.zero_rmse,r.random_rmse,r.shuffled_rmse)>=1.1*r.transfer_rmse and r.invalid<=.01)
def decide():
    df=pd.read_csv(O/'metrics_by_seed.csv')
    detail=pd.read_csv(O/'transfer_metrics.csv')
    m=df.query("tag=='id' and test=='fresh' and steps==6400")
    z=m[(m.coord=='a')|(m.method=='Correlation')].copy()
    export(z,'constraint_metrics')
    export(z[z.method.isin(SH)],'coverage_metrics')
    export(df.query("tag=='id' and test=='fresh' and method in ['Scale','Correlation']"),'long_training/trajectory')
    keys=['tag','arch','test','method','coord','steps','protocol']
    summary=df.groupby(keys)[['transfer_rmse','transfer_mae','point_rmse','norm_rmse','mrr','observed_norm','unseen_norm','composition_rmse','u_lin_rmse','u_nl_rmse','scale_cv','slope_sd','violation']].agg(['mean','std','count'])
    summary.columns=['_'.join(k) for k in summary.columns]
    export(summary.reset_index(),'metrics_summary')
    out=[]
    for _,g in df[df.tag.isin(SUB)&(df.test=='fresh')&(df.coord!='u').where(df.method=='Scale',True)].groupby(['arch','seed','method','coord']):
        assert len(g)==4
        ref=g[g.tag=='Uniform'].iloc[0];base=aligned(ref)
        for r in g.itertuples():
            out.append(dict(**{k:getattr(r,k) for k in keys+['seed','transfer_rmse','observed_norm','slope_mean','slope_sd','u_lin_rmse','mrr']},delta=r.transfer_rmse-ref.transfer_rmse,curve_rms=float(np.mean((aligned(r)-base)**2)**.5)))
    dist=pd.DataFrame(out);export(dist,'distribution_metrics')
    timing=pd.read_csv(O/'complexity/timing.csv')
    values=[]
    for r in timing.itertuples():
        a=r.arch if r.arch!='pixels' else 'cnn';method=r.method
        group=df.query("arch==@a and seed==42 and tag=='id' and method==@method and steps in [0,6400]")
        group=group[group.coord=='a'] if len(group)>2 else group
        values.append(dict(zip(group.test,group.transfer_rmse)))
    cost=pd.concat([timing,pd.DataFrame(values)],axis=1)
    cost['pareto']=pareto(cost);cost.loc[cost.arch!='pixels','neural_pareto']=pareto(cost[cost.arch!='pixels'])
    export(cost,'complexity_metrics')
    records=[];effects=[]
    for a,s in product(ARCH,SEEDS):
        sub=df.query('arch==@a and seed==@s')
        def row(t='id',test='fresh',name='Scale',coord='a',k=6400):
            f=sub.query("tag==@t and test==@test and method==@name and coord==@coord and steps==@k")
            assert len(f)==1
            return f.iloc[0]
        pos=row();early=row(k=400);raw=row(coord='u');free=row(name='Correlation',coord='u');c1=row(name='PositiveFree')
        density=dist.query("arch==@a and seed==@s and method=='Scale'")
        points=[row(test='shift')]+[row(t) for t in SUB]+[row(t,'gap') for t in ['FullGap','DownstreamGap']]
        mixed=detail.query("arch==@a and seed==@s and method=='Scale' and coord=='a' and tag in ['DownstreamGap','FullGap'] and ((test=='fresh' and subset in ['start_only','end_only','cross']) or (test=='gap' and subset=='deep'))")
        assert len(mixed)==8
        g2=pos.transfer_rmse<=.30 and pos.transfer_rmse<early.transfer_rmse
        g3=pos.transfer_rmse<=.90*c1.transfer_rmse and pos.mrr>=c1.mrr
        g4=valid(pos)
        g5=g4 and row(test='shift').transfer_rmse<=.30 and cost.query("arch==@a and method=='Scale'").iloc[0].h_params<=2100
        g6=all(r.transfer_rmse<=.3 and r.mrr>=.8 for r in points) and density.delta.abs().max()<=.15 and mixed.transfer_rmse.max()<=.45
        records.append(dict(arch=a,seed=s,G2=g2,G3=g3,G4_raw=valid(raw),G4_native=g4,G5=g5,G6=g6,G7=g2 and g3 and g4 and g6,W=valid(row(name='S1',coord='u',k=1600)),fixed_equivalent=pos.transfer_rmse<=row(name='ACLength',coord='fixed',k=0).transfer_rmse+.02,max_density_drift=density.delta.abs().max(),max_mixed=mixed.transfer_rmse.max(),max_ood=max(r.transfer_rmse for r in points),min_ood_mrr=min(r.mrr for r in points)))
        for label,r in [('400',early),('Free',free),('PositiveFree',c1),('raw',raw),('S1',row(name='S1',coord='u',k=1600)),('ACLength',row(name='ACLength',coord='fixed',k=0))]:
            effects.append(dict(arch=a,seed=s,reference=label,difference=pos.transfer_rmse-r.transfer_rmse))
    g=pd.DataFrame(records)
    export(g,'gate_by_seed')
    eff=pd.DataFrame(effects)
    export(eff,'constraint_ablation/paired')
    ef=eff.groupby(['arch','reference']).difference.agg(['mean','std']).reset_index()
    ef['dz']=ef['mean']/ef['std'];export(ef,'constraint_ablation/effects')
    p=pd.read_csv(O/'identifiability_metrics.csv')
    best=p.loc[p.groupby(['coverage','form','split']).val.idxmin()]
    export(best,'identifiability/minima')
    count=int((abs(best.query("form=='Ratio' and coverage in ['Scale','Dense32']").alpha-1)<=.125).sum())
    gates=[dict(gate='G0',passed=1,total=1,status='PASS'),dict(gate='G1',passed=count,total=4,status='PASS' if count==4 else 'PARTIAL')]
    for k in g.columns[2:11]:
        num=int(g[k].sum())
        gates.append(dict(gate=k,passed=num,total=6,status=result(num,6)))
    final='PASS' if count==4 and g[['G2','G3','G4_native','G5','G6','G7']].all().all() else 'PARTIAL' if g.G2.all() or g.G3.all() or g.G4_native.sum()>=3 else 'FAIL'
    gates.append(dict(gate='G8',status=final))
    table(O/'gates.csv',gates)
    save(O/'summary.json',dict(verdict=final,stage_b2=False,training=80,steps=6400,history_exact=16,new=1905,stress=1024,rows=len(df),detail=len(detail),gates=gates,primary=z[z.method=='Scale'].groupby('arch').transfer_rmse.agg(['mean','std']).to_dict('index')))
    print(read(O/'summary.json'))
if __name__=='__main__':
    for k in ['evaluation','design','scoring','registered','freeze','images','math','validation']:verify(k)
    decide()
