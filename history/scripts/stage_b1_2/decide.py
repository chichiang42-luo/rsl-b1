from .evaluate import *
def load(name):return pd.read_csv(O/(name+'.csv'))
def aligned(t,a,s,n,test='fresh'):return np.load(E/label(t,a,s)/f'{test}_{n}_align.npy')
def rates(y,u,d):
    ix=y.argsort();r=y[ix]
    j=np.searchsorted(r,r+d).clip(1,len(r)-1)
    j-=(abs(r[j-1]-r-d)<abs(r[j]-r-d)).astype(int)
    ok=abs(r[j]-r-d)<.025
    return r[ok],(u[ix[j]]-u[ix])[ok]/(r[j]-r)[ok]
def info(r):
    return min(r.u_nl_r2,r.q_nl_r2)>=.8 and min(r.train_var,r.q_var)>1e-6 and not r.collapsed and min(r.zero_rmse,r.random_rmse,r.shuffled_rmse)>=1.1*r.transfer_rmse
def go():
    for k in ['math','prepared','registration','inference','evaluated','paths','power_fit','freeze']:verify(k)
    f=load('metrics_by_seed');d=f.query("relation=='add'");b=load('transfer_metrics');i=load('intrinsic_metrics')
    assert not f.duplicated(['tag','arch','seed','test','method','relation']).any()
    assert len(list(CP.glob('*.pt')))==118 and len(d)>0
    keys=['tag','arch','seed','test','method','protocol','relation']
    for name,cols in [('coordinate_metrics','train_var u_var u_rank q_rank q_var collapsed affine_r2 spearman slope_mean slope_sd val_aligned_rmse u_z_residual q_dz_residual u_lin_rmse u_nl_rmse u_nl_r2 q_nl_r2 within_delta_var'),('retrieval_metrics','n recall1 recall5 mrr')]:
        f[keys+cols.split()].to_csv(O/(name+'.csv'),index=False)
    f.groupby([k for k in keys if k!='seed'])[['transfer_rmse','transfer_mae','norm_rmse','mrr','recall1','recall5','u_nl_r2','q_nl_r2','u_z_residual']].agg(['count','mean','std']).pipe(lambda x:x.set_axis(['_'.join(y) for y in x.columns],axis=1)).to_csv(O/'metrics_summary.csv')
    y=np.load(F/'fresh_r.npy')
    dist=[]
    for r in d[d.tag.isin(TAGS)&(d.test=='fresh')].itertuples():
        n=r.method
        p=E/label('Uniform',r.arch,42)/f'fresh_{n}_align.npy'
        if not p.exists():continue
        u=aligned(r.tag,r.arch,42,n)
        v=np.load(p)
        ref=d[(d.tag=='Uniform')&(d.arch==r.arch)&(d.test=='fresh')&(d.method==n)].iloc[0]
        dist.append(dict(tag=r.tag,arch=r.arch,method=n,seed=42,transfer=r.transfer_rmse,change=r.transfer_rmse-ref.transfer_rmse,aligned_rms=rms(u-v),slope_rms=rms(rates(y,u-v,.25)[1]),fixed_change_rms=rms(2*rates(y,u-v,2)[1]),mrr=r.mrr,norm_rmse=r.norm_rmse))
    dist=pd.DataFrame(dist);dist.to_csv(O/'distribution_metrics.csv',index=False)
    bench=read(O/'selection_rules.json')['benchmarks']
    rows=[];effects=[]
    def part(t,test,a,s):return d[(d.arch==a)&(d.seed==s)&(d.tag==t)&(d.test==test)].set_index('method')
    for a,s in product(ARCH,SEEDS):
        IDF=part('id','fresh',a,s)
        for n in ['True','Scale','AE-CDF','Sqrt','S1']:
            def gate(g,passed,context='',**extra):
                rows.append(dict(arch=a,seed=s,method=n,gate=g,context=context,passed=bool(passed),**extra))
            def compare(t,test,g,extra=True):
                z=part(t,test,a,s);r=z.loc[n]
                comp=z.loc[[k for k in bench if k in z.index and k!=n]]
                px=comp.transfer_rmse.min();norm=comp.norm_rmse.min();mrr=comp.mrr.max()
                ok=(r.transfer_rmse<=.02 and r.norm_rmse<=.005 and r.mrr>=.99) if px<=.02 else (r.transfer_rmse<=px*.9 and r.norm_rmse<=norm*.9 and r.mrr>mrr)
                if n in ['Sqrt','S1']:ok=r.transfer_rmse<=.3 and r.mrr>=.8
                gate(g,ok and info(r) and extra,t+'-'+test,information=info(r),rmse=r.transfer_rmse,best_px=px,best=comp.transfer_rmse.idxmin(),best_norm=norm,best_mrr=mrr,diff=r.transfer_rmse-px,vs_sqrt=r.transfer_rmse-z.loc['Sqrt'].transfer_rmse,extra=bool(extra))
            if n in ['Sqrt','S1']:
                for t,test in [('id','fresh'),('id','shift'),('gap','gap')]:compare(t,test,'G7')
                continue
            if n!='AE-CDF':
                sub=i[(i.tag=='id')&(i.test=='fresh')&(i.arch==a)&(i.seed==s)&(i.scale=='seen')].set_index('method')
                gate('G1',sub.loc[n].normalized<=.2,'fresh',prediction=sub.loc[n].normalized,AE=sub.loc['AE'].normalized,StatPC=sub.loc['StatPC'].normalized)
            compare('id','fresh','G2')
            if n=='True':
                c=IDF.loc[['AE','Preserve','Shuffled','StatPC']]
                r=IDF.loc[n]
                gate('G3',info(r) and r.transfer_rmse<=.9*c.transfer_rmse.min() and r.mrr>=c.mrr.max(),'fresh',information=info(r),best_px=c.transfer_rmse.min(),best_mrr=c.mrr.max())
                for q in [*c.index,'ConstantTarget','RandomTarget','ACLength','Sqrt','S1']:
                    effects.append(dict(arch=a,seed=s,control=q,difference_px=r.transfer_rmse-IDF.loc[q].transfer_rmse,relative_gain=1-r.transfer_rmse/IDF.loc[q].transfer_rmse,delta_mrr=r.mrr-IDF.loc[q].mrr))
            compare('id','shift','G4')
            if s==42:
                for t in TAGS:
                    q=dist[(dist.tag==t)&(dist.arch==a)&(dist.method==n)].iloc[0]
                    compare(t,'fresh','G4',abs(q.change)<=.15 and q.aligned_rms<=.2)
            mixed=b[(b.tag=='gap')&(b.test=='fresh')&(b.arch==a)&(b.seed==s)&(b.method==n)&(b.relation=='add')&b.subset.isin(['start_only','end_only'])]
            assert len(mixed)==2
            compare('gap','gap','G5',mixed.norm_rmse.max()<=.25 and mixed.transfer_rmse.max()<=1.5*IDF.loc[n].transfer_rmse+.05)
    g=pd.DataFrame(rows)
    table(O/'causal_controls/paired.csv',effects)
    pd.DataFrame(effects).groupby(['arch','control']).difference_px.agg(['mean','std',lambda z:z.mean()/z.std()]).rename(columns={'<lambda_0>':'paired_dz'}).to_csv(O/'causal_controls/effects.csv')
    summary={}
    for n,z in g.groupby('method'):
        gates={k:dict(passed=int(v.passed.sum()),total=len(v)) for k,v in z.groupby('gate')}
        if n not in ['Sqrt','S1']:
            six=z[z.gate.isin(['G2','G5'])].groupby(['arch','seed']).passed.all()
            gates['G6']=dict(passed=int(six.sum()),total=len(six))
        summary[n]=dict(gates=gates,passed=bool(z.passed.all()))
    valid=any(summary[n]['gates'][k]['passed']==6 for n in ['True','Scale'] for k in ['G1','G2'])
    result='PASS' if summary['True']['passed'] else 'PARTIAL' if valid else 'FAIL'
    table(O/'gates.csv',rows+[dict(gate='G0',passed=True,context='hash, replay, FFT, mathematical controls, dedup, frozen inference')]+[dict(gate='G6',method=n,passed=q['gates']['G6']['passed']==6,context='all seeds both encoders G2+G5') for n,q in summary.items() if 'G6' in q['gates']]+[dict(gate='G7',method=n,passed=q['passed'],context='protocol aggregate') for n,q in summary.items()]+[dict(gate='G8',context=result,passed=result=='PASS')])
    save(O/'summary.json',dict(verdict=result,stage_b2=False,configs=118,images=2364,rows=len(f),detail=len(b),structure=len(i),protocols=summary))
    print(read(O/'summary.json'))
if __name__=='__main__':go()
