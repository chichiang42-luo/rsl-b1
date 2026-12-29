"""Extra arithmetic and file checks. No fitting of experimental models."""
import json,sys
from pathlib import Path
import numpy as np,torch
from scipy.stats import t
from compile_results import compile_all,truth_check,O
from provenance import P,ROOT,sha,save
from execute import read,W,SEEDS,LOG,check
from evaluate import STRICT
from minimal_core import load,curves,tensor,operator
from minimal_core.core import quotient,signature
def numerical(tables,dec):
    q=tables['paired_stats']
    check();metrics={}
    m,cp=load(P/'minimal_core/candidate.pt')
    assert cp['meta']['group']=='A1' and cp['meta']['seed']==SEEDS[0]
    x=np.load(P/'minimal_core/demo.npy')
    z=tensor(x);u,f=quotient(z);v=torch.linspace(-1,1,64)
    restored=u*f[:,1,None,None,None]+f[:,0,None,None,None]+v*f[:,2,None,None,None]+v[:,None]*f[:,3,None,None,None]
    metrics['reconstruction_max']=float((z-restored).abs().max())
    assert metrics['reconstruction_max']<1e-5
    direct=[]
    for im in x.astype(float)/255:
        border=np.r_[im[0],im[-1],im[1:-1,0],im[1:-1,-1]]
        j=im-np.median(border)
        direct.append([((j[:,:64-k]*j[:,k:]).sum()+(j[:64-k]*j[k:]).sum())/(2*(j*j).sum()) for k in range(64)])
    metrics['direct_fft_max']=float(np.max(abs(curves(x).numpy()-direct)))
    assert metrics['direct_fft_max']<2e-6
    rr=np.random.default_rng(187).uniform(3,28,(3,200))
    op=cp['op'];zz=rr/op['scale']+op['origin']
    pred=operator(*zz,op);ans=rr[2]*rr[1]/rr[0]
    metrics['conjugacy_max']=float(abs((pred-op['origin'])*op['scale']-ans).max())
    assert metrics['conjugacy_max']<1e-10
    # Independent check of the tests with the explicit t formula.
    n=len(SEEDS);mx=0
    for r in q.itertuples():
        deviation=(r.ci_hi-r.ci_lo)/(2*t.ppf(.975,n-1))
        if deviation<1.e-13:continue
        stat=(r.difference-r.margin)/deviation
        p=t.cdf(stat,n-1) if r.margin else 2*t.sf(abs(stat),n-1)
        mx=max(mx,float(abs(p-r.p)))
    assert mx<1e-8
    metrics.update(paired_p_max=mx,contrasts=len(q))
    for seed in SEEDS:
        path=W/f'feedback_{seed}.pt'
        bundle=torch.load(path,weights_only=True,map_location='cpu')
        assert all(torch.equal(v,bundle['laws']['C4'][k]) for k,v in bundle['laws']['Init'].items())
        for group in ('A0','A1','A2','A6'):
            model,cp=load(W/f'{group}_{seed}.pt')
            assert signature(model.F)==cp['meta']['law_hash']
    # Re-evaluate all primary paired differences directly without pandas grouping.
    d={k:[] for k in q[q.family.isin(['H1','H2','H3'])].name}
    for seed in SEEDS:
        def vals(df,group,metric):
            return [getattr(r,metric) for r in df.itertuples() if r.seed==seed and r.group==group and getattr(r,'test',None) in [*STRICT,None]]
        for k in d:
            if k.startswith('NI_'):
                df=tables['ood_generalization'];a,b,m='A3',k.split('_')[1],'relation'
            elif len(k)==1:
                df=tables['coevolution_final'];a='C3'
                b={'A':'Init','B':'C0','C':'Init','D':'C4'}[k];m='law_mse' if k in 'AB' else 'encoder_mse'
            else:
                df=tables['encoder_internalization'];a,b,m=k.split('_')
            d[k].append(sum(vals(df,a,m))/len(vals(df,a,m))-sum(vals(df,b,m))/len(vals(df,b,m)))
    max_pair_delta=max(abs(np.mean(v)-q.loc[q.name==k,'difference'].item()) for k,v in d.items())
    assert max_pair_delta<1.e-10
    metrics.update(primary_paired_diff_max=max_pair_delta,primary_tests=len(d),checkpoint_count=len(list(W.glob('*.pt'))),
                   original_run_exceptions=len(read(LOG)['failures']),historical_weight_retraining=False)
    return metrics
if __name__=='__main__':
    tables,dec=compile_all()
    res=numerical(tables,dec)
    save(O/'consistency.json',res);print(res)
