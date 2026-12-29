from .protocol import *
from .metrics import *
import pandas as pd
import itertools
from .formula import execute

def write(df,file):
    df.to_csv(B/file,index=False,encoding='utf-8-sig')
def summary(df,by):
    vals=df.select_dtypes(include=np.number).columns.difference(['seed'])
    agg=df.groupby(by)[vals].agg(['mean','std'])
    agg.columns=['_'.join(c) for c in agg.columns]
    return agg.reset_index()

def alignment(forms):
    lookup={};rows=[]
    for f in sorted(forms,key=lambda a:a['seed']):
        ds,ar,k=f['dataset'],f['arch'],f['method']
        p=B/'evaluations'/ds/ar/str(f['seed'])/(k+'.npz')
        z=np.load(p);u=z['train_anchor'].ravel()
        ref=lookup.setdefault((ds,ar,k),[u,None])
        corr=float(np.corrcoef(u,ref[0])[0,1])
        scale=np.sign(corr)*u.std();m=u.mean()
        assert sha(f['file'])==f['sha']
        formula=read(f['file'])
        c,x,y,l,t,r=formula['coefficients']
        # q_new(v,w) = q_old(m+s*v,m+s*w)/s
        co=np.array([(c+m*(x+y)+m*m*(l+t+r))/scale,x+m*(2*l+t),y+m*(2*r+t),scale*l,scale*t,scale*r])
        if ref[1] is None:ref[1]=co
        f.update(aligned_coefficients=co.tolist(),anchor_corr=corr,aligned_distance_to_42=float(np.linalg.norm(co-ref[1])),support=formula['retained'])
        grid=np.array(formula['scan']['a'])
        np.testing.assert_allclose(execute(f['file'],grid,formula['scan']['b']),formula['scan']['q'],atol=1e-12)
        rows.append({**{key:f[key] for key in ['dataset','arch','method','seed','terms','error','aligned_distance_to_42','anchor_corr']},
          'retained':' '.join(f['support']),'jacobian_max':formula['jacobian_norm_max'],'cancellation':formula['cancellation_ratio'],'perturbation':formula['max_local_change'],
          'val_before':formula['pruning']['before_val'],'val_proposed':formula['pruning']['trial_val'],'accepted':formula['pruning']['accepted']})
    save(B/'formula_manifest.json',forms)
    write(pd.DataFrame(rows),'formula_stability.csv')

def collect():
    verify()
    rows=[];details=[];forms=[];gates=[];checks=[];controls=[];extras=[]
    for ds in (ID,OOD):
        tr=np.load(B/'datasets'/ds/'trials.npz')
        quad,y=tr['quad'],tr['y'];a,b,c,d=quad.T
        assert (np.diff(np.sort(quad),axis=1)>0).all()
        assert tr['mismatch'].max()<=.01 and min(abs(y[a]-y[c]))>=.5
        cand=tr['candidates']
        assert (cand[:,0]==quad[:,2:]).all()
        assert (np.diff(np.sort(np.column_stack((a,b,cand.reshape(len(a),-1))),axis=1),axis=1)>0).all()
        assert (abs((y[cand[:,1:,1]]-y[cand[:,1:,0]])-(y[b]-y[a])[:,None])>=.1).all()
        seen=set(read(B/'datasets'/ID/'train_sha256.json'))
        keep=np.array([h not in seen for h in read(B/'datasets'/ds/'test_sha256.json')])
        valid=keep[quad].all(1)
        controls.append(dict(dataset=ds,n_trials=len(a),mismatch_max=float(tr['mismatch'].max()),mismatch_mean=float(tr['mismatch'].mean()),n_disjoint=int(valid.sum()),
            random_recall1=1/32,random_recall5=5/32,random_mrr=float(np.mean(1/np.arange(1,33))),**prefixes(recall(tr['pixel_ranks']),'pixel_')))
        for arch,seed in itertools.product(['cnn','vit'],[42,43,44]):
            directory=B/'evaluations'/ds/arch/str(seed)
            item=read(directory/'results.json')
            R={m['method']:m for m in item['metrics']}
            assert len(R)==28 and R['constant']['q_trace']==R['constant']['composition']==0
            assert R['constant']['real_rmse']>0 and R['constant']['real_latent_rmse']==0
            assert R['diff']['composition']<1e-10
            forms+=item['formula'];details+=item['detail']
            for method,r in R.items():
                z=np.load(directory/(method+'.npz'))
                np.testing.assert_allclose(r['real_rmse'],rms(z['pred']-y[d]),rtol=1e-10)
                np.testing.assert_allclose(r['mrr'],np.mean(1/z['ranks']),rtol=1e-10)
                np.testing.assert_allclose(r['q_trace'],np.var(z['q'].astype(float),axis=0,ddof=1).sum(),atol=1e-10)
                if ds==OOD:
                    r.update(disjoint_quad_n=int(valid.sum()),disjoint_rmse=rms(z['pred'][valid]-y[d][valid]))
                r['G1']=bool(min(r['u_trace'],r['q_trace'])>1e-6 and min(r['u_nl_r2'],r['q_nl_r2'])>=.8 and min(r['a_sensitivity'],r['b_sensitivity'])>=.05)
                r['formula_ok']=r['formula_error']<=1e-5 if 'formula_error' in r else None
                if 'steps' in r:
                    base=['z','PCA','pixelPC','StageA','oldAE','diff']
                    if method.startswith('W'):base+=['Wdiff']
                    for suffix in ['_centered','_linear']:
                        if method.endswith(suffix):base+=['diff'+suffix]+(['Wdiff'+suffix] if method.startswith('W') else [])
                    best=min(base,key=lambda k:R[k]['real_rmse'])
                    best_abs=min(base,key=lambda k:R[k]['u_nl_rmse'])
                    retrieval={k:R[k]['mrr'] for k in base}
                    retrieval.update(pixel=r['pixel_mrr'],random=controls[-1]['random_mrr'])
                    best_r=max(retrieval,key=retrieval.get)
                    r.update(best_transfer=best,best_absolute=best_abs,best_retrieval=best_r,
                        gain=1-r['real_rmse']/R[best]['real_rmse'],absolute_gain=1-r['u_nl_rmse']/R[best_abs]['u_nl_rmse'],
                        mrr_diff=r['mrr']-retrieval[best_r])
                    for neg in ['zero','random','shuffled']:r[neg+'_increase']=r[neg+'_rmse']/r['real_rmse']-1
                    r['G2']=r['gain']>=.1 and r['mrr_diff']>0 and min(r[k+'_increase'] for k in ['zero','random','shuffled'])>=.1
                    if ds==OOD:r['G3_radius']=r['G1'] and r['G2'] and r['absolute_gain']>=.1
                    gates.append({k:r.get(k) for k in ['dataset','arch','seed','protocol','method','G1','G2','G3_radius','best_transfer','gain','best_retrieval','mrr_diff','best_absolute','absolute_gain','zero_increase','random_increase','shuffled_increase']})
                rows.append(r)
            checks.append(dict(dataset=ds,arch=arch,seed=seed,n=len(R),formula_max=max(m.get('formula_error',0) for m in R.values())))
    alignment(forms)
    data=pd.DataFrame(rows)
    write(data,'metrics_by_seed.csv')
    by=['dataset','arch','protocol','method']
    write(summary(data,by),'metrics_summary.csv')
    write(pd.DataFrame(details),'transfer_metrics.csv')
    write(summary(pd.DataFrame(details),by+['subset']),'transfer_summary.csv')
    write(data[data.dataset==OOD],'holdout_metrics.csv')
    write(data[by+['seed','guaranteed','identity','inverse','composition','train_identity','train_inverse','train_composition','a_sensitivity','b_sensitivity','q_use','q_trace','q_rank','q_repeats','recall1','recall5','mrr']],'relation_metrics.csv')
    write(pd.DataFrame(gates),'gates.csv')
    write(pd.DataFrame(controls),'controls/retrieval.csv')
    write(data[data.method.isin(['constant','random','only','preserve','diff'])],'controls/negative.csv')
    G0=max(m['formula_max'] for m in checks)<=1e-5
    passes=lambda r:r['G1'] and r['G2'] and r.get('G3_radius',True)
    def success(k,domain,seeds):
        s=[g for g in gates if g['method']==k and g['dataset'] in domain and g['seed'] in seeds]
        return len(s)==2*len(seeds)*len(domain) and all(map(passes,s))
    methods=['local','Wtransfer']
    expanded=G0 and any(success(k,[ID,OOD],[42]) for k in methods)
    assert not expanded,'expansion required'
    confirmed=any(success(k,[ID],[42,43,44]) for k in methods)
    result=dict(verdict='INCONCLUSIVE' if not G0 else 'PARTIAL' if confirmed else 'FAIL',G0=G0,
        primary={k:dict(ID_passes=sum(passes(r) for r in gates if r['dataset']==ID and r['method']==k),
            holdout_passes=sum(passes(r) for r in gates if r['dataset']==OOD and r['method']==k)) for k in methods},
        multivariate='blocked by seed42 progression rule',G4='no explicit candidate with replicated ID and OOD gains' if not any(success(k,[ID,OOD],[42,43,44]) for k in ['explicit','Wexplicit']) else 'check stability',
        G5=confirmed,stage_B2=False,models_trained=len(gates),evaluation_rows=len(data),formulas=len(forms),
        total_training_seconds=float(data.seconds.sum()),max_gpu_bytes=int(data.gpu_peak_bytes.max()),checks=checks,controls=controls)
    save(B/'summary.json',result)
    print(result)
if __name__=='__main__':collect()
