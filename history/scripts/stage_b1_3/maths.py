from .design import *
from scripts.stage_b1_1.metrics import trials,radii,measure,rms
import time,shutil
from scipy.optimize import nnls
from scipy.sparse import csr_matrix
def oracle():
    t,y=[radii(ID,k) for k in ('train','val')]
    pairs=trials(y);a,b,c,d=pairs[0].T
    target=y[c]+y[b]-y[a];twice=target+y[b]-y[a]
    rows=[]
    for name,f,inv,op,invop,unary,special in [
        ('Radius',lambda r:r,lambda x:x,0,0,0,'none'),
        ('Affine',lambda r:12-2.3*r,lambda x:(12-x)/2.3,2,2,0,'division'),
        ('Area',np.square,lambda x:np.sqrt(x.clip(0)),1,1,1,'square, sqrt'),
        ('Log',np.log,np.exp,1,1,1,'log, exp'),
        ('Cubic',lambda r:r**3,np.cbrt,1,1,1,'pow3, cbrt'),
        ('Sinh',lambda r:np.sinh((r-14)/6),lambda x:6*np.arcsinh(x)+14,3,3,1,'sinh, asinh'),
        ('Monotonic',lambda r:r/(r+10),lambda x:10*x/(1-x),2,3,0,'division, pole at 1'),
        ('Constant',lambda r:r*0,None,1,0,0,'none'),
        ('Random',lambda r:np.random.default_rng(len(r)).normal(size=len(r)),None,0,0,0,'random lookup')]:
        u=f(y);m=measure(f(t)[:,None],u[:,None],t,y,pairs)[0]
        if not inv:assert m['u_nl_r2']<.1
        if name=='Constant':assert m['collapsed'] and m['latent_rmse']==0
        for eq in [False,True]:
            row=dict(coordinate='Oracle-'+name,operation='Equivalent' if eq else 'Fixed',f_ops=op,inverse_ops=invop if inv else None,functions=special,trainable=0,probe_fixed_rmse=m['transfer_rmse'],probe_single=m['u_nl_rmse'],variance=m['train_var'])
            if inv:
                def T(ua,ub,uc):
                    return f(inv(uc)+inv(ub)-inv(ua)) if eq else uc+ub-ua
                ua,ub,uc=u[a],u[b],u[c]
                p=T(ua,ub,uc);v=inv(p)
                valid=(v>0)&np.isfinite(v)
                w=inv(T(ua,ub,p));use=(twice>=5)&(twice<=24)
                ok=use&valid&(w>0)&np.isfinite(w)
                ops=2+int(eq)*(op+3*invop)
                start=time.perf_counter()
                for _ in range(200):T(ua,ub,uc)
                row.update(single_rmse=rms(inv(u)-y),exact_rmse=rms(v[valid]-target[valid]),matched_rmse=rms(v[valid]-y[d[valid]]),invalid=1-valid.mean(),composition_rmse=rms(w[ok]-twice[ok]),composition_invalid=1-ok.sum()/use.sum(),composition_n=int(ok.sum()),relation_ops=ops,tree_nodes=2*ops+1-4*unary*int(eq),ns_per_relation=(time.perf_counter()-start)*1e9/(200*len(a)),status='valid-only')
                if eq:assert valid.all() and ok.sum()==use.sum() and row['exact_rmse']<1e-9 and row['matched_rmse']<=.01 and row['composition_rmse']<1e-9
            else:row.update(status='no inverse')
            rows.append(row)
    table(O/'equivalent_operation_metrics.csv',rows)
def counter():
    r=np.linspace(5.11,23.92,12);s=np.array(SPARSE)
    def true(q):
        x=np.clip(q/2,0,1)
        return 2*(np.arccos(x)-x*np.sqrt(1-x*x))/np.pi
    rows=[]
    for name,a in [('constant',r*0+10),('random',np.random.default_rng(45).uniform(5,20,len(r))),('quadratic',r**2/14),('separated',20.**np.arange(len(r))),('flat',r*0+10),('near-linear',r**1.0001)]:
        sh=s if name!='flat' else np.arange(50,55)
        x=(sh/a[:,None]).ravel();z=true(sh/r[:,None]).ravel()
        keys,idx=np.unique(x,return_inverse=True)
        vals=np.bincount(idx,weights=z)/np.bincount(idx)
        fit=lambda q:np.interp(q,keys,vals)
        off=np.array(HIDDEN)
        rows.append(dict(case=name,knots=len(keys),train=rms(fit(x)-z),offgrid=rms(fit(off/a[:,None])-true(off/r[:,None])),monotone=bool((np.diff(vals)<=0).all()),overlap=overlap(a,sh)))
    assert rows[0]['train']>.01 and max(k['train'] for k in rows[1:])<1e-12
    table(O/'identifiability/counterexamples.csv',rows)
def basis(a,s,free):
    x=np.log(a/14);z=np.log(s.clip(.25)/14)
    def knots(v,lo,hi,n):
        q=np.clip((v-lo)*(n-1)/(hi-lo),0,n-1)
        j=q.astype(int).clip(max=n-2)
        return [(j,1-q+j),(j+1,q-j)]
    if free:
        pairs=[(8*i+j,u*v) for i,u in knots(x,-2.2,1.2,8) for j,v in knots(z,-4.1,1.51,8)]
    else:pairs=knots(z-x,-5.4,3.8,64)
    return csr_matrix((np.hstack([v for i,v in pairs]),(np.tile(np.arange(len(a)),len(pairs)),np.hstack([i for i,v in pairs]))),shape=(len(a),64))
def profiles():
    t,y=[radii(ID,k) for k in ('train','val')]
    ot,ov=[np.load(old.R/f'{ID}_{k}.npz') for k in ('train','val')]
    a,b,c,d=trials(y)[0].T
    rows=[];cover=[]
    for n,sh in SH.items():
        yy=ot['curve'][:,sh]
        cover.append(dict(name=n,shifts=str(sh),val=str(sh),unseen=str([v for v in HIDDEN if v not in sh]),diagonal=str(DIAG),active_fraction=((yy>.01)&(yy<.99)).mean(),variable=str(np.array(sh)[yy.std(0)>.01].tolist()),avg_effective=((yy>.01)&(yy<.99)).sum(1).mean()*(5/32 if n=='Random' else 1)))
        for split in [0,1]:
            sl=slice(split*1024,(split+1)*1024)
            shifts=np.tile(sh,(1024,1))
            if n=='Random':shifts=np.random.default_rng(95+split).permuted(shifts,axis=1)[:,:5]
            target=np.take_along_axis(ot['curve'][sl],shifts,1).ravel()
            for alpha in np.arange(.25,2.01,.125):
                at,av=[14*(r/14)**alpha for r in (t[sl],y)]
                pred=av[c]+av[b]-av[a];ok=pred>0
                tr=rms(14*(pred[ok]/14)**(1/alpha)-y[d[ok]])
                iou=overlap(at,sh)
                for form in ['Free','Ratio','Decreasing']:
                    X=basis(np.repeat(at,shifts.shape[1]),shifts.ravel(),form=='Free')
                    M=(X.T@X).toarray()+np.eye(64)*1e-7;rhs=X.T@target
                    coef=np.linalg.solve(M,rhs)
                    if form=='Decreasing':
                        L=np.linalg.cholesky(M).T
                        U=np.triu(np.ones_like(M))
                        coef=U@nnls(L@U,L@coef,maxiter=2000)[0]
                    def test(ss,diag=False):
                        if not len(ss):return None
                        q=np.array(ss)* (np.sqrt(2) if diag else 1.)
                        ref=ov['diag'] if diag else ov['curve'][:,ss]
                        return rms(basis(np.repeat(av,len(q)),np.tile(q,len(av)),form=='Free')@coef-ref.ravel())
                    rows.append(dict(coverage=n,split=split,alpha=alpha,form=form,train=rms(X@coef-target),val=test(sh),unseen=test([v for v in HIDDEN if v not in sh]),diagonal=test(DIAG,True),overlap=iou,transfer=tr,invalid=1-ok.mean(),lo=min(sh)/max(at),hi=max(sh)/min(at)))
        print(n,len(rows))
    table(O/'identifiability_metrics.csv',rows);table(O/'coverage_design.csv',cover)
if __name__=='__main__':
    verify('design')
    for name in ['structural_identifiability.md','audit.md']:
        shutil.copyfile(SRC/name,O/name)
    oracle();counter();profiles()
    seal('math',[D/'design.json',SRC/'maths.py',O/'structural_identifiability.md',O/'audit.md',O/'equivalent_operation_metrics.csv',O/'identifiability_metrics.csv',O/'coverage_design.csv',O/'identifiability/counterexamples.csv'])
