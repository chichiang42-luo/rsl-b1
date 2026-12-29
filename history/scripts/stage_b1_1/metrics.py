"""Evaluation only. All fits use the reference training rows."""
from .common import *
from scripts.stage_b1.metrics import rms,score,probe,stats,recall,retrieve,diff,candidates,prefixes
from scripts.stage_b1.groups import radii,match
from scipy.stats import spearmanr

def trials(y,kind='add',seed=568):
    t=y if kind=='add' else 10*np.log(y)
    quad=match(t,2048,seed)
    cand=candidates(t,quad)
    a,b,c,d=quad.T
    assert np.all(abs(t[b]-t[a]-t[d]+t[c])<=.01)
    assert (np.diff(np.sort(np.c_[quad[:,:2],cand.reshape(len(a),-1)],axis=1),axis=1)>0).all()
    i,j=cand[:,1:].transpose(2,0,1)
    assert (abs(t[j]-t[i]-(t[b]-t[a])[:,None])>=.1).all()
    return quad,cand

def oracle(key,r,seed):
    return {'Radius':r,'Affine':-2.3*r+12,'Log':np.log(r),'Area':r**2,'Cubic':r**3,
            'Constant':r*0,'Random':np.random.default_rng(seed).normal(size=len(r))}[key][:,None]

def inverse(key,x):
    x=x.ravel()
    if key=='Radius':return x
    if key=='Affine':return (x-12)/(-2.3)
    if key=='Log':return np.exp(x)
    if key=='Area':return np.sqrt(x.clip(0))
    if key=='Cubic':return np.cbrt(x.clip(0))

def decode_scores(x,u,t,y,name):
    out={}
    for non,kind in [(False,'lin'),(True,'nl')]:
        fn=probe(x,t,non)
        out.update(prefixes(score(y,fn(u)),name+'_'+kind+'_'))
    return out,fn

def residual(x,u,z,w):
    # Independent optimal affine decoder, fitted on training samples only.
    X=x.astype(float)-x.mean(0,dtype=float)
    coef=np.linalg.lstsq(X,z-z.mean(0),rcond=1e-8)[0]
    pred=(u-x.mean(0))@coef+z.mean(0)
    return float(np.sum((pred-w)**2)/np.sum((w-z.mean(0))**2))

def measure(x,u,t,y,pairs,kind='add',key='',savefile=None,extra=None):
    x,u=x.astype(float),u.astype(float)
    quad,cand=pairs
    a,b,c,d=quad.T
    g=np.random.default_rng(763)
    it,jt=g.integers(len(t),size=(2,4096))
    i,j=g.integers(len(y),size=(2,4096))
    qt,qe=x[jt]-x[it],u[j]-u[i]
    T,Y=(t,y) if kind=='add' else (np.log(t),np.log(y))
    m,decode=decode_scores(x,u,t,y,'u')
    m.update(decode_scores(qt,qe,T[jt]-T[it],Y[j]-Y[i],'q')[0])
    if extra is not None:
        z,w=extra
        m['u_z_residual']=residual(x,u,z,w)
        m['q_dz_residual']=residual(qt,qe,z[jt]-z[it],w[j]-w[i])
    for k,v in [('u',u),('q',qe)]:
        st=stats(v)
        m.update({k+'_rank':st['rank'],k+'_var':st['trace']})
    s=np.sqrt(x.var(0).sum()+EPS)
    m.update(train_var=x.var(0).sum(),norm_var=u.var(0).sum()/s**2,collapsed=bool(x.var(0).sum()<1e-6))
    if u.shape[1]==1 and np.ptp(x)>0 and np.ptp(u)>0:
        slope,bias=np.polyfit(t,x.ravel(),1)
        order=y.argsort()
        # Local secant in ~0.25 px windows, avoiding quantization-scale denominators.
        other=order[np.searchsorted(y[order],y[order]+.25).clip(max=len(y)-1)]
        valid=y[other]-y[order]<.5
        valid&=y[other]-y[order]>=.24
        ix,iy=order[valid],other[valid]
        rates=(u[iy,0]-u[ix,0])/(y[iy]-y[ix])/s
        m.update(affine_r2=score(u.ravel(),slope*y+bias)['r2'],spearman=spearmanr(y,u[:,0]).statistic,
                 slope_mean=rates.mean(),slope_sd=rates.std(),aligned_rmse=m['u_lin_rmse'])
    ranks=retrieve(u,diff,quad,cand)
    q=u[b]-u[a]
    rng=np.random.default_rng(65)
    hat=u[c]+q
    pred=decode(hat)
    point=decode(u[d])
    ctrl={'zero':u[c],'random':u[c]+rng.normal(size=q.shape)*qt.std(0)+qt.mean(0),
          'shuffled':u[c]+q[rng.permutation(len(q))]}
    controls={k:decode(v) for k,v in ctrl.items()}
    oracle_hat=inverse(key,hat)
    if oracle_hat is not None:
        m.update(inverse_single=rms(inverse(key,u)-y),inverse_rmse=rms(oracle_hat-y[d]),
                 invalid_fraction=float(np.mean(oracle_hat<=0)))
        ok=oracle_hat>0
        if ok.any():m['inverse_valid_rmse']=rms(oracle_hat[ok]-y[d][ok])
    delta=Y[b]-Y[a]
    rate=100 if kind=='add' else 1000
    bins=np.round(delta*rate)
    ids=np.argsort(bins)
    blocks=np.split(ids,np.where(np.diff(bins[ids]))[0]+1)
    blocks=[k for k in blocks if len(k)>=2]
    if blocks:
        m['within_delta_var']=np.average([q[k].var(0).sum() for k in blocks],weights=list(map(len,blocks)))
        m['within_delta_n']=sum(map(len,blocks))
    sub={'all':np.ones(len(a),bool),'start_low':y[c]<12,'start_mid':(y[c]>=12)&(y[c]<=18),'start_high':y[c]>18,
         'gap_all':((y[quad]>=12)&(y[quad]<=18)).all(1),'deep':((y[quad]>=13)&(y[quad]<=17)).all(1)}
    if kind=='add':
        mag=abs(delta)
        sub.update(small=mag<2,large=mag>3,band_2_3=(mag>=2)&(mag<=3)&(abs(y[d]-y[c])>=2)&(abs(y[d]-y[c])<=3))
    else:
        sub.update(small=abs(delta)<.15,large=abs(delta)>=.15)
    ins=(y>=12)&(y<=18)
    base=~ins[a]&~ins[b]
    sub.update(start_only=base&ins[c]&~ins[d],end_only=base&~ins[c]&ins[d])
    detail=[]
    for label,k in sub.items():
        if not k.any():continue
        e=hat[k]-u[d[k]]
        raw=np.sqrt((e**2).sum(1).mean())
        r=dict(subset=label,n=int(k.sum()),latent_rmse=raw,mismatch_mse=raw**2,norm_rmse=raw/s,
               relative=raw/np.sqrt((q[k]**2).sum(1).mean()+EPS),point_rmse=rms(point[k]-y[d[k]]),
               bias_rmse=rms(pred[k]-point[k]),transfer_rmse=rms(pred[k]-y[d[k]]),
               transfer_mae=abs(pred[k]-y[d[k]]).mean(),**recall(ranks[k]))
        for name,v in controls.items():r[name+'_rmse']=rms(v[k]-y[d[k]])
        detail.append(r)
        if label=='all':m.update(r)
    if savefile:
        savefile.parent.mkdir(exist_ok=True,parents=True)
        np.savez_compressed(savefile,u=u,y=y,mean=x.mean(0),scale=s,aligned=probe(x,t,False)(u),
                            delta=delta,q=q,pred=pred,point=point,quad=quad,ranks=ranks)
    assert all(np.isfinite(v) for v in m.values() if isinstance(v,(float,np.floating)))
    return m,detail

KEYS=['Radius','Affine','Area','Log','Cubic','Constant','Random']
if __name__=='__main__':
    t,y=[radii(ID,s) for s in ('train','test')]
    original=np.load(B/'datasets'/ID/'trials.npz')
    rows=[]
    for kind in ('add','mul'):
        pairs=trials(y,kind)
        if kind=='add':
            assert np.array_equal(pairs[0],original['quad']) and np.array_equal(pairs[1],original['candidates'])
        out={}
        for key in KEYS:
            m,_=measure(oracle(key,t,59),oracle(key,y,60),t,y,pairs,kind,key)
            out[key]=m
            rows.append(dict(method=key,relation=kind,**m))
            print(kind,key,*(round(m[k],6) for k in ['latent_rmse','transfer_rmse','mrr']),m.get('inverse_rmse'))
        for key in (['Radius','Affine'] if kind=='add' else ['Log']):
            assert out[key]['inverse_rmse']<(.01 if kind=='add' else .025) and out[key]['mrr']==1
        assert out['Constant']['collapsed'] and out['Constant']['latent_rmse']==0
        assert max(out[k]['u_nl_r2'] for k in ('Random','Constant'))<.1
        if kind=='add':
            for key in ('Area','Log','Cubic'):
                assert out[key]['inverse_single']<1e-10 and out[key]['inverse_rmse']>.1
            small=measure(t[:,None]**2*1e-4,y[:,None]**2*1e-4,t,y,pairs)[0]
            assert np.isclose(small['norm_rmse'],out['Area']['norm_rmse'],rtol=.001)
            assert np.isclose(small['latent_rmse'],out['Area']['latent_rmse']*1e-4)
    table(O/'oracle_controls/oracles.csv',rows)
    seal('oracle_pass',[O/'oracle_controls/oracles.csv',Path(__file__),Path(__file__).with_name('audit.md')])
