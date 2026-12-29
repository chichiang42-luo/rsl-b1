import numpy as np
def rms(x):return float(np.sqrt(np.mean(np.square(x,dtype=float))))
def score(y,p):
    e=p-y
    return dict(rmse=rms(e),mae=float(abs(e).mean()),r2=float(1-np.mean(e**2)/y.var()) if y.var()>0 else None)
def probe(x,y,nonlinear):
    x=x.astype(float)
    m=x.mean(0);s=max(np.linalg.norm(x-m)/np.sqrt(len(x)),1e-12)
    g=np.random.default_rng(34194)
    w=g.normal(size=(x.shape[1],32));b=g.normal(size=32)
    def design(t):
        a=(t-m)/s
        return np.tanh(a@w+b) if nonlinear else a
    f=design(x);fm=f.mean(0);f-=fm
    if nonlinear:coef=np.linalg.solve(f.T@f+np.eye(32)*1e-6*len(x),f.T@(y-y.mean()))
    else:coef=np.linalg.lstsq(f,y-y.mean(),rcond=1e-8)[0]
    return lambda t:(design(t)-fm)@coef+y.mean()

def stats(x):
    x=x.astype(float)
    eig=np.maximum(0,np.linalg.eigvalsh(np.atleast_2d(np.cov(x.T))))
    p=eig[eig>0]/max(eig.sum(),1e-30)
    a,b=np.random.default_rng(62).integers(len(x),size=(2,8192));mask=a!=b
    return dict(trace=float(eig.sum()),rank=float(np.exp(-p@np.log(p))) if len(p) else 0.,
        distance=float(np.linalg.norm(x[a[mask]]-x[b[mask]],axis=1).mean()),
        repeats=1-len(np.unique(x,axis=0))/len(x),eigenvalues=eig.tolist(),variance=x.var(0,ddof=1).tolist())

def candidates(y,quad):
    g=np.random.default_rng(502)
    pairs=[]
    for a,b,c,d in quad:
        row=[[c,d]]
        for j in range(20):
            pool=g.permutation(len(y))
            pool=pool[~np.isin(pool,[a,b,c,d])]
            i,k=pool.reshape(-1,2).T
            ix=np.where(abs(y[k]-y[i]-y[b]+y[a])>=.1)[0][:31]
            if len(ix)==31:
                row.extend(zip(i[ix],k[ix]));break
        assert len(row)==32
        pairs.append(row)
    return np.array(pairs)

def retrieve(u,q,quad,cand,raw=False):
    # One positive per trial; random tie breaking independent of relation code.
    ranks=[];rng=np.random.default_rng(412)
    for start in range(0,len(quad),32 if raw else 256):
        idx=slice(start,start+(32 if raw else 256))
        a,b=quad[idx,:2].T
        r=q(u[a],u[b])
        i,j=cand[idx].transpose(2,0,1)
        other=q(u[i.ravel()],u[j.ravel()]).reshape(len(a),32,-1)
        dist=np.linalg.norm(other-r[:,None,:],axis=-1)
        ties=rng.random(dist.shape)
        ranks.extend(1+((dist<dist[:,0:1])|((dist==dist[:,0:1])&(ties<ties[:,0:1]))).sum(1))
    return np.asarray(ranks)
def recall(r):
    return dict(recall1=float(np.mean(r==1)),recall5=float(np.mean(r<=5)),mrr=float(np.mean(1/r)))
def consistency(u,q):
    a,b,c=np.random.default_rng(974).integers(len(u),size=(3,4096))
    a,b,c=u[a],u[b],u[c]
    r=q(a,b)
    return dict(identity=rms(q(a,a))**2,inverse=rms(r+q(b,a))**2,composition=rms(r+q(b,c)-q(a,c))**2,
        a_sensitivity=rms(r-q(c,b))/max(rms(r),1e-15),b_sensitivity=rms(r-q(a,c))/max(rms(r),1e-15))

def diff(a,b):return b-a
def pc1(x,z):
    m=x.mean(0,dtype=float);xc=x-m
    v=np.linalg.eigh(xc.T@xc)[1][:,-1:]
    return xc@v,(z-m)@v
def prefixes(d,p):return {p+k:v for k,v in d.items()}
