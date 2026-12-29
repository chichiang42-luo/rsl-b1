"""All observables are defined on intact images. No metadata imports."""
from .base import *
from scipy.fft import rfft2,irfft2
S=np.array([1,2,4,8,16,3,6,12])
def corr(x,center=False):
    if center:x=x-x.mean((1,2),keepdims=True)
    n=x.shape[-1]
    f=rfft2(x,s=(2*n,2*n))
    return irfft2(f.real**2+f.imag**2)
def checks():
    x=np.random.default_rng(88).random((3,64,64))
    err=[]
    for centered in [False,True]:
        q=corr(x,centered)
        t=x-x.mean((1,2),keepdims=True) if centered else x
        for i,j in [(0,0),(1,2),(17,0),(0,63),(16,16),(33,51)]:
            d=(t[:,:64-i,:64-j]*t[:,i:,j:]).sum((1,2))
            err.append(np.max(abs(d-q[:,i,j])))
    cyc=irfft2(abs(rfft2(x))**2)
    delta=abs(cyc[0,0,63]-corr(x)[0,0,63])
    assert max(err)<1e-9 and delta>1
    lock(O/'autocorrelation/checks.json',dict(max_abs_error=max(err),circular_error_at_63=delta,zero_padding='2H x 2W; sums, no wrap; overlap mean divides by (H-|dy|)(W-|dx|); axis average normalized by C00',scales=S.tolist()))
def calc(im):
    x=im.astype(float)/255
    n=x.shape[-1]
    p=x.sum((1,2))
    assert p.min()>0
    a=np.arange(n)+.5
    cx=x.sum(1)@a/p;cy=x.sum(2)@a/p
    second=(x.sum(1)+x.sum(2))@(a*a)/p
    moment=np.sqrt(np.maximum(0,second-cx**2-cy**2))
    per=sum(abs(np.diff(x,axis=j)).sum((1,2)) for j in [1,2])
    q=corr(x)
    raw=(q[:,0,:n]+q[:,:n,0])/2
    c=raw/raw[:,:1]
    diag=q[:,S,S]/raw[:,:1]
    del q
    qc=corr(x,True)
    centered=(qc[:,0,:n]+qc[:,:n,0])/2/qc[:,0,0,None].clip(min=1e-12)
    del qc
    # Local box mean RMS, within-window variance, adjacent gradient, concentration ratio.
    def integral(y):return np.pad(y.cumsum(1).cumsum(2),((0,0),(1,0),(1,0)))
    A=integral(x);B2=integral(x*x)
    multi=[]
    for s in S:
        def pool(z):return (z[:,s:,s:]+z[:,:-s,:-s]-z[:,s:,:-s]-z[:,:-s,s:])/(s*s)
        l=pool(A);m2=(l*l).mean((1,2))
        var=(pool(B2)-l*l).mean((1,2)).clip(min=0)
        grad=sum(abs(np.diff(l,axis=j)).mean((1,2)) for j in [1,2])/2
        multi.append(np.c_[np.sqrt(m2),var,grad,m2/(p/n**2+1e-10)])
    return dict(multi=np.stack(multi,1),curve=c,raw=raw,centered=centered,overlap=raw/(n*(n-np.arange(n))),diag=diag,
        diff=np.diff(c),corr=c[:,S,None],geom=np.c_[p,cx,cy,second,moment,per,np.trapz(c,axis=1),raw[:,0]/n**2])
def observations(im):
    parts=[calc(im[i:i+96]) for i in range(0,len(im),96)]
    return {k:np.concatenate([d[k] for d in parts]) for k in parts[0]}
def normalize(x):
    mean=x.mean(0);scale=x.std(0).clip(min=1e-7)
    return mean,scale
def statpc(train,test):
    def flat(t):return np.concatenate([t[k][:,:5] for k in ('corr','multi')],2).reshape(len(t['corr']),-1)
    x=flat(train);m,s=normalize(x)
    x=(x-m)/s
    v=np.linalg.eigh(x.T@x)[1][:,-1:]
    return x@v,((flat(test)-m)/s)@v

