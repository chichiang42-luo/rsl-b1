"""Label-free fit diagnostics on fixed deterministic rows."""
import numpy as np
from scipy.spatial.distance import pdist, squareform
from scipy.stats import spearmanr
from sklearn.manifold import trustworthiness

def effective_rank(x):
    s=np.linalg.svd(x-x.mean(0),compute_uv=False)**2; p=s/max(s.sum(),1e-30); p=p[p>1e-15]
    return float(np.exp(-(p*np.log(p)).sum())) if len(p) else 0.

def metrics(z,pred,u):
    z=np.asarray(z,dtype=float); pred=np.asarray(pred,dtype=float); u=np.asarray(u,dtype=float)
    err=np.mean((z-pred)**2); residual=np.sum((z-pred)**2)/max(np.sum(z*z),1e-30)
    ids=np.linspace(0,len(z)-1,min(256,len(z)),dtype=int); x=z[ids]; y=pred[ids]; v=u[ids]
    dx=pdist(x); dy=pdist(y); du=pdist(v); eps=1e-30
    xc=x-x.mean(0); yc=y-y.mean(0)
    cka=np.sum((xc.T@yc)**2)/max(np.linalg.norm(xc.T@xc)*np.linalg.norm(yc.T@yc),eps)
    def neighbors(d):
        m=squareform(d); np.fill_diagonal(m,np.inf); return np.argsort(m,axis=1)[:,:10]
    nx=neighbors(dx); ny=neighbors(dy); nu=neighbors(du)
    overlap=lambda a,b:float(np.mean([len(set(i)&set(j))/10 for i,j in zip(a,b)]))
    corr=np.corrcoef(u.T) if u.shape[1]>1 and np.all(u.std(0)>1e-12) else None
    return dict(mse=float(err),rmse=float(np.sqrt(err)),residual=float(residual),variance_retention=float(np.var(pred,axis=0).sum()/max(np.var(z,axis=0).sum(),eps)),cka=float(cka),distance_error=float(np.sum((dx-dy)**2)/max(np.sum(dx**2),eps)),knn=overlap(nx,ny),latent_knn=overlap(nx,nu),latent_trustworthiness=float(trustworthiness(x,v,n_neighbors=10)),latent_distance_spearman=float(spearmanr(dx,du).statistic) if np.std(du)>0 else None,latent_variance=np.var(u,axis=0).tolist(),latent_correlation=corr.tolist() if corr is not None else None,latent_rank=effective_rank(u),latent_saturation=float(np.mean(np.abs(u)>.99)),latent_near_duplicate_pairs=float(np.mean(du<1e-5)),latent_collapsed=bool(np.var(u,axis=0).sum()<1e-10))
