"""Training-only baseline fitting and observable diagnostics."""
from .protocol import *
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components,dijkstra
from concurrent.futures import ProcessPoolExecutor
R=O/'coordinate_baselines'
R.mkdir(exist_ok=True)

def ranks(x,y):
    vals,counts=np.unique(x,return_counts=True)
    f=(np.cumsum(counts)-counts/2)/len(x)
    return np.interp(x,vals,f),np.interp(y,vals,f)
def extend(train,w,arc):
    dist,idx=cKDTree(train).query(w,k=4)
    wt=1/np.maximum(dist,1e-12)
    return ((arc[idx]*wt).sum(1)/wt.sum(1))[:,None]
def graph(x,pc):
    n=len(x)
    dist,j=cKDTree(x).query(x,k=33)
    i=np.arange(n)[:,None]
    # Handle duplicate observations, including a tied self index.
    keep=j!=i
    sel=keep&(np.cumsum(keep,axis=1)<=32)
    j=j[sel].reshape(n,32)
    dist=dist[sel].reshape(n,32)
    g=csr_matrix((dist.clip(min=1e-12).ravel(),(np.repeat(i,32),j.ravel())),shape=(n,n))
    g=g.maximum(g.T)
    count,labels=connected_components(g,directed=False)
    order=pc.ravel().argsort()
    pos=order.argsort()
    jump=abs(pos[:,None]-pos[j])
    bridges=[]
    if count>1:
        g=g.tolil()
        for a,b in zip(order[:-1],order[1:]):
            if labels[a]!=labels[b]:
                length=max(np.linalg.norm(x[a]-x[b]),1e-12)
                g[a,b]=g[b,a]=length
                bridges.append(float(length))
        g=g.tocsr()
    first=dijkstra(g,indices=0).argmax()
    arc=dijkstra(g,indices=first)
    assert np.isfinite(arc).all()
    return j,dist,arc,dict(components=int(count),bridges=len(bridges),longest_bridge=max(bridges,default=0),
        median_radius=float(np.median(dist[:,-1])),pc_jump_gt128=float((jump>128).mean()),
        max_pc_jump=int(jump.max()),max_edge=float(dist.max()),diameter=float(arc.max()))
def observe(x,sums,pc,p):
    # Match signed changes by independent observable rules, audit with labels only after freeze.
    g=np.random.default_rng(74)
    i,j=g.integers(len(x),size=(2,60000))
    obs={'sum':sums[j]-sums[i],'z':np.linalg.norm(x[j]-x[i],axis=1),
         'signed_z':np.linalg.norm(x[j]-x[i],axis=1)*np.sign(pc[j,0]-pc[i,0])}
    for name,v in obs.items():
        a,b=v.argsort().reshape(-1,2).T
        ix=np.c_[i[a],j[a],i[b],j[b]]
        valid=(np.diff(np.sort(ix,axis=1),axis=1)>0).all(1)
        frozen_array(R/(p+'_'+name+'.npy'),ix[valid][:8192])
        yield dict(rule=name,**{k:float(np.std(t[a[valid]]-t[b[valid]])/np.std(t)) for k,t in obs.items()})

def fit(task):
    tag,arch,s=task
    p=f'{tag}_{arch}_{s}'
    x,_,norm=training(*task)
    sums=np.load(D/f'{dataset(tag)}_train_sum.npy')
    if tag in STRESS:sums=sums[np.load(D/(tag+'.npy'))]
    xc=x-x.mean(0,dtype=float)
    vec=np.linalg.eigh(xc.T@xc)[1][:,-1:]
    pc=xc@vec
    j,dist,arc,audit=graph(x,pc)
    fixed={'PCA':pc,'PixelSum':sums[:,None],'Sqrt':np.sqrt(sums[:,None]),'Rank':ranks(sums,sums)[0][:,None],'Arc':arc[:,None]}
    for name,arr in dict(fixed,vec=vec,j=j,dist=dist).items():
        frozen_array(R/(p+'_'+name+'.npy'),arr)
    lock(R/(p+'.json'),dict(graph=audit,normalizer=norm.as_dict(),observable=list(observe(x,sums,pc,p))))
    print(p,audit['components'],flush=True)
    return dict(tag=tag,arch=arch,seed=s,**audit)
if __name__=='__main__':
    verify('registration')
    with ProcessPoolExecutor(3) as pool:
        rows=list(pool.map(fit,product(['id','gap']+STRESS,ARCH,SEEDS)))
    table(R/'graphs.csv',rows)
    seal('baseline',[*R.glob('*'),Path(__file__)])
