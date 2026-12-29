"""Static features, images' observables and opaque sample indices only."""
from .stats import *
from scripts.train_rsl_v02_structure import Normalizer
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor
import torch,time,sys
from torch import nn
from torch.nn.functional import softplus
ARCH=['cnn','vit']
SEEDS=[42,43,44]
TAGS=['Uniform','HighRadius','Bimodal','Gap']
PRIMARY=['True','Correlation','Multiscale','Scale']
CONTROLS=['Shuffled','ConstantTarget','RandomTarget','Preserve']
DIAG=['MultiHead','LinearF','PolyF','LinearH','Spatial','K2','K4','Exp','PositiveNet']
PILOT=[('id',a,42,n) for a in ARCH for n in PRIMARY]
def jobs():
    for s in SEEDS:
        for a in ARCH:
            for n in PRIMARY+CONTROLS+(DIAG if s==42 else []):yield 'id',a,s,n
            for n in ['True','Scale','Correlation']:yield 'gap',a,s,n
            if s==42:
                for t in TAGS:
                    for n in PRIMARY+(['Preserve'] if t=='Gap' else []):yield t,a,s,n
def key(j):return '_'.join(map(str,j))
def ds_for(t):return OOD if t=='gap' else ID
def ids(t):return np.load(D/(t+'.npy')) if t in TAGS else slice(None)
def getobs(t,part):
    with np.load(R/f'{ds_for(t)}_{part}.npz') as ar:
        return {k:ar[k][ids(t) if part=='train' else slice(None)] for k in ('multi','corr','geom')}
def getz(t,a,s,sp=False):
    path=sources(ds_for(t),a,s)[0]
    x,v=[np.load(R/f'{a}_{k}_mean.npy' if sp else path/(k+'.npy')) for k in ['train','val']]
    x=x[ids(t)]
    norm=Normalizer.fit(x)
    return norm.apply(x),norm.apply(v),norm
def count(m):return sum(p.numel() for p in m.parameters())
class Model(nn.Module):
    def __init__(self,n,seed,d):
        super().__init__()
        torch.manual_seed(seed)
        self.name=n
        self.k=k=int(n[1]) if n in ['K2','K4'] else 1
        self.target='multi' if n=='Multiscale' else 'corr'
        self.ratio=n in ['Scale','Exp','PositiveNet']
        self.joint=n in ['True']+CONTROLS
        self.h=nn.Linear(d,k) if n=='LinearH' else nn.Sequential(nn.Linear(d,16),nn.Tanh(),nn.Linear(16,k))
        self.G=nn.Linear(k,d) if self.joint else None
        if self.G is not None:
            with torch.no_grad():
                self.G.bias.zero_();self.G.weight.div_(d**.5)
        out=4 if self.target=='multi' else 1
        self.positive=nn.Sequential(nn.Linear(1,4),nn.Tanh(),nn.Linear(4,1)) if n=='PositiveNet' else None
        if n=='MultiHead':self.F=nn.Sequential(nn.Linear(k,10),nn.Tanh(),nn.Linear(10,5))
        elif n in ['LinearF','PolyF']:self.F=nn.Linear(2 if n=='LinearF' else 5,1)
        else:self.F=nn.Sequential(nn.Linear(1 if self.ratio else k+1,16),nn.Tanh(),nn.Linear(16,out))
    def scale(self,u):
        if self.name=='Exp':return 8*torch.exp(u.clamp(-8,8))
        return 8*softplus(1+(self.positive(u) if self.positive is not None else u))+1e-5
    def pred(self,u,sc):
        if self.name=='MultiHead':return self.F(u).unsqueeze(-1)
        if self.ratio:v=(sc/self.scale(u)).unsqueeze(-1)
        else:
            a=u[:,None].expand(-1,len(sc),-1)
            b=(torch.log2(sc)/2-1)[None,:,None].expand(len(u),-1,-1)
            v=torch.cat([a,b,a*a,a*b,b*b] if self.name=='PolyF' else [a,b],-1)
        return self.F(v)
    def loss(self,x,y,sc):
        u=self.h(x)
        rec=(self.G(u)-x).square().sum(1).mean() if self.joint else 0.
        if self.name=='Preserve':return rec
        return rec+(self.pred(u,sc)-y).square().mean()
def calibration(obs,target):
    y=obs[target][:,:5]
    return y.mean((0,1)),y.std((0,1)).clip(min=1e-7)
def target_array(y,n,s):
    rng=np.random.default_rng(s+901)
    if n=='Shuffled':return y[rng.permutation(len(y))]
    if n=='RandomTarget':return y.mean(0)+y.std(0)*rng.normal(size=y.shape)
    if n=='ConstantTarget':return np.broadcast_to(y.mean(0),y.shape).copy()
    return y
@lru_cache(maxsize=3)
def data(t,a,s,sp):
    x,v,_=getz(t,a,s,sp)
    return torch.from_numpy(x),torch.from_numpy(v),getobs(t,'train'),getobs(t,'val')
def train(task):
    j,steps,folder=task
    t,a,s,n=j
    f=folder/(key(j)+'.pt')
    cfg=dict(job=list(j),code=sha(SRC/'learn.py'),prepared=sha(D/'prepared.json'),pilot=sha(D/'pilot_rule.json'))
    cp=torch.load(f,weights_only=True) if f.exists() else None
    if cp:
        assert cp['cfg']==cfg
        if cp['step']==steps:return cp['history']
        assert cp['step']<steps
    x,v,ot,ov=data(t,a,s,n=='Spatial')
    model=Model(n,s,x.shape[1])
    mu,sd=calibration(ot,model.target)
    y,w=[torch.tensor(target_array((o[model.target][:,:5]-mu)/sd,n,s+i*1000),dtype=torch.float32) for i,o in enumerate([ot,ov])]
    sc=torch.tensor(S[:5],dtype=torch.float32)
    opt=torch.optim.Adam(model.parameters(),lr=.005)
    gen=torch.Generator().manual_seed(s)
    start=0;elapsed=0;hist=[]
    if cp:
        model.load_state_dict(cp['state']);opt.load_state_dict(cp['opt']);gen.set_state(cp['rng'])
        start=cp['step'];elapsed=cp['seconds'];hist=cp['history']
    begin=time.perf_counter()
    for step in range(start+1,steps+1):
        ix=torch.randint(len(x),(256,4),generator=gen)[:,0]
        loss=model.loss(x[ix],y[ix],sc)
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        if step%400==0:
            with torch.no_grad():
                val=float(model.loss(v,w,sc))
                assert np.isfinite(val)
                hist.append(dict(step=step,train=float(loss),val=val,var=float(model.h(x).var(0).sum())))
                obj=dict(cfg=cfg,step=step,history=hist,state=model.state_dict(),opt=opt.state_dict(),rng=gen.get_state(),
                    seconds=elapsed+time.perf_counter()-begin,mean=mu.tolist(),sd=sd.tolist(),h=count(model.h),G=count(model.G) if model.joint else 0,
                    F=count(model.F),positive=count(model.positive) if model.positive else 0,total=count(model))
                for dest in [f]+([folder/(key(j)+f'.{step}.pt')] if folder!=CP and step in [400,1600,6400] else []):
                    tmp=dest.with_suffix('.tmp');torch.save(obj,tmp);tmp.replace(dest)
    print(key(j),steps,round(val,6),round(obj['seconds'],2),flush=True)
    return hist
def pilot():
    verify('math');verify('prepared')
    root=O/'pilot';root.mkdir(exist_ok=True)
    lock(D/'pilot_rule.json',dict(jobs= [list(j) for j in PILOT],budgets=[400,1600,6400],rule='Earliest budget with all eight validation MSE within +0.02 of final. Reuse exact prefixes. Last step only. Shared tanh16, k=1, True joint lambda=1, Correlation and Multiscale prediction only, Scale uses 8 softplus(1+u). Adam .005 B256; no test.',code=sha(SRC/'learn.py')))
    with ProcessPoolExecutor(4) as pool:results=list(pool.map(train,[(j,6400,root) for j in PILOT]))
    table(root/'curves.csv',[dict(job=key(j),**r) for j,rows in zip(PILOT,results) for r in rows])
    steps=next(b for b in (400,1600,6400) if all(rs[b//400-1]['val']<=rs[-1]['val']+.02 for rs in results))
    lock(D/'budget.json',dict(steps=steps))
    seal('pilot',[*root.glob('*'),D/'budget.json',D/'pilot_rule.json',SRC/'learn.py'])
    print('selected',steps)
if __name__=='__main__':pilot()

