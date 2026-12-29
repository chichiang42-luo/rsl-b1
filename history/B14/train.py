"""B1.4 training. Only features, image observables and opaque row IDs."""
from scripts.stage_b1_3.train import *
from scripts.stage_b1_2.visual import encoder
from functools import lru_cache
R=Path('B14');T=R/'data';W=R/'weights';W.mkdir(exist_ok=True)
methods=['Dense64','Dense32','Scale','Medium16','Random','Rand64','PositiveFree','Free49','Correlation','Soft10','Shape','Log']
dist=SUB+['LowRadius','FullGap']
def matrix():
    for n in methods:
        for a,s in product(ARCH,SEEDS):yield 'id',a,s,n
    for t,a,s in product(dist+['E2'],ARCH,SEEDS):yield t,a,s,'Dense64'
def shifts(n):return SH.get(n,SH['Dense64'] if n=='Rand64' else SPARSE)
class Alt(Extension):
    def __init__(self,n,s):
        super().__init__('PositiveFree' if n=='Free49' else n,s)
        self.name=n
        self.ratio=n!='Free49'
    def pred(self,u,sc):
        if self.name=='Free49':
            return self.F(torch.stack([u.expand(-1,len(sc)),(torch.log2(sc)/2-1).expand(len(u),-1)],-1))
        return self.F((torch.log(sc)-torch.log(self.scale(u))).unsqueeze(-1))
    def loss(self,x,y,sc):return (self.pred(self.h(x),sc)-y).square().mean()
def build(n,s):return Alt(n,s) if n in ['Free49','Log'] else make(n,s)
def ids(t):return np.load(T/'low.npy') if t=='LowRadius' else l.ids(tag(t))
@lru_cache(maxsize=1)
def features(t,a,s):
    if t=='E2':
        m=encoder(ID,a,s)
        x,v=[old.forward(m,np.load(T/(k+'.npy')))[0] for k in ('mixtrain','mixval')]
        y,w=[np.load(T/(k+'_curve.npy')) for k in ('mixtrain','mixval')]
        np.save(R/f'{a}_{s}_mixed_train.npy',x)
    else:
        p=old.sources(ds(t),a,s)[0]
        x,v=[np.load(p/(k+'.npy')) for k in ('train','val')]
        y,w=[np.load(old.R/f'{ds(t)}_{k}.npz')['curve'] for k in ('train','val')]
        ix=ids(t);x,y=x[ix],y[ix]
    norm=l.Normalizer.fit(x)
    return norm.apply(x),norm.apply(v),y,w,norm
def run(j):
    torch.set_num_threads(1)
    t,a,s,n=j;dest=W/(key(j)+'.6400.pt')
    if dest.exists():
        assert load(dest)['job']==list(j)
        return
    start=time.perf_counter()
    x,v,y,w,norm=features(t,a,s)
    x,v=map(torch.from_numpy,(x,v))
    sh=shifts(n);sc=torch.tensor(sh,dtype=torch.float32)
    mu,sd=l.calibration(dict(corr=y[:,SPARSE,None]),'corr')
    effective=((y[:,sh]>.01)&(y[:,sh]<.99)).sum(1).mean()
    rand=n in ['Random','Rand64']
    y,w=[torch.tensor((z[:,sh,None]-mu)/sd,dtype=torch.float32) for z in (y,w)]
    m=build(n,s);opt=torch.optim.Adam(m.parameters(),lr=.005)
    gen=torch.Generator().manual_seed(s);g=torch.Generator().manual_seed(s+7700)
    hist=[];nobs=5 if rand else len(sh);begin=time.perf_counter()
    for step in range(1,6401):
        ix=torch.randint(len(x),(256,4),generator=gen)[:,0]
        cols=torch.randperm(len(sh),generator=g)[:5] if rand else slice(None)
        loss=m.loss(x[ix],y[ix][:,cols],sc[cols])
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        if step%400:continue
        with torch.no_grad():
            val=float(m.loss(v,w,sc));assert np.isfinite(val)
            hist.append(dict(step=step,train=float(loss),val=val,var=float(m.h(x).var())))
            if step in BUDGET:
                cp=dict(job=list(j),step=step,history=hist,state=m.state_dict(),opt=opt.state_dict(),rng=gen.get_state(),shift=g.get_state(),
                    seconds=time.perf_counter()-begin,prep=begin-start,mean=mu.tolist(),sd=sd.tolist(),norm=norm.as_dict(),F=l.count(m.F),h=l.count(m.h),
                    effective=float(effective*nobs/len(sh)),queries=step*256*nobs,protocol=sha(R/'protocol.md'))
                f=W/(key(j)+f'.{step}.pt');tmp=f.with_suffix('.tmp');torch.save(cp,tmp);tmp.replace(f)
    print(key(j),round(val,6),round(cp['seconds'],2),flush=True)
if __name__=='__main__':
    assert sha(R/'protocol.md')==read(R/'registered.json')['protocol']
    with ProcessPoolExecutor(3) as pool:list(pool.map(run,matrix()))
    print('Done',len(list(matrix())))

