"""Unlabeled training. No radius, evaluation, or trial imports."""
from .design import *
from scripts.stage_b1_2 import learn as l
from torch import nn
from torch.nn.functional import softplus,linear
import time,torch,tempfile,shutil
from concurrent.futures import ProcessPoolExecutor
ORIGINAL=['Scale','Exp','PositiveNet','Correlation','Preserve']
class Extension(l.Model):
    def __init__(self,n,s):
        super().__init__('Scale',s,128)
        self.name=n
        if n in [*SOFT,'PositiveFree']:
            self.F=nn.Sequential(nn.Linear(2,12),nn.Tanh(),nn.Linear(12,1))
        if n=='Keep':
            self.G=nn.Linear(1,128)
            with torch.no_grad():self.G.bias.zero_();self.G.weight.div_(128**.5)
    def output(self,a,sc):
        if self.name in [*SOFT,'PositiveFree']:
            inputs=torch.stack([(a/8).expand(-1,len(sc)),(torch.log2(sc)/2-1).expand(len(a),-1)],-1)
            return self.F(inputs)
        r=(sc/a).unsqueeze(-1)
        if self.name=='Shape':
            f,g=self.F[0],self.F[2]
            h=torch.tanh(linear(r,softplus(f.weight),f.bias))
            return linear(h,-softplus(g.weight)/16,g.bias)
        return self.F(r)
    def pred(self,u,sc):return self.output(self.scale(u),sc)
    def loss(self,x,y,sc):
        u=self.h(x);a=self.scale(u)
        p=self.output(a,sc)
        v=(p-y).square().mean()
        if self.name in SOFT:
            penalty=((p[:,:-1]-self.output(2*a,sc[1:])).square().mean()+(p[:,1:]-self.output(a/2,sc[:-1])).square().mean())/2
            v=v+SOFT[self.name]*penalty
        if self.name=='Keep':v=v+(self.G(u)-x).square().sum(1).mean()
        return v
def make(n,s):return l.Model(n,s,128) if n in ORIGINAL else Extension(n,s)
def task(j):
    t,a,s,n=j
    return (tag(t),a,s,n)
def file(j,k=6400,folder=P):return folder/(key(j)+f'.{k}.pt')
def load(p):return torch.load(p,weights_only=True)
def train(j):
    t,a,s,n=j
    path=P/(key(j)+'.pt')
    if n in ORIGINAL:
        l.key=lambda _:key(j)
        return l.train((task(j),6400,P))
    x,v,ot,_=l.data('id',a,s,False)
    mu,sd=l.calibration(ot,'corr')
    sh=SH.get(n,SPARSE)
    sc=torch.tensor(sh,dtype=torch.float32)
    def get(k):
        c=np.load(old.R/f'{ID}_{k}.npz')['curve'][:,sh,None]
        if n=='Permute' and k=='train':c=c[np.random.default_rng(s+901).permutation(len(c))]
        return torch.tensor((c-mu)/sd,dtype=torch.float32)
    y,w=get('train'),get('val')
    cfg=dict(job=list(j),seal=sha(D/'registered.json'))
    m=make(n,s);opt=torch.optim.Adam(m.parameters(),lr=.005)
    rng=torch.Generator().manual_seed(s);shift=torch.Generator().manual_seed(s+7700)
    start=0;elapsed=0;hist=[]
    if path.exists():
        cp=load(path);assert cp['cfg']==cfg
        m.load_state_dict(cp['state']);opt.load_state_dict(cp['opt'])
        rng.set_state(cp['rng']);shift.set_state(cp['shift'])
        start=cp['step'];elapsed=cp['seconds'];hist=cp['history']
    begin=time.perf_counter()
    for step in range(start+1,6401):
        ix=torch.randint(len(x),(256,4),generator=rng)[:,0]
        cols=torch.randperm(len(sh),generator=shift)[:5] if n=='Random' else slice(None)
        loss=m.loss(x[ix],y[ix][:,cols],sc[cols])
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        if step%400:continue
        with torch.no_grad():
            val=float(m.loss(v,w,sc));assert np.isfinite(val)
            hist.append(dict(step=step,train=float(loss),val=val,var=float(m.h(x).var(0).sum())))
            obj=dict(cfg=cfg,step=step,history=hist,state=m.state_dict(),opt=opt.state_dict(),rng=rng.get_state(),shift=shift.get_state(),seconds=elapsed+time.perf_counter()-begin,mean=mu.tolist(),sd=sd.tolist(),h=l.count(m.h),G=l.count(m.G) if m.G else 0,F=l.count(m.F),positive=0,total=l.count(m))
            for dest in ([file(j,step)] if step in BUDGET else [])+[path]:
                tmp=dest.with_suffix('.tmp');torch.save(obj,tmp);tmp.replace(dest)
    print(key(j),hist[-1]['val'],flush=True)
    return hist
def compare(p,q):
    x,y=load(p),load(q)
    assert x['history']==y['history'] and torch.equal(x['rng'],y['rng'])
    assert all(torch.equal(x['state'][k],v) for k,v in y['state'].items()),p
def replay():
    checked=[]
    for a,n in product(ARCH,['Scale','Correlation','Exp','PositiveNet']):
        j=('id',a,42,n)
        for k in BUDGET if n in ['Scale','Correlation'] else [400]:
            ref=old.O/'pilot'/file(j,k).name if k>400 else old.CP/(key(j)+'.pt')
            compare(file(j,k),ref);checked.append(str(ref))
    j=('id','cnn',42,'Scale')
    with tempfile.TemporaryDirectory(dir=O/'logs') as tmp:
        shutil.copyfile(file(j,400),Path(tmp)/(key(j)+'.pt'))
        l.train((j,1600,Path(tmp)))
        compare(file(j,1600),file(j,1600,Path(tmp)))
    lock(D/'replay.json',dict(exact=checked,resume='400->1600 exact'))
if __name__=='__main__':
    for name in ['audit','images','design','math']:verify(name)
    seal('registered',[D/(n+'.json') for n in ['audit','images','design','math']]+[SRC/'train.py'])
    J=list(jobs())
    with ProcessPoolExecutor(4) as pool:
        for num,group in enumerate([J[:12],J[12:42],J[42:]]):
            records=list(pool.map(train,group))
            f=D/f'history{num}.csv'
            table(f,[dict(job=key(j),**r) for j,h in zip(group,records) for r in h])
            for j in group:
                for k in BUDGET:
                    p=file(j,k)
                    if not p.exists() and k==6400:shutil.copyfile(P/(key(j)+'.pt'),p)
                    d=load(p)
                    assert d['step']==k and d['cfg']['job']==list(task(j))
            seal('phase'+str(num),[f]+[file(j,k) for j in group for k in BUDGET])
    replay()
    seal('freeze',[D/(n+'.json') for n in ['registered','phase0','phase1','phase2','replay']]+list(P.glob('*.pt')))
