"""Workers receive feature arrays and permitted index sets, never targets or test rows."""
from .protocol import *
from .optimize import checkpoint,ROOT,Model
from concurrent.futures import ProcessPoolExecutor
import torch,time
from functools import lru_cache

@lru_cache(maxsize=2)
def tensors(tag,a,s):
    x,v,_=training(tag,a,s)
    return torch.from_numpy(x),torch.from_numpy(v)

def model_for(n,h):
    torch.manual_seed(h)
    m=Model('Wdiff' if n=='Wdiff' else 'diff','linear' if n.startswith('Linear') else 'mlp')
    if n=='Only':m.G=None
    elif not n.startswith('Default'):
        with torch.no_grad():
            m.G.bias.zero_()
            m.G.weight.div_(128**.5)
    assert m.R is None
    return m

def standard(n):
    return n.endswith('S1') or n.endswith('Geo') or n in ('Shuffle','Order','Clock','Speed')
def cost(m,n,x,ix,target=None,denom=None,stats=None):
    if n in ['AE','LinearAE','Wdiff','WA']:return m.objective(x,ix)
    raw=m.h(x[ix.flatten()]).view(ix.shape)
    source=raw[:,0] if n.endswith('Geo') else raw
    mu,var=(source.mean(),source.var(unbiased=False)) if stats is None else stats
    u=(raw-mu)/(var+EPS).sqrt() if standard(n) else raw
    if n.endswith('Geo'):
        penalty=((abs(u[:,1]-u[:,0])-target)**2).mean()/denom
    elif n=='Order':
        penalty=torch.relu(.1-torch.diff(u,dim=1)).square().mean()
    elif n in ('Clock','Speed'):
        penalty=torch.diff(u,n=2,dim=1).square().mean()
    else:
        penalty=(u[:,3]-u[:,2]-u[:,1]+u[:,0]).square().mean()
        if n=='S2':penalty=penalty/(var+EPS)
    if n=='Only':return penalty
    return (m.G(u[:,:1])-x[ix[:,0]]).square().sum(1).mean()+penalty

def train(job):
    tag,arch,s,h,n=job
    file=CP/(key(job)+'.pt')
    steps=read(D/'budget.json')['steps']
    cfg=dict(job=list(job),steps=steps,code=sha(__file__),seal=sha(D/'registration.json'))
    old=None
    if file.exists():
        old=torch.load(file,weights_only=True)
        assert cfg==old['cfg']
        if old['step']==steps:return old['history']
    x,v=tensors(tag,arch,s)
    m=model_for(n,h)
    opt=torch.optim.Adam(m.parameters(),lr=.005)
    gen=torch.Generator().manual_seed(h)
    pool=vi=None
    if protocol(n)=='W':
        def indices(split):
            p=D/f'{dataset(tag)}_{split}_shuffled.npy' if n=='Shuffle' else B/f'datasets/{dataset(tag)}/W_{split}.npy'
            return torch.from_numpy(np.load(p)).long()
        pool,vi=indices('train'),indices('val')
    if protocol(n)=='O':pool=torch.from_numpy(np.load(D/(n+'.npy'))).long()
    if n.endswith('Geo'):
        def graph_array(k):return torch.from_numpy(np.load(O/f'coordinate_baselines/{tag}_{arch}_{s}_{k}.npy'))
        nn,dist=graph_array('j'),graph_array('dist').float()
        denom=dist.square().mean()+EPS
    history=[]
    start=0
    elapsed=0.
    if old is None and tag=='id' and s==h==42 and n in ['AE','Wdiff']:
        label='diff' if n=='AE' else 'Wdiff'
        old=torch.load(ROOT/f'{arch}_{label}_centered.1600.pt',weights_only=True)
        assert steps==1600
        history=[dict(step=r['step'],train=r['train'],val_rec=r['rec_val'],val_loss=r['val'],raw_var=r['u_var']) for r in old['hist']]
    if old is not None:
        start=old['step']
        m.load_state_dict(old['state'])
        opt.load_state_dict(old['optimizer'])
        gen.set_state(old['rng'])
        history=old.get('history',history)
        elapsed=old.get('seconds',0.)
    begin=time.perf_counter()
    @torch.no_grad()
    def log(step,loss):
        u,w=m.h(x),m.h(v)
        mu,var=u.mean(),u.var(unbiased=False)
        if standard(n):w=(w-mu)/(var+EPS).sqrt()
        rec=float((m.G(w)-v).square().sum(1).mean()) if m.G is not None else None
        val=float(cost(m,n,v,vi,stats=(mu,var))) if vi is not None else None
        row=dict(step=step,train=loss,val_rec=rec,val_loss=val,raw_var=float(var),raw_mean=float(mu),
                 G_norm=float(m.G.weight.norm()) if m.G is not None else None)
        if history and history[-1]['step']==step:history[-1]=row
        else:history.append(row)
        obj=dict(cfg=cfg,step=step,history=history,optimizer=opt.state_dict(),state=m.state_dict(),
            rng=gen.get_state(),seconds=elapsed+time.perf_counter()-begin,mu=float(mu),var=float(var))
        checkpoint(file,obj)
    if start==steps:log(steps,history[-1]['train'])
    for i in range(start+1,steps+1):
        if n.endswith('Geo'):
            a=torch.randint(len(x),(256,),generator=gen)
            b=torch.randint(nn.shape[1],(256,),generator=gen)
            loss=cost(m,n,x,torch.stack((a,nn[a,b]),1),dist[a,b],denom)
        else:
            ix=pool[torch.randint(len(pool),(256,),generator=gen)] if pool is not None else torch.randint(len(x),(256,4),generator=gen)
            loss=cost(m,n,x,ix)
        if not torch.isfinite(loss):raise FloatingPointError(job)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if i%200==0:log(i,float(loss.detach()))
    print(key(job),history[-1]['val_rec'],flush=True)
    return history

if __name__=='__main__':
    verify('baseline')
    verify('registration')
    seal('learning',[Path(__file__),D/'registration.json',D/'baseline.json',*ROOT.glob('*.1600.pt')])
    with ProcessPoolExecutor(4) as pool:
        for stage in (4,5,6,7):
            tasks=[j for j in jobs() if phase(j)==stage]
            records=list(pool.map(train,tasks))
            f=D/f'phase{stage}.csv'
            table(f,[dict(run=key(j),**r) for j,rows in zip(tasks,records) for r in rows])
            seal(f'phase{stage}',[f]+[CP/(key(j)+'.pt') for j in tasks])
    seal('freeze',[D/(k+'.json') for k in ('learning','phase4','phase5','phase6','phase7')]+list(CP.glob('*.pt')))
