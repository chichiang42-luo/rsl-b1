"""Extend B1 final states in a separate tree, with no test imports."""
from .common import *
from scripts.stage_b1.train import Model,load,Normalizer,fingerprint,provenance
import torch, itertools
from concurrent.futures import ProcessPoolExecutor
ROOT=O/'optimization_diagnostics'
ROOT.mkdir(exist_ok=True)
tasks=list(itertools.product(['cnn','vit'],['diff','Wdiff','local','Wtransfer'],['default','rescaled']))
def checkpoint(p,obj):
    tmp=p.with_suffix('.new')
    torch.save(obj,tmp)
    tmp.replace(p)

def run(task):
    arch,mode,init=task
    key=mode+('_centered' if init=='rescaled' else '')
    p=ROOT/(arch+'_'+key+'.pt')
    if p.exists():
        old=torch.load(p,weights_only=True)
        if old['step']==6400:return old['hist']
    src=B/f'checkpoints/{ID}/{arch}/42/{key}.pt'
    cfg=torch.load(src,weights_only=True)['cfg']
    assert cfg['encoder_sha']==provenance(ID,arch,42)['encoder_sha']
    X,V=[load(Path(cfg['cache']),s) for s in ('train','val')]
    assert cfg['train']==fingerprint(X) and cfg['val']==fingerprint(V)
    norm=Normalizer.fit(X)
    x,v=[torch.tensor(norm.apply(z)) for z in (X,V)]
    weak=mode.startswith('W')
    if weak:
        pool,vi=[torch.from_numpy(np.load(B/'datasets'/ID/f'W_{s}.npy')).long() for s in ('train','val')]
    else:vi=torch.randint(len(v),(2048,4),generator=torch.Generator().manual_seed(767))
    gen=torch.Generator().manual_seed(42)
    def batch(g):
        return pool[torch.randint(len(pool),(256,),generator=g)] if weak else torch.randint(len(x),(256,4),generator=g)
    ix=batch(torch.Generator().manual_seed(939))
    torch.manual_seed(42)
    m=Model(mode,'mlp')
    opt=torch.optim.Adam(m.parameters(),lr=.005)
    if init=='rescaled':
        with torch.no_grad():
            m.G.bias.zero_()
            m.G.weight.div_(128**.5)
    def record(step):
        loss=m.objective(x,ix)
        rec=(m.G(m.h(x[ix[:,0]]))-x[ix[:,0]]).square().sum(1).mean()
        def grad(value):
            grads=torch.autograd.grad(value,list(m.parameters()),allow_unused=True,retain_graph=True)
            return float(sum(a.square().sum() for a in grads if a is not None).sqrt())
        r=dict(arch=arch,mode=mode,init=init,step=step,grad=grad(loss),grad_rec=grad(rec),
               grad_other=grad(loss-rec) if mode!='diff' else 0.,train=float(loss.detach()))
        with torch.no_grad():
            u,w=m.h(x),m.h(v)
            coef=torch.linalg.lstsq(torch.cat([u,torch.ones_like(u)],1).double(),x.double(),driver='gelsd').solution.float()
            err=lambda a,b:float((a-b).square().sum(1).mean())
            r.update(val=float(m.objective(v,vi)),rec_train=err(m.G(u),x),rec_val=err(m.G(w),v),
                     ls_train=err(u*coef[0]+coef[1],x),ls_val=err(w*coef[0]+coef[1],v),
                     u_mean=float(u.mean()),u_var=float(u.var()),G_norm=float(m.G.weight.norm()),
                     bias2=float(m.G.bias.square().sum()),saturation=float((m.h[:2](x).abs()>.99).float().mean()))
        return r
    hist=[record(0)]
    cp=torch.load(p if p.exists() else src,weights_only=True)
    m.load_state_dict(cp['state'])
    opt.load_state_dict(cp['optimizer'])
    gen.set_state(cp['rng'])
    if 'hist' in cp:hist=cp['hist']
    else:
        hist.append(record(400))
        assert abs(hist[-1]['val']-cp['history'][-1]['val'])<1e-5
    for step in range(cp['step']+1,6401):
        loss=m.objective(x,batch(gen))
        if not torch.isfinite(loss):raise FloatingPointError(key)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step%200==0:
            hist.append(record(step))
            if step%800==0:
                obj=dict(step=step,state=m.state_dict(),optimizer=opt.state_dict(),rng=gen.get_state(),hist=hist,source=sha(src))
                checkpoint(p,obj)
                if step==1600:checkpoint(p.with_suffix('.1600.pt'),obj)
    print(task,hist[-1]['val'],flush=True)
    return hist
if __name__=='__main__':
    verify('oracle_pass')
    lock(D/'pilot_rule.json',dict(tasks=[list(t) for t in tasks],budgets=[400,1600,6400],
        rule='First budget where all rescaled validation objectives <= final + .01 and reconstruction <= final + .01 and train reconstruction <= final + .01. Otherwise 6400. Initialization sensitivity assessed separately at selected step. No test.',
        epsilon=EPS,loss='S0 raw, S1 train-batch standardization with gradient and frozen global train stats at inference, S2 raw reconstruction plus ratio to training batch variance with gradient. lambda=1.'))
    seal('pilot',[D/'pilot_rule.json',Path(__file__),D/'oracle_pass.json'])
    with ProcessPoolExecutor(4) as pool:
        histories=list(pool.map(run,tasks))
    table(O/'optimization_metrics.csv',[r for h in histories for r in h])
    for steps in [400,1600,6400]:
        if all(all(next(r for r in h if r['step']==steps)[k]<=h[-1][k]+.01 for k in ('val','rec_val','rec_train')) for h in histories if h[0]['init']=='rescaled'):break
    lock(D/'budget.json',dict(steps=steps,init='rescaled',data=sha(O/'optimization_metrics.csv')))
    print(steps)
