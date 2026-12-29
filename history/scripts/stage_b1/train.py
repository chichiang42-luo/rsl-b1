"""Learning sees frozen representations and, only in W, precomputed positive indices."""
from scripts.eval_runtime import configure
configure()
from .protocol import *
import sys,time,traceback
import numpy as np
import torch
from torch import nn
from scripts.train_rsl_v02_structure import Normalizer,fingerprint
from scripts.run_rsl_v02_expansion import source_cache
from scripts.final_vit_holdout import locations

def provenance(ds,arch,seed,group='D01'):
    run,_,cache,_=locations(arch,ds,group,seed)
    cfg=read(run/'config.json');stat=read(run/'status.json')
    assert Path(cfg['data_root']).resolve()==(Path('data')/ds).resolve()
    assert (cfg['group_id'],cfg['seed'],cfg.get('encoder_type','cnn'))==(group,seed,arch)
    assert stat['status']=='finished' and stat['epoch']==(0 if group=='A' else 100)
    assert cache==source_cache(ds,arch,group,seed)
    return dict(cache=str(cache),encoder_sha=sha(run/'checkpoints/final.pt'),config_sha=sha(run/'config.json'))

def load(cache,s):
    x=np.load(cache/f'{s}.npy')
    names=read(cache/f'{s}_files.json')
    assert x.shape==((10000 if s=='train' else 1000),128) and np.isfinite(x).all()
    assert names==[f'{i:06d}.png' for i in range(len(x))]
    return x

def specs():
    for mode in modes:yield mode,'mlp'
    for mode in ['diff','local','Wtransfer','Wdiff']:yield mode,'linear'
def name(mode,h):return mode+('_linear' if h=='linear' else '')
def count(obj):return sum(p.numel() for p in obj.parameters()) if obj is not None else 0

class Model(nn.Module):
    def __init__(self,mode,h):
        super().__init__()
        self.mode=mode
        self.h=nn.Linear(128,1) if h=='linear' else nn.Sequential(nn.Linear(128,16),nn.Tanh(),nn.Linear(16,1))
        self.G=None if mode=='only' else nn.Linear(1,128)
        self.R=None
        # Separate stream so the same R is used with and without reconstruction.
        torch.manual_seed(torch.initial_seed()+100)
        if mode.lower().endswith('explicit'):self.R=nn.Linear(6,1,bias=False)
        elif not mode.endswith('diff'):self.R=nn.Sequential(nn.Linear(2,8),nn.Tanh(),nn.Linear(8,1))
    def q(self,a,b):
        if self.R is None:return b-a
        parts=[a,b] if isinstance(self.R,nn.Sequential) else [torch.ones_like(a),a,b,a*a,a*b,b*b]
        return self.R(torch.cat(parts,-1))
    def objective(self,x,idx):
        a,b,c,d=idx.T
        u,v,w=self.h(x[torch.cat([a,b,c])]).chunk(3)
        rec=0 if self.G is None else (self.G(u)-x[a]).square().sum(1).mean()
        if self.mode=='diff':return rec
        q=self.q(u,v)
        if self.mode in ('only','preserve'):
            cost=(self.q(u,u).square()+(q+self.q(v,u)).square()+(q+self.q(v,w)-self.q(u,w)).square()).mean()/3
        else:
            if not self.mode.startswith('W'):w,d=u,b
            cost=(self.G(w+q)-x[d]).square().sum(1).mean()
        return rec+cost

def train(ds,arch,seed,mode,h,x,v,identity):
    tag=f'{ds}/{arch}/{seed}/{name(mode,h)}'
    file=B/'checkpoints'/(tag+'.pt');file.parent.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(seed);model=Model(mode,h);opt=torch.optim.Adam(model.parameters(),lr=.005)
    gen=torch.Generator().manual_seed(seed)
    cfg=dict(**identity,mode=mode,h=h,seed=seed,protocol='W' if mode.startswith('W') else 'U',seal=sha(B/'configs/seal.json'))
    if mode.startswith('W'):
        root=B/'datasets'/ds
        paths=[root/f'W_{s}.npy' for s in ('train','val')]
        cfg['group_files']=[sha(p) for p in paths]
        pool,vi=[torch.from_numpy(np.load(p)).long() for p in paths]
    else:vi=torch.randint(len(v),(2048,4),generator=torch.Generator().manual_seed(767))
    history=[];start=0;elapsed=0
    if file.exists():
        cp=torch.load(file,weights_only=True)
        assert cp['cfg']==cfg
        if cp['complete']:return sha(file)
        start=cp['step'];model.load_state_dict(cp['state']);opt.load_state_dict(cp['optimizer'])
        gen.set_state(cp['rng']);history=cp['history'];elapsed=cp['seconds']
    t=time.perf_counter()
    for i in range(start+1,401):
        ix=pool[torch.randint(len(pool),(256,),generator=gen)] if mode.startswith('W') else torch.randint(len(x),(256,4),generator=gen)
        loss=model.objective(x,ix)
        if not torch.isfinite(loss):raise FloatingPointError(tag)
        opt.zero_grad();loss.backward();opt.step()
        if i==1 or i%40==0:
            with torch.no_grad():
                error=float(model.objective(v,vi))
                history.append(dict(step=i,train=float(loss.detach()),val=error))
                pruning=None
                if i==400 and mode.lower().endswith('explicit'):
                    w=model.R.weight;before=w.clone();w[w.abs()<.01]=0
                    trial=float(model.objective(v,vi));accepted=trial<=1.01*error
                    pruning=dict(before=before.flatten().tolist(),proposal=w.flatten().tolist(),before_val=error,trial_val=trial,accepted=accepted)
                    if not accepted:w.copy_(before)
            cp=dict(cfg=cfg,state=model.state_dict(),optimizer=opt.state_dict(),rng=gen.get_state(),step=i,
                    history=history,pruning=pruning,seconds=elapsed+time.perf_counter()-t,gpu_peak_bytes=0,complete=i==400)
            tmp=file.with_suffix('.tmp');torch.save(cp,tmp);tmp.replace(file)
    print(tag,round(cp['seconds'],3),error,flush=True)
    return sha(file)

def run(ds,seed):
    verify();assert ds in (ID,OOD) and seed in (42,43,44)
    assert not read(B/'controls/synthetic.json')['random']['accepted']
    manifest={}
    for arch in ['cnn','vit']:
        ident=provenance(ds,arch,seed)
        cache=Path(ident['cache'])
        X,V=[load(cache,s) for s in ('train','val')]
        norm=Normalizer.fit(X)
        ident.update(train=fingerprint(X),val=fingerprint(V),normalization=norm.as_dict(),train_code=sha(__file__))
        x,v=[torch.tensor(norm.apply(z)) for z in (X,V)]
        for m,h in specs():
            digest=train(ds,arch,seed,m,h,x,v,ident)
            manifest[arch+'/'+name(m,h)]=digest
    lock(B/'configs'/f'{ds}_{seed}_freeze.json',manifest)
if __name__=='__main__':
    try:
        for seed in sys.argv[1:]:
            for ds in (ID,OOD):run(ds,int(seed))
    except BaseException:
        with (B/'logs/failures.log').open('a',encoding='utf8') as f:traceback.print_exc(file=f)
        raise
