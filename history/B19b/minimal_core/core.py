"""CPU implementation. Only torch and numpy needed. B19-compatible quotient CNN."""
import math,time,json,hashlib
from pathlib import Path
import torch
from torch import nn
import numpy as np
cfg=json.loads(Path(__file__).with_name('config.json').read_text())
lags=torch.arange(cfg['lag_count'],dtype=torch.float32)
def tensor(x):return torch.as_tensor(x[:,None],dtype=torch.float32)/255.
def curves(x):
    """Zero-padded axial autocorrelation. x is N x 64 x 64 uint8."""
    out=[]
    for i in range(0,len(x),64):
        z=tensor(x[i:i+64])[:,0]
        border=torch.cat((z[:,0],z[:,-1],z[:,1:-1,0],z[:,1:-1,-1]),1)
        z=z-torch.quantile(border,.5,dim=1)[:,None,None]
        p=sum(torch.fft.rfft(q,n=128).abs().square().sum(1) for q in [z,z.transpose(1,2)])
        c=torch.fft.irfft(p,n=128)[:,:64]
        out.append(c/c[:,:1].clamp_min(1e-8))
    return torch.cat(out)
def stream():
    c=1; layers=[]
    for d in (12,24,48):
        layers.extend([nn.Conv2d(c,d,3,2,1),nn.GELU()]);c=d
    return nn.Sequential(*layers,nn.Flatten(),nn.Linear(3072,176),nn.GELU(),nn.Linear(176,64))
def quotient(x):
    mu=x.mean((2,3),keepdim=True);xc=x-mu
    t=torch.linspace(-1,1,64,device=x.device)
    y,u=torch.meshgrid(t,t,indexing='ij')
    gx,gy=[(xc*v).sum((2,3),keepdim=True)/v.square().sum() for v in (u,y)]
    q=xc-gx*u-gy*y;sd=(q.square().mean((2,3),keepdim=True)+1e-4).sqrt()
    return q/sd,torch.cat([mu,sd,gx,gy],1).flatten(1)
class Encoder(nn.Module):
    def __init__(self):
        super().__init__();self.s=stream();self.a=stream()
    def forward(self,x):
        u,f=quotient(x)
        return self.s(u),self.a(x),f
class Model(nn.Module):
    def __init__(self,seed,group='A1'):
        super().__init__(); self.group=group
        torch.manual_seed(seed+17500);self.enc=Encoder()
        self.bn=nn.BatchNorm1d(64,affine=False)
        self.ba=nn.BatchNorm1d(64,affine=False)
        self.app=nn.Sequential(nn.Linear(64,64),nn.Tanh(),nn.Linear(64,132))
        self.h=nn.Linear(64,1);nn.init.zeros_(self.h.weight);nn.init.constant_(self.h.bias,12.)
        self.F=nn.Sequential(nn.Linear(1,16),nn.Tanh(),nn.Linear(16,1))
        if group=='A0':
            self.rel=nn.Linear(64,1)
            self.loc=nn.Sequential(nn.Linear(65,32),nn.Tanh(),nn.Linear(32,2))
        if group=='A5':self.recon=nn.Linear(64,64)
    def law(self,a,s=lags,wrong=False):
        t=s*(1+s/28) if wrong else s
        return self.F((t[None,:]/a.clamp(.5,120.)).unsqueeze(-1)).squeeze(-1)*.3+.25
    def forward(self,x):
        s,v,_=self.enc(x)
        return self.h(self.bn(s)),torch.cat((s,v),1)
    def verify_structure(self,x,a):
        return (self.law(a)-curves(x)).square().mean(1)
@torch.no_grad()
def solve(m,c,a0,wrong=False,steps=5,s=lags,detail=False):
    q=a0.clamp(.5,120).log()
    for _ in range(steps):
        def fn(e):return m.law((q+e).exp(),s,wrong)
        r=fn(0)-c;j=(fn(.001)-fn(-.001))/.002
        h=j.square().mean(1,keepdim=True)
        d=(-(r*j).mean(1,keepdim=True)/(h+.001)).clamp(-.6,.6)
        q=(q+d).clamp(math.log(.5),math.log(120.))
    return (q.exp(),h,d,r.square().mean(1,keepdim=True)) if detail else q.exp()
def count(m):return sum(p.numel() for p in m.parameters())
def signature(mod):
    return hashlib.sha256(b''.join(v.detach().numpy().tobytes() for v in mod.state_dict().values())).hexdigest()
def fit(x,seed,group='A1',r=None,pilot=False):
    """Train on complete images. Only A4 receives radii. A3 reuses A1."""
    assert (group=='A4')==(r is not None)
    start=time.perf_counter();m=Model(seed,group)
    source=signature(m.enc); images=tensor(x);n=len(images);bs=cfg['batch']
    g=torch.Generator().manual_seed(seed+292); epochs=1 if pilot else cfg['epochs']
    batches=torch.cat([torch.randperm(n,generator=g) for _ in range(epochs)]).view(-1,bs)
    marg=torch.cat((images.mean(2),images.mean(3)),2).flatten(1)
    marg=(marg-marg.mean(0))/marg.std(0).clamp_min(.01)
    hw=law_sig=teacher=None;math_group=group in ('A0','A1','A2','A6')
    pre_steps=(80 if pilot else cfg['law_steps']) if math_group else 0
    if math_group:
        c=curves(x)
        # Linear interpolation of the observed first half-height crossing.
        i=(c>.5).sum(1,keepdim=True).clamp(1,63)
        hi=c.gather(1,i-1);lo=c.gather(1,i)
        hw=((i-1+(hi-.5)/(hi-lo).clamp_min(.00001))/cfg['halfwidth_prior']).clamp(3,28)
        opt=torch.optim.Adam(m.F.parameters(),lr=.025)
        gen=torch.Generator().manual_seed(seed+171)
        for j in range(pre_steps):
            ix=torch.randint(n,(128,),generator=gen)
            loss=((m.law(hw[ix])-c[ix])/.3).square().mean()
            opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        law_sig=signature(m.F)
    m.F.requires_grad_(False)
    if group in ('A2','A6','A0'):
        teacher,curv,_,_=solve(m,c,hw,wrong=group=='A6',detail=True)
    if group=='A4':teacher=torch.as_tensor(r,dtype=torch.float32).view(-1,1)
    if group=='A5':pool=torch.nn.functional.avg_pool2d(images,8).flatten(1)
    head=[p for k,p in m.named_parameters() if not k.startswith('enc.') and p.requires_grad]
    opt=torch.optim.AdamW([{'params':m.enc.parameters()},{'params':head}],weight_decay=.0001)
    trace=[]
    for step,ix in enumerate(batches,1):
        u=min(1,step/30) if step<=30 else .55+.45*math.cos(math.pi*(step-30)/(len(batches)-30))
        for par,lr in zip(opt.param_groups,[cfg['lr_enc'],cfg['lr_head']]):par['lr']=lr*u
        s,v,f=m.enc(images[ix]);z=m.bn(s);a=m.h(z)
        app=(m.app(m.ba(v))-torch.cat([marg[ix],f],1)).square().mean()
        if group=='A1':
            primary=((m.law(a)-c[ix])/.3).square().mean()+.5*torch.relu(.5-a).square().mean()
        elif group=='A5':
            primary=(m.recon(z)-pool[ix]).square().mean()
        elif group=='A0':
            q=a.clamp(.5,120.).log();qt=teacher[ix].log()
            weight=(curv[ix]/curv[ix].mean().clamp_min(1e-6)).clamp(.25,4.)
            l1=(weight*(q-qt).square()).sum()/weight.sum()
            e=m.rel(z)-qt;l2=(e-e.roll(1,0)).square().mean()
            with torch.no_grad():base=(m.law(a)-c[ix]).square().mean(1,keepdim=True)
            local=0.
            for delta in (-.15,.15):
                _,_,d,r0=solve(m,c[ix],(q+delta).exp(),steps=1,detail=True)
                pred=m.loc(torch.cat([z,torch.full_like(a,delta)],1))
                local=local+((pred[:,:1]-d).square()+.25*(pred[:,1:]-100*(r0-base)).square()).mean()
            primary=.5*l1+.5*l2+.1*local
        else:
            primary=((a-teacher[ix])/6).square().mean()
        loss=primary+.5*app
        assert torch.isfinite(loss)
        opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step()
        if step==1 or step%32==0 or step==len(batches):
            trace.append([step,float(primary.detach()),float(app.detach())])
    m.eval()
    active=count(m.enc)+(count(m.h) if group!='A5' else 65)
    mac=2*(12*9*1024+24*12*9*256+48*24*9*64+3072*176+176*64)
    ne=bs*len(batches)
    lag_eval=(pre_steps*128*3+(n*15 if teacher is not None and math_group else 0)+
              ne*({'A1':3,'A0':7}.get(group,0)))*64
    meta=dict(seed=seed,group=group,seconds=time.perf_counter()-start,init_hash=source,law_hash=law_sig,
        batch_hash=hashlib.sha256(batches.numpy().tobytes()).hexdigest(),steps=len(batches),batch=bs,images=n,enc_samples=ne,
        gt_train_labels=n if group=='A4' else 0,gt_law_selection=0,gt_model_selection=0,gt_validation=0,
        enc_params=count(m.enc),deploy_params=active,training_params=count(m)-(0 if math_group else count(m.F))-(65 if group=='A5' else 0),
        encoder_macs=mac,law_lag_evals=lag_eval,gflops_proxy=(6*ne*mac+64*lag_eval)/1e9)
    return m,meta,trace
@torch.no_grad()
def latent(enc,x):
    enc.eval()
    return torch.cat([torch.cat(enc(tensor(x[i:i+64]))[:2],1) for i in range(0,len(x),64)]).numpy().astype(float)
@torch.no_grad()
def forward(m,x):
    m.eval()
    return torch.cat([m(tensor(x[i:i+64]))[0] for i in range(0,len(x),64)]).numpy().astype(float).ravel()
def train_operator(m,x,seed):
    """Two free parameters, scale and origin. No labels. F held fixed."""
    start=time.perf_counter()
    z=torch.tensor(forward(m,x),dtype=torch.float32)[:,None];c=curves(x)
    u=nn.Parameter(torch.zeros(2));opt=torch.optim.Adam([u],lr=.025)
    g=torch.Generator().manual_seed(seed+394)
    for i in range(cfg['op_steps']):
        ix=torch.randint(len(x),(128,),generator=g)
        a=(z[ix]-u[0])*u[1].exp()
        opt.param_groups[0]['lr']=.025*(.55+.45*math.cos(math.pi*i/cfg['op_steps']))
        loss=((m.law(a)-c[ix])/.3).square().mean()
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
    return dict(origin=u[0].item(),scale=u[1].exp().item(),seconds=time.perf_counter()-start)
def operator(a,b,c,op,kind='mul'):
    if kind=='add':return c+b-a
    if kind!='mul':raise ValueError(kind)
    o=op['origin'];return o+(c-o)*(b-o)/(a-o)
def load(path):
    cp=torch.load(path,weights_only=True,map_location='cpu')
    model=Model(cp['meta']['seed'],cp['meta']['group'])
    model.load_state_dict(cp['state']);model.eval().requires_grad_(False)
    return model,cp
