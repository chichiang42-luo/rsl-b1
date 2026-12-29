from .train import *
from scripts.stage_b1_1.metrics import trials,radii,measure,rms,probe
from scripts.stage_b1_2.visual import encoder
from scripts.stage_b1_2.stats import corr
from .audit import prior
from scripts.circle_render import CircleRenderer
from scipy.fft import rfft,irfft
import pandas as pd
STRESS=['disk','foreground','background','position']
def model(j,k):
    cp=load(file(j,k))
    m=make(j[-1],j[2]);m.load_state_dict(cp['state']);m.eval().requires_grad_(False)
    return m,cp
def duration(fn,n,loops=7):
    fn();times=[]
    for _ in range(loops):
        b=time.perf_counter();fn();times.append((time.perf_counter()-b)*1e6/n)
    return float(np.median(times))
def regression():
    df=pd.read_csv(old.O/'metrics_by_seed.csv')
    y=np.load(old.F/'fresh_r.npy');pairs=trials(y)
    t=radii(ID,'train');rows=[]
    for a,n in product(ARCH,['Scale','Correlation','Exp','PositiveNet']):
        j=('id',a,42,n)
        x,_,norm=l.getz('id',a,42)
        w=norm.apply(np.load(old.E/f'{ID}_{a}_42_fresh.npy'))
        for k in BUDGET if n in ['Scale','Correlation'] else [400]:
            m,_=model(j,k)
            u,v=[m.h(torch.from_numpy(q)) for q in [x,w]]
            if m.ratio:u,v=m.scale(u),m.scale(v)
            score=measure(u.numpy(),v.numpy(),t,y,pairs)[0]['transfer_rmse']
            label=n if k==400 else n+'-'+str(k)
            ref=df.query("tag=='id' and test=='fresh' and relation=='add' and seed==42 and arch==@a and method==@label").iloc[0]
            assert abs(score-ref.transfer_rmse)<1e-8
            rows.append(dict(arch=a,name=n,steps=k,rmse=score,reference=ref.transfer_rmse))
    table(O/'long_training/replay.csv',rows);print('Replay',len(rows))
def bench():
    ref=pd.read_csv(old.O/'coordinate_learning/complexity.csv')
    im=old.images(ID,'val',64)
    rows=[]
    for a in ARCH:
        enc=encoder(ID,a,42)
        row=ref[ref.arch==a].iloc[0]
        x,_,norm=l.getz('id',a,42)
        batch=torch.tensor(im[:,None],dtype=torch.float32)/255
        z=torch.from_numpy(norm.apply(enc(batch).numpy()))
        for j in jobs():
            if j[1]!=a or j[0]!='id' or j[2]!=42:continue
            n=j[-1];m,cp=model(j,6400)
            fn=lambda v:m.scale(m.h(v)) if m.ratio else m.h(v)
            def run():return fn(torch.from_numpy(norm.apply(enc(batch).numpy())))
            u=m.h(z)
            sc=torch.tensor(SH.get(n,SPARSE),dtype=torch.float32)
            h=cp['h']+cp['positive']
            rows.append(dict(arch=a,method=n,train_params=cp['total'],encoder_params=row.encoder_params,deploy_params=h+row.encoder_params,F_params=cp['F'],h_params=h,G_params=cp['G'],encoder_MAC=row.encoder_MAC,head_MAC=2064+8*int(n=='PositiveNet'),F_MAC_per_shift=sum(p.in_features*p.out_features for p in m.F if isinstance(p,nn.Linear)),mapping='exp clamped' if n=='Exp' else 'MLP4+softplus' if n=='PositiveNet' else 'softplus' if m.ratio else 'identity',mapping_ops_excl_MLP=4 if m.ratio else 0,relation_ops=2,relation_nodes=5,relation_params=0,training_s=cp['seconds'],head_us=duration(lambda:fn(z),64,31),total_us=duration(run,64),profile_us=duration(lambda:m.pred(u,sc),64,31)))
    for name,fn in [('SqrtPixelSum',lambda:np.sqrt((im/255).sum((1,2)))),('ACLength',lambda:ac([im/255]))]:
        rows.append(dict(arch='pixels',method=name,train_params=0,deploy_params=0,relation_ops=2,relation_nodes=5,relation_params=0,total_us=duration(fn,64)))
    table(O/'complexity/timing.csv',rows)
def ac(xs):
    q=0
    for x in xs:
        for axis in (1,2):
            f=rfft(x,n=128,axis=axis)
            q=q+irfft((abs(f)**2).sum(3-axis))[:,:64]
    return np.trapz(q/q[:,:1],axis=1)
def variants(im):
    x=im/255
    b=np.median(np.concatenate([x[:,0],x[:,-1],x[:,1:-1,0],x[:,1:-1,-1]],1),axis=1)
    return np.stack([ac([x]),ac([x-x.mean((1,2),keepdims=True)]),ac([np.diff(x,axis=j,append=np.take(x,[-1],axis=j)) for j in (1,2)]),ac([x-b[:,None,None]])],1)
def background():
    t=radii(ID,'train')
    im=old.images(ID,'train')
    tx=np.concatenate([variants(im[i:i+96]) for i in range(0,len(im),96)])
    assert np.allclose(tx[:,0],tx[:,3]) and np.allclose(tx[:,0],l.getobs('id','train')['geom'][:,6])
    rows=[]
    for k in STRESS:
        y=np.load(F/f'{k}_r.npy');pairs=trials(y)
        u=variants(np.load(F/f'{k}.npy'))
        for i,n in enumerate(['Raw','MeanCentered','Gradient','BackgroundAdjusted']):
            m=measure(tx[:,i:i+1],u[:,i:i+1],t,y,pairs)[0]
            rows.append(dict(condition=k,method='AC-'+n,single=m['u_nl_rmse'],transfer=m['transfer_rmse'],mrr=m['mrr']))
    table(O/'background_controls/fixed.csv',rows)
    for a in ARCH:
        enc=encoder(ID,a,42)
        x,_,norm=l.getz('id',a,42);m,_=model(('id',a,42,'Scale'),6400)
        for k in STRESS:
            y=np.load(F/f'{k}_r.npy')
            w=norm.apply(old.forward(enc,np.load(F/f'{k}.npy'))[0])
            tx,u=[m.scale(m.h(torch.from_numpy(z))).numpy() for z in [x,w]]
            r=measure(tx,u,t,y,trials(y))[0]
            rows.append(dict(condition=k,method=a+'-Scale42',single=r['u_nl_rmse'],transfer=r['transfer_rmse'],mrr=r['mrr']))
    table(O/'background_controls/metrics.csv',rows)
def check():
    seen=prior();renderer=CircleRenderer()
    for k in ['fresh','gap','shift']+STRESS:
        im=np.load(F/f'{k}.npy');rr=np.load(F/f'{k}_r.npy');meta=read(F/f'{k}.json')
        assert len(im)==len(rr)==len(meta['hashes'])
        for x,r,h in zip(im,rr,meta['hashes']):
            assert old.digest(x)==h and h not in seen
            if k not in STRESS:assert np.array_equal(renderer.render(r),x)
            seen.add(h)
    assert len(seen)==54018+2929
if __name__=='__main__':
    for name in ['audit','design','math','images','registered','freeze']:verify(name)
    regression();bench();check();background()
    seal('validation',[D/'freeze.json',SRC/'validation.py',O/'long_training/replay.csv',O/'complexity/timing.csv',*list((O/'background_controls').glob('*.csv'))])
