from .stats import *
from .visual import encoder
from scripts.stage_b1_1.metrics import radii,trials,measure
from scripts.circle_render import CircleRenderer
from sklearn.decomposition import PCA
import pandas as pd
def audit():
    from scipy.linalg import solve
    rows=[]
    for ds,n in [(ID,1200),('circles_v2_position',1024)]:
        im=np.load(R/(ds+'_probe.npy'))
        obs=observations(im)
        md=pd.concat([pd.read_csv(Path('data')/ds/'metadata'/(k+'.csv')).iloc[:count] for k,count in [('train',n),('val',len(im)-n)]])
        targets=dict(zip(['sum','mx','my','second','moment'],obs['geom'].T[:5]))
        targets.update(ac8=obs['corr'][:,3,0],var8=obs['multi'][:,3,1],grad4=obs['multi'][:,2,2],radius=md.radius.values)
        if ds!=ID:targets.update(cx=md.cx.values,cy=md.cy.values)
        keys=[k for k,y in targets.items() if np.std(y[:n])>1e-9]
        Y=np.stack([targets[k] for k in keys],1)
        raw=im.reshape(len(im),-1).astype('f')/255
        xp=PCA(32,svd_solver='randomized',random_state=42).fit(raw[:n]).transform(raw)
        def run(name,x):
            x=x.astype(float)
            x-=x[:n].mean(0)
            x/=np.sqrt(np.sum(x[:n]**2)/n)
            for mode in ['linear','tanh32']:
                A=x
                if mode!='linear':
                    g=np.random.default_rng(34194)
                    A=np.tanh(x@g.normal(size=(x.shape[1],32))+g.normal(size=32))
                    A-=A[:n].mean(0)
                t=A[:n];v=A[n:]
                ym=Y[:n].mean(0);y=Y[:n]-ym
                if t.shape[1]<=n:p=v@solve(t.T@t+np.eye(t.shape[1])*n*1e-6,t.T@y,assume_a='pos')
                else:p=(v@t.T)@solve(t@t.T+np.eye(n)*n*1e-6,y,assume_a='pos')
                err=(p+ym-Y[n:])**2
                for j,key in enumerate(keys):
                    rows.append(dict(dataset=ds,representation=name,dim=x.shape[1],probe=mode,target=key,train=n,val=len(v),rmse=err[:,j].mean()**.5,r2=1-err[:,j].mean()/Y[n:,j].var()))
        run('pixels',raw);run('pixelPC32',xp)
        for a in ['cnn','vit']:
            with np.load(R/f'{ds}_{a}_probe.npz') as arr:
                h=arr['h']
                run(a+'-spatial',h.reshape(len(h),-1))
                run(a+'-mean',h.mean(1));run(a+'-global',arr['z'])
    table(O/'representation_audit.csv',rows)
    print('probe rows',len(rows))
def cache():
    for ds in [ID,OOD]:
        for part in ['train','val']:
            im=images(ds,part)
            f=R/f'{ds}_{part}.npz'
            if not f.exists():np.savez(f,**observations(im))
            with np.load(f) as ar:assert np.allclose(ar['geom'][:,0],np.load(H/f'configs/{ds}_{part}_sum.npy'))
            print(f)
    for part in ['train','val']:
        im=images(ID,part)
        for a in ['cnn','vit']:
            path=R/f'{a}_{part}_mean.npy'
            if path.exists():continue
            m=encoder(ID,a,42)
            out=[]
            for i in range(0,len(im),512):
                z,h=forward(m,im[i:i+512],True)
                out.append(h.mean(1))
            frozen_array(path,np.concatenate(out))
            print(path)
def baseline():
    t,y=[radii(ID,k) for k in ('train','val')]
    pair=trials(y)
    rows=[]
    for k,j in [('PixelSum',0),('SpatialMoment',4),('Perimeter',5),('ACLength',6)]:
        a,b=[np.load(R/f'{ID}_{part}.npz')['geom'][:,j:j+1] for part in ['train','val']]
        rows.append(dict(method=k,**measure(a,b,t,y,pair)[0]))
    table(O/'autocorrelation/validation.csv',rows)
    print([(r['method'],r['transfer_rmse']) for r in rows])
def fresh():
    from PIL import Image
    seen={v for p in (B/'datasets').glob('*/*_sha256.json') for v in read(p)}
    for p in Path('data/circles_smoke').glob('*/*.png'):
        with Image.open(p) as im:seen.add(digest(np.asarray(im)))
    for p in Path('outputs/rsl_stage2').glob('*/scans/inputs/images.npz'):seen.update(map(digest,np.load(p)['pixels']))
    for k in ['fresh','gap','shift']:seen.update(read(H/f'confirmation_tests/{k}.json')['hashes'])
    old=len(seen)
    renderer=CircleRenderer()
    for tag,seed,lo,counts in [('fresh',121701,5,[50]*19),('gap',121702,12,[90]*6),('shift',121703,5,[10+4*j for j in range(19)])]:
        g=np.random.default_rng(seed);r=[];imgs=[];reject=0
        for l in g.permutation(np.repeat(np.arange(lo,lo+len(counts)),counts)):
            for _ in range(100000):
                y=g.uniform(l,l+1)
                x=renderer.render(y)
                h=digest(x)
                if h not in seen:break
                reject+=1
            else:raise ValueError(l)
            seen.add(h);r.append(y);imgs.append(x)
        frozen_array(F/(tag+'.npy'),np.stack(imgs))
        frozen_array(F/(tag+'_r.npy'),np.array(r))
        lock(F/(tag+'.json'),dict(seed=seed,low=lo,counts=counts,rejected=reject,hashes=list(map(digest,imgs))))
        print(tag,len(imgs),reject)
    lock(O/'audit/dedup.json',dict(old=old,new=len(seen)-old,intersection=0))
    # Data construction only, not part of U training.
    y=radii(ID,'train')
    frozen_array(D/'Gap.npy',np.random.default_rng(1717).choice(np.flatnonzero((y<12)|(y>18)),3000,replace=False))
    for name,prev in [('Uniform','Uniform'),('HighRadius','Nonuniform'),('Bimodal','Clustered')]:
        frozen_array(D/(name+'.npy'),np.load(H/f'configs/{prev}.npy'))
if __name__=='__main__':
    verify('math');checks();audit()
    cache();baseline();fresh()
    seal('prepared',[*F.glob('*'),*D.glob('*.npy'),*R.glob('*'),*O.glob('autocorrelation/*'),O/'representation_audit.csv',O/'audit/dedup.json',Path('scripts/circle_render.py'),SRC/'visual.py',SRC/'stats.py',SRC/'prepare.py'])
