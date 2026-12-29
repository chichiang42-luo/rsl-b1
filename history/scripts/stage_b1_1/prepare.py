"""Independent data constructor. Never imported by learners."""
from .common import *
from scripts.stage_b1.groups import radii
from scripts.circle_render import CircleRenderer
from PIL import Image
import hashlib, shutil, itertools

def digest(x):return hashlib.sha256(x.tobytes()).hexdigest()
def fresh():
    historical=list((B/'datasets').glob('*/*_sha256.json'))
    seen=set(h for p in historical for h in read(p))
    for p in Path('data/circles_smoke').glob('*/*.png'):
        with Image.open(p) as im:seen.add(digest(np.asarray(im)))
    for p in Path('outputs/rsl_stage2').glob('*/scans/inputs/images.npz'):
        seen.update(map(digest,np.load(p)['pixels']))
    renderer=CircleRenderer()
    old=len(seen)
    for tag,seed,lo,counts in [('fresh',261216,5,[60]*19),('gap',261217,12,[100]*6),
                                ('shift',261218,5,[10+4*i for i in range(19)])]:
        g=np.random.default_rng(seed)
        imgs=[]
        labels=[]
        rejects=0
        bins=np.repeat(np.arange(lo,lo+len(counts)),counts)
        for left in g.permutation(bins):
            for _ in range(100000):
                r=g.uniform(left,left+1)
                x=renderer.render(r)
                h=digest(x)
                if h not in seen:break
                rejects+=1
            else:raise ValueError(left)
            seen.add(h)
            imgs.append(x)
            labels.append(r)
        frozen_array(F/(tag+'.npy'),np.stack(imgs))
        frozen_array(F/(tag+'_r.npy'),np.asarray(labels))
        lock(F/(tag+'.json'),dict(seed=seed,lo=lo,counts=counts,rejects=rejects,hashes=list(map(digest,imgs))))
        print(tag,len(imgs),rejects,flush=True)
    assert len(seen)==old+1140+600+874
    lock(O/'audit/duplicates.json',dict(historical_unique=old,new_unique=len(seen)-old,intersection=0,
        old_pixel_audit=read(B/'audit/pixels.json'),files={str(p):sha(p) for p in historical}))

def shuffle(pool):
    g=np.random.default_rng(764)
    order=g.permutation(len(pool))
    for _ in range(100):
        a,b=pool[:,:2].T
        c,d=pool[order,2:].T
        bad=np.where((a==c)|(a==d)|(b==c)|(b==d)|(order==np.arange(len(pool))))[0]
        if not len(bad):break
        js=np.unique(np.r_[bad,g.choice(len(pool),len(bad)*3,replace=False)])
        order[js]=g.permutation(order[js])
    else:raise ValueError('derangement failed')
    assert np.array_equal(np.sort(order),np.arange(len(pool)))
    return np.c_[pool[:,:2],pool[order,2:]]

def construct():
    for ds in [ID,OOD]:
        for split in ['train','val']:
            y=radii(ds,split)
            p=B/'datasets'/ds/f'W_{split}.npy'
            pool=np.load(p)
            alt=shuffle(pool)
            frozen_array(D/f'{ds}_{split}_shuffled.npy',alt)
            def mismatch(m):
                a,b,c,d=m.T
                return abs(y[b]-y[a]-y[d]+y[c])
            for i,j in [(0,1),(2,3)]:
                assert not np.any((abs(y[pool[:,i]]-y[pool[:,j]])>=2)&(abs(y[pool[:,i]]-y[pool[:,j]])<=3))
            assert mismatch(pool).max()<=.01
            lock(O/f'audit/{ds}_{split}_pairs.json',dict(n=len(pool),true=float(mismatch(pool).mean()),
                shuffled=float(mismatch(alt).mean()),preserved='exact pair multisets AB and CD, no repeated endpoints within trial'))
        y=radii(ds,'train')
        for tag in (['Uniform','Nonuniform','Clustered'] if ds==ID else ['Holdout']):
            w={'Uniform':np.ones_like(y),'Nonuniform':.1+(y-5)/19,'Clustered':.04+np.exp(-((y-9)/1.45)**2)+np.exp(-((y-19)/1.45)**2),'Holdout':np.ones_like(y)}[tag]
            ids=np.random.default_rng(1717).choice(len(y),3000,replace=False,p=w/w.sum())
            frozen_array(D/(tag+'.npy'),ids)
        if ds==ID:
            g=np.random.default_rng(1907)
            order=y.argsort()
            for tag in ('Order','Clock','Speed'):
                n=60000
                if tag=='Order':
                    ids=np.sort(g.integers(len(y),size=(n,4)),axis=1)
                    ids=ids[(np.diff(ids,axis=1)>0).all(1)]
                elif tag=='Clock':
                    stride=g.integers(10,1001,size=(n,1))
                    ids=g.integers(0,len(y)-3*stride)+stride*np.arange(4)
                else:
                    stride=g.uniform(.1,4,(n,1))
                    target=g.uniform(5,24-3*stride)+stride*np.arange(4)
                    yy=y[order]
                    j=yy.searchsorted(target).clip(1,len(y)-1)
                    ids=j-(abs(yy[j-1]-target)<abs(yy[j]-target)).astype(int)
                frozen_array(D/(tag+'.npy'),order[ids])
                dy=np.diff(y[order[ids]],axis=1)
                lock(O/f'audit/{tag}.json',dict(n=len(ids),mean_step=float(dy.mean()),mean_step_sd=float(dy.std(1).mean())))
def pixels():
    for ds in [ID,OOD]:
        for split in ['train','val','test']:
            sums=[]
            for i,h in enumerate(read(B/'datasets'/ds/(split+'_sha256.json'))):
                with Image.open(Path('data')/ds/split/f'{i:06d}.png') as im:x=np.asarray(im)
                assert digest(x)==h
                sums.append(x.sum()/255)
            frozen_array(D/f'{ds}_{split}_sum.npy',np.asarray(sums))
            print(ds,split,'verified',flush=True)
if __name__=='__main__':
    verify('oracle_pass')
    shutil.copyfile(Path(__file__).with_name('audit.md'),O/'audit/start.md')
    fresh()
    construct()
    pixels()
    seal('splits',[*F.glob('*.npy'),*F.glob('*.json'),*D.glob('*.npy'),*O.glob('audit/*'),
                   *B.glob('datasets/*/W_*.npy'),*Path('data').glob('*/metadata/*.csv'),Path(__file__)])
