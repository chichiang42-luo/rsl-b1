"""Create independent splits. Radius is a construction variable; for unsupervised
training no metadata file is opened. Run from project root with -B."""
from pathlib import Path
import csv,json,hashlib,sys
import numpy as np
from PIL import Image
from scipy.special import ndtr
from provenance import ROOT,P,save,sha
sys.path.insert(0,str(ROOT))
from scripts.stage_b1.groups import match
D=P/'data'
def digest(x):return hashlib.sha256(x.tobytes()).hexdigest()
def history():
    b=ROOT/'outputs/rsl_v02'; h=set()
    read=lambda p:json.loads(p.read_text(encoding='utf-8-sig'))
    for f in (b/'stage_b1/datasets').glob('*/*_sha256.json'):h.update(read(f))
    for f in (ROOT/'data/circles_smoke').glob('*/*.png'):
        with Image.open(f) as im:h.add(digest(np.asarray(im)))
    for f in (ROOT/'outputs/rsl_stage2').glob('*/scans/inputs/images.npz'):h.update(map(digest,np.load(f)['pixels']))
    for stage in ('stage_b1_1','stage_b1_2','stage_b1_3'):
        for f in (b/stage/'confirmation_tests').glob('*.json'):
            if stage=='stage_b1_3' or f.stem in ('fresh','gap','shift'):h.update(read(f)['hashes'])
    with (b/'stage_b1_2/geometry_priors/conditions.csv').open(encoding='utf-8-sig') as f:h.update(r['hash'] for r in csv.DictReader(f))
    for folder in range(14,20):
        for f in sorted((ROOT/f'B{folder}/data').glob('*.npy')):
            x=np.load(f,mmap_mode='r')
            if x.dtype==np.uint8 and x.shape[1:]==(64,64):h.update(map(digest,x))
    assert len(h)>=116995,len(h)
    return h

def in_support(r):
    return (r>=5)&(r<24)&np.logical_not(((r>=8)&(r<10))|((r>=15)&(r<18))|((r>=19)&(r<21)))
def from_cache(rng,n):
    with (ROOT/'data/circles_radius_holdout/metadata/train.csv').open(encoding='utf-8-sig') as f:
        r=np.array([float(row['radius']) for row in csv.DictReader(f)])
    r=np.r_[r,np.load(ROOT/'B16/data/sc_gap_left_meta.npy')[:,0]]
    ix=rng.choice(np.where(in_support(r))[0],n,replace=False)
    x=np.concatenate([np.load(ROOT/'B14/pilot_train.npy'),np.load(ROOT/'B16/data/sc_gap_left.npy')])[ix]
    assert np.max(abs(np.sqrt(x.sum((1,2))/255/np.pi)-r[ix]))<.02
    return x,np.c_[r[ix],np.tile([32.,32.,1.,0.],(n,1))]
yy,xx=np.mgrid[0:64,0:64]+.5
def render(rng,r,kind):
    cx=cy=32.; fg=1.; bg=0.; ramp=0.
    if kind in ['mild','combo']:
        delta=1.5 if kind=='mild' else 4.
        cx,cy=32+rng.uniform(-delta,delta,2)
        bg,fg=rng.uniform(.10,.32),rng.uniform(.66,.90)
        if kind=='combo':ramp=rng.choice([-1.,1.])*.085*(xx-32)/32
    dx=xx-cx;dy=yy-cy
    if kind in ['independent','combo']:
        cov=ndtr((r-np.hypot(dx,dy))/.37)
    else:
        # Pixel area by deterministic regular subpixel quadrature along the edge.
        d=np.hypot(dx,dy);cov=(d<r).astype(float);edge=abs(d-r)<=.72
        k=8 if kind=='mild' else 12
        o=(np.arange(k)+.5)/k-.5
        cov[edge]=(((dx[edge,None]+o)**2)[:,:,None]+((dy[edge,None]+o)**2)[:,None,:]<=r*r).mean((1,2))
    x=np.rint(np.clip(bg+(fg-bg)*cov+ramp,0,1)*255).astype('uint8')
    return x,[r,cx,cy,fg,bg]
def generate(part):
    D.mkdir(exist_ok=True)
    if part=='dev':
        seen=history();np.save(D/'history.npy',np.array(sorted(seen),dtype='S64'))
        info={'history_unique':len(seen),'splits':{}}
    else:
        info=json.loads((D/'isolation.json').read_text())
        seen=set(np.load(D/'history.npy').astype(str))
        for k in ('train','dev'):
            for x in np.load(D/f'{k}.npy'):seen.add(digest(x))
    def emit(key,x,t,raw_seed,rejected=0,reused=0):
        hs=[digest(im) for im in x];assert len(set(hs))==len(x)
        if key in ('train','support','dev','appearance'): assert in_support(t[:,0]).all()
        np.save(D/f'{key}.npy',x);np.save(D/f'{key}_meta.npy',t)
        if key not in ('train','support','dev'):
            if key=='gap_right':
                a=np.load(ROOT/'B16/data/gap_right_pairs.npz')['quad']
                m=np.load(ROOT/'B18/data/gap_right_ratio_pairs.npz')['quad']
            else:
                a=match(t[:,0],2048,raw_seed+123);m=match(10*np.log(t[:,0]),2048,raw_seed+321)
            for u,q in [(t[:,0],a),(10*np.log(t[:,0]),m)]:
                i,j,k,l=q.T
                assert (abs(u[j]-u[i]+u[k]-u[l])<=.0100001).all()
                assert (np.diff(np.sort(q,axis=1),axis=1)>0).all()
            np.savez(D/f'{key}_quad.npz',add=a,mul=m)
        info['splits'][key]=dict(n=len(x),seed=raw_seed,rejected=rejected,reused_historical=reused,sha256=sha(D/f'{key}.npy'))
        print(key,len(x),flush=True)
    def fresh(seed,key,n):
        rng=np.random.default_rng(seed)
        imgs=[]; labels=[];rej=0
        for i in range(n):
            for count in range(10000):
                r=rng.uniform(5,24)
                if key=='low':r=rng.uniform(3.5,4.99)
                elif key=='high':r=rng.uniform(24.01,27.5)
                elif key in ('double','independent'):r=rng.uniform(8,10)+11*(i%2)
                elif not in_support(r):continue
                typ={'train':'mild','appearance':'mild','support':'mild' if i%2 else 'aa'}.get(key,key)
                x,l=render(rng,r,typ); h=digest(x)
                if h not in seen:
                    if key=='double':
                        xc,lc=render(rng,r,'combo'); hc=digest(xc)
                        if hc in seen:rej+=1;continue
                        seen.add(hc);combos.append((xc,lc))
                    seen.add(h);imgs.append(x);labels.append(l);break
                rej+=1
            else:raise RuntimeError('depletion')
        x,t=np.stack(imgs),np.array(labels)
        if key=='train':
            x0,t0=from_cache(rng,3*n)
            idx=rng.permutation(4*n)
            x,t=np.concatenate([x,x0])[idx],np.concatenate([t,t0])[idx]
        emit(key,x,t,seed,rej,3*n if key=='train' else 0)
    combos=[]
    if part=='dev':
        fresh(931900,'train',1024);fresh(931901,'dev',192)
    else:
        for i,(key,n) in enumerate([('support',256),('double',384),('independent',384),('low',192),('high',192),('appearance',256)]):
            fresh(931902+i,key,n)
        emit('combo',np.stack([x for x,l in combos]),np.array([l for x,l in combos]),931903)
        emit('gap_right',np.load(ROOT/'B16/data/gap_right.npy'),np.load(ROOT/'B16/data/gap_right_meta.npy')[:,:5],160003,reused=384)
    check(info)
    save(D/'isolation.json',info)
def check(info=None):
    if info is None:info=json.loads((D/'isolation.json').read_text())
    past=set(np.load(D/'history.npy').astype(str));seen=set()
    for key,row in info['splits'].items():
        x=np.load(D/f'{key}.npy');t=np.load(D/f'{key}_meta.npy')
        h=set(map(digest,x))
        assert len(x)==len(h)==len(t)==row['n'] and len(h&past)==row['reused_historical'] and not h&seen,key
        seen.update(h)
        if key in ('double','combo','independent'):assert not in_support(t[:,0]).any()
    info.update(cross_split_duplicates=0,unique_images=len(seen),new_images=len(seen-past))
    return info
if __name__=='__main__':generate(sys.argv[1])
