from .base import *
from scripts.stage_b1_2 import learn as l, stats, visual
from scripts.stage_b1.groups import radii
from scripts.circle_render import CircleRenderer
from scripts.stage_b1_2.stress import render
import torch,sys,scipy,sklearn,ast,csv
from PIL import Image
def prior():
    seen=set()
    for p in (B/'datasets').glob('*/*_sha256.json'):seen.update(read(p))
    for p in Path('data/circles_smoke').glob('*/*.png'):
        with Image.open(p) as im:seen.add(digest(np.asarray(im)))
    for p in Path('outputs/rsl_stage2').glob('*/scans/inputs/images.npz'):seen.update(map(digest,np.load(p)['pixels']))
    for root in [H,old.O]:
        for k in ['fresh','gap','shift']:seen.update(read(root/f'confirmation_tests/{k}.json')['hashes'])
    with (old.O/'geometry_priors/conditions.csv').open(encoding='utf-8-sig') as f:
        seen.update(r['hash'] for r in csv.DictReader(f))
    assert len(seen)==54018
    return seen
def run():
    files=[];inventory=[]
    for root in [H,old.O]:
        for p in Path('scripts',root.name).glob('*.py'):
            code=p.read_text(encoding='utf-8-sig')
            inventory.append(dict(path=str(p),sha=sha(p),lines=len(code.splitlines()),symbols=' '.join(z.name for z in ast.walk(ast.parse(code)) if isinstance(z,(ast.ClassDef,ast.FunctionDef)))))
            files.append(p)
    table(O/'audit/sources.csv',inventory)
    rows=[]
    for ds0 in [ID,OOD,'circles_v2_position','circles_v3_position_radius']:
        seen=set()
        for k in ['train','val','test']:
            im=old.images(ds0,k);hh=set(map(digest,im))
            assert len(hh)==len(im) and not hh&seen
            seen.update(hh)
            rows.append(dict(dataset=ds0,part=k,n=len(im)))
            files.extend([Path('data')/ds0/'metadata'/f'{k}.csv',B/'datasets'/ds0/f'{k}_sha256.json'])
            if ds0 not in [ID,OOD]:continue
            y=radii(ds0,k);assert len(y)==len(im)
            rows[-1].update(gap=int(((y>=12)&(y<=18)).sum()),low=y.min(),high=y.max())
            if k!='test':
                cache=old.R/f'{ds0}_{k}.npz';files.append(cache)
                with np.load(cache) as ar:
                    assert np.allclose(stats.calc(im[:32])['curve'],ar['curve'][:32])
            if k!='train':continue
            for a in l.ARCH:
                for s in l.SEEDS:
                    m=visual.encoder(ds0,a,s)
                    path=old.sources(ds0,a,s)[0]
                    ref=np.load(path/'train.npy')[:128]
                    z,h=old.forward(m,im[:128],True)
                    err=np.linalg.norm(z-ref)/np.linalg.norm(ref-ref.mean(0))
                    assert err<.001
                    if ds0==ID and s==42:
                        assert np.allclose(h.mean(1),np.load(old.R/f'{a}_train_mean.npy')[:128],atol=.0001)
                    files.extend([path/'train.npy',path/'val.npy'])
                    print(ds0,a,s,err,h.shape)
    table(O/'audit/splits.csv',rows)
    x=np.random.default_rng(458).normal(size=(4,64,64));errors=[]
    for v in [x,x-x.mean((1,2),keepdims=True),im[:4]/255]:
        fft=stats.corr(v)
        for i,j in [(i,0) for i in range(64)]+[(0,j) for j in range(64)]+[(i,i) for i in range(64)]:
            errors.append(float(abs((v[:,:64-i,:64-j]*v[:,i:,j:]).sum((1,2))-fft[:,i,j]).max()))
    assert max(errors)<1e-9
    cp=[]
    for p in sorted((old.O/'pilot').glob('*.*.pt'))+sorted(old.CP.glob('*.pt')):
        d=torch.load(p,weights_only=True);j=d['cfg']['job']
        assert d['step']==int(p.name.split('.')[1] if p.parent!=old.CP else 400)
        m=l.Model(j[-1],j[2],64 if j[-1]=='Spatial' and j[1]=='cnn' else 128)
        m.load_state_dict(d['state']);assert d['opt']['param_groups'][0]['lr']==.005
        cp.append(dict(path=str(p),job=key(j),step=d['step'],sha=sha(p),seconds=d['seconds'],loss=d['history'][-1]['val']))
    table(O/'audit/checkpoints.csv',cp)
    lock(O/'audit/runtime.json',dict(python=sys.version,exe=sys.executable,torch=str(torch.__version__),numpy=np.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__,threads=torch.get_num_threads(),max_fft_error=max(errors),old_hash_count=len(prior())))
    files.extend([*old.D.glob('*.npy'),*old.R.glob('*'),H/'configs/sources.json',*[r/'evidence_snapshot.json' for r in (B,H,old.O)],Path('scripts/circle_render.py'),*Path('scripts/stage_b1').glob('*.py'),Path('scripts/train_rsl_v02_structure.py')])
    seal('audit',files+[SRC/'audit.py',SRC/'base.py',*list((O/'audit').glob('*'))])
def construct():
    verify('audit')
    seen=prior();renderer=CircleRenderer()
    for tag0,seed,lo,counts in [('fresh',130001,5,[40]*19),('gap',130002,12,[80]*6),('shift',130003,5,[8+3*i for i in range(19)])]+[(k,130011+i,6,[16]*16) for i,k in enumerate(['disk','foreground','background','position'])]:
        g=np.random.default_rng(seed);rr=[];ims=[];rej=0;params=[]
        for left in g.permutation(np.repeat(np.arange(lo,lo+len(counts)),counts)):
            for _ in range(100000):
                r=g.uniform(left,left+1)
                if seed<130010:im,meta=renderer.render(r),{}
                else:im,meta=render(tag0,r,g)
                h=digest(im)
                if h not in seen:break
                rej+=1
            else:raise RuntimeError((tag0,left))
            rr.append(r);ims.append(im);seen.add(h);params.append(meta)
        frozen_array(F/(tag0+'.npy'),np.stack(ims));frozen_array(F/(tag0+'_r.npy'),np.array(rr))
        lock(F/(tag0+'.json'),dict(seed=seed,lo=lo,counts=counts,rejected=rej,hashes=list(map(digest,ims)),render_args=params if meta else None))
        print(tag0,len(rr),rej)
    seal('images',[*F.glob('*'),D/'audit.json'])
if __name__=='__main__':
    run();construct()
