from scripts.stage_b1_3.validation import *
from scripts.stage_b1_2 import stats
import ast,json,platform
R=Path('B14')
items=[]
for root in [] if (R/'history.csv').exists() else ['scripts','models','datasets','losses','configs','tests','outputs','data']:
    print(root,len(items),flush=True)
    for p in Path(root).rglob('*'):
        if p.suffix not in ['.py','.json','.md','.csv','.ps1'] or not p.is_file():continue
        raw=p.read_bytes()
        txt=raw.decode('utf-8-sig',errors='replace')
        symbols=''
        if p.suffix=='.py':symbols=','.join(i.name for i in ast.walk(ast.parse(txt)) if isinstance(i,(ast.FunctionDef,ast.ClassDef)))
        if p.suffix=='.json' and txt.strip():
            try:json.loads(txt)
            except ValueError:symbols='nonstandard'
        items.append(dict(path=p.as_posix(),bytes=len(raw),lines=txt.count('\n')+1,sha256=old.hashlib.sha256(raw).hexdigest(),symbols=symbols))
if items:pd.DataFrame(items).to_csv(R/'history.csv',index=False)
print(len(items),platform.python_version(),torch.__version__,np.__version__,flush=True)
rows=[]
for ds0 in [ID,OOD,'circles_v2_position','circles_v3_position_radius']:
    seen=set()
    for k in ['train','val','test']:
        hashes=read(B/"datasets"/ds0/(k+"_sha256.json"))
        hh=set(hashes)
        assert len(hh)==len(hashes) and not hh&seen
        seen.update(hh)
        row=dict(ds=ds0,split=k,n=len(hh))
        if ds0 in (ID,OOD):
            y=radii(ds0,k)
            row.update(gap=int(((y>=12)&(y<=18)).sum()))
            if k!='test':
                renderer=CircleRenderer()
                im=np.stack([renderer.render(r) for r in y])
                assert list(map(digest,im))==hashes
                assert not im[:,[0,-1]].any() and not im[:,:,[0,-1]].any()
                ref=np.load(old.R/f'{ds0}_{k}.npz')['curve']
                err=max(abs(stats.calc(im[i:i+64])['curve']-ref[i:i+64]).max() for i in [0,len(im)-64])
                assert err<1e-10
                row.update(max_error=err,border_max=0)
                if ds0==OOD:np.save(R/('pilot_'+k),im)
        print(row,flush=True);rows.append(row)
pd.DataFrame(rows).to_csv(R/'splits.csv',index=False)
ref=pd.read_csv(O/'metrics_by_seed.csv')
train=radii(ID,'train')
y=np.load(F/'fresh_r.npy')
pairs=trials(y)
replay=[]
for a,s in product(ARCH,SEEDS):
    x,_,norm=l.getz('id',a,s)
    w=norm.apply(np.load(E/f'{ID}_{a}_{s}_fresh.npy'))
    for n in ['Scale','ACLength','SqrtPixelSum']+(['Medium16','Dense32','Dense64','Random'] if s==42 else []):
        if n in ['ACLength','SqrtPixelSum']:
            ix=6 if n=='ACLength' else 0
            u,v=[o['geom'][:,ix:ix+1]**(1 if ix else .5) for o in [l.getobs('id','train'),np.load(E/'fresh_obs.npz')]]
        else:
            m,_=model(('id',a,s,n),6400)
            u,v=[m.scale(m.h(torch.from_numpy(z))).numpy() for z in (x,w)]
        r=measure(u,v,train,y,pairs)[0]
        b=ref.query("tag=='id' and arch==@a and seed==@s and test=='fresh' and method==@n and coord!='u' and steps in [6400,0]").iloc[0]
        assert abs(r['transfer_rmse']-b.transfer_rmse)<1e-8
        replay.append(dict(arch=a,seed=s,method=n,reference=b.transfer_rmse,recomputed=r['transfer_rmse'],mrr=r['mrr']))
pd.DataFrame(replay).to_csv(R/'replay.csv',index=False)
print(pd.DataFrame(replay).groupby(['arch','method']).recomputed.mean())



