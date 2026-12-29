"""Frozen evaluation only. All probe fits use training rows. Val alignment is diagnostic."""
from .formal import filekey
from .power import *
from scripts.stage_b1_1.metrics import measure,trials,KEYS,oracle,radii,probe,rms
from scripts.stage_b1_1.baseline import ranks,extend,graph
from scripts.stage_b1_1.learn import model_for,standard
from itertools import product
import pandas as pd
def tests(t):
    return ['gap','fresh'] if t=='gap' else ['fresh','shift']+(['gap'] if t=='Gap' else [])
def label(t,a,s):return filekey((t,a,s))
def oldtag(t):return {'HighRadius':'Nonuniform','Bimodal':'Clustered'}.get(t,t)
def methods(task,test,ot,ov,oe,x,v,w):
    t,a,s=task
    xyz=x,v,w
    yield 'z','U0',xyz,None,{}
    vec=np.linalg.eigh(x.astype(float).T@x)[1][:,-1:]
    pcs=[(u-x.mean(0,dtype=float))@vec for u in xyz]
    yield 'PCA','U0',pcs,None,{}
    if t=='Gap':arc=graph(x,pcs[0])[2]
    else:arc=np.load(H/f'coordinate_baselines/{oldtag(t)}_{a}_{s}_Arc.npy').ravel()
    yield 'Arc','U0',[arc[:,None],extend(x,v,arc),extend(x,w,arc)],None,{}
    obs=[ot,ov,oe]
    for name,j in [('PixelSum',0),('SpatialMoment',4),('Perimeter',5),('ACLength',6)]:
        parts=[o['geom'][:,j:j+1] for o in obs]
        yield name,'U1-fixed' if j==6 else 'G',parts,None,{}
        if j==0:
            yield 'Sqrt','G',[np.sqrt(b) for b in parts],None,{}
            yield 'PixelSum-Rank','U0',[ranks(parts[0],b)[1] for b in parts],None,{}
    yield 'StatPC','U1-fixed',[statpc(ot,o)[1] for o in obs],None,{}
    cfg=read(D/'transforms.json')[t]
    for group in zip(*(apply_fit(o,cfg) for o in obs)):
        yield group[0][0],'U1-library',[g[1] for g in group],None,{}
    old=[] if t=='Gap' else ['AE','Geo']
    if t in ['id','gap']:old+=['Wdiff','S1']
    if t=='id' and s==42:old+=['Order','Clock','Speed']
    for n in old:
        cp=torch.load(H/f'checkpoints/{oldtag(t)}_{a}_{s}_{s}_{n}.pt',weights_only=True)
        m=model_for(n,s);m.load_state_dict(cp['state']);m.eval().requires_grad_(False)
        parts=[m.h(torch.from_numpy(q)).numpy() for q in xyz]
        if standard(n):parts=[(p-cp['mu'])/(cp['var']+1e-8)**.5 for p in parts]
        yield n,('W' if n in ['Wdiff','S1'] else 'O' if n in ['Order','Speed','Clock'] else 'U0'),parts,None,dict(steps=1600,raw_var=cp['var'])
        if n=='AE':yield 'AE-CDF','U0',[ranks(parts[0],p)[1] for p in parts],None,dict(steps=1600)
    for j in jobs():
        if j[:3]!=task:continue
        n=j[-1];paths=[CP/(filekey(j)+'.pt')]
        if j in PILOT and test=='fresh':paths.extend([O/f'pilot/{filekey(j)}.{b}.pt' for b in [1600,6400]])
        for f in paths:
            cp=torch.load(f,weights_only=True)
            assert cp['cfg']['job']==list(j)
            name=n if f.parent==CP else f"{n}-{cp['step']}"
            inputs=xyz
            if n=='Spatial':
                tx,tv,norm=getz(t,a,s,True)
                inputs=tx,tv,norm.apply(np.load(E/f'{a}_{test}_sp.npy'))
            m=Model(n,s,inputs[0].shape[1])
            m.load_state_dict(cp['state']);m.eval().requires_grad_(False)
            u=[m.h(torch.from_numpy(q)) for q in inputs]
            meta={k:cp[k] for k in ['seconds','h','F','G','total','positive']}
            meta.update(steps=cp['step'],val=cp['history'][-1]['val'],active=cp['total']-(cp['F'] if n=='Preserve' else 0))
            if m.G is not None:meta['decoder_residual']=float(((m.G(u[-1]).numpy()-w)**2).sum()/(w**2).sum())
            pred=None
            if n!='Preserve':
                sc=torch.tensor(S if n!='MultiHead' else S[:5],dtype=torch.float32)
                pred=(m.target,m.pred(u[-1],sc).numpy()*np.array(cp['sd'])+np.array(cp['mean']))
            parts=[q.numpy() for q in u]
            if m.ratio:
                pos=[m.scale(q).numpy() for q in u]
                yield name,'U1-ratio',pos,pred,meta
                yield name+'-u','U1-ratio',parts,None,meta
                yield name+'-log','U1-ratio',[np.log(q) for q in pos],None,meta
            else:yield name,'U0' if n=='Preserve' else 'U1-control' if n in CONTROLS else 'U1',parts,pred,meta
            if t=='Gap' and n=='Preserve':
                yield 'AE','U0',parts,None,meta
                yield 'AE-CDF','U0',[ranks(parts[0],q)[1] for q in parts],None,meta
def intrinsic(base,ot,oe,pred,xt,xe):
    n=base['method']
    if n in ('AE','StatPC','Preserve'):
        def design(u):return np.c_[np.ones(len(u)),u,u*u]
        pred=('corr',(design(xe)@np.linalg.lstsq(design(xt),ot['corr'][:,:5,0],rcond=None)[0])[:,:,None])
    if pred is None:return []
    k,p=pred
    sd=calibration(ot,k)[1]
    e=p-oe[k][:,:p.shape[1]]
    rows=[]
    for group,span in [('seen',slice(5)),('unseen',slice(5,None))]+[(str(b),slice(i,i+1)) for i,b in enumerate(S)]:
        z=e[:,span]
        if z.size:rows.append(dict(**base,target=k,scale=group,rmse=rms(z),normalized=rms(z/sd),quadratic_probe=n in ['AE','StatPC','Preserve']))
    return rows
@lru_cache(maxsize=6)
def truth(ds,part):return radii(ds,part)
def score_task(task):
    t,a,s=task
    folder=E/label(*task);folder.mkdir(exist_ok=True)
    result=folder/'scores.json'
    if result.exists():return read(result)
    ds=ds_for(t)
    x,v,norm=getz(t,a,s)
    ot,ov=[getobs(t,k) for k in ['train','val']]
    train=truth(ds,'train')[ids(t)];val=truth(ds,'val')
    rows=[];detail=[];struct=[]
    for test in tests(t):
        y=np.load(F/(test+'_r.npy'))
        w=norm.apply(np.load(E/f'{ds}_{a}_{s}_{test}.npy'))
        with np.load(E/(test+'_obs.npz')) as ar:oe={k:ar[k] for k in ot}
        pairs={}
        for kind in (['add','mul'] if test=='fresh' else ['add']):
            with np.load(E/f'{test}_{kind}.npz') as ar:pairs[kind]=ar['quad'],ar['cand']
        def allparts():
            yield from methods(task,test,ot,ov,oe,x,v,w)
            if a=='cnn' and s==42:
                for n in KEYS+['Sinh']:
                    yield n,'Oracle',[np.sinh((r[:,None]-14)/6) if n=='Sinh' else oracle(n,r,59+i) for i,r in enumerate([train,val,y])],None,{}
        for n,proto,(xt,xv,xe),pred,meta in allparts():
            base=dict(tag=t,arch=a,seed=s,test=test,method=n,protocol=proto)
            struct+=intrinsic(base,ot,oe,pred,xt,xe)
            aligned=probe(xv,val,False)(xe)
            for kind,p in pairs.items():
                if meta.get('steps',0)>400 and proto.startswith('U1') and kind=='mul':continue
                dest=folder/f'{test}_{n}.npz' if kind=='add' else None
                met,sub=measure(xt,xe,train,y,p,kind,n,dest,None if n=='z' else (x,w))
                if n=='z':met.update(u_z_residual=0.,q_dz_residual=0.)
                if dest:
                    frozen_array(folder/f'{test}_{n}_align.npy',aligned)
                met.update(meta)
                met['val_aligned_rmse']=rms(aligned-y)
                met['collapsed']=bool(met.get('raw_var',met['train_var'])<=1e-6)
                rows.append(dict(**base,relation=kind,**met))
                detail.extend(dict(**base,relation=kind,**d) for d in sub)
    out=dict(rows=rows,detail=detail,intrinsic=struct)
    save(result,out);print(task,len(rows),flush=True)
    return out
if __name__=='__main__':
    for name in ['inference','power_fit','freeze','registration','paths']:verify(name)
    seal('evaluation_code',[SRC/'evaluate.py',Path('scripts/stage_b1_1/metrics.py'),Path('scripts/stage_b1/metrics.py'),Path('scripts/stage_b1/groups.py')])
    tasks=list(product(['id','gap'],ARCH,SEEDS))+list(product(TAGS,ARCH,[42]))
    with ProcessPoolExecutor(3) as pool:out=list(pool.map(score_task,tasks))
    for k,name in [('rows','metrics_by_seed'),('detail','transfer_metrics'),('intrinsic','intrinsic_metrics')]:
        table(O/(name+'.csv'),[r for d in out for r in d[k]])
    seal('evaluated',[*E.glob('*/scores.json'),O/'metrics_by_seed.csv',O/'transfer_metrics.csv',O/'intrinsic_metrics.csv',D/'evaluation_code.json'])
