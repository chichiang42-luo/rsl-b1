"""Only executed after training freeze. Separate trials, inference and scoring."""
from .learn import model_for,standard,jobs,key,CP,protocol,training
from .protocol import *
from .metrics import measure,trials,oracle,KEYS,radii
from .baseline import ranks,extend,R
from scripts.evaluate_rsl import extract
from models.factory import build_encoder
from scripts.stage_b1.metrics import rms
from concurrent.futures import ProcessPoolExecutor
import torch,hashlib,sys
from functools import lru_cache
E=O/'evaluations'
E.mkdir(exist_ok=True)
SETS={'id':['fresh','shift','old'],'gap':['gap','fresh','old'],'Holdout':['gap']}
def tests(tag):return SETS.get(tag,['fresh'])
def targets(tag,test):
    if test=='old':return radii(dataset(tag),'test')
    return np.load(F/(test+'_r.npy'))
def qpath(tag,test,kind):
    stem=dataset(tag) if test=='old' else ''
    return E/f'{stem}_{test}_{kind}.npz'
def build_trials():
    for tag,test in [('id','old'),('gap','old'),('id','fresh'),('gap','gap'),('id','shift')]:
        y=targets(tag,test)
        for kind in ['add','mul']:
            if kind=='mul' and test!='fresh':continue
            qa,c=trials(y,kind)
            p=qpath(tag,test,kind)
            np.savez_compressed(p,quad=qa,candidates=c)
    for test in ['fresh','shift','gap']:
        imgs=np.load(F/(test+'.npy'))
        assert [hashlib.sha256(x.tobytes()).hexdigest() for x in imgs]==read(F/(test+'.json'))['hashes']
def features(task):
    tag,arch,s=task
    ds=dataset(tag)
    run,ev,cache,_=locations(arch,ds,'D01',s)
    model=build_encoder(read(run/'config.json'))
    model.load_state_dict(torch.load(run/'checkpoints/final.pt',map_location='cpu',weights_only=True)['model'])
    model.eval().requires_grad_(False)
    # Check image scaling and cache alignment against a held-back historic batch.
    gray=np.load(B/'datasets'/ds/'gray.npy')[:128].astype('f')/255
    ref=np.load(cache/'test.npy')[:128]
    error=float(np.linalg.norm(extract(model,gray,'cpu')-ref)/np.linalg.norm(ref-ref.mean(0)))
    assert error<.001,(task,error)
    for test in tests(tag):
        if test=='old':continue
        images=np.load(F/(test+'.npy'))
        file=E/f'{ds}_{arch}_{s}_{test}.npy'
        if not file.exists():frozen_array(file,extract(model,images.astype('f')/255,'cpu'))
    print('inference',task,error,flush=True)
    return dict(tag=tag,arch=arch,encoder=s,cache_relative_error=error)

def observations(task,t):
    tag,arch,s=task
    p=f'{tag}_{arch}_{s}'
    for name in ['sum','z','signed_z']:
        a,b,c,d=np.load(R/(p+'_'+name+'.npy')).T
        err=abs(t[b]-t[a]-t[d]+t[c])
        yield dict(tag=tag,arch=arch,encoder=s,rule=name,n=len(a),mean_abs=err.mean(),median_abs=np.median(err),
                   within_tol=(err<=.01).mean(),opposite=((t[b]-t[a])*(t[d]-t[c])<0).mean())
def methods(task,x,w,t,y,sums):
    tag,arch,s=task
    p=f'{tag}_{arch}_{s}'
    def fetch(k):return np.load(R/(p+'_'+k+'.npy'))
    for name,u in [('PCA',(w-x.mean(0,dtype=float))@fetch('vec')),('Arc',extend(x,w,fetch('Arc').ravel())),
                   ('PixelSum',sums),('Sqrt',np.sqrt(sums)),('Rank',ranks(fetch('PixelSum'),sums)[1])]:
        yield name,'Prior' if name=='Sqrt' else 'Base',s,fetch(name),u,{}
    yield 'z','Base',s,x,w,{}
    for name in (KEYS if arch=='cnn' and s==42 else ['Constant','Random']):
        yield name,'Oracle' if name not in ['Constant','Random'] else 'Base',s,oracle(name,t,59),oracle(name,y,60),{}
    for job in jobs():
        if job[:3]!=task:continue
        h,n=job[-2:]
        m=model_for(n,h)
        cp=torch.load(CP/(key(job)+'.pt'),weights_only=True)
        assert cp['step']==1600 and cp['cfg']['job']==list(job)
        m.load_state_dict(cp['state'])
        m.eval().requires_grad_(False)
        ut,u=[m.h(torch.from_numpy(a)) for a in (x,w)]
        meta=dict(raw_train_var=cp['var'],raw_test_var=float(u.var(unbiased=False)),val_rec=cp['history'][-1]['val_rec'],
                  steps=cp['step'],G_norm=cp['history'][-1]['G_norm'])
        if standard(n):
            ut,u=[(a-cp['mu'])/(cp['var']+EPS)**.5 for a in (ut,u)]
        if m.G is not None:
            meta['decoder_residual']=float(((m.G(u).numpy()-w)**2).sum()/(w**2).sum())
        yield n,protocol(n),h,ut.numpy(),u.numpy(),meta
        if n=='AE' and h==s:
            a,b=ranks(ut.numpy(),u.numpy())
            yield 'Uniformize','U0',h,a,b,dict(steps=1600,val_rec=meta['val_rec'])

def score_task(task):
    tag,arch,s=task
    stem=f'{tag}_{arch}_{s}'
    out=E/stem
    out.mkdir(exist_ok=True)
    file=out/'scores.json'
    if file.exists():return read(file)
    x,_,norm=training(*task)
    ds=dataset(tag)
    t=radii(ds,'train')
    if tag in STRESS:t=t[np.load(D/(tag+'.npy'))]
    rows=[]
    details=[]
    for test in tests(tag):
        y=targets(tag,test)
        if test=='old':
            cache=Path(read(D/'sources.json')[f'{ds}_{arch}_{s}']['cache'])
            w=norm.apply(np.load(cache/'test.npy'))
            sums=np.load(D/f'{ds}_test_sum.npy')[:,None]
        else:
            w=norm.apply(np.load(E/f'{ds}_{arch}_{s}_{test}.npy'))
            sums=np.load(F/(test+'.npy')).sum((1,2))[:,None]/255
        cases={}
        for kind in (['add','mul'] if test=='fresh' else ['add']):
            with np.load(qpath(tag,test,kind)) as data:cases[kind]=data['quad'],data['candidates']
        for n,proto,h,ut,u,meta in methods(task,x,w,t,y,sums):
            for kind,pairs in cases.items():
                label=dict(tag=tag,test=test,relation=kind,arch=arch,encoder=s,head=h,method=n,protocol=proto)
                savefile=out/f'{test}_{kind}_{h}_{n}.npz' if kind=='add' and (n!='z' or s==42) else None
                m,detail=measure(ut,u,t,y,pairs,kind,n,savefile,None if n=='z' else (x,w))
                if n=='z':m.update(u_z_residual=0.,q_dz_residual=0.)
                m.setdefault('raw_train_var',m['train_var'])
                m.setdefault('raw_test_var',m['u_var'])
                m.update(meta)
                m['collapsed']=bool(m['raw_train_var']<=1e-6)
                rows.append(dict(**label,**m))
                details.extend(dict(**label,**d) for d in detail)
    result=dict(scores=rows,detail=details,obs=list(observations(task,t)))
    save(file,result)
    print(stem,len(rows),flush=True)
    return result

if __name__=='__main__':
    for name in ['splits','registration','oracle_pass','learning','freeze','baseline','assessment']:verify(name)
    build_trials()
    with ProcessPoolExecutor(3) as pool:
        diag=list(pool.map(features,product(['id','gap'],ARCH,SEEDS)))
        table(E/'cache_check.csv',diag)
        runs=list(pool.map(score_task,product(['id','gap']+STRESS,ARCH,SEEDS)))
    rows=[r for run in runs for r in run['scores']]
    table(O/'metrics_by_seed.csv',rows)
    table(O/'transfer_metrics.csv',[r for run in runs for r in run['detail']])
    table(O/'unsupervised/observable_matching.csv',[r for run in runs for r in run['obs']])
    seal('scoring',[O/'metrics_by_seed.csv',O/'transfer_metrics.csv',*E.glob('*.npz'),*E.glob('*.npy'),*E.glob('*/scores.json')])
