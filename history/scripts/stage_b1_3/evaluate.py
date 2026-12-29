"""Frozen evaluation. Radii read only here and in isolated construction and mathematical controls."""
from .validation import *
from scripts.stage_b1_1.baseline import ranks
from scripts.stage_b1_1.learn import model_for
from scripts.stage_b1.metrics import recall
from functools import lru_cache
@lru_cache(None)
def truth(dataset):return radii(dataset,'train')
def ts(v):return torch.tensor(v,dtype=torch.float32)
def structure(m,cp,u,obs,scale):
    n=m.name;sh=SH.get(n,SPARSE)
    def estimate(sc):return m.pred(u,ts(sc)).numpy()[:,:,0]*cp['sd'][0]+cp['mean'][0]
    result={}
    for name,v in [('observed',sh),('common',SPARSE),('unseen',[z for z in HIDDEN if z not in sh]),('diag',DIAG)]:
        if not v:continue
        pred=estimate(np.asarray(v)*np.sqrt(2) if name=='diag' else v)
        target=obs['diag'] if name=='diag' else obs['curve'][:,v]
        result[name]=rms(pred-target)
        result[name+'_norm']=result[name]/cp['sd'][0]
    if m.ratio:
        a=m.scale(u);sc=ts([1,2,4,8])
        def f(x,t):
            if isinstance(m,Extension):return m.output(x,t)
            return m.F((t/x).unsqueeze(-1))
        for factor in (1.5,2.):
            result['violation' if factor==1.5 else 'violation2']=rms((f(a,sc)-f(a*factor,sc*factor)).numpy())
        result.update(overlap=overlap(scale,sh),scale_min=float(a.min()),scale_max=float(a.max()))
    return result
def variants(t,a,s,test,x,w,ot,oe):
    for j in jobs():
        if j[:3]!=(t,a,s):continue
        n=j[-1]
        for k in BUDGET if t=='id' and test=='fresh' else [6400]:
            m,cp=model(j,k)
            raw=[m.h(torch.from_numpy(z)) for z in (x,w)]
            ux,ue=[v.numpy() for v in raw]
            info=dict(seconds=cp['seconds'],params=cp['total']-(cp['F'] if n=='Preserve' else 0),F_params=cp['F'] if n!='Preserve' else 0,val=cp['history'][-1]['val'])
            if m.ratio:
                xt,xe=[m.scale(z).numpy() for z in raw]
                st=structure(m,cp,raw[-1],oe,xt)
                yield n,k,'a',xt,xe,dict(**st,**info),(ux,ue)
            else:
                if n!='Preserve':info.update(structure(m,cp,raw[-1],oe,None))
            yield n,k,'u',ux,ue,info,None
            if n=='Preserve':yield 'AE-CDF',k,'rank',*ranks(ux,ue),info,None
    if t in ['id','FullGap']:
        cp=load(H/f'checkpoints/{tag(t)}_{a}_{s}_{s}_S1.pt')
        m=model_for('S1',s);m.load_state_dict(cp['state']);m.eval().requires_grad_(False)
        yield 'S1',1600,'u',*[(m.h(torch.from_numpy(z)).numpy()-cp['mu'])/(cp['var']+1e-8)**.5 for z in [x,w]],{},None
    for n,i in [('ACLength',6),('SqrtPixelSum',0)]:
        yield n,0,'fixed',*[o['geom'][:,i:i+1]**(1 if i else .5) for o in (ot,oe)],{},None
def score(task):
    t,a,s=task
    folder=E/key(task);folder.mkdir(exist_ok=True)
    dest=folder/'scores.json'
    if dest.exists():return read(dest)
    train=truth(ds(t))[l.ids(tag(t))];x,_,norm=l.getz(tag(t),a,s)
    if t in ['DownstreamGap','FullGap']:assert not ((train>=12)&(train<=18)).any()
    ot=l.getobs(tag(t),'train')
    rows=[];detail=[];native=[]
    for test in ['fresh']+(['shift'] if t!='FullGap' else [])+(['gap'] if t in ['DownstreamGap','FullGap'] else []):
        y=np.load(F/f'{test}_r.npy')
        w=norm.apply(np.load(E/f'{ds(t)}_{a}_{s}_{test}.npy'))
        with np.load(E/f'{test}_obs.npz') as q:oe={k:q[k] for k in ['curve','diag','geom']}
        with np.load(E/f'{test}_pairs.npz') as f:pairs=f['quad'],f['cand']
        i,j,c,d=pairs[0].T
        cross=((y[c]<12)&(y[d]>18))|((y[c]>18)&(y[d]<12))
        twice=y[c]+2*(y[j]-y[i]);use=(twice>=5)&(twice<=24)
        for n,k,coord,xt,xe,info,raw in variants(t,a,s,test,x,w,ot,oe):
            base=dict(tag=t,arch=a,seed=s,test=test,method=n,coord=coord,steps=k,protocol=protocol(n))
            path=folder/f'{test}_{n}_{k}_{coord}.npz'
            m,sub=measure(xt,xe,train,y,pairs,savefile=path,extra=(x,w))
            with np.load(path) as ar:
                u=ar['u'];hat=u[c]+ar['q'];hat2=hat+ar['q']
                if cross.any():
                    z=cross
                    sub.append(dict(subset='cross',n=int(z.sum()),transfer_rmse=rms(ar['pred'][z]-y[d[z]]),point_rmse=rms(ar['point'][z]-y[d[z]]),norm_rmse=rms(hat[z]-u[d[z]])/ar['scale'],**recall(ar['ranks'][z])))
            valid=np.ones(len(i),bool)
            if coord=='a' or coord=='fixed':valid=hat[:,0]>0
            if coord=='rank':valid=(hat[:,0]>=0)&(hat[:,0]<=1)
            m['invalid']=1-valid.mean()
            m['composition_rmse']=rms(probe(xt,train,True)(hat2[use])-twice[use])
            m['composition_n']=int(use.sum())
            if coord=='a':
                ratio=xe[:,0]/y
                m.update(scale_cv=ratio.std()/ratio.mean())
                rr=dict(**base,scale_add_rmse=m['transfer_rmse'],raw_probe_single=rms(probe(raw[0],train,True)(raw[1])-y),status='noninjective-unresolved')
                if n!='PositiveNet':
                    if n=='Exp':
                        valid=(hat[:,0]>8*np.exp(-8))&(hat[:,0]<8*np.exp(8))
                        v=np.log(hat[valid]/8)
                        rr['clamp_rate']=float((abs(raw[1])>=8).mean())
                    else:
                        valid=hat[:,0]>1e-5
                        z=(hat[valid]-1e-5)/8
                        v=z+np.log(-np.expm1(-z))-1
                    rr.update(status='valid-only',inverse_invalid=1-valid.mean(),equivalent_u_rmse=rms(probe(raw[0],train,True)(v)-y[d[valid]]) if valid.any() else None)
                native.append(rr)
            rows.append(dict(**base,**m,**info))
            detail.extend(dict(**base,**v) for v in sub)
    result=dict(rows=rows,detail=detail,native=native)
    save(dest,result);print(task,len(rows),flush=True)
    return result
if __name__=='__main__':
    for k in ['design','scoring','freeze','inference','images']:verify(k)
    tasks=list(dict.fromkeys(j[:3] for j in jobs()))
    with ProcessPoolExecutor(3) as pool:results=list(pool.map(score,tasks))
    names=['metrics_by_seed.csv','transfer_metrics.csv','equivalent_solutions/native.csv']
    for field,f in zip(['rows','detail','native'],names):
        table(O/f,[row for r in results for row in r[field]])
    seal('evaluation',[O/f for f in names]+list(E.glob('*/*.json'))+[D/'inference.json'])
