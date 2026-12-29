"""Frozen scoring only. One independent readout per training distribution."""
from pilot import *
from scripts.stage_b1_1.metrics import probe,recall,rms,diff,retrieve,stats,radii
from scripts.stage_b1_2.stats import corr,S
from scripts.stage_b1_3.validation import ac,duration
import pandas as pd
Q=R/'eval';Q.mkdir(exist_ok=True)
visual=['disk','background','foreground','contrast','position','aa','gradient','mixed']
tests=['fresh','shift','gap']+visual
def arr(k,ext=''):return np.load(T/(k+ext+'.npy'))
def attr(k):return arr(k,'_meta')
@lru_cache(None)
def dataset(k):
    im=arr(k);r=attr(k)[:,0]
    c=arr(k,'_curve');obs=[]
    for start in range(0,len(im),64):
        x=im[start:start+64]/255
        q=corr(x);obs.append(np.c_[(q[:,0,:64]+q[:,:64,0])/2,q[:,S,S]]/q[:,0,0,None])
    with np.load(T/(k+'_pairs.npz')) as z:return r,z['quad'],z['cand'],np.concatenate(obs),c
def strata(r,q):
    a,b,c,d=q.T
    mag=abs(r[b]-r[a]);gap=(r>=12)&(r<=18);base=~gap[a]&~gap[b]
    return dict(small=mag<2,medium=(mag>=2)&(mag<=3),large=mag>3,
        positive=r[b]>r[a],negative=r[b]<r[a],edge=(r[d]<=6)|(r[d]>=23),
        low=r[c]<12,mid=gap[c],high=r[c]>18,deep=((r[q]>=13)&(r[q]<=17)).all(1),
        C_only=base&gap[c]&~gap[d],D_only=base&gap[d]&~gap[c],
        cross=((r[c]<12)&(r[d]>18))|((r[d]<12)&(r[c]>18)))
def error(e):
    v=abs(e);p=np.percentile(v,[50,90,95,99])
    return dict(n=len(e),rmse=rms(e),mae=v.mean(),p50=p[0],p90=p[1],p95=p[2],p99=p[3],worst=v.max(),failure=(v>.5).mean())
def grade(base,x,u,train,positive,records,detail,comp,save=False):
    k=base['test'];r,q,cand,_,_=dataset(k)
    a,b,c,d=q.T;x=x.astype(float);u=u.astype(float)
    decode=probe(x,train,True)
    rank=retrieve(u,diff,q,cand)
    delta=u[b]-u[a];out=u[c]+delta
    pred=decode(out);e=pred-r[d];single=decode(u)-r
    rev=decode(u[d]-delta)-r[c]
    g=np.random.default_rng(763);i,j=g.integers(len(x),size=(2,4096));qt=x[j]-x[i]
    g=np.random.default_rng(65)
    other=u[c]+g.normal(size=delta.shape)*qt.std(0)+qt.mean(0)
    null=[rms(decode(z)-r[d]) for z in (u[c],other,u[c]+delta[g.permutation(len(q))])]
    groups=strata(r,q);worst=0
    for name,ix in groups.items():
        if ix.any():
            detail.append(dict(**base,subset=name,**error(e[ix]),**recall(rank[ix]),point=rms(single[d[ix]])))
            worst=max(worst,rms(e[ix]))
    records.append(dict(**base,**error(e),**recall(rank),reverse=rms(rev),single=rms(single),point=rms(single[d]),
        linear=rms(probe(x,train,False)(u)-r),train_var=x.var(0).sum(),invalid=float((out<=0).mean()) if positive else 0,
        zero=null[0],random=null[1],shuffle=null[2],worst_group=worst,match=rms(r[c]+r[b]-r[a]-r[d])))
    if save:
        np.savez_compressed(Q/(key(base.values())+'.npz'),r=r,q=q,u=u,pred=pred,rank=rank,reverse=rev,single=single)
    if k!='fresh':return
    dr=r[b]-r[a];last=r[c]+16*dr;common=(last>=5)&(last<=24)
    order=r.argsort();assert common.sum()>0
    for L0 in [1,2,4,8,16]:
        exact=r[c]+L0*dr;h=u[c]+L0*delta;estimate=decode(h)
        idx=r[order].searchsorted(exact).clip(1,len(r)-1)
        z=order[idx-(abs(exact-r[order[idx-1]])<abs(exact-r[order[idx]])).astype(int)]
        for label,ix in [('all',(exact>=5)&(exact<=24)),('common',common)]:
            comp.append(dict(**base,length=L0,cohort=label,**error((estimate-exact)[ix]),quant=rms((r[z]-exact)[ix]),matched=rms((estimate-r[z])[ix]),invalid=(h[ix]<=0).mean() if positive else 0))
def diag(m,cp,n,raw,corrected=False):
    k='fresh';_,_,_,obs,curve=dataset(k)
    sh=shifts('Dense64' if n=='F4' else n);unseen=[v for v in HIDDEN if v not in sh]
    row={}
    for label,points in [('observed',sh),('common',SPARSE),('unseen',unseen),('diag',S)]:
        if not len(points):continue
        sc=torch.Tensor(np.asarray(points)*(np.sqrt(2) if label=='diag' else 1))
        target=obs[:,64:] if label=='diag' else obs[:,points]
        if n=='F4':
            v=torch.stack([raw.expand(-1,len(sc)),(torch.log2(sc.clamp(min=.25))/2-1).expand(len(raw),-1)],-1)
            p=m.F(v)
        else:p=m.pred(raw,sc)
        row[label]=rms(p.numpy()[:,:,0]*cp['sd'][0]+cp['mean'][0]-target)
    return row
def normalize(z,cp):
    n=cp['norm']
    return torch.tensor((z-np.array(n['mean']))/n['scale'],dtype=torch.float32)
def probes(base,z,w,rows):
    y=attr('mixtrain');v=attr('mixed')
    for j,name in enumerate(['radius','x','y','fg','bg','contrast']):
        for non in [False,True]:
            out=probe(z,y[:,j],non)(w)
            rows.append(dict(**base,attribute=name,probe='tanh32' if non else 'OLS',rmse=rms(out-v[:,j]),r2=1-((out-v[:,j])**2).mean()/v[:,j].var()))
def bench(enc,m,cp):
    x=arr('fresh')[:64]
    def fn():
        z=enc(torch.tensor(x[:,None],dtype=torch.float32)/255).numpy()
        raw=m.h(normalize(z,cp))
        return m.scale(raw) if m.ratio else raw
    return duration(fn,64)
def write(out,rows):
    p=Q/(out+'.json');save(p,rows)
def pack():
    return {v:[] for v in ['metrics','strata','composition','profiles','probe','complexity','equiv','trajectory','representations']}
def represent(base,z,rows):
    s=stats(z)
    rows.append(dict(**base,variance=s['trace'],rank=s['rank'],collapse=s['trace']<=1e-6))
def mapped(base,x,u,t,raw,rows):
    r,q,*_=dataset('fresh');a,b,c,d=q.T
    x=x.astype(float);u=u.astype(float);f=probe(x,t,True)
    h=u[c]+u[b]-u[a];valid=h[:,0]>0
    orig=f(h);err=rms(orig-r[d])
    for name,rec in [('log',np.exp(np.log(u))),('dual',.5*(np.exp(np.log(u))+np.sqrt(u**2)))]:
        v=rec[c]+rec[b]-rec[a];ok=valid&(v[:,0]>0)
        rows.append(dict(**base,space=name,max_delta=abs(v-h).max(),invalid=1-ok.mean(),native=err,conjugate=rms(f(np.exp(np.log(v[ok])))-r[d[ok]]) if ok.any() else None,
            direct_log=rms(probe(np.log(x),t,True)(np.log(u[c])+np.log(u[b])-np.log(u[a]))-r[d]),
            direct_raw=rms(probe(raw[0],t,True)(raw[1][c]+raw[1][b]-raw[1][a])-r[d])))

def paths(a,s,source,enc,keys):
    z={}
    for k in keys:
        p=Q/f'{a}_{s}_{source}_{k}.npy'
        if not p.exists():
            im=np.load(R/'pilot_train.npy')[:2048] if k=='fit' else arr(k)
            v=old.forward(enc,im)[0]
            tmp=p.with_suffix('.tmp')
            with tmp.open('wb') as fp:np.save(fp,v)
            tmp.replace(p)
        z[k]=np.load(p)
    return z
def costs(a,m,cp,enc):
    cnn=a=='cnn'
    return dict(encoder=l.count(enc),head=l.count(m.h),predictor=l.count(m.F),relation=0,ops=2,
        enc_MAC=3588096 if cnn else 55985152,head_MAC=2064,F_MAC=sum(f.in_features*f.out_features for f in m.F if isinstance(f,nn.Linear)),
        nonlinear_enc=16*32**2+32*16**2+64*8**2+256 if cnn else 4*65*512,
        softmax_rows=0 if cnn else 4*4*65,norm_rows=0 if cnn else 9*65,
        nonlinear_head=16+int(m.ratio),us=bench(enc,m,cp),seconds=cp['seconds'],prep=cp['prep'],queries=cp['queries'])
@torch.no_grad()
def neural(task0):
    a,s,source=task0;out=key(task0)
    if (Q/(out+'.json')).exists():return
    pack0=pack();pilot0=source.startswith('F') or source=='Init'
    if pilot0:
        enc=init(a,source)
        if source!='Init':
            cp=load(W/f'pilot_{a}_42_{source}.512.pt')
            enc.load_state_dict(cp['enc'])
        js=[('pilot',a,s,source)]
    else:
        enc=encoder(OOD if source=='gap' else ID,a,s)
        js=[j for j in matrix() if j[1:3]==(a,s) and (j[0]=='FullGap')==(source=='gap')]
    enc.requires_grad_(False).eval()
    keys0=['fresh','gap'] if source=='gap' else tests+['mixtrain']
    if pilot0:keys0=['mixed','mixtrain'] if source=='Init' else tests+['fit','mixtrain']
    z=paths(a,s,source,enc,keys0)
    print('features',out,flush=True)
    if source!='gap':
        desc=dict(arch=a,seed=s,method=source,space='z')
        represent(desc,z['mixed'],pack0['representations'])
        probes(desc,z['mixtrain'],z['mixed'],pack0['probe'])
    if source=='Init':write(out,pack0);return
    for j in js:
        t,_,_,n=j
        if pilot0:
            tx=z['fit'];train=radii(OOD,'train')[:len(tx)]
        elif t=='E2':
            tx=np.load(R/f'{a}_{s}_mixed_train.npy');train=attr('mixtrain')[:,0]
            assert np.allclose(tx,z['mixtrain'],atol=1e-5)
        else:
            tx=np.load(old.sources(ds(t),a,s)[0]/'train.npy')[ids(t)]
            train=radii(ds(t),'train')[ids(t)]
        if t in ['FullGap','DownstreamGap','pilot']:assert not ((train>=12)&(train<=18)).any()
        for k in ([512] if pilot0 else BUDGET if t=='id' else [6400]):
            if not pilot0:cp=load(W/(key(j)+f'.{k}.pt'))
            assert cp['job']==list(j) and cp['step']==k and cp['protocol']==sha(R/'protocol.md')
            m=build(('Free49' if n=='F4' else 'Dense64') if pilot0 else n,s)
            m.load_state_dict(cp['state']);m.eval()
            base=dict(tag=t,arch=a,seed=s,method=n,step=k)
            def raw(v):return m.h(normalize(v,cp))
            def coord(v):
                h=raw(v);return (m.scale(h) if m.ratio else h).numpy()
            x=coord(tx)
            final=k in [512,6400]
            primary=final and (pilot0 or t=='E2' or (n=='Dense64' and t=='id'))
            if final:
                pack0['complexity'].append(dict(**base,**costs(a,m,cp,enc)))
                pack0['trajectory'].extend(dict(tag=t,arch=a,seed=s,method=n,**h) for h in cp['history'])
            if primary:
                desc=dict(arch=a,seed=s,method=n if pilot0 else t,space='coordinate')
                probes(desc,coord(z['mixtrain']),coord(z['mixed']),pack0['probe'])
                represent(desc,coord(z['mixed']),pack0['representations'])
                represent(dict(**base,space='z_fresh'),z['fresh'],pack0['representations'])
            if t=='id' and n in ['Dense64','Log','Scale'] and final:
                mapped(base,x,coord(z['fresh']),train,[raw(tx).numpy(),raw(z['fresh']).numpy()],pack0['equiv'])
            pr=diag(m,cp,('Dense64' if pilot0 and n!='F4' else n),raw(z['fresh']))
            pack0['profiles'].append(dict(**base,**pr,effective=cp.get('effective'),queries=cp['queries'],val=cp['history'][-1]['val']))
            which=tests if primary else ['fresh']+(['shift'] if final and t=='id' else [])+(['gap'] if t in ['DownstreamGap','FullGap'] else [])
            for test in which:
                grade(dict(**base,test=test),x,coord(z[test]),train,m.ratio,pack0['metrics'],pack0['strata'],pack0['composition'],final)
    write(out,pack0);print('scored',out,flush=True)
def fixed():
    pack0=pack();x=l.getobs('id','train')['geom'];train=radii(ID,'train')
    for n in ['AC','Border','Sqrt']:
        base=dict(tag='fixed',arch='pixels',seed=0,method=n,step=0)
        def measure0(im):
            u=im/255
            if n=='Sqrt':return np.sqrt(u.sum((1,2)))
            if n=='Border':
                b=np.median(np.concatenate([u[:,0],u[:,-1],u[:,1:-1,0],u[:,1:-1,-1]],1),1)
                u=u-b[:,None,None]
            return ac([u])
        im=arr('fresh')[:64];us=duration(lambda:measure0(im),64)
        pack0['complexity'].append(dict(**base,encoder=0,head=0,predictor=0,relation=0,ops=2,us=us,seconds=0,queries=0))
        for test in tests:
            tx=x[:,6:7] if n!='Sqrt' else np.sqrt(x[:,:1])
            u=measure0(arr(test))[:,None]
            if n=='Border':assert np.allclose(u[:,0],np.trapz(arr(test,'_curve'),axis=1))
            grade(dict(**base,test=test),tx,u,train,True,pack0['metrics'],pack0['strata'],pack0['composition'],True)
    write('fixed',pack0)
def collect(tasks):
    rows=pack()
    for name in ['fixed']+list(map(key,tasks)):
        d=read(Q/(name+'.json'))
        for k in rows:rows[k]+=d[k]
    for k,v in rows.items():
        pd.DataFrame(v).to_csv(R/(k+'.csv'),index=False)
        print(k,len(v))
if __name__=='__main__':
    import sys
    tasks=list(product(ARCH,SEEDS,['id','gap']))+list(product(ARCH,[42],['Init','F0','F1','F2','F3','F4']))
    if 'cache' in sys.argv:
        for a,s,src in tasks[:12]:
            paths(a,s,src,encoder(ID if src=='id' else OOD,a,s),tests+['mixtrain'] if src=='id' else ['fresh','gap'])
            print(a,s,src,flush=True)
    else:
        assert len(list(W.glob('*.6400.pt')))==114 and len(list(W.glob('*.512.pt')))==10
        if not (Q/'fixed.json').exists():fixed()
        for task0 in tasks:neural(task0)
        collect(tasks)


