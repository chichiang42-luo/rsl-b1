from .train import *
from .groups import radii,match
from .metrics import *
from .formula import export
from scripts.rsl_v02_postfreeze import frozen_transform
from scripts.rsl_v02_baselines import predict
from functools import lru_cache

def source(ds,arch,seed,group):
    prov=provenance(ds,arch,seed,group)
    _,ev,cache,_=locations(arch,ds,group,seed)
    assert read(ev/'metrics.json')['checkpoint_sha256']==prov['encoder_sha']
    raw=[load(cache,s) for s in ('train','val','test')]
    prov.update({s:fingerprint(z) for s,z in zip(('train','val','test'),raw)})
    return prov,raw

def params(H=0,R=0,G=0,F=0):
    return dict(h_params=H,R_params=R,T_params=0,G_params=G,formula_params=F,total_params=H+R+G+F)
def baseline(ds,arch,seed,raw):
    seal=read(A/'final_selection_seal.json')
    for method,tag in [('explicit','StageA'),('mlp_ae','oldAE')]:
        key=seal['selected']['primary'][ds+'_'+arch+'_D01'][method]['0.01']
        if seed!=42:key=seal['selected']['replicas'][key][str(seed)]
        run=A/key
        for f,h in seal['artifacts'][key].items():assert sha(run/f)==h,(key,f)
        ident=read(run/'identity.json')
        assert ident['train_hash']==fingerprint(raw[0]) and ident['val_hash']==fingerprint(raw[1])
        m=read(run/'metrics.json')
        p=params(m['h_params'],G=m['coefficient_params'] if tag=='oldAE' else 0,F=m['coefficient_params'] if tag=='StageA' else 0)
        p.update(stageA_id=key)
        if tag=='StageA':
            transform=frozen_transform(run)
            train,_,test=[transform(x) for x in raw]
            p['formula_error']=max(r['max_abs_normalized_error'] for r in transform.formula_checks)
            p['terms']=m['retained_terms']
            p['residual']=float(np.sum((test['z_hat']-raw[2])**2)/np.sum((raw[2]-raw[0].mean(0,dtype=float))**2))
            yield tag,train['u'],test['u'],diff,p,None
        else:
            x,_,ut=predict(run,raw[0]);z,zh,u=predict(run,raw[2])
            p['residual']=float(np.sum((zh-z)**2)/np.sum(z*z))
            yield tag,ut,u,diff,p,None

def models(ds,arch,seed,raw,prov,manifest):
    norm=Normalizer.fit(raw[0])
    x,v,z=[norm.apply(a) for a in raw]
    yield 'constant',x[:,:1]*0,z[:,:1]*0,diff,params(),None
    yield 'z',x,z,diff,params(),None
    yield 'PCA',*pc1(x,z),diff,params(128),None
    for gr in ('A','B'):
        pr,zs=source(ds,arch,seed,gr);prov[gr]=pr
        n=Normalizer.fit(zs[0])
        yield 'z_'+gr,n.apply(zs[0]),n.apply(zs[2]),diff,params(),None
    cache=source_cache(ds,'pixel_pca','pixel_pca')
    pix=[load(cache,s) for s in ('train','test')]
    prov['pixelPC']=[fingerprint(p) for p in pix]
    yield 'pixelPC',*pc1(*pix),diff,params(128),None
    yield from baseline(ds,arch,seed,raw)
    cfg=read(B/'configs/diagnostic.json')
    for key in ['random']+[name(*s) for s in specs()]+[m+'_centered' for m in cfg['modes']]:
        mode=key.split('_')[0]
        torch.manual_seed(seed)
        model=Model('only' if key=='random' else mode,'linear' if key.endswith('_linear') else 'mlp')
        cp=None
        meta=params(count(model.h),count(model.R),count(model.G))
        if key!='random':
            path=B/'checkpoints'/ds/arch/str(seed)/(key+'.pt')
            assert sha(path)==manifest[arch+'/'+key]
            cp=torch.load(path,weights_only=True)
            assert cp['complete'] and cp['step']==400
            for field in ('train','val','encoder_sha'):assert cp['cfg'][field]==prov['D01'][field]
            assert cp['cfg']['train_code']==sha(Path(__file__).with_name('train.py'))
            model.load_state_dict(cp['state'])
            meta.update(seconds=cp['seconds'],gpu_peak_bytes=cp['gpu_peak_bytes'],steps=400,val_loss=cp['history'][-1]['val'])
            if cp['pruning']:
                meta.update(formula_params=6,R_params=0,terms=int(torch.count_nonzero(model.R.weight)))
        model.eval().requires_grad_(False)
        u=model.h(torch.from_numpy(z))
        if model.G is not None:
            pred=model.G(u).numpy()
            meta.update(residual=float(np.sum((pred-z)**2)/np.sum(z*z)))
        def relation(a,b,m=model):
            return m.q(torch.tensor(a,dtype=torch.float32),torch.tensor(b,dtype=torch.float32)).numpy()
        yield key,model.h(torch.from_numpy(x)).numpy(),u.numpy(),relation,meta,(cp,model)

@lru_cache(maxsize=2)
def design(ds):
    yt,y=[radii(ds,s) for s in ('train','test')]
    quad=match(y,2048,568)
    cand=candidates(y,quad)
    pix=np.load(B/'datasets'/ds/'gray.npy').astype('f')/255
    rank=retrieve(pix,diff,quad,cand,True)
    a,b,c,d=quad.T
    err=np.abs(y[b]-y[a]-y[d]+y[c])
    np.savez_compressed(B/'datasets'/ds/'trials.npz',quad=quad,candidates=cand,pixel_ranks=rank,mismatch=err,y=y)
    return yt,y,quad,cand,rank

def evaluate(ds,arch,seed):
    verify();audit=read(B/'audit/pixels.json')
    assert not any(r['within']+r['cross'] for r in audit['splits'].values())
    manifest={}
    for prefix in ('','diagnostic_'):
        manifest.update(read(B/'configs'/f'{prefix}{ds}_{seed}_freeze.json'))
    out=B/'evaluations'/ds/arch/str(seed);out.mkdir(parents=True,exist_ok=True)
    pr,raw=source(ds,arch,seed,'D01');prov={'D01':pr}
    yt,y,quad,cand,pixelrank=design(ds)
    a,b,c,d=quad.T
    delta=y[b]-y[a]
    rng=np.random.default_rng(763)
    it,jt=rng.integers(len(yt),size=(2,4096))
    i,j=rng.integers(len(y),size=(2,4096))
    masks={'all':np.ones(len(a),bool),'small':abs(delta)<2,'band_2_3':(abs(delta)>=2)&(abs(delta)<=3)&(abs(y[d]-y[c])>=2)&(abs(y[d]-y[c])<=3),'large':abs(delta)>3,'far_start':abs(y[a]-y[c])>=2}
    if ds==OOD:masks['interior']=((y[quad]>=13)&(y[quad]<=17)).all(1)
    records=[];detail=[];formulas=[];spectra={}
    for key,ut,u,q,meta,extra in models(ds,arch,seed,raw,prov,manifest):
        label=dict(dataset=ds,arch=arch,seed=seed,method=key,protocol='W' if key.startswith('W') else 'U')
        r=dict(**label,**meta,k=u.shape[1],guaranteed=key.split('_')[0] in ['constant','z','PCA','pixelPC','StageA','oldAE','diff','Wdiff'])
        qt=q(ut[it],ut[jt]);qe=q(u[i],u[j]);rel=q(u[a],u[b])
        spectra[key]={}
        for kind,X,Y,t,l in [('u',ut,u,yt,y),('q',qt,qe,yt[jt]-yt[it],y[j]-y[i])]:
            st=stats(Y);spectra[key][kind]=st
            r.update(prefixes({k:v for k,v in st.items() if k not in ('variance','eigenvalues')},kind+'_'))
            for non in [False,True]:
                probe_fn=probe(X,t,non)
                pred=probe_fn(Y)
                r.update(prefixes(score(l,pred),kind+('_nl_' if non else '_lin_')))
                if kind=='u' and non:
                    decode=probe_fn
                    if ds==OOD:
                        mask=(y>=13)&(y<=17)
                        r.update(prefixes(score(y[mask],pred[mask]),'interior_'))
        r.update(consistency(u,q));r.update(prefixes(consistency(ut,q),'train_'))
        ranks=retrieve(u,q,quad,cand)
        g=np.random.default_rng(65)
        controls={'real':rel,'zero':np.zeros_like(rel),'random':g.normal(size=rel.shape)*rel.std(0)+rel.mean(0),'shuffled':rel[g.permutation(len(rel))]}
        hats={k:u[c]+v for k,v in controls.items()}
        ys={k:decode(v) for k,v in hats.items()}
        for subset,mask in masks.items():
            m=dict(**label,subset=subset,n=int(mask.sum()),**recall(ranks[mask]),**prefixes(recall(pixelrank[mask]),'pixel_'))
            for k in hats:
                m[k+'_rmse']=rms(ys[k][mask]-y[d][mask])
                m[k+'_latent_rmse']=rms(hats[k][mask]-u[d][mask])
            detail.append(m)
            if subset=='all':r.update(m)
        r['q_use']=rms(ys['real']-ys['shuffled'])
        if 'explicit' in key:
            cp,model=extra
            ia=np.concatenate([ut[it],u[i],u[a],u[c]]);ib=np.concatenate([ut[jt],u[j],u[b],u[d]])
            f=export(B/'formulas'/ds/arch/str(seed)/(key+'.json'),cp,model,(ia,ib,q(ia,ib)))
            r['formula_error']=f['error'];formulas.append({**label,**f})
        assert all(np.isfinite(v) for v in r.values() if isinstance(v,float))
        np.savez_compressed(out/(key+'.npz'),u=u,q=qe,dy=y[j]-y[i],ranks=ranks,rel=rel,train_anchor=ut[:512],pred=ys['real'],target=y[d],start=y[c],delta=delta)
        records.append(r)
    save(out/'results.json',dict(metrics=records,detail=detail,formula=formulas,provenance=prov,spectra=spectra))
    print(ds,arch,seed,len(records),'done',flush=True)

if __name__=='__main__':
    try:
        for seed in sys.argv[1:]:
            for ds in (ID,OOD):
                for arch in ['cnn','vit']:evaluate(ds,arch,int(seed))
    except BaseException:
        with (B/'logs/failures.log').open('a',encoding='utf8') as f:traceback.print_exc(file=f)
        raise
