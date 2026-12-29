from train import *
import pandas as pd
import sys
assert __debug__
for p,h in read(R/'registered.json')['hashes'].items():assert sha(p)==h,p
rows=[]
for j in matrix():
    p=W/(key(j)+'.6400.pt')
    if 'partial' in sys.argv and not p.exists():continue
    for k in BUDGET:
        cp=load(W/(key(j)+f'.{k}.pt'))
        assert cp['job']==list(j) and cp['step']==k and len(cp['history'])==k//400
        assert all(torch.isfinite(v).all() for v in cp['state'].values())
        assert cp['protocol']==sha(R/'protocol.md')
        if j[0]=='id' and file(j,k).exists():
            ref=load(file(j,k))
            err=max(float(abs(v-ref['state'][name]).max()) for name,v in cp['state'].items())
            rows.append(dict(job=key(j),step=k,maxdiff=err,exact=err==0,rng=torch.equal(cp['rng'],ref['rng'])))
print(pd.DataFrame(rows).groupby('exact').size(),flush=True)
table(R/('partial_check.csv' if 'partial' in sys.argv else 'checkpoint_check.csv'),rows)
if 'partial' in sys.argv:sys.exit()
for f in W.glob('*.512.pt'):
    cp=load(f)
    assert cp['step']==512 and len(cp['history'])==512
    assert all(torch.isfinite(v).all() for field in ['state','enc'] for v in cp[field].values())
assert len(list(W.glob('*.512.pt')))==10
from scripts.stage_b1_3.audit import prior
seen=prior()
for p in F.glob('*.json'):seen.update(read(p)['hashes'])
for k in pd.read_csv(R/'data.csv').split:
    im=np.load(T/(k+'.npy'));hh=set(map(digest,im))
    assert not seen&hh and len(hh)==len(im)
    seen.update(hh)
    if k in ['mixtrain','mixval']:continue
    r=np.load(T/(k+'_meta.npy'))[:,0]
    with np.load(T/(k+'_pairs.npz')) as ar:
        q,cand=ar['quad'],ar['cand'];a,b,c,d=q.T
        assert np.max(abs(r[c]+r[b]-r[a]-r[d]))<=.01 and len(q)==2048
        assert np.array_equal(cand[:,0],q[:,2:])
        assert (np.diff(np.sort(np.c_[a,b,cand.reshape(len(q),-1)],axis=1),axis=1)>0).all()
        i,j=cand[:,1:].transpose(2,0,1)
        assert (abs(r[j]-r[i]-(r[b]-r[a])[:,None])>=.1).all()
assert len(seen)==63003
from scripts.stage_b1.metrics import rms,retrieve,diff
df=pd.read_csv(R/'metrics.csv')
assert not df.duplicated(['tag','arch','seed','method','step','test']).any()
assert np.isfinite(df.select_dtypes('number')).all().all()
for row in df.itertuples():
    if row.step in (400,1600):continue
    p=Q0=R/'eval'/(key([row.tag,row.arch,row.seed,row.method,row.step,row.test])+'.npz')
    with np.load(p) as d,np.load(T/(row.test+'_pairs.npz')) as pairs:
        assert np.array_equal(d['q'],pairs['quad'])
        ranks=retrieve(d['u'],diff,d['q'],pairs['cand'])
        assert np.array_equal(ranks,d['rank'])
        assert np.allclose([rms(d['pred']-d['r'][d['q'][:,3]]),np.mean(1/ranks)],[row.rmse,row.mrr])
for p,h in read(O/'evidence_snapshot.json')['sha256'].items():assert sha(p)==h,p
print('Verified legacy snapshot, registrations, all checkpoints, pixel isolation, rankings and endpoint errors',len(df))
save(R/'checks.json',dict(legacy=True,verified=len(df),pixels=len(seen),time=datetime.datetime.now().isoformat()))
