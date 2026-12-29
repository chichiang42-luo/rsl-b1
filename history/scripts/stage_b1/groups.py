"""W-only preparation. Never imported by the learning process."""
from .protocol import *
import csv,sys
import numpy as np
def radii(ds,s):
    root=Path('data')/ds
    with (root/'metadata'/f'{s}.csv').open(encoding='utf-8-sig') as f:
        rows=list(csv.DictReader(f))
    assert [r['filename'] for r in rows]==sorted(p.name for p in (root/s).glob('*.png'))
    y=np.array([float(r['radius']) for r in rows])
    assert ((y>=5)&(y<=24)).all()
    if ds==OOD:assert np.all(((y>=12)&(y<=18))==(s=='test'))
    return y

def match(y,n,seed,weak=False):
    rng=np.random.default_rng(seed);order=y.argsort();r=y[order]
    out=[]
    for _ in range(200):
        a,b,c=rng.integers(len(y),size=(3,max(n,4096)))
        v=y[b]-y[a];t=y[c]+v
        i=r.searchsorted(t).clip(1,len(r)-1)
        d=order[i-(abs(t-r[i-1])<abs(t-r[i])).astype(int)]
        w=y[d]-y[c]
        ok=(abs(y[a]-y[c])>=.5)&(abs(v)>=.1)&(abs(w-v)<=.01)&(a!=d)&(b!=c)&(b!=d)
        if weak:
            for delta in [v,w]:ok&=(abs(delta)<2)|(abs(delta)>3)
        out.append(np.stack([a,b,c,d],axis=1)[ok])
        if sum(map(len,out))>=n:return np.concatenate(out)[:n]
    raise ValueError("insufficient matching")
if __name__=='__main__':
    verify()
    for ds in sys.argv[1:]:
        assert ds in (ID,OOD)
        for s,n in [('train',120000),('val',2048)]:
            y=radii(ds,s)
            rows=match(y,n,109,True)
            d=B/'datasets'/ds;d.mkdir(parents=True,exist_ok=True)
            f=d/f'W_{s}.npy'
            if f.exists():assert np.array_equal(np.load(f),rows)
            else:np.save(f,rows)
            a,b,c,e=rows.T
            err=abs(y[b]-y[a]-y[e]+y[c])
            lock(d/f'W_{s}_audit.json',dict(n=n,max_mismatch=float(err.max()),mean_mismatch=float(err.mean()),sha256=sha(f)))
            print(ds,s,n,err.max())
