"""Post-freeze legacy diagnostics only. No formal ranking."""
from .optimize import *
from scripts.stage_b1.metrics import probe,rms
from scripts.stage_b1.groups import radii
import pandas as pd

@torch.no_grad()
def run_legacy():
    verify('freeze')
    orig=pd.read_csv(B/'metrics_by_seed.csv')
    trials=np.load(B/'datasets'/ID/'trials.npz')
    t,y=radii(ID,'train'),trials['y']
    a,b,c,d=trials['quad'].T
    records=[]
    for arch,mode,init in tasks:
        tag=mode+('_centered' if init=='rescaled' else '')
        cache=Path(provenance(ID,arch,42)['cache'])
        X,W=[load(cache,k) for k in ('train','test')]
        norm=Normalizer.fit(X)
        x,w=[torch.from_numpy(norm.apply(z)) for z in (X,W)]
        for step,f in [(400,B/f'checkpoints/{ID}/{arch}/42/{tag}.pt'),(1600,ROOT/f'{arch}_{tag}.1600.pt'),(6400,ROOT/f'{arch}_{tag}.pt')]:
            cp=torch.load(f,weights_only=True)
            m=Model(mode,'mlp')
            m.load_state_dict(cp['state'])
            u,v=m.h(x).numpy(),m.h(w)
            fn=probe(u,t,True)
            q=m.q(v[a],v[b]).numpy()
            native=rms(fn(v[c].numpy()+q)-y[d])
            if step==400:
                ref=orig.query('dataset==@ID and seed==42 and arch==@arch and method==@tag').real_rmse.iloc[0]
                assert abs(native-ref)<1e-4,(tag,native,ref)
            records.append(dict(arch=arch,mode=mode,init=init,step=step,legacy_native_rmse=native,
                fixed_diff_rmse=rms(fn(v[c].numpy()+(v[b]-v[a]).numpy())-y[d]),single_rmse=rms(fn(v.numpy())-y)))
    table(ROOT/'historical_transfer.csv',records)

if __name__=='__main__':run_legacy()
