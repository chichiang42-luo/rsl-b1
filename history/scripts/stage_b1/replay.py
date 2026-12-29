"""Exercise interrupted checkpoint recovery without writing to the experiment tree."""
from . import train as t
from .protocol import *
from unittest.mock import patch
import tempfile,torch

def replay(mode):
    orig=B/'checkpoints'/ID/'cnn/42'/(mode+'.pt')
    ref=torch.load(orig,weights_only=True)
    ident=t.provenance(ID,'cnn',42)
    cache=Path(ident['cache'])
    X,V=[t.load(cache,s) for s in ('train','val')]
    norm=t.Normalizer.fit(X)
    ident.update(train=t.fingerprint(X),val=t.fingerprint(V),normalization=norm.as_dict(),train_code=sha(t.__file__))
    x,v=[torch.tensor(norm.apply(z)) for z in (X,V)]
    with tempfile.TemporaryDirectory(dir=B/'audit') as d:
        root=Path(d);save(root/'configs/seal.json',read(B/'configs/seal.json'))
        assert sha(root/'configs/seal.json')==sha(B/'configs/seal.json')
        args=(ID,'cnn',42,mode,'mlp',x,v,ident)
        if mode.startswith('W'):
            for s in ['train','val']:
                p=Path('datasets')/ID/f'W_{s}.npy'
                (root/p).parent.mkdir(parents=True,exist_ok=True)
                (root/p).write_bytes((B/p).read_bytes())
        original_save=torch.save
        def breakpoint_save(cp,path):
            if cp['step']==240:raise InterruptedError()
            original_save(cp,path)
        with patch.object(t,'B',root):
            try:
                with patch.object(torch,'save',breakpoint_save):t.train(*args)
            except InterruptedError:pass
            p=root/orig.relative_to(B)
            partial=torch.load(p,weights_only=True)
            assert not partial['complete'] and partial['step']==200
            t.train(*args)
            final=torch.load(p,weights_only=True)
            assert final['history']==ref['history']
            assert all(torch.equal(v,final['state'][k]) for k,v in ref['state'].items())
    return dict(mode=mode,interrupted_at=240,resumed_from=200,exact_history=True,exact_weights=True)
if __name__=='__main__':
    verify()
    save(B/'audit/replay.json',[replay(k) for k in ['local','Wtransfer']])
