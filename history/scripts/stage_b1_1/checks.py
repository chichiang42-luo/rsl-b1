"""Read-only regression tests plus a temporary interruption simulation."""
from . import learn
from .common import *
from .metrics import measure,oracle,trials,radii
from .prepare import shuffle
import tempfile,torch
from unittest.mock import patch
from scripts.stage_b1.train import Model
from scripts.stage_b1.diagnostic import Centered

def check_cost():
    x=torch.randn(128,128,generator=torch.Generator().manual_seed(36))
    ix=torch.arange(128).reshape(-1,4)
    m=learn.model_for('Wdiff',42)
    torch.manual_seed(42)
    ref=Centered('Wdiff','mlp')
    assert torch.equal(learn.cost(m,'Wdiff',x,ix),ref.objective(x,ix))
    for n in ['S0','S1','S2','Only','Geo']:
        m=learn.model_for(n,42)
        with torch.no_grad():
            for v in m.h.parameters():v.zero_()
        loss=learn.cost(m,n,x,ix,torch.ones(32),1.)
        loss.backward()
        assert torch.isfinite(loss) and all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)
    for ds in [ID,OOD]:
        p=np.load(B/'datasets'/ds/'W_train.npy')
        alt=shuffle(p)
        assert np.array_equal(p[:,:2],alt[:,:2])
        assert np.array_equal(np.unique(p[:,2:],axis=0,return_counts=True)[1],np.unique(alt[:,2:],axis=0,return_counts=True)[1])
        assert np.array_equal(np.unique(p[:,2:],axis=0),np.unique(alt[:,2:],axis=0))
        assert (np.diff(np.sort(alt,axis=1),axis=1)>0).all()

def replay(name):
    job=('id','cnn',42,42,name)
    original=learn.checkpoint
    def interrupt(p,obj):
        original(p,obj)
        if obj['step']==400:raise InterruptedError
    with tempfile.TemporaryDirectory(dir=O/'audit') as tmp,patch.object(learn,'CP',Path(tmp)):
        try:
            with patch.object(learn,'checkpoint',interrupt):learn.train(job)
        except InterruptedError:pass
        else:raise AssertionError('interruption missing')
        learn.train(job)
        file=learn.key(job)+'.pt'
        old,new=[torch.load(d/file,weights_only=True) for d in (CP,Path(tmp))]
        assert old['history']==new['history']
        assert all(torch.equal(new['state'][k],v) for k,v in old['state'].items())
        return dict(run=learn.key(job),interrupt=400,restored=1600,exact=True)
if __name__=='__main__':
    check_cost()
    lock(D/'replay.json',[replay(n) for n in ('Geo','S1')])
    print('All diagnostics passed')
