from .protocol import *
import numpy as np
def check():
    verify()
    g=np.random.default_rng(42)
    y=g.normal(size=(4096,1))
    a,b,c=g.integers(len(y),size=(3,4096))
    out={}
    for label,u in [('constant',y*0),('random',g.normal(size=y.shape)),('signal',y)]:
        q=u[b]-u[a]
        score=float(np.corrcoef(q.ravel(),(y[b]-y[a]).ravel())[0,1]**2) if q.var()>0 else None
        out[label]=dict(closure=float(np.mean((q+u[c]-u[b]-(u[c]-u[a]))**2)),q_var=float(q.var()),delta_linear_association=score,accepted=bool(q.var()>1e-6 and score>.8))
    assert [v["accepted"] for v in out.values()]==[False,False,True] and max(v['closure'] for v in out.values())<1e-25
    lock(B/'controls/synthetic.json',out)
    print(out)
if __name__=='__main__':check()
