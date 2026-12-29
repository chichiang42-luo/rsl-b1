"""Standalone NumPy float64 execution of exported scalar relations."""
import numpy as np
import json
from pathlib import Path
def execute(path,a,b):
    coef=json.loads(Path(path).read_text(encoding='utf8'))['coefficients']
    a,b=np.asarray(a,dtype=float),np.asarray(b,dtype=float)
    c,x,y,s,t,u=coef
    return c+a*x+b*y+s*a*a+t*a*b+u*b*b

def export(file,cp,model,pairs):
    from .protocol import save,sha
    w=model.R.weight.detach().numpy().ravel().astype(float)
    terms=['1','a','b','a*a','a*b','b*b']
    data=dict(coefficients=w.tolist(),basis=terms,retained=[k for k,z in zip(terms,w) if z],
        formula='q(a,b) = '+(' + '.join(f'({v!r})*{k}' for k,v in zip(terms,w.tolist()) if v) or '0'),
        variables=[s for s in 'ab' if any(s in term and val for term,val in zip(terms,w))],
        pruning=cp['pruning'],tolerance=1e-5)
    save(file,data)
    a,b,q=[np.asarray(x,dtype=float).ravel() for x in pairs]
    c,x,y,s,t,u=w
    jac=np.stack([x+2*s*a+t*b,y+t*a+2*u*b],1)
    parts=np.stack([a*0+1,a,b,a*a,a*b,b*b],1)*w
    e=1e-4
    err=abs(execute(file,a,b)-q)
    grid=np.linspace(min(a),max(a),201)
    fixed=np.full_like(grid,np.median(b))
    # Coordinates for sign comparison are aligned later using shared training rows.
    data.update(max_abs_error=float(err.max()),n_checked=len(a),cancellation_ratio=float(np.abs(parts).sum()/max(np.abs(q).sum(),1e-15)),
        jacobian=['x+2*s*a+t*b','y+t*a+2*u*b'],order='c,x,y,s,t,u',jacobian_abs_mean=abs(jac).mean(0).tolist(),jacobian_norm_max=float(np.linalg.norm(jac,axis=1).max()),
        perturbation_eps=e,max_local_change=float(abs(execute(file,a+e,b-e)-execute(file,a,b)).max()),
        scan=dict(a=grid.tolist(),b=float(fixed[0]),q=execute(file,grid,fixed).tolist()),inverse_break=[float(2*c),float(x+y),float(s+u),float(t)])
    save(file,data)
    return dict(file=str(file),sha=sha(file),error=data['max_abs_error'],terms=len(data['retained']))
