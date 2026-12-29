"""Training, calibrated scalar evaluation and head-free diagnostics are separate calls."""
import time,json,hashlib
from pathlib import Path
import numpy as np
import torch
from provenance import P,ROOT,sha,save
from minimal_core import cfg,fit,train_operator,solve,load,curves,latent,forward,operator
D=P/'data'
GROUPS=('A0','A1','A2','A4','A5','A6')
TESTS=('gap_right','double','independent','combo','low','high','appearance')
STRICT=('double','independent','combo')
SEEDS=tuple(range(31901,31906))
def modelpath(directory,seed,group):return directory/f'{group}_{seed}.pt'
def fit_once(directory,seed,group):
    path=modelpath(directory,seed,group)
    if path.exists():raise FileExistsError(path)
    x=np.load(D/'train.npy')
    y=np.load(D/'train_meta.npy')[:,0] if group=='A4' else None
    m,meta,trace=fit(x,seed,group,y)
    # All comparison models with a valid law can obtain the same fixed map.
    op=train_operator(m,x[:1024],seed) if group in ('A0','A1','A2','A6') else None
    cp=dict(state=m.state_dict(),meta=meta,trace=trace,op=op,
            training_sha=sha(D/'train.npy'),seal=sha(P/'registered.json'))
    tmp=path.with_suffix('.tmp');torch.save(cp,tmp);tmp.replace(path)
    return meta
def xy(split):
    return np.load(D/f'{split}.npy'),np.load(D/f'{split}_meta.npy')[:,:5]
def ridge(x,y):
    mu=x.mean(0);sd=np.maximum(x.std(0),1e-8)
    z=(x-mu)/sd; bias=y.mean(0)
    w=np.linalg.solve(z.T@z+cfg['ridge']*np.eye(x.shape[1]),z.T@(y-bias))
    return lambda q:((q-mu)/sd)@w+bias
def calibrate(z,r):
    t=np.linalg.lstsq(np.c_[z,np.ones_like(z)],r,rcond=1e-10)[0]
    return lambda v:t[0]*v+t[1]
def rmse(v):
    return float(np.sqrt(np.mean(np.square(np.nan_to_num(v,nan=1e6,posinf=1e6,neginf=-1e6)))))
def trials(z,r,dec,op,key):
    q=np.load(D/f'{key}_quad.npz')
    rows={};lo=r.min();hi=r.max()
    for name in ('add','mul'):
        i,j,k,l=q[name].T
        a,b,v=z[i],z[j],z[k];t=r[k].copy()
        bad=np.zeros(len(a),dtype=bool)
        for step in range(1,5):
            kind=name if step%2==1 else ('mul' if name=='add' else 'add')
            with np.errstate(all='ignore'):
                v=operator(a,b,v,op,kind);t=operator(r[i],r[j],t,{'origin':0},kind)
                bad|=(~np.isfinite(v))|(v<=op['origin'])|(dec(v)<=0)
                if kind=='mul':bad|=(a-op['origin']<=1e-6)|(b<=op['origin'])
            if step in (1,4):
                prefix=name if step==1 else name+'4'
                mask=np.ones(len(t),dtype=bool) if step==1 else (t>=lo)&(t<=hi)
                target=r[l] if step==1 else t
                rows[prefix+'_n']=int(mask.sum())
                rows[prefix]=rmse(dec(v[mask])-target[mask]) if mask.any() else None
                rows['illegal_'+prefix]=float(bad.mean())
                rows['nonfinite_'+prefix]=int((~np.isfinite(v)).sum())
    rows.update(illegal_single=float(((dec(z)<=0)|~np.isfinite(z)|(z<=op['origin'])).mean()),
                single=rmse(dec(z)-r),sd=float(z.std()),collapse=bool(z.std()<1e-6 or not np.isfinite(z).all()))
    rows['relation']=(rows['add']+rows['mul'])/2
    return rows
@torch.no_grad()
def corrected(m,x,z):
    return solve(m,curves(x),torch.tensor(z[:,None],dtype=torch.float32),wrong=m.group=='A6').numpy().ravel().astype(float)
def evaluate(directory,seed,group,probe=False):
    m,cp=load(modelpath(directory,seed,group))
    assert cp['meta']['seed']==seed and cp['meta']['group']==group and cp['seal']==sha(P/'registered.json')
    sup,sy=xy('support')
    assert len(sup)==cfg['support']
    base=dict(seed=seed,group=group,run=f'{group}_{seed}',gt_train=cp['meta']['gt_train_labels'],
              gt_selection=0,gt_val=0,gt_law_select=0,gt_support=len(sy),support_hash=sha(D/'support.npy'))
    # Head-free evaluation does not call Model.forward or consult F, H, BN or the operator.
    if probe or group=='A5':
        enc=m.enc.eval().requires_grad_(False)
        zs=latent(enc,sup)
        if probe:
            del m,cp
            full=ridge(zs,sy);struct=ridge(zs[:,:64],sy[:,0])
            paired=None
        else: ssl=ridge(zs[:,:64],sy[:,0])
    if not probe:
        get=(lambda x:ssl(latent(enc,x)[:,:64])) if group=='A5' else (lambda x:forward(m,x))
        s=get(sup)
        dec=calibrate(s,sy[:,0]) if group!='A5' else lambda q:q
        op=cp['op']
        if op:dc=calibrate(corrected(m,sup,s),sy[:,0])
    rows=[]
    for key in TESTS:
        x,y=xy(key);r=y[:,0]
        row=dict(**base,test=key,gt_test=len(r))
        if probe:
            zz=latent(enc,x)
            pred=full(zz);z=pred[:,0];other=struct(zz[:,:64])
            if key=='double':paired=(r,z,zz)
            raw=trials(z,r,lambda a:a,{'origin':0},key)
            raw.update(gt_probe_images=len(sy),gt_probe_scalars=sy.size,gt_calibration_extra=0,
                       struct_single=rmse(other-r),struct_relation=trials(other,r,lambda a:a,{'origin':0},key)['relation'],
                       x_rmse=rmse(pred[:,1]-y[:,1]),y_rmse=rmse(pred[:,2]-y[:,2]),
                       fg_rmse=rmse(pred[:,3]-y[:,3]),bg_rmse=rmse(pred[:,4]-y[:,4]))
            if key in ('appearance','combo'):
                raw['other_r2']=float((1-((pred[:,1:]-y[:,1:])**2).mean(0)/y[:,1:].var(0)).mean())
            if key=='combo':
                assert np.array_equal(r,paired[0])
                raw['same_radius_drift']=rmse(z-paired[1])
                raw['struct_cosine']=float(np.mean(np.sum(paired[2][:,:64]*zz[:,:64],axis=1)/
                    np.maximum(np.linalg.norm(paired[2][:,:64],axis=1)*np.linalg.norm(zz[:,:64],axis=1),1e-12)))
            rows.append(dict(**row,**raw))
            continue
        z=get(x)
        common=dict(gt_probe_images=len(sy) if group=='A5' else 0,gt_calibration=len(sy) if group!='A5' else 0)
        rows.append(dict(**row,**common,tier=1,method='forward',single=rmse(dec(z)-r),
                         uncalibrated_single=rmse(z-r) if group!='A5' else None,sd=float(z.std()),
                         collapse=bool(z.std()<1e-6 or not np.isfinite(z).all())))
        rows.append(dict(**row,**common,tier=2,method='Op0',**trials(z,r,dec,{'origin':0},key)))
        # Physical-space operation, with exactly the same support as the other alternatives.
        rows.append(dict(**row,**common,tier=2,method='physical',**trials(dec(z),r,lambda a:a,{'origin':0},key)))
        if op:
            grp='A3' if group=='A1' else group
            rows.append(dict(**{**row,'group':grp},**common,tier=2,method='Op3',origin=op['origin'],scale=op['scale'],
                             **trials(z,r,dec,op,key)))
            # Separate hybrid path: observations from this test image enter only here.
            u=corrected(m,x,z)
            rows.append(dict(**row,**common,tier=3,method='GN5',**trials(dc(u),r,lambda a:a,{'origin':0},key)))
    return rows
