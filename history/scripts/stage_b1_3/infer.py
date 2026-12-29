from .validation import *
from scripts.stage_b1.groups import match
from scripts.stage_b1_2.stats import observations
def pairs_for(y):
    if len(y)%2==0:return trials(y)
    quad=match(y,2048,568);g=np.random.default_rng(502);cand=[]
    for a,b,c,d in quad:
        pool=g.permutation(len(y));pool=pool[~np.isin(pool,[a,b,c,d])][:-1]
        i,k=pool.reshape(-1,2).T
        idx=np.flatnonzero(abs(y[k]-y[i]-y[b]+y[a])>=.1)[:31]
        assert len(idx)==31
        cand.append(np.vstack([[c,d],np.c_[i[idx],k[idx]]]))
    return quad,np.stack(cand)
def infer(job):
    dataset,a,s=job
    enc=encoder(dataset,a,s)
    for test in (['fresh','gap'] if dataset==OOD else ['fresh','gap','shift']):
        p=E/f'{dataset}_{a}_{s}_{test}.npy'
        if not p.exists():
            z=old.forward(enc,np.load(F/f'{test}.npy'))[0]
            frozen_array(p,z)
    print(job,flush=True)
if __name__=='__main__':
    for k in ['registered','design','images','validation','freeze']:verify(k)
    seal('scoring',[SRC/'infer.py',SRC/'evaluate.py',SRC/'decide.py',D/'validation.json'])
    for test in ['fresh','gap','shift']:
        y=np.load(F/f'{test}_r.npy')
        q,c=pairs_for(y)
        np.savez(E/f'{test}_pairs.npz',quad=q,cand=c)
        np.savez(E/f'{test}_obs.npz',**observations(np.load(F/f'{test}.npy')))
    with ProcessPoolExecutor(3) as pool:list(pool.map(infer,product([ID,OOD],ARCH,SEEDS)))
    seal('inference',[*E.glob('*.npy'),*E.glob('*.npz'),D/'scoring.json'])
