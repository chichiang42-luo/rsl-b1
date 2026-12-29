from .learn import *
from .visual import encoder
from scripts.stage_b1_1.metrics import trials
from scripts.circle_render import CircleRenderer
from itertools import product
def infer(j):
    ds,a,s=j
    model=encoder(ds,a,s)
    gray=np.load(B/'datasets'/ds/'gray.npy')[:128].reshape(-1,64,64)
    ref=np.load(sources(ds,a,s)[0]/'test.npy')[:128]
    rel=np.linalg.norm(forward(model,gray)[0]-ref)/np.linalg.norm(ref-ref.mean(0))
    assert rel<.001
    for test in (['gap','fresh'] if ds==OOD else (['fresh','shift','gap'] if s==42 else ['fresh','shift'])):
        im=np.load(F/(test+'.npy'))
        sp=s==42 and ds==ID and test!='gap'
        z,h=forward(model,im,sp)
        frozen_array(E/f'{ds}_{a}_{s}_{test}.npy',z)
        if sp:frozen_array(E/f'{a}_{test}_sp.npy',h.mean(1))
    print(j,rel,flush=True)
    return dict(dataset=ds,arch=a,encoder=s,relative_error=rel,params=count(model))
if __name__=='__main__':
    for k in ['prepared','math','pilot','registration','freeze','paths','power_fit']:verify(k)
    r=CircleRenderer()
    seen=set()
    for test in ['fresh','shift','gap']:
        im=np.load(F/(test+'.npy'));y=np.load(F/(test+'_r.npy'))
        for img,v,h in zip(im,y,read(F/(test+'.json'))['hashes']):
            assert h not in seen and digest(img)==h and np.array_equal(r.render(v),img)
            seen.add(h)
        for kind in (['add','mul'] if test=='fresh' else ['add']):
            quad,cand=trials(y,kind)
            np.savez(E/f'{test}_{kind}.npz',quad=quad,cand=cand)
        np.savez(E/(test+'_obs.npz'),**observations(im))
    with ProcessPoolExecutor(3) as pool:table(E/'sources.csv',pool.map(infer,product([ID,OOD],ARCH,SEEDS)))
    seal('inference',[*E.glob('*.npy'),*E.glob('*.npz'),E/'sources.csv',SRC/'infer.py'])

