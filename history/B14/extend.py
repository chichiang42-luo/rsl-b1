"""Exploratory E2 raw-target control. No change to any registered gate."""
import train as core
from train import *
from scripts.stage_b1_2.stats import corr
def raw_curve(k):
    im=np.load(T/f'{k}.npy');out=[]
    for i in range(0,len(im),64):
        q=corr(im[i:i+64]/255)
        out.append((q[:,0,:64]+q[:,:64,0])/(2*q[:,0,0,None]))
    return np.concatenate(out)
@lru_cache(maxsize=2)
def getcurve(k):return raw_curve(k)
def mixed(t,a,s):
    assert t=='MixRaw'
    x=np.load(R/f'eval/{a}_{s}_id_mixtrain.npy')
    v=old.forward(encoder(ID,a,s),np.load(T/'mixval.npy'))[0]
    norm=l.Normalizer.fit(x)
    return norm.apply(x),norm.apply(v),getcurve('mixtrain'),getcurve('mixval'),norm
if __name__=='__main__':
    core.W=R/'supplement';core.W.mkdir(exist_ok=True)
    core.features=mixed
    if not (R/'supplement.json').exists():
        lock(R/'supplement.json',dict(time=datetime.datetime.now().isoformat(),code=sha(R/'extend.py'),rule='Exploratory E2 raw vs corrected. Same 2048 images, 6400 steps all six. No change in gates.'))
    for a,s in product(ARCH,SEEDS):core.run(('MixRaw',a,s,'Dense64'))
