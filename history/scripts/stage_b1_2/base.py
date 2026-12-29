from pathlib import Path
import datetime, hashlib
import numpy as np
from scripts.stage_b1_1.common import B, ID, OOD, read, save, lock, sha, table, frozen_array
H=B.parent/'stage_b1_1'
O=B.parent/'stage_b1_2'
D=O/'configs'
F=O/'confirmation_tests'
R=O/'intrinsic_statistics'
CP=O/'checkpoints'
E=O/'evaluations'
SRC=Path('scripts/stage_b1_2')
for p in [D,F,R,CP,E,O/'audit',O/'logs',O/'figures',O/'reports']:p.mkdir(exist_ok=True,parents=True)
def seal(name,files):
    path=D/(name+'.json')
    hashes={p.as_posix():sha(p) for p in sorted(set(files))}
    if path.exists():assert hashes==read(path)['sha256'],name
    else:lock(path,dict(time=datetime.datetime.now().astimezone().isoformat(),sha256=hashes))
    print(name,len(hashes),sha(path),flush=True)
def verify(name):
    for p,h in read(D/(name+'.json'))['sha256'].items():assert sha(p)==h,p
def digest(a):return hashlib.sha256(a.tobytes()).hexdigest()
def sources(ds,a,s):
    cache=Path(read(H/'configs/sources.json')[f'{ds}_{a}_{s}']['cache'])
    return cache,cache.parents[2]
def network(ds,a,s):
    import torch
    from models.factory import build_encoder
    cache,run=sources(ds,a,s)
    path=run/'checkpoints/final.pt'
    spec=read(H/'configs/sources.json')[f'{ds}_{a}_{s}']
    assert sha(path)==spec['encoder_sha'] and sha(run/'config.json')==spec['config_sha']
    m=build_encoder(read(run/'config.json'))
    m.load_state_dict(torch.load(path,map_location='cpu',weights_only=True)['model'])
    return m.eval().requires_grad_(False)
def forward(m,im,spatial=False):
    import torch
    zs=[];xs=[]
    with torch.inference_mode():
        for i in range(0,len(im),64):
            x=torch.tensor(im[i:i+64,None],dtype=torch.float32)/255
            if not spatial:z=m(x)
            elif hasattr(m,'features'):
                h=m.features(x)
                z=m.projection(h)
                xs.append(h.flatten(2).transpose(1,2).numpy())
            else:
                z,l,_=m.diagnose(x)
                xs.append(m.norm(l['layer4'])[:,1:].numpy())
            zs.append(z.numpy())
    return np.concatenate(zs),np.concatenate(xs) if xs else None
def images(ds,part,n=None):
    from PIL import Image
    hashes=read(B/'datasets'/ds/(part+'_sha256.json'))
    out=[]
    for i,h in enumerate(hashes[:n]):
        with Image.open(Path('data')/ds/part/f'{i:06d}.png') as f:im=np.asarray(f)
        assert digest(im)==h
        out.append(im)
    return np.stack(out)

