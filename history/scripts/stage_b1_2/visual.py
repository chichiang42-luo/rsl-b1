from .base import *
from scripts.final_vit_holdout import locations
from models.factory import build_encoder
import torch
def encoder(ds,a,s):
    run,ev,cache,_=locations(a,ds,'D01',s)
    path=run/'checkpoints/final.pt'
    spec=read(H/'configs/sources.json')[f'{ds}_{a}_{s}']
    assert cache==Path(spec['cache']) and sha(path)==spec['encoder_sha'] and sha(run/'config.json')==spec['config_sha']
    m=build_encoder(read(run/'config.json'))
    m.load_state_dict(torch.load(path,map_location='cpu',weights_only=True)['model'])
    return m.eval().requires_grad_(False)
def extract_spatial():
    verify('math')
    for ds,n,v in [(ID,1200,500),('circles_v2_position',1024,400)]:
        im=np.concatenate([images(ds,k,l) for k,l in [('train',n),('val',v)]])
        frozen_array(R/(ds+'_probe.npy'),im)
        for a in ['cnn','vit']:
            m=encoder(ID,a,42)
            z,h=forward(m,im,True)
            if ds==ID:
                ref=np.load(sources(ID,a,42)[0]/'train.npy')[:n]
                err=np.linalg.norm(z[:n]-ref)/np.linalg.norm(ref-ref.mean(0))
                assert err<.001,err
            f=R/f'{ds}_{a}_probe.npz'
            if not f.exists():np.savez(f,z=z,h=h)
            print(ds,a,z.shape,h.shape,sum(p.numel() for p in m.parameters()),flush=True)
if __name__=='__main__':extract_spatial()
