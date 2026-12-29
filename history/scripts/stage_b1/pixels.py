"""Read-only audit, executed separately after freeze."""
from .protocol import *
import numpy as np
from PIL import Image
import itertools
def audit():
    verify()
    for ds in (ID,OOD):assert (B/'configs'/f'{ds}_42_freeze.json').exists()
    sets={};summary={}
    for ds in (ID,OOD,'circles_v2_position','circles_v3_position_radius'):
        seen=set()
        for s,n in [('train',10000),('val',1000),('test',1000)]:
            key=ds+'/'+s
            d=B/'datasets'/ds;d.mkdir(parents=True,exist_ok=True)
            hashes=[];pix=[]
            files=sorted((Path('data')/ds/s).glob('*.png'))
            assert len(files)==n
            for i,p in enumerate(files):
                assert p.name==f'{i:06d}.png'
                with Image.open(p) as im:
                    assert im.mode=='L' and im.size==(64,64)
                    raw=im.tobytes()
                hashes.append(hashlib.sha256(raw).hexdigest())
                if s=='test' and ds in (ID,OOD):pix.append(np.frombuffer(raw,np.uint8))
            if pix:np.save(d/'gray.npy',np.stack(pix))
            lock(d/(s+'_sha256.json'),hashes)
            local=set(hashes);sets[key]=local
            summary[key]=dict(n=n,within=n-len(local),cross=len(local&seen))
            print(key,summary[key],flush=True)
            assert len(local)==n and not local&seen
            seen.update(local)
    overlap={a+' vs '+b:len(sets[a]&sets[b]) for a,b in itertools.combinations(sets,2) if a.split('/')[0]!=b.split('/')[0]}
    lock(B/'audit/pixels.json',dict(splits=summary,between_tasks=overlap))
if __name__=='__main__':audit()
