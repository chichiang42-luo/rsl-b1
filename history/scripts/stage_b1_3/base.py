from scripts.stage_b1_2 import base as old
from scripts.stage_b1_2.base import Path, B,H,ID,OOD,table,read,save,lock,sha,np,digest,frozen_array,datetime
O=B.parent/'stage_b1_3'
SRC=Path('scripts/stage_b1_3')
D=O/'configs'
P=O/'checkpoints'
F=O/'confirmation_tests'
E=O/'evaluations'
for p in [D,P,F,E,O/'audit',O/'logs',O/'figures',O/'reports',O/'background_controls']:p.mkdir(parents=True,exist_ok=True)
def seal(k,files):
    p=D/(k+'.json')
    d={str(v):sha(v) for v in sorted(set(files))}
    if p.exists():assert d==read(p)['sha256'],k
    else:lock(p,dict(time=datetime.datetime.now().astimezone().isoformat(),sha256=d))
    print(k,len(d),sha(p),flush=True)
def verify(k):
    for p,h in read(D/(k+'.json'))['sha256'].items():assert sha(p)==h,p
def key(j):return '_'.join(map(str,j))
def tag(t):return {'DownstreamGap':'Gap','FullGap':'gap'}.get(t,t)
def ds(t):return OOD if t=='FullGap' else ID
def overlap(a,sh):
    s=np.array(sh);s=s[s>0]
    v=np.asarray(a).reshape(-1)[:512]
    l=s.min()/v;h=s.max()/v
    i=np.triu_indices(len(v),1)
    return float((np.maximum(np.minimum.outer(h,h)-np.maximum.outer(l,l),0)/(np.maximum.outer(h,h)-np.minimum.outer(l,l)))[i].mean())
