from scripts.stage_b1_3.validation import *
from scripts.stage_b1_2.stats import corr
R=Path('B14');T=R/'data';T.mkdir(exist_ok=True)
seen=prior()
for p in F.glob('*.json'):seen.update(read(p)['hashes'])
assert len(seen)==56947
rng=np.random.default_rng(1717)
y=radii(ID,'train')
weights=.1+(24-y)/19
np.save(T/'low',rng.choice(len(y),3000,replace=False,p=weights/weights.sum()))
def generate(r,mode):
    cx,cy=rng.uniform(-6,6,2)+32 if mode in ['mixed','position'] else (32,32)
    bg=rng.uniform(.08,.35) if mode in ['background','mixed','contrast'] else 0
    fg=rng.uniform(.35,.9) if mode=='foreground' else rng.uniform(.52,1) if mode in ['mixed','contrast'] else 1
    k=4 if mode=='aa' else 8
    a=(np.arange(64*k)+.5)/k
    disk=((a-cx)**2+(a[:,None]-cy)**2<=r*r).reshape(64,k,64,k).mean((1,3))
    if mode=='gradient':bg=.2+rng.uniform(.06,.18)*np.linspace(-1,1,64)[None,:]
    x=np.floor(255*(bg+(fg-bg)*disk)+.5).astype('uint8')
    b=float(np.mean(bg))
    return x,[r,cx,cy,fg,b,fg-b]
def curve(x):
    out=[]
    for i in range(0,len(x),64):
        z=x[i:i+64]/255
        b=np.median(np.concatenate([z[:,0],z[:,-1],z[:,1:-1,0],z[:,1:-1,-1]],1),1)
        q=corr(z-b[:,None,None]);out.append((q[:,0,:64]+q[:,:64,0])/(2*q[:,0,0,None]))
    return np.concatenate(out)
info=[]
def store(name,ims,meta,rej,seed,trial=True):
    x=np.stack(ims);attrs=np.array(meta);r=attrs[:,0]
    np.save(T/(name+'.npy'),x);np.save(T/(name+'_meta.npy'),attrs)
    np.save(T/(name+'_curve.npy'),curve(x))
    if trial:
        q,c=trials(r)
        np.savez(T/(name+'_pairs.npz'),quad=q,cand=c)
    info.append(dict(split=name,n=len(x),seed=seed,rejected=rej,sha=sha(T/(name+'.npy'))))
    print(info[-1],flush=True)
renderer=CircleRenderer()
for name,seed,lo,counts in [('fresh',140001,5,[32]*19),('shift',140002,5,[0]+[6+2*i for i in range(1,18)]+[48]),('gap',140003,12,[64]*6)]:
    rng=np.random.default_rng(seed);ims=[];meta=[];rej=0
    for left in rng.permutation(np.repeat(np.arange(lo,lo+len(counts)),counts)):
        for _ in range(200000):
            r=rng.uniform(left,left+1);x=renderer.render(r);h=digest(x)
            if h not in seen:break
            rej+=1
        else:raise ValueError((name,left))
        seen.add(h);ims.append(x);meta.append([r,32,32,1,0,1])
    store(name,ims,meta,rej,seed)
names=['disk','background','foreground','contrast','position','gradient','aa']
rng=np.random.default_rng(140011);records=[];rej=0
while len(records)<256:
    r=rng.uniform(6,22)
    row=[generate(r,k) for k in names];hh=set(digest(x) for x,m in row)
    if len(hh)!=len(row) or hh&seen:rej+=1;continue
    records.append(row);seen.update(hh)
for name,part in zip(names,zip(*records)):
    store(name,*zip(*part),rej,140011)
for seed,(name,n) in enumerate([('mixtrain',2048),('mixval',256),('mixed',512)],140012):
    rng=np.random.default_rng(seed);ims=[];meta=[];rej=0
    while len(ims)<n:
        x,m=generate(rng.uniform(5,24),'mixed');h=digest(x)
        if h in seen:rej+=1;continue
        seen.add(h);ims.append(x);meta.append(m)
    store(name,ims,meta,rej,seed,name=='mixed')
table(R/'data.csv',info)
assert len(seen)==56947+sum(i['n'] for i in info)
print(len(seen))

