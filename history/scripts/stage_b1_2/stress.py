from .evaluate import *
from .visual import encoder
def render(tag,r,rng):
    n=96 if tag=='resolution' else 64
    k=n/64
    cx,cy=rng.uniform(-6,6,2)+32 if tag=='position' else (32,32)
    bg=rng.uniform(.08,.35) if tag=='background' else 0.
    fg=rng.uniform(.35,.9) if tag=='foreground' else 1.
    y,x=np.ogrid[:n*8,:n*8]
    y=(y+.5)/(8*k)-cy;x=(x+.5)/(8*k)-cx
    b=r*rng.uniform(.45,.93) if tag in ['ellipse','rectangle'] else r
    if tag=='rectangle':mask=(abs(x)<r)&(abs(y)<b)
    else:
        d=(x/r)**2+(y/b)**2
        mask=d<=1
        if tag=='ring':mask&=d>(1-2/r)**2
    im=np.floor(255*(bg+(fg-bg)*mask.reshape(n,8,n,8).mean((1,3)))+.5).astype('uint8')
    return im,dict(cx=cx,cy=cy,fg=fg,bg=bg,half_x=r,half_y=b,n=n,hash=digest(im))
def run():
    verify('evaluated')
    root=O/'geometry_priors';root.mkdir(exist_ok=True)
    rng=np.random.default_rng(1718)
    train=radii(ID,'train')
    ot=getobs('id','train')
    fields={'PixelSum':0,'Sqrt':0,'Perimeter':5,'SpatialMoment':4,'ACLength':6,'PixelSum-Rank':0}
    def coord(o,name,k):
        b=o['geom'][:,fields[name]:fields[name]+1]/k**(2 if fields[name]==0 else 1)
        if name=='Sqrt':return np.sqrt(b)
        if name=='PixelSum-Rank':return ranks(ot['geom'][:,:1],b)[1]
        return b
    records=[];scores=[];preds=[]
    seen={v for p in (B/'datasets').glob('*/*_sha256.json') for v in read(p)}
    for p in [F,H/'confirmation_tests']:
        for test in ['fresh','gap','shift']:seen.update(read(p/(test+'.json'))['hashes'])
    for tag in ['disk','foreground','background','position','resolution','ring','ellipse','rectangle']:
        imgs=[];rr=[]
        for i in range(24):
            for _ in range(1000):
                r=6+16*(i+rng.random())/24
                img,row=render(tag,r,rng)
                if row['hash'] not in seen:break
            else:raise ValueError(tag)
            seen.add(row['hash']);imgs.append(img);rr.append(r);records.append(dict(condition=tag,**row))
        im=np.stack(imgs);rr=np.array(rr)
        frozen_array(root/(tag+'.npy'),im)
        obs=observations(im)
        for n in fields:
            xx=coord(ot,n,1);u=coord(obs,n,im.shape[1]/64)
            row=dict(condition=tag,method=n,mean=u.mean(),sd=u.std(),rms_vs_half_x_after_affine=None)
            if tag not in ['ring','ellipse','rectangle']:
                row.update(rms_vs_half_x_after_affine=rms(probe(xx,train,False)(u)-rr),nonlinear_rmse=rms(probe(xx,train,True)(u)-rr))
            for z,rec in zip(u,records[-24:]):rec[n]=float(z[0])
            scores.append(row)
        if tag=='resolution':continue
        for a in ARCH:
            z,_=forward(encoder(ID,a,42),im)
            x,_,norm=getz('id',a,42)
            w=norm.apply(z)
            for n in PRIMARY:
                cp=torch.load(CP/f'id_{a}_42_{n}.pt',weights_only=True)
                m=Model(n,42,128);m.load_state_dict(cp['state']);m.eval().requires_grad_(False)
                u=m.h(torch.from_numpy(w))
                pred=m.pred(u,torch.tensor(S,dtype=torch.float32)).numpy()*np.array(cp['sd'])+np.array(cp['mean'])
                preds+=intrinsic(dict(condition=tag,arch=a,seed=42,method=n),ot,obs,(m.target,pred),None,None)
            # Historical graph & PCA are meaningful only on native 64x64.
            if tag not in ['ring','ellipse','rectangle']:
                vec=np.load(H/f'coordinate_baselines/id_{a}_42_vec.npy')
                arc=np.load(H/f'coordinate_baselines/id_{a}_42_Arc.npy').reshape(-1,1)
                for name,tx,te in [('PCA',x@vec,w@vec),('Arc',arc,extend(x,w,arc.ravel()))]:
                    scores.append(dict(condition=tag,method=a+'-'+name,mean=te.mean(),sd=te.std(),rms_vs_half_x_after_affine=rms(probe(tx,train,False)(te)-rr),nonlinear_rmse=rms(probe(tx,train,True)(te)-rr)))
    table(root/'conditions.csv',records);table(root/'scores.csv',scores);table(root/'prediction.csv',preds)
    seal('stress',[SRC/'stress.py',*root.glob('*')])
if __name__=='__main__':run()
