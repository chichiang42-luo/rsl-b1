from train import *
from models.factory import build_encoder
from scripts.final_vit_holdout import locations
def init(a,n):
    if n in ['F3','F4','Init']:
        torch.manual_seed(42)
        return build_encoder(read(locations(a,OOD,'D01',42)[0]/'config.json')).eval()
    return encoder(OOD,a,42)
def pilot(a):
    torch.set_num_threads(1)
    x,v=[torch.from_numpy(np.load(R/f'pilot_{k}.npy')[:,None]).float()/255 for k in ('train','val')]
    y,w=[np.load(old.R/f'{OOD}_{k}.npz')['curve'] for k in ('train','val')]
    mu,sd=l.calibration(dict(corr=y[:,SPARSE,None]),'corr')
    y,w=[torch.tensor((r[:,:,None]-mu)/sd,dtype=torch.float32) for r in (y,w)]
    sc=torch.arange(64,dtype=torch.float32)
    for n in ['F0','F1','F2','F3','F4']:
        f=W/f'pilot_{a}_42_{n}.512.pt'
        if f.exists():continue
        start=time.perf_counter()
        enc=init(a,n);enc.requires_grad_(n in ['F2','F3','F4'])
        if n=='F1':(enc.projection[-1] if a=='cnn' else enc.output).requires_grad_(True)
        with torch.no_grad():
            z=torch.cat([enc(b) for b in x[:512].split(64)])
            mean=z.mean(0);scale=(z.var(0).sum()+1e-12).sqrt()
        m=build('Free49' if n=='F4' else 'Dense64',42)
        pars=[p for p in enc.parameters() if p.requires_grad]
        opt=torch.optim.Adam([dict(params=m.parameters(),lr=.005),dict(params=pars,lr=.0001)])
        gen=torch.Generator().manual_seed(42);hist=[]
        def cost(z,t):
            u=m.h((enc(z)-mean)/scale)
            if n=='F4':
                inp=torch.stack([u.expand(-1,64),(torch.log2(sc.clamp(min=.25))/2-1).expand(len(z),-1)],-1)
                pred=m.F(inp)
            else:pred=m.pred(u,sc)
            return (pred-t).square().mean()
        prep=time.perf_counter()-start
        for step in range(1,513):
            ix=torch.randint(len(x),(16,),generator=gen)
            loss=cost(x[ix],y[ix]);opt.zero_grad(set_to_none=True);loss.backward()
            grad=float(sum(p.grad.square().sum() for p in pars if p.grad is not None)**.5)
            opt.step()
            rec=dict(step=step,train=float(loss.detach()),grad=grad)
            assert np.isfinite(grad+rec['train'])
            hist.append(rec)
            if step%64==0:
                with torch.no_grad():
                    rec['val']=float(cost(v[:128],w[:128]))
                    z=enc(v[:128]);rec['var']=float(z.var(0).sum())
                    eig=torch.linalg.eigvalsh(torch.cov(z.double().T)).clamp(min=1e-30)
                    pr=eig/eig.sum();rec['rank']=float(torch.exp(-pr@torch.log(pr)))
                if step in (256,512):
                    out=W/f'pilot_{a}_42_{n}.{step}.pt';tmp=out.with_suffix('.tmp')
                    torch.save(dict(job=['pilot',a,42,n],step=step,state=m.state_dict(),enc=enc.state_dict(),opt=opt.state_dict(),rng=gen.get_state(),history=hist,seconds=time.perf_counter()-start-prep,prep=prep,norm=dict(mean=mean.tolist(),scale=float(scale)),mean=mu.tolist(),sd=sd.tolist(),queries=step*16*64,F=l.count(m.F),h=l.count(m.h),protocol=sha(R/'protocol.md')),tmp);tmp.replace(out)
                print(a,n,rec,flush=True)
if __name__=='__main__':
    with ProcessPoolExecutor(2) as pool:list(pool.map(pilot,ARCH))
