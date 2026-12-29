"""Independent B1.1 scoring of all ID heads at 6400. No tuning."""
from score import *
from scripts.stage_b1_1.metrics import measure
r,quad,cand,*_=dataset('fresh')
t=radii(ID,'train');rows=[]
with torch.no_grad():
    for a,s in product(ARCH,SEEDS):
        x,_,normal=l.getz('id',a,s)
        v=normal.apply(np.load(Q/f'{a}_{s}_id_fresh.npy'))
        for n in methods:
            j=('id',a,s,n)
            m=build(n,s);cp=load(W/(key(j)+'.6400.pt'))
            m.load_state_dict(cp['state'])
            def coord(z):
                u=m.h(torch.from_numpy(z));return (m.scale(u) if m.ratio else u).numpy()
            d=measure(coord(x),coord(v),t,r,(quad,cand))[0]
            rows.append(dict(arch=a,seed=s,method=n,rmse=d['transfer_rmse'],mrr=d['mrr'],mae=d['transfer_mae'],single=d['u_nl_rmse']))
        print(a,s,flush=True)
table(R/'crosscheck.csv',rows)
print(pd.DataFrame(rows).pivot(index='method',columns=['arch','seed'],values='rmse'))
