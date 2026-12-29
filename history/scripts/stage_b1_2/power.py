"""No generation variables. Profile a scalar transform with a restricted decoder."""
from .learn import *
from scipy.optimize import minimize,nnls
from scipy.special import expit
def energy(o):return o['geom'][:,7]+1e-8
def basis(x,name):
    if name=='AffineEnergy':return x[:,None]
    if name=='QuadraticEnergy':return np.c_[x,x*x]
    if name=='MonotoneSpline':return np.clip(x[:,None]-np.arange(8)/8,0,1/8)
    if name=='MonotoneNet':return expit(10*(x[:,None]-(np.arange(8)+.5)/8))
def apply_fit(o,cfg):
    m=energy(o)
    yield 'Power',m[:,None]**cfg['alpha']
    for name,spec in cfg['library'].items():
        yield name,(basis(m/cfg['unit'],name)@np.asarray(spec['coef'])+spec['bias'])[:,None]
def fit(t,curves,opt):
    ot,ov=[getobs(t,k) for k in ['train','val']]
    x,v=map(energy,[ot,ov])
    yt,yv=[o['corr'][:,:5,0] for o in [ot,ov]]
    mu,sd=normalize(yt)
    y=(yt-mu)/sd;w=(yv-mu)/sd
    def profile(a,full=False):
        u=x**float(a);q=u-u.mean()
        coef=(q@y)/(q@q)
        train=np.mean((q[:,None]*coef-y)**2)
        if not full:return train
        val=np.mean(((v**a-u.mean())[:,None]*coef-w)**2)
        return train,val
    for a in np.linspace(.05,2,79):
        tr,va=profile(a,True)
        curves.append(dict(tag=t,alpha=a,train=tr,val=va,inverse_energy_rmse=np.mean(((v**a)**(1/a)-v)**2)**.5))
    cfg=dict(unit=x.max(),library={})
    for init in [.15,.7,1.7]:
        res=minimize(lambda a:profile(a[0]),[init],bounds=[(.05,2)],method='L-BFGS-B',tol=1e-12)
        a=res.x[0];tr,va=profile(a,True)
        opt.append(dict(tag=t,init=init,alpha=a,train=tr,val=va,success=bool(res.success),boundary=bool(abs(a-.05)<1e-5 or abs(a-2)<1e-5)))
        if init==.7:cfg['alpha']=a
    direction=np.linalg.eigh(y.T@y)[1][:,-1]
    if np.sum(direction)<0:direction=-direction
    z=y@direction
    for n in ['AffineEnergy','QuadraticEnergy','MonotoneSpline','MonotoneNet']:
        b=basis(x/cfg['unit'],n);q=b-b.mean(0)
        beta=nnls(q,z)[0] if n.startswith('Monotone') else np.linalg.lstsq(q,z,rcond=None)[0]
        cfg['library'][n]=dict(coef=beta.tolist(),bias=-b.mean(0)@beta,terms=len(beta)+1,
            val_pc_rmse=float(np.mean(((basis(v/cfg['unit'],n)-b.mean(0))@beta-w@direction)**2)**.5))
    return cfg
if __name__=='__main__':
    verify('registration')
    curves=[];opt=[]
    cfg={t:fit(t,curves,opt) for t in ['id','gap']+TAGS}
    lock(D/'transforms.json',cfg)
    table(O/'identifiability_metrics.csv',curves)
    table(O/'identifiability/starts.csv',opt)
    seal('power_fit',[D/'transforms.json',O/'identifiability_metrics.csv',O/'identifiability/starts.csv',SRC/'power.py'])

