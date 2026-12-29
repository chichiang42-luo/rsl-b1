"""Phase 0/1. Historical data and known mathematical examples only."""
from .base import *
from scripts.stage_b1_1.metrics import trials,measure,radii,oracle,KEYS
import torch,sys,scipy,sklearn,csv
def main():
    files=list((H/'configs').glob('*'))
    for p in files:
        if p.suffix=='.json':read(p)
        if p.suffix=='.npy':assert np.isfinite(np.load(p)).all()
        if p.suffix=='.csv':
            with p.open(encoding='utf-8-sig') as f:assert all(len(r)>1 for r in csv.DictReader(f))
    for k in ['experiment_protocol','selection_rules','success_criteria','evidence_snapshot']:files.append(H/(k+'.json'))
    for p in [B,H]:
        for path,h in read(p/'evidence_snapshot.json')['sha256'].items():assert sha(path)==h,path
    lock(O/'audit/environment.json',dict(python=sys.executable,version=sys.version,torch=torch.__version__,cuda=torch.cuda.is_available(),gpu='RTX 3050 laptop 4096 MiB (nvidia-smi), original CPU stack',numpy=np.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__,history={str(p):sha(p) for p in files}))
    t,y=[radii(ID,k) for k in ['train','test']]
    rows=[]
    for kind in ['add','mul']:
        pairs=trials(y,kind)
        for k in KEYS+['Sinh']:
            x,u=[np.sinh((v[:,None]-14)/6) if k=='Sinh' else oracle(k,v,seed) for v,seed in [(t,59),(y,60)]]
            m,_=measure(x,u,t,y,pairs,kind,k)
            def obs(r):return np.c_[r/20,(r/20)**2,np.log(r),np.exp(-4/r)]
            rev={'Radius':lambda a:a,'Affine':lambda a:(a-12)/-2.3,'Area':np.sqrt,'Cubic':np.cbrt,'Log':np.exp,'Sinh':lambda a:6*np.arcsinh(a)+14}
            if k in rev:
                z=rev[k](u.ravel())
                m['free_stats_rmse']=float(np.mean((obs(z)-obs(y))**2)**.5)
                assert m['free_stats_rmse']<1e-12
            for deg in (1,2,3):
                design=lambda a:np.vander(a.ravel()/max(1,abs(x).max()),deg+1)
                fit=design(u)@np.linalg.lstsq(design(x),obs(t),rcond=None)[0]
                m[f'deg{deg}_stats_rmse']=np.mean((fit-obs(y))**2)**.5
            if k=='Constant':assert m['collapsed'] and m['latent_rmse']==0
            if k=='Random':assert m['u_nl_r2']<.1
            if k==('Radius' if kind=='add' else 'Log'):assert m['inverse_rmse']<.02 and m['mrr']==1
            if k=='Area' and kind=='add':
                small=measure(x*1e-4,u*1e-4,t,y,pairs)[0]
                assert np.isclose(small['norm_rmse'],m['norm_rmse'],rtol=.001)
                assert m['inverse_rmse']>1
            rows.append(dict(method=k,relation=kind,**m))
            print(k,kind,m['transfer_rmse'],m.get('free_stats_rmse'))
    f=O/'mathematical_controls/oracles.csv'
    table(f,rows)
    lock(f.with_suffix('.json'),dict(reparameterization='Any bijection on the image manifold preserves unconstrained reconstruction by composing its inverse. I0-I3 only break this through capacity, regularity or optimization. I4 fixes relative dilation but not units or raw u. Test a, raw and log separately. Power profile uses a restricted affine decoder and an exact inverse counterexample. No supervised coordinate selection.',noncommuting=dict(r=10,delta=2,ratio=1.5,translate_then_scale=18,scale_then_translate=17)))
    seal('math',[f,f.with_suffix('.json'),SRC/'diagnose.py',SRC/'base.py',O/'audit/environment.json',O/'audit/start.md'])
if __name__=='__main__':main()
