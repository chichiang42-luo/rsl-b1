"""Read-only checks unless --record is explicitly requested for first publication."""
from .validation import *
from .base import verify
from scripts.stage_b1_2.verify import verify_run
from scripts.stage_b1.metrics import retrieve,diff
from PIL import Image
import sys
def main():
    assert __debug__
    verify_run()
    for name in ['audit','images','design','math','registered','phase0','phase1','phase2','freeze','validation','scoring','inference','evaluation']:verify(name)
    check()
    mat=pd.read_csv(D/'matrix.csv')
    assert len(mat)==len(list(jobs()))==80
    for j in jobs():
        for k in BUDGET:
            cp=load(file(j,k))
            assert cp['cfg']['job']==list(task(j)) and cp['step']==k
            assert all(torch.isfinite(v).all() for v in cp['state'].values())
            assert np.isfinite([r['val'] for r in cp['history']]).all()
    assert len(read(D/'replay.json')['exact'])==16
    for t in SUB:
        ix=l.ids(tag(t));assert len(set(ix))==len(ix)==3000
        if t=='DownstreamGap':assert not ((radii(ID,'train')[ix]>=12)&(radii(ID,'train')[ix]<=18)).any()
    for test in ['fresh','gap','shift']:
        y=np.load(F/f'{test}_r.npy')
        with np.load(E/f'{test}_pairs.npz') as ar:
            q=ar['quad'];cand=ar['cand']
        a,b,c,d=q.T
        assert len(a)==2048 and np.max(abs(y[b]-y[a]+y[c]-y[d]))<=.01
        assert np.array_equal(q[:,2:],cand[:,0])
        assert (np.diff(np.sort(np.c_[q[:,:2],cand.reshape(len(q),-1)],axis=1),axis=1)>0).all()
        i,j=cand[:,1:].transpose(2,0,1)
        assert (abs(y[j]-y[i]-(y[b]-y[a])[:,None])>=.1).all()
    df=pd.read_csv(O/'metrics_by_seed.csv')
    summary=read(O/'summary.json')
    assert not summary['stage_b2'] and len(df)==summary['rows']
    assert not df.duplicated(['tag','arch','seed','method','coord','test','steps']).any()
    assert len(pd.read_csv(O/'transfer_metrics.csv'))==summary['detail']
    assert len(pd.read_csv(O/'identifiability_metrics.csv'))==450
    assert len(df.query("method=='Scale' and coord=='a' and steps==6400 and test=='fresh'"))==36
    primary=df.query("tag=='id' and test=='fresh' and method=='Scale' and coord=='a' and steps==6400")
    assert len(primary)==6 and primary.transfer_rmse.max()<=.30 and primary.mrr.min()>=.80
    for a,g in primary.groupby('arch'):
        assert np.allclose([g.transfer_rmse.mean(),g.transfer_rmse.std()],[summary['primary'][a][v] for v in ('mean','std')])
    by_seed=pd.read_csv(O/'gate_by_seed.csv')
    assert len(by_seed)==6 and by_seed.G7.sum()==2 and by_seed.G4_native.all() and not by_seed.G4_raw.any()
    assert summary['verdict']=='PARTIAL'
    costs=pd.read_csv(O/'complexity_metrics.csv')
    assert costs.loc[costs.pareto,'method'].tolist()==['SqrtPixelSum']
    assert costs.loc[costs.arch!='pixels','neural_pareto'].notna().all()
    assert read(O/'audit/runtime.json')['max_fft_error']<1e-9
    assert len(pd.read_csv(O/'background_controls/metrics.csv'))==24
    oc=pd.read_csv(O/'equivalent_operation_metrics.csv')
    eq=oc.query("operation=='Equivalent' and status=='valid-only'")
    assert len(eq)==7 and eq.exact_rmse.max()<1e-9 and eq.composition_rmse.max()<1e-9 and eq.matched_rmse.max()<=.01
    for r in df.itertuples():
        path=E/key((r.tag,r.arch,r.seed))/f'{r.test}_{r.method}_{r.steps}_{r.coord}.npz'
        with np.load(path) as ar:
            a,b,c,d=ar['quad'].T
            u=ar['u'];y=ar['y'];ranks=ar['ranks']
            assert np.array_equal(y,np.load(F/f'{r.test}_r.npy'))
            e=ar['pred']-y[d]
            assert np.allclose([rms(e),abs(e).mean(),rms(u[c]+(u[b]-u[a])-u[d])/ar['scale'],np.mean(1/ranks),np.mean(ranks==1),np.mean(ranks<=5),rms(ar['point']-y[d])],[r.transfer_rmse,r.transfer_mae,r.norm_rmse,r.mrr,r.recall1,r.recall5,r.point_rmse],atol=1e-10)
            if r.method=='Scale' and r.coord=='a':
                with np.load(E/f'{r.test}_pairs.npz') as pp:
                    assert np.array_equal(ranks,retrieve(u,diff,pp['quad'],pp['cand']))
    for p in (O/'figures').glob('*.png'):
        with Image.open(p) as im:im.verify()
    assert len(list((O/'figures').glob('*.png')))==15
    pdf=O/'reports/rsl_v02_stage_b1_3_zh.pdf'
    assert pdf.read_bytes().startswith(b'%PDF') and sha(pdf.with_suffix('.md'))==sha(SRC/'report.md')
    snapshot=O/'evidence_snapshot.json'
    paths=[p for root in [O,SRC] for p in root.rglob('*') if p.is_file() and not {'logs','__pycache__'}.intersection(p.parts) and p!=snapshot]
    if '--record' in sys.argv:
        lock(snapshot,dict(sha256={p.as_posix():sha(p) for p in sorted(paths)},excluded=['logs','__pycache__'],local_only=True,stage_b2=False))
    recorded=read(snapshot)['sha256']
    assert {p.as_posix() for p in paths}==set(recorded)
    for p,h in recorded.items():assert sha(p)==h,p
    print('Verified',len(recorded),'files;',len(df),'rows, all checkpoints, trials, oracle, legacy snapshots, no B2.',sha(snapshot))
if __name__=='__main__':main()
