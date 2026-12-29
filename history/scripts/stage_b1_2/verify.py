"""Read-only by default. Independent checks with no model selection."""
from .base import *
from scripts.circle_render import CircleRenderer
import sys,csv,pandas as pd
from PIL import Image
def snapshot():
    files=[p for p in O.rglob('*') if p.is_file() and 'logs' not in p.parts and p.name!='evidence_snapshot.json']
    files.extend(p for p in SRC.glob('*') if p.is_file())
    files.extend([B/'evidence_snapshot.json',H/'evidence_snapshot.json',Path('scripts/circle_render.py')])
    lock(O/'evidence_snapshot.json',dict(sha256={p.as_posix():sha(p) for p in sorted(files)},excluded=['logs','render previews'],history='B1 and B1.1 snapshots checked recursively',stage_b2=False))
def verify_run():
    for k in ['math','prepared','registration','pilot','paths','phase4','phase5','phase6','phase7','freeze','power_fit','inference','evaluation_code','evaluated','stress']:verify(k)
    for root in [B,H]:
        for p,h in read(root/'evidence_snapshot.json')['sha256'].items():assert sha(p)==h,p
    for part in ['registration','baseline','freeze','splits']:
        for p,h in read(H/f'configs/{part}.json')['sha256'].items():assert sha(p)==h,p
    seen={v for p in (B/'datasets').glob('*/*_sha256.json') for v in read(p)}
    for p in Path('data/circles_smoke').glob('*/*.png'):
        with Image.open(p) as f:seen.add(digest(np.asarray(f)))
    for p in Path('outputs/rsl_stage2').glob('*/scans/inputs/images.npz'):seen.update(map(digest,np.load(p)['pixels']))
    for split in ['fresh','shift','gap']:seen.update(read(H/f'confirmation_tests/{split}.json')['hashes'])
    assert len(seen)==51462
    renderer=CircleRenderer()
    for split in ['fresh','shift','gap']:
        im=np.load(F/(split+'.npy'));rr=np.load(F/(split+'_r.npy'))
        spec=read(F/(split+'.json'))
        assert len(im)==len(rr)==sum(spec['counts'])==len(spec['hashes'])
        for x,r,h in zip(im,rr,spec['hashes']):
            assert h==digest(x) and h not in seen and np.array_equal(renderer.render(r),x)
            seen.add(h)
    assert len(seen)==51462+2364
    stress=O/'geometry_priors'
    for split,sub in pd.read_csv(stress/'conditions.csv').groupby('condition'):
        im=np.load(stress/(split+'.npy'))
        assert len(sub)==len(im)==24
        for x,h in zip(im,sub['hash']):
            assert h==digest(x) and h not in seen
            seen.add(h)
    assert len(seen)==51462+2364+192
    df=pd.read_csv(O/'metrics_by_seed.csv')
    summary=read(O/'summary.json')
    assert len(df)==summary['rows']==1886
    assert len(pd.read_csv(O/'transfer_metrics.csv'))==summary['detail']==19288
    assert len(pd.read_csv(O/'intrinsic_metrics.csv'))==summary['structure']==3036
    assert len(list(CP.glob('*.pt')))==len(pd.read_csv(D/'matrix.csv'))==118
    assert read(D/'replay.json')['exact']
    n=0
    for r in df.itertuples():
        if r.relation!='add':continue
        tag='DownstreamGap' if r.tag=='Gap' else r.tag
        file=E/f'{tag}_{r.arch}_{r.seed}'/f'{r.test}_{r.method}.npz'
        with np.load(file) as ar:
            a,b,c,d=ar['quad'].T
            u=ar['u'];y=ar['y'];ranks=ar['ranks'];err=ar['pred']-y[d]
            assert np.array_equal(y,np.load(F/(r.test+'_r.npy')))
            assert np.max(abs(y[b]-y[a]-y[d]+y[c]))<=.01
            assert len(ranks)==2048 and min(ranks)>=1 and max(ranks)<=32
            e=u[c]+(u[b]-u[a])-u[d]
            raw=np.sqrt(np.sum(e*e,axis=1).mean())
            assert np.allclose([raw,raw/ar['scale'],np.sqrt((err**2).mean()),abs(err).mean(),np.mean(1/ranks),np.mean(ranks==1),np.mean(ranks<=5)],
                [r.latent_rmse,r.norm_rmse,r.transfer_rmse,r.transfer_mae,r.mrr,r.recall1,r.recall5],rtol=1e-7,atol=1e-11),file
        n+=1
    q=df.query("tag=='id' and test=='fresh' and relation=='add'")
    piv=q.pivot(index=['arch','seed'],columns='method',values='transfer_rmse')
    assert (piv['True']<piv.Preserve).all()
    assert (piv['True']>piv.ACLength).all() and (piv.ACLength>piv.Sqrt).all()
    assert np.allclose(piv.groupby(level=0)['True'].mean(),[.93743,1.78042],atol=.00001)
    assert np.allclose(piv.ACLength,.04044,atol=.00001)
    assert summary['verdict']=='PARTIAL' and not summary['stage_b2']
    assert summary['protocols']['True']['gates']['G3']==dict(passed=4,total=6)
    assert len(list((O/'figures').glob('*.png')))==15
    assert sha(SRC/'report.md')==sha(O/'reports/rsl_v02_stage_b1_2_zh.md')
    assert (O/'reports/rsl_v02_stage_b1_2_zh.pdf').read_bytes().startswith(b'%PDF')
    print('Verified original snapshots, 2364 new renders, 192 stress images, 118 checkpoints and',n,'additive rows')
    if '--record' in sys.argv:
        lock(O/'audit/verification.json',dict(additive_rows=n,history_unique=51462,confirmation_unique=2364,stress_unique=192,replay=True))
        snapshot()
    files=read(O/'evidence_snapshot.json')['sha256']
    for path,h in files.items():assert sha(path)==h,path
    print('Verified B1.2 snapshot',len(files),'files',sha(O/'evidence_snapshot.json'))
if __name__=='__main__':verify_run()
