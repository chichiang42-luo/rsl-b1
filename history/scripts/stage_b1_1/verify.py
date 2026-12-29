"""Independent integrity and numerical checks. No training or fitting."""
from .common import *
import hashlib,sys
import pandas as pd
from scripts.circle_render import CircleRenderer
from scripts.stage_b1.snapshot import validate

def files():
    return [p for p in O.rglob('*') if p.is_file() and 'logs' not in p.parts and p.name!='evidence_snapshot.json']+[
        p for p in Path('scripts/stage_b1_1').glob('*') if p.is_file()]+[B/'evidence_snapshot.json',
        *Path('configs').glob('*.json'),*Path('scripts').glob('*rsl_v02*.py'),*Path('models').glob('*.py'),
        *Path('losses').glob('*.py'),Path('scripts/circle_render.py'),Path('scripts/final_vit_holdout.py'),Path('scripts/evaluate_rsl.py')]
def main():
    validate()
    old=read(B/'evidence_snapshot.json')['sha256']
    for p,h in old.items():assert sha(p)==h,p
    print('Legacy verified',len(old))
    for phase in ['oracle_pass','pilot','splits','registration','baseline','learning','phase4','phase5','phase6','phase7','freeze','assessment','scoring']:
        verify(phase)
    hashes=set()
    for path,h in read(O/'audit/duplicates.json')['files'].items():
        assert sha(path)==h
        hashes.update(read(path))
    renderer=CircleRenderer()
    n=0
    for split in ['fresh','gap','shift']:
        pics=np.load(F/(split+'.npy'))
        rr=np.load(F/(split+'_r.npy'))
        spec=read(F/(split+'.json'))
        assert len(pics)==len(rr)==len(spec['hashes'])==sum(spec['counts'])
        for im,r,h in zip(pics,rr,spec['hashes']):
            assert np.array_equal(renderer.render(r),im) and hashlib.sha256(im.tobytes()).hexdigest()==h
            assert h not in hashes
            hashes.add(h)
            n+=1
    assert n==2614
    df=pd.read_csv(O/'metrics_by_seed.csv')
    assert len(df)==1505 and len(list(CP.glob('*.pt')))==182
    cnt=0
    for row in df.itertuples():
        if row.relation!='add' or (row.method=='z' and row.encoder!=42):continue
        p=O/f'evaluations/{row.tag}_{row.arch}_{row.encoder}/{row.test}_add_{row.head}_{row.method}.npz'
        with np.load(p) as f:
            a,b,c,d=f['quad'].T
            u=f['u']
            ranks=f['ranks']
            assert len(ranks)==2048 and min(ranks)>=1 and max(ranks)<=32
            e=u[b]-u[a]+u[c]-u[d]
            values=[np.mean(1/ranks),np.mean(ranks==1),np.mean(ranks<=5),np.sqrt(np.mean((f['pred']-f['y'][d])**2)),
                    np.sqrt(np.mean((f['point']-f['pred'])**2)),np.sqrt(np.mean(np.sum(e*e,axis=1)))/f['scale']]
            assert np.allclose(values,[row.mrr,row.recall1,row.recall5,row.transfer_rmse,row.bias_rmse,row.norm_rmse],rtol=1e-7,atol=1e-11),p
        cnt+=1
    d=df.query('tag=="id" and test=="fresh" and relation=="add" and encoder==head')
    pivot=d.pivot(index=['arch','encoder'],columns='method',values='transfer_rmse')
    assert len(pivot)==6 and (pivot.S1<=.9*pivot[['WA','AE','Shuffle']].min(axis=1)).all()
    assert (pivot.S1<pivot.Wdiff).sum()==5
    g=pd.read_csv(O/'gates.csv')
    assert g.groupby('gate').passed.sum().to_dict()=={2:6,3:1,4:0}
    assert read(O/'summary.json')['verdict']=='PARTIAL'
    assert len(list((O/'figures').glob('*.png')))==12 and (O/'reports/rsl_v02_stage_b1_1_zh.pdf').read_bytes().startswith(b'%PDF')
    assert all(r['exact'] for r in read(D/'replay.json'))
    print('Verified fresh renders',n,'recomputed saved additive rows',cnt)
    p=O/'evidence_snapshot.json'
    if 'record' in sys.argv:
        lock(p,dict(sha256={f.as_posix():sha(f) for f in sorted(files())},old_snapshot=sha(B/'evidence_snapshot.json'),
                    excluded=['logs','preview'],recomputed_additive_rows=cnt))
    meta=read(p)
    for path,h in meta['sha256'].items():assert sha(path)==h,path
    print('Verified B1.1 files',len(meta['sha256']),'snapshot',sha(p))
if __name__=='__main__':main()
