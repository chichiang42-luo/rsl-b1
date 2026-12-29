"""Verify only by default. Record explicitly after rebuilding in a clean copy."""
from pathlib import Path
import numpy as np,pandas as pd,json,sys,hashlib
from PIL import Image
R=Path('B14')
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def csv(n):return pd.read_csv(R/(n+'.csv'))
def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
assert __debug__
for p,h in read(R/'registered.json')['hashes'].items():assert sha(p)==h,p
for p,h in read('outputs/rsl_v02/stage_b1_3/evidence_snapshot.json')['sha256'].items():assert sha(p)==h,p
def results():
    raw=csv('metrics');z=raw.query("tag=='id' and step==6400 and test=='fresh'")
    q=csv('crosscheck').merge(z,on=['arch','seed','method'],suffixes=['_old',''])
    assert len(q)==len(z)==72
    for k in ['rmse','mae','mrr','single']:assert np.allclose(q[k],q[k+'_old'],rtol=1e-7,atol=1e-8),k
    assert len(csv('matrix'))==114 and len(csv('trajectory'))==114*16+512*10
    assert len(csv('supplement_metrics'))==66 and len(csv('supplement_trajectory'))==96
    assert len(csv('gates'))==33 and len(csv('by_seed'))==6
    for root,k,count in [('weights',6400,114),('weights',512,10),('supplement',6400,6)]:
        assert len(list((R/root).glob(f'*.{k}.pt')))==count
    for row in csv('supplement_metrics').itertuples():
        with np.load(R/f'eval/MixRaw_{row.arch}_{row.seed}_Dense64_6400_{row.test}.npz') as ar:
            err=ar['pred']-ar['r'][ar['q'][:,3]]
            assert np.isclose(row.rmse,np.mean(err**2)**.5) and np.isclose(row.mrr,(1/ar['rank']).mean())
    assert len(list((R/'figures').glob('*.png')))==17
    text=(R/'report.md').read_text(encoding='utf8')
    for i in range(1,18):
        src=f'figures/{i:02d}.png'
        assert src in text
        with Image.open(R/src) as im:im.verify()
    assert (R/'output/pdf/RSL_B14_zh.pdf').read_bytes().startswith(b'%PDF')
    print('Checked 130 training runs, 72 reference scores, gate matrix, data and figures.')
results()
snap=R/'manifest.json'
if 'record' in sys.argv:
    assert not snap.exists()
    included=[p for p in R.rglob('*') if p.is_file() and '__pycache__' not in p.parts and 'tmp' not in p.parts and p.suffix not in ['.err','.out','.tmp'] and not p.name.endswith('.resume.pt')]
    snap.write_text(json.dumps({p.as_posix():sha(p) for p in sorted(included)},ensure_ascii=False,indent=2),encoding='utf8')
files=read(snap)
for p,h in files.items():assert sha(p)==h,p
print('Verified',len(files),'files',sha(snap))
