"""Verify immutable evidence plus run completion. Logs and preview renders are auxiliary."""
from .protocol import *
import sys,csv
def validate():
    verify()
    assert sha(Path(__file__).with_name('diagnostic.py'))==read(B/'configs/diagnostic.json')['sha']
    stats=read(B/'summary.json')
    assert stats['models_trained']==228 and stats['evaluation_rows']==336 and stats['G0']
    assert len(read(B/'audit/replay.json'))==2
    assert len(list((B/'figures').glob('*.png')))==10
    assert (B/'reports/rsl_v02_stage_b1_zh.pdf').read_bytes().startswith(b'%PDF-')
    with (B/'metrics_by_seed.csv').open(encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
    assert len(rows)==len({(r['dataset'],r['arch'],r['method'],r['seed']) for r in rows})==336
    for r in rows:
        key=Path(r['dataset'])/r['arch']/r['seed']/r['method']
        assert (B/'evaluations'/key.with_suffix('.npz')).exists()
        if r['steps']:
            assert int(float(r['steps']))==400
            prefix='diagnostic_' if r['method'].endswith('_centered') else ''
            file=B/'configs'/(prefix+r['dataset']+'_'+r['seed']+'_freeze.json')
            assert sha(B/'checkpoints'/key.with_suffix('.pt'))==read(file)[r['arch']+'/'+r['method']]
    for rec in read(B/'formula_manifest.json'):
        assert rec['sha']==sha(rec['file']) and rec['error']<=1e-5
if __name__=='__main__':
    validate()
    p=B/'evidence_snapshot.json'
    if sys.argv[1]=='check':
        mapping=read(p)['sha256']
        for path,digest in mapping.items():assert sha(path)==digest,path
        print('Verified',len(mapping),'files')
    elif sys.argv[1]=='record':
        paths=[f for f in B.rglob('*') if f.is_file() and f!=p and not {'logs','render'}&set(f.parts)]
        paths+=[f for f in Path('scripts/stage_b1').glob('*') if f.is_file()]
        paths+=[A/'final_selection_seal.json',A/'reports/rsl_v02_stage_a_zh.pdf',A/'summary.json',A/'selected_comparisons.csv']
        lock(p,dict(sha256={f.as_posix():sha(f) for f in sorted(paths)},excluded=['logs','render']))
        print(len(paths),'records')
    else:raise ValueError('use check or record')
