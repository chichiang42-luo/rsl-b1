from train import *
import platform
assert 'Verified 1150 files' in (R/'v.log').read_text(encoding='utf-8-sig')
names=['protocol.md','data.csv','history.csv','splits.csv','replay.csv','train.py','pilot.py','audit.py','data.py','v.log','pilot_train.npy','pilot_val.npy']
table(R/'matrix.csv',[dict(tag=t,arch=a,seed=s,method=n,steps=6400) for t,a,s,n in matrix()])
files=[R/k for k in names]+[R/'matrix.csv',O/'evidence_snapshot.json']+list(T.glob('*'))
assert len(list(matrix()))==114 and len(list(T.glob('*_pairs.npz')))==11
lock(R/'registered.json',dict(local=datetime.datetime.now().astimezone().isoformat(),protocol=sha(R/'protocol.md'),python=platform.python_version(),torch=str(torch.__version__),numpy=np.__version__,hashes={p.as_posix():sha(p) for p in files}))

