"""Shared file and provenance utilities. No target or group construction."""
from scripts.stage_b1.protocol import B, A, ID, OOD, sha, read, save, lock
from pathlib import Path
import datetime, csv
import numpy as np

O = B.parent / "stage_b1_1"
D = O / "configs"
F = O / "confirmation_tests"
CP = O / "checkpoints"
EPS = 1e-8
for dr in (D,F,CP,O/'logs',O/'audit',O/'reports',O/'figures'):
    dr.mkdir(exist_ok=True,parents=True)

def table(file, rows):
    rows=list(rows)
    assert rows
    file.parent.mkdir(exist_ok=True,parents=True)
    tmp=file.with_suffix('.tmp')
    with tmp.open('w',encoding='utf-8-sig',newline='') as fp:
        w=csv.DictWriter(fp,list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)
    tmp.replace(file)

def seal(name, files):
    p=D/(name+'.json')
    hashes={str(f):sha(f) for f in sorted(set(map(Path,files)))}
    if p.exists():
        assert hashes==read(p)['sha256'],name
    else:
        lock(p,dict(time=datetime.datetime.now().astimezone().isoformat(),sha256=hashes))
    print(name,len(hashes),sha(p),flush=True)

def verify(name):
    for path,digest in read(D/(name+'.json'))['sha256'].items():
        assert sha(path)==digest,path

def frozen_array(p,x):
    if p.exists():
        assert np.array_equal(np.load(p),x),p
    else:
        tmp=p.with_suffix('.new')
        with tmp.open('wb') as f: np.save(f,x)
        tmp.replace(p)
