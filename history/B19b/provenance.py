"""Run from project root. Read-only inventory of legacy files."""
import json, hashlib,os,sys,time
from pathlib import Path
from datetime import datetime,timezone
P=Path(__file__).resolve().parent
ROOT=P.parent
def stamp():return datetime.now(timezone.utc).isoformat()
def sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(p,data):
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
    tmp.replace(p)
def inventory():
    entries={}
    for name in ['B14','B15','B16','B17','B18','B19','outputs','scripts','data','models','datasets','losses','configs']:
        base=ROOT/name; count=0; size=0
        for root,dirs,files in os.walk(base):
            for f in files:
                p=Path(root)/f; s=p.stat()
                row=[s.st_size,s.st_mtime_ns]
                # Every historical file tracked by size and mtime. Hash research stages, source and configs.
                if name.startswith('B') or p.suffix in ('.py','.json','.yaml','.md','.csv'):row.append(sha(p))
                entries[p.relative_to(ROOT).as_posix()]=row
                count+=1;size+=s.st_size
        print(name,count,size,flush=True)
    return entries
def check_b19(entries):
    old=json.loads((ROOT/'B19/manifest.json').read_text(encoding='utf8'))['files']
    dif=[k for k,v in old.items() if k not in entries or entries[k][-1]!=v['sha256']]
    return {'manifest_count':len(old),'weights':sum(k.endswith('.pt') for k in old),'mismatches':dif}
def main():
    f=P/'legacy_snapshot.json'; t=stamp()
    data=inventory(); checked=check_b19(data)
    print(checked)
    if not f.exists():
        assert sys.argv[1]=='begin'
        save(f,dict(start=t,end=stamp(),B19=checked,entries=data))
    else:
        old=json.loads(f.read_text(encoding='utf8'))['entries']
        diff=[k for k in old.keys()|data.keys() if old.get(k)!=data.get(k)]
        print('differences',len(diff),diff[:20])
        if 'close' in sys.argv:save(P/'legacy_check.json',dict(start=t,end=stamp(),B19=checked,total=len(old),hashed=sum(len(v)==3 for v in old.values()),differences=diff))
        assert not diff
if __name__=='__main__':main()
