from pathlib import Path
import platform,datetime,json
import numpy as np,pandas as pd
R=Path('B14')
def ts(p):return datetime.datetime.fromtimestamp(p.stat().st_mtime).astimezone()
def stamp(k):return ts(R/k).isoformat()
c=pd.read_csv(R/'complexity.csv')
extra=pd.read_csv(R/'supplement_resources.csv')
info={}
for name,group in [('frozen',c[c.step==6400]),('pilot',c[c.step==512]),('supplement',extra)]:
    info[name]=dict(n=len(group),optimization_process_seconds=float(group.seconds.sum()),preparation_process_seconds=float(group.prep.sum()),target_queries=int(group.queries.sum()))
start=datetime.datetime.fromisoformat(json.loads((R/'registered.json').read_text())['local'])
end=max(map(ts,(R/'weights').glob('*.6400.pt')))
info.update(cpu='Intel Core i5-11400H, 6 physical cores',training='PyTorch CPU 2.5.1 single thread per worker',platform=platform.platform(),registered=start.isoformat(),last_main_checkpoint=end.isoformat(),registration_to_last_seconds=(end-start).total_seconds(),score=stamp('metrics.csv'),checks=stamp('checks.json'),outputs_bytes_before_report=sum(p.stat().st_size for p in R.rglob('*') if p.is_file()),note='Elapsed span includes interruptions and concurrent work. Process seconds include saved prefixes, not lost retries, historical D01 or full audit. No energy meter.')
(R/'resources.json').write_text(json.dumps(info,indent=2),encoding='utf8')
print(info)
