"""Single isolated feasibility check. Never opens a final circle split."""
import sys,time,numpy as np
from provenance import P,ROOT,save,stamp
sys.path.insert(0,str(ROOT))
import torch,feedback
from minimal_core import cfg,fit,forward,curves,train_operator
def run():
    assert not (P/'registered.json').exists()
    assert (P/'audit/audit_summary.json').exists()
    torch.set_num_threads(cfg['threads'])
    start=time.perf_counter();out=P/'pilot'
    out.mkdir(exist_ok=True)
    log=out/'summary.json'
    if log.exists():raise RuntimeError('Pilot already started')
    data=dict(start=stamp(),seed=31900,circle=[],selection_labels=0)
    save(log,data)
    x=np.load(P/'data/train.npy')[:1024];d=np.load(P/'data/dev.npy')
    # Feasibility only. No supervision, no radius validation.
    for key in ('A0','A1','A2','A5','A6'):
        m,meta,tr=fit(x,31900,key,pilot=True)
        example=forward(m,d)
        row=dict(group=key,seconds=meta['seconds'],last=tr[-1],sd=float(example.std()) if key!='A5' else None)
        if key=='A1':
            row['op']=train_operator(m,x,31900)
            row['structure_dev']=float(m.verify_structure(d,torch.Tensor(example[:,None])).detach().mean())
        data['circle'].append(row);print(row,flush=True);save(log,data)
    data['feedback']=feedback.run(31900,out)
    data.update(finished=stamp(),wall_s=time.perf_counter()-start);save(log,data)
    for r in data['feedback']:print(r['group'],r['seconds'],r['law_mse'],r['system_mse'])
if __name__=='__main__':run()
