"""Formal run manager, from project root. Logs are written atomically."""
import os,sys,json,shutil,time,traceback,platform
from pathlib import Path
from provenance import P,ROOT,save,stamp,sha
sys.path.insert(0,str(ROOT))
os.chdir(ROOT)
import numpy as np,torch,scipy
import circles,feedback,bridge
from evaluate import GROUPS,SEEDS,TESTS,evaluate,fit_once,modelpath,cfg,load
torch.set_num_threads(cfg['threads'])
R=P/'raw';W=P/'weights';LOG=P/'experiment_registry.json';BUD=P/'resource_budget.json'
def read(p):return json.loads(p.read_text(encoding='utf8'))
def state(phase,msg):
    (P/'STATE.md').write_text(f'# B1.9b · Phase {phase}\n\n{stamp()} · {msg}\n\n按 experiment_registry.json 跟踪，正式检查点在 weights/，原始分数在 raw/。\n',encoding='utf8')
    (P/'NEXT_ACTION.md').write_text('若实验中断，从项目根运行 python -B B19b/execute.py run，先核对异常日志，已完成作业不重训。不得更换协议或追加种子。' if phase<7 else '只做统计、重评分核验及报告封存，不再进行计划内训练。',encoding='utf8')
def seal():
    assert not (P/'registered.json').exists()
    assert not list(W.glob('*.pt')) and not R.exists() and not (circles.D/'double.npy').exists()
    prior=read(P/'pilot/summary.json')
    assert 'finished' in prior and prior['seed']==31900
    shutil.copyfile(ROOT/'B19/protocol.md',P/'audit/original_B19_protocol.md')
    audit=read(P/'audit/audit_summary.json')
    sources=[*P.glob('*.py'),*P.glob('*protocol.md'),*P.glob('minimal_core/*.py'),P/'minimal_core/config.json',
             *P.glob('data/*.npy'),P/'pilot/summary.json',P/'legacy_snapshot.json',P/'audit/original_B19_protocol.md',
             ROOT/'models/rsl_encoder.py',ROOT/'scripts/stage_b1/groups.py',ROOT/'scripts/stage_b1/protocol.py',
             *ROOT.glob('B19/data/b19_shape_mix*.npy'),*ROOT.glob('B19/data/b19_two_obj*.npy'),ROOT/'B19/data/sixteen_ray_lags.npy',
             ROOT/'B19/manifest.json',ROOT/'B18/data/gap_right_ratio_pairs.npz',*ROOT.glob('B16/data/gap_right*')]
    hashes={p.relative_to(ROOT).as_posix():sha(p) for p in sources}
    save(P/'registered.json',dict(stage='RSL-v0.2-B1.9b',utc=stamp(),seeds=SEEDS,pilot=31900,limit_s=14400,
        historical=audit,formal_weights_at_seal=len(list(W.glob('*.pt'))),new_test_data_at_seal=False,
        groups=GROUPS,tests=TESTS,alias={'A3':'A1+fixed Op3'},sha256=hashes))
    save(LOG,dict(phase=2,seal=sha(P/'registered.json'),pilot='pilot/summary.json',runs={},failures=[]))
    save(BUD,dict(training_limit_s=14400,threads=4,device='cpu',cpu='i5-11400H 6C/12T',ram_visible_kib=24881092,ram_free_initial_kib=2924420,
                  gpu='RTX 3050 Laptop, 4096 MiB, CPU-only PyTorch',F_free_initial_bytes=53672222720,
                  python=platform.python_version(),pytorch=str(torch.__version__),numpy=np.__version__,scipy=scipy.__version__,
                  pilot_s=prior['wall_s'],charged_s=prior['wall_s'],reason='CPU PyTorch, memory pressure. Sequential CNN only. Wall limit includes validation and scoring.'))
    state(2,'协议已封存，尚无正式检查点。')
def check():
    reg=read(P/'registered.json')
    assert sha(P/'registered.json')==read(LOG)['seal']
    for k,h in reg['sha256'].items():assert sha(ROOT/k)==h,k
def dispatch(kind,seed,group,mode='train',directory=W):
    if kind=='fit':
        p=modelpath(directory,seed,group)
        if mode=='train' and not p.exists():fit_once(directory,seed,group)
        m,cp=load(p);op=cp['op']
        meta=dict(**cp['meta'],file=p.name,sha=sha(p),op_seconds=op['seconds'] if op else 0.,
                  op_params=2 if op else 0,training_sha=cp['training_sha'])
        meta['deploy_params']+=meta['op_params']
        meta['gflops_total']=meta['gflops_proxy']+((2*1024*meta['encoder_macs']+64*cfg['op_steps']*128*64*3)/1e9 if op else 0)
        return [meta]
    if kind in ('scalar','probe'):return evaluate(directory,seed,group,kind=='probe')
    if kind=='feedback':
        if (directory/f'feedback_{seed}.pt').exists():mode='rescore'
        return feedback.run(seed,directory,mode)
    if kind=='bridge':return bridge.run(seed,directory,mode)
    raise KeyError(kind)
def jobs():
    for phase,kind in [(3,'fit'),(3,'scalar'),(4,'probe'),(5,'feedback'),(6,'bridge')]:
        for seed in SEEDS:
            for group in (GROUPS if phase<5 else ['all']):
                yield phase,kind,seed,group,f'{kind}_{seed}_{group}'
def formal():
    check();log=read(LOG);budget=read(BUD)
    W.mkdir(exist_ok=True);R.mkdir(exist_ok=True)
    state(3,'生成隔离测试与校准数据，随后固定训练。')
    if not (P/'data/formal_index.json').exists():
        circles.generate('formal')
        save(P/'data/formal_index.json',{f.name:sha(f) for f in circles.D.iterdir() if f.is_file()})
    for k,h in read(P/'data/formal_index.json').items():assert sha(circles.D/k)==h
    for phase,kind,seed,group,key in jobs():
        path=R/(key+'.json')
        if log['runs'].get(key,{}).get('done'):
            assert sha(path)==log['runs'][key]['sha'];continue
        if budget['charged_s']>=budget['training_limit_s']:
            state(7,'预算耗尽，未完成的比较记 INCONCLUSIVE。');return
        start=time.perf_counter();log['phase']=phase
        rec=log['runs'][key]={'started':stamp(),'done':False}
        state(phase,'进行中 '+key);save(LOG,log);print(stamp(),key,flush=True)
        try:
            rows=dispatch(kind,seed,group)
            save(path,rows)
            rec.update(done=True,sha=sha(path),finished=stamp())
        except BaseException as exc:
            log['failures'].append({'key':key,'time':stamp(),'error':traceback.format_exc()})
            raise
        finally:
            rec.update(seconds=time.perf_counter()-start)
            budget['charged_s']+=rec['seconds'];save(LOG,log);save(BUD,budget)
    log.update(phase=7,training_done=stamp());save(LOG,log);state(7,'正式训练和评分均已完成。')
if __name__=='__main__':
    if sys.argv[1]=='seal':seal()
    elif sys.argv[1]=='run':formal()
    else:raise ValueError(sys.argv)
