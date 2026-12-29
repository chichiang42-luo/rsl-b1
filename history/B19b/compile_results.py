"""Aggregate complete immutable per-run records. Does not run optimizers or score weights."""
import itertools,json,os,shutil
from pathlib import Path
import pandas as pd,numpy as np
from execute import read,sha,save,check,P,W,R,BUD,LOG,SEEDS,TESTS,GROUPS,jobs,circles
from evaluate import STRICT
from adjudicate import adjudicate
from scipy.stats import t
O=P/'results'
def csv(df,path):
    path.parent.mkdir(exist_ok=True,parents=True)
    df.to_csv(path,index=False,encoding='utf-8-sig',lineterminator='\n')
def complete(df,cols,values,metrics):
    actual=list(df[cols].itertuples(index=False,name=None))
    assert len(actual)==len(set(actual)) and set(actual)==set(itertools.product(*values)),cols
    assert np.isfinite(df[metrics].to_numpy(float)).all(),metrics

def truth_check():
    """Post-seal test-design audit only. No change to any scored endpoint."""
    rows=[]
    for key in TESTS:
        t=np.load(P/'data'/f'{key}_meta.npy')[:,0];q=np.load(P/'data'/f'{key}_quad.npz')
        for name in ('add','mul'):
            i,j,k,l=q[name].T
            u,v,z=t[i],t[j],t[k].copy()
            bad=np.zeros(len(z),dtype=bool)
            for step in range(4):
                add=(step%2==0)==(name=='add')
                z=(z+v-u) if add else z*v/u
                bad|=z<=0
                if not step:err=float(np.mean((z-t[l])**2)**.5)
            used=(z>=t.min())&(z<=t.max())
            rows.append(dict(test=key,first=name,n=len(i),unique_quad=len(np.unique(q[name],axis=0)),
                input_floor=err,invalid_truth=int(bad.sum()),invalid_rate=float(bad.mean()),
                rmse_subset=int(used.sum()),invalid_in_rmse_subset=int((used&bad).sum()),
                target_outside_both_bands=int((used&~(((z>=8)&(z<10))|((z>=19)&(z<21)))).sum()) if key in STRICT else None))
    return pd.DataFrame(rows)

def raw_tables():
    check();log=read(LOG)
    assert log['phase']==7 and set(log['runs'])=={q[-1] for q in jobs()}
    parts={k:[] for k in ['fit','scalar','probe','feedback','bridge']}
    for phase,kind,seed,group,key in jobs():
        entry=log['runs'][key];p=R/(key+'.json')
        assert entry['done'] and sha(p)==entry['sha'] and entry['started']>read(P/'registered.json')['utc']
        values=read(p);assert all(v['seed']==seed for v in values)
        parts[kind].extend(values)
    return {k:pd.DataFrame(v) for k,v in parts.items()}
def measure():
    parts=raw_tables()
    meta,ops,probes,co,bridge=parts.values()
    complete(meta,['seed','group'],[SEEDS,GROUPS],['steps','seconds','gflops_total'])
    assert meta.sha.is_unique and meta.init_hash.nunique()==len(SEEDS)
    for _,r in meta.iterrows():assert sha(W/r.file)==r.sha
    for _,g in meta.groupby('seed'):
        assert g.init_hash.nunique()==g.batch_hash.nunique()==g.law_hash.nunique()==1
        assert g.law_hash.notna().sum()==4 and (g.steps==384).all()
    assert ops.support_hash.nunique()==probes.support_hash.nunique()==1 and ops.support_hash[0]==probes.support_hash[0]
    assert np.isfinite(ops.single).all() and not ops.duplicated(['seed','group','test','method']).any()
    for method,groups in [('forward',GROUPS),('Op0',GROUPS),('physical',GROUPS),('Op3',('A3','A0','A2','A6')),('GN5',('A0','A1','A2','A6'))]:
        complete(ops[ops.method==method],['seed','group','test'],[SEEDS,groups,TESTS],
                 ['single']+([] if method=='forward' else ['add','mul','add4','mul4','relation']))
    complete(probes,['seed','group','test'],[SEEDS,GROUPS,TESTS],['single','relation','add','mul','add4','mul4'])
    complete(co,['seed','group'],[SEEDS,['Init','C0','C1','C2','C3','C4','Rand','Weak','Later']],['law_mse','system_mse'])
    assert np.isfinite(co[co.group!='C0'].encoder_mse).all()
    assert co.groupby('seed').batch_sha256.nunique().eq(1).all()
    complete(bridge,['seed','group'],[SEEDS,['SUP','SSL','RSL','ANALYTIC']],['rmse'])
    assert (bridge.status=='ok').all() and bridge.groupby('seed').init_sha.nunique().eq(1).all()
    assert bridge.groupby('seed').order_sha.nunique().eq(1).all()
    assert bridge[bridge.group=='ANALYTIC'].rmse.nunique()==1
    assert read(BUD)['charged_s']<read(BUD)['training_limit_s']
    assert circles.check()['cross_split_duplicates']==0
    for name in ['shape_mix','two_obj']:
        seen=set()
        for s in ['train','val','test']:
            arr=np.load(P.parent/f'B19/data/b19_{name}_{s}.npy')
            h=set(map(circles.digest,arr))
            assert len(h)==len(arr) and not (h&seen)
            seen|=h
    paired,d,main=adjudicate(ops,probes,co,bridge,meta)
    complete(main,['seed','group','test'],[SEEDS,(*GROUPS,'A3'),TESTS],['add','mul','relation'])
    # Independent summation and Holm verification.
    for fam,v in paired.groupby('family'):
        for _,r in v.iterrows():
            p=max(u.p*(v.p>=u.p).sum() for _,u in v.iterrows() if u.p<=r.p)
            assert abs(r.holm-min(p,1))<1e-10 and abs(r['mean']-r.ref-r.difference)<1e-9
    assert np.allclose(main[main.group=='A1']['add'],main[main.group=='A3']['add'],atol=1e-10)
    reference=truth_check()
    for _,r in reference.iterrows():
        tmp=main[main.test==r.test]
        assert (tmp[r['first']+'4_n']==r.rmse_subset).all()
    compact=main[main.test.isin(STRICT)].groupby(['group','run','seed','method'],as_index=False)[['single','add','mul','relation','add4','mul4']].mean()
    compact=compact.merge(meta.assign(run=meta.group+'_'+meta.seed.astype(str)).drop(columns=['group']),on=['run','seed'])
    compact['weights_shared']=compact.group.isin(['A1','A3'])
    compact.loc[compact.group=='A1','deploy_params']-=2
    compact.loc[compact.group=='A1','gflops_total']=compact.loc[compact.group=='A1','gflops_proxy']
    compact.loc[compact.group=='A1',['op_params','op_seconds']]=0
    return dict(minimal_core=compact,training_runs=meta,operation_compatibility=ops,ood_generalization=main,
        encoder_internalization=probes,coevolution_final=co,multiobject_bridge=bridge,paired_stats=paired,
        truth_feasibility=reference),d

def ledger(tables):
    meta=tables['training_runs'];rows=[]
    fields='task seed group trained_images training_gt validation_gt model_selection_gt law_selection_gt calibration_gt probe_gt probe_scalars unique_support_gt test_gt comment'.split()
    test_n=sum(read(P/'data/isolation.json')['splits'][k]['n'] for k in TESTS)
    for r in meta.itertuples():
        rows.append(['circle',r.seed,r.group,r.images,r.gt_train_labels,0,0,0,0 if r.group=='A5' else 256,256,1280,256,test_n,
          '同一支持集按图计，半径与四个外观属性。A5 的标量读出取同批半径。A1 与 A3 同权重。'])
    for r in tables['coevolution_final'].itertuples():
        rows.append(['shapes',r.seed,r.group,r.n_train_images,0,0,0,0,0,r.n_probe,2*r.n_probe,r.n_probe,r.n_eval,
                     '两条射线训练，几何评价每图双轴。C0 只评价留出结构。各组共享支持集。'])
    for r in tables['multiobject_bridge'].itertuples():
        rows.append(['bridge',r.seed,r.group,r.n_train_images,r.n_train_labels,0,0,0,0,r.n_probe_labels,r.n_probe_labels,
                     r.n_probe_labels,r.n_test_labels,'探针距离即物理映射，SUP 支持图在训练图中。解析组无拟合。'])
    rows.extend([['pilot',31900,'circle',1024,0,0,0,0,0,0,0,0,0,'dev 仅结构检查，未取真值。'],
        ['pilot',31900,'shapes',1536,0,384,0,0,0,512,1024,512,0,'val 在先导测量两轴，不用于选型。'],
        ['design',0,'split',0,0,0,0,0,0,0,0,0,0,'分区读取 12,048 个历史半径。全部生成属性、真值四元组另见 data/，此行为构造用途。']])
    return pd.DataFrame(rows,columns=fields)
def compile_all(check_only=False):
    tables,d=measure();tables['label_ledger']=ledger(tables)
    for k,v in tables.items():
        f=O/(k+'.csv')
        if check_only:
            assert v.to_csv(index=False,lineterminator='\n').encode('utf-8-sig')==f.read_bytes(),k
        else:csv(v,f)
    if check_only:assert d==read(O/'verdicts.json')
    else:
        save(O/'verdicts.json',d)
        src=W/f'A1_{SEEDS[0]}.pt'
        shutil.copyfile(src,P/'minimal_core/candidate.pt')
        np.save(P/'minimal_core/demo.npy',np.load(P/'data/dev.npy')[:3])
        assert sha(src)==sha(P/'minimal_core/candidate.pt')
    print('Aggregate and numerical consistency OK.',d,flush=True)
    return tables,d
if __name__=='__main__':compile_all()
