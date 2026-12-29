"""Sequential label-free staged search. Every phase is resumable; metadata is absent.

The full matrix is NOT launched at once: first F2 two betas, then validation-
shortlisted controls, then locked hyperparameters on encoder seeds43/44.
"""
from scripts.eval_runtime import configure
configure()
import argparse
import json
import traceback
from pathlib import Path
import numpy as np
from scripts.eval_io import write_json
from scripts.train_rsl_v02_structure import train,select_models,evaluate_test,fingerprint
from scripts.rsl_v02_baselines import train as baseline_train,evaluate_test as baseline_test
from scripts.rsl_v02_relation import train_relation
R=Path('outputs/rsl_v02/stage_a')
DATASETS=('circles_v1','circles_v2_position','circles_v3_position_radius','circles_radius_holdout')
KS=(1,2,3,4,8)

def source_cache(ds,arch,group,seed=42):
    if arch=='pixel_pca':
        return Path('outputs/rsl_v01/formal/baselines/pca_128/eval/final/embeddings') if ds=='circles_v1' else Path(f'outputs/rsl_stage2/{ds}/evaluation/baselines/pca_128/embeddings')
    if arch=='vit': return Path(f'outputs/rsl_vit_v01/{ds}/formal/{group}/seed_{seed}/evaluation/embeddings')
    if ds=='circles_v1':return Path(f'outputs/rsl_v01/formal/{group}/seed_{seed}/eval/final/embeddings')
    return Path(f'outputs/rsl_stage2/{ds}/evaluation/{group}/seed_{seed}/embeddings')

def sources():
    # B/D01 first; random model and train-PCA pixel controls added without labels.
    for ds in DATASETS:
        for group in ('B','D01','A'):
            for arch in ('cnn','vit'):yield dict(dataset=ds,architecture=arch,group=group,key=f'{ds}_{arch}_{group}')
        yield dict(dataset=ds,architecture='pixel_pca',group='pixel_pca',key=f'{ds}_pixel_pca')

def execute(source,k,beta=0.,family='F2',encoder='mlp',equal_weights=False,seed=42,phase='screen',method='explicit',relation=False):
    if phase=='screen' and method=='explicit' and source['dataset']=='circles_v1' and source['architecture'] in ('cnn','vit') and source['group'] in ('B','D01'):
        run_name=f"{source['architecture']}_{source['group']}_k{k}_F2_beta{beta:g}_seed42"
        prior=R/'visual_pilot_v3'/run_name/'metrics.json'
        if prior.exists():
            r=json.loads(prior.read_text(encoding='utf-8'))
            required=('identity.json','formula.json','coefficients.npy','latent_encoder.pt','normalization.json','pruning_history.json','last.pt')
            if not all((prior.parent/n).is_file() for n in required):raise ValueError('incomplete reusable pilot artifacts')
            identity=json.loads((prior.parent/'identity.json').read_text(encoding='utf-8'))
            cache=source_cache(source['dataset'],source['architecture'],source['group'],seed)
            if any(identity[key+'_hash']!=fingerprint(np.load(cache/(key+'.npy'),allow_pickle=False)) for key in ('train','val')):raise ValueError('pilot cache identity mismatch')
            if any(r['config'].get(key)!=value for key,value in dict(k=k,beta=beta,family=family,encoder=encoder,seed=seed,postprocess_version=3).items()):raise ValueError('pilot config mismatch')
            r.update(id=prior.parent.relative_to(R).as_posix(),source_key=source['key'],method='explicit');return r
    cache=source_cache(source['dataset'],source['architecture'],source['group'],seed)
    cfg=dict(dataset=source['dataset'],architecture=source['architecture'],group=source['group'],source=source['key'],cache=str(cache),k=k,beta=beta,family=family,encoder=encoder,equal_weights=equal_weights,seed=seed,epochs=200,device='cpu',postprocess_version=3)
    suffix=f'{method}_k{k}_{family}_beta{beta:g}_{encoder}_equal{int(equal_weights)}_seed{seed}'+('_relation' if relation else '')
    directory=R/phase/source['key']/suffix
    if relation:cfg.update(relation_alpha=.1,relation_p=2)
    print('RUN',directory,flush=True)
    try:
        tr=np.load(cache/'train.npy',allow_pickle=False); va=np.load(cache/'val.npy',allow_pickle=False)
        if method!='explicit':
            cfg['method']=method;cfg['match_family']=family
            r=baseline_train(tr,va,directory,cfg)
        elif relation:r=train_relation(tr,va,directory,cfg,cache,Path('data')/source['dataset'])
        else:r=train(tr,va,directory,cfg)
        # Globally unique row IDs; saved model directory IDs remain unchanged.
        r=dict(r,id=directory.relative_to(R).as_posix(),source_key=source['key'],method=method)
        print('DONE',r['id'],r['val']['residual'],flush=True)
        return r
    except Exception as e:
        directory.mkdir(parents=True,exist_ok=True)
        write_json(directory/'failure.json',dict(config=cfg,error=str(e),traceback=traceback.format_exc(),test_used=False))
        print('FAILED',directory,str(e),flush=True)
        return None

def collect(phase):
    rows=[]
    if phase=='screen':
        for p in (R/'visual_pilot_v3').glob('*/metrics.json'):
            r=json.loads(p.read_text(encoding='utf-8'));source='circles_v1_'+r['config']['source'];r.update(id=p.parent.relative_to(R).as_posix(),source_key=source,method='explicit');rows.append(r)
    for p in (R/phase).glob('*/*/metrics.json'):
        failure=p.parent/'failure.json'
        if failure.exists() and failure.stat().st_mtime>p.stat().st_mtime:continue
        r=json.loads(p.read_text(encoding='utf-8'));r.update(id=p.parent.relative_to(R).as_posix(),source_key=p.parent.parent.name,method=r['config'].get('method','explicit'));rows.append(r)
    return rows

def persist(phase,rows):
    write_json(R/f'{phase}_metrics.json',rows)
    selected={}
    for source in sorted(set(r['source_key'] for r in rows)):
        selected[source]={}
        # Different complexity proxies never compete in one Pareto ranking.
        for method in sorted(set(r['method'] for r in rows if r['source_key']==source)):
            candidates=[r for r in rows if r['source_key']==source and r['method']==method]
            selected[source][method]=select_models(candidates)
    write_json(R/f'{phase}_selection_seal.json',dict(selected=selected,test_used=False,metadata_used=False,protocol='PLAN.md and EXPANSION_PROTOCOL.md'))
    return selected

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--phase',choices=['screen','controls','replicate','test'],required=True);parser.add_argument('--source',action='append');parser.add_argument('--worker',action='store_true',help='compute source only; parent publishes global state');args=parser.parse_args()
    if not json.loads((R/'synthetic_gate.json').read_text(encoding='utf-8'))['passed']:raise RuntimeError('synthetic gate failed')
    if not (R/'visual_pilot_v3_gate.json').exists():raise RuntimeError('finish visual pilot before expansion')
    if not json.loads((R/'visual_pilot_v3_gate.json').read_text(encoding='utf-8'))['passed']:raise RuntimeError('visual pilot contains severe collapse/nonfinite outputs; expansion stopped')
    selected_sources=[s for s in sources() if not args.source or s['key'] in args.source]
    if args.phase=='screen':
        for s in selected_sources:
            for k in KS:
                for beta in (0.,.001):execute(s,k,beta,phase='screen')
                for method in ('pca_linear','pca_polynomial','mlp_ae'):execute(s,k,phase='screen',method=method)
            if not args.worker:persist('screen',collect('screen'))
    elif args.phase=='controls':
        initial=collect('screen')
        for s in selected_sources:
            candidates=[r for r in initial if r['source_key']==s['key'] and r['method']=='explicit']
            all_source=[r for r in initial if r['source_key']==s['key']]
            attempts={(r['method'],r['config']['k'],r['config'].get('beta',0.)) for r in all_source}
            failed=[]
            for p in (R/'screen'/s['key']).glob('*/failure.json'):
                f=json.loads(p.read_text(encoding='utf-8'));c=f['config'];attempts.add((c.get('method','explicit'),c['k'],c.get('beta',0.)));failed.append(str(p))
            required={('explicit',k,b) for k in KS for b in (0.,.001)}|{(method,k,0.) for k in KS for method in ('pca_linear','pca_polynomial','mlp_ae')}
            if not required<=attempts or not candidates:raise RuntimeError('screen source incomplete or no valid explicit candidate: '+s['key'])
            picked=set(v for v in select_models(candidates).values() if v)
            shortlist=[r for r in candidates if r['id'] in picked]
            if not shortlist:
                # Fit-only diagnostic continuation, not a fabricated feasible solution.
                shortlist=[min(candidates,key=lambda r:r['val']['residual'])]
            dims=sorted(set(r['config']['k'] for r in shortlist))
            write_json(R/'controls'/s['key']/'screening_decision.json',dict(shortlisted_ids=[r['id'] for r in shortlist],dims=dims,failed_attempts=failed,rule='union of validation budget selections; if none, best validation residual for diagnostic controls only',test_used=False,metadata_used=False))
            for k in dims:
                for family in ('F1','F3'):execute(s,k,.001,family=family,phase='controls')
                for beta in (1e-5,1e-4,1e-2):execute(s,k,beta,phase='controls')
                execute(s,k,.001,encoder='linear',phase='controls')
                execute(s,k,.001,equal_weights=True,phase='controls')
            # Separate supplemental relation lane, never mixed with fit-only selections.
            chosen=min(shortlist,key=lambda r:(r['used_variables'],r['complexity'],r['total_params']))['config']
            if s['architecture']!='pixel_pca':execute(s,chosen['k'],chosen['beta'],phase='relation',relation=True)
            if not args.worker:persist('controls',initial+collect('controls'))
        if not args.worker:persist('relation',collect('relation'))
    elif args.phase=='replicate':
        rows=collect('screen')+collect('controls');selection=json.loads((R/'controls_selection_seal.json').read_text(encoding='utf-8'))['selected']
        for s in selected_sources:
            for method,choices in selection.get(s['key'],{}).items():
                for model_id in sorted(set(x for x in choices.values() if x)):
                    c=next(r for r in rows if r['id']==model_id)['config']
                    for seed in (43,44):execute(s,c['k'],c.get('beta',0.),c.get('family','F2'),c.get('encoder','mlp'),c.get('equal_weights',False),seed,phase='replicate',method=method)
            if not args.worker:write_json(R/'replicate_metrics.json',collect('replicate'))
    else:
        # This phase is run only after all screening/controls/replicates are complete.
        from scripts.finalize_rsl_v02_stage_a import audit_completion
        completion=audit_completion(R)
        if not completion['complete']: raise RuntimeError('test prohibited before all selections and replications finish: '+str(completion['pending']))
        rows=collect('screen')+collect('controls');sel=json.loads((R/'controls_selection_seal.json').read_text(encoding='utf-8'))['selected']
        picked={v for methods in sel.values() for choices in methods.values() for v in choices.values() if v}
        for r in rows+collect('replicate')+collect('relation'):
            if args.source and r['source_key'] not in args.source: continue
            if r['id'] not in picked and not r['id'].startswith(('replicate/','relation/')):continue
            dest=Path(r['path'])/'postfreeze_test.json'
            if dest.exists():continue
            arr=np.load(Path(r['config']['cache'])/'test.npy')
            score=(evaluate_test if r['method']=='explicit' else baseline_test)(r['path'],arr);write_json(dest,score)

if __name__=='__main__':main()
