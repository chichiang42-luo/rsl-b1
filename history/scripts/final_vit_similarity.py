"""Train-fitted cross-architecture alignment and shared-scale supplemental probes."""
from scripts.eval_runtime import configure
configure()
import csv
import hashlib
from pathlib import Path
import numpy as np
from scipy.linalg import solve
from scipy.spatial.distance import pdist
from scripts.eval_io import read_json,write_json,load_embeddings,indices,SPLITS
from scripts.stage2_metrics import errors,make_inputs,CUTS
from scripts.analyze_structure import relation_metrics
from scripts.run_vit_experiments import DATASETS,GROUPS

OUT=Path('outputs/rsl_vit_v01/final/similarity')

def linear_cka(x,y):
    x=np.asarray(x,dtype=np.float64); y=np.asarray(y,dtype=np.float64)
    x=x-x.mean(0); y=y-y.mean(0)
    denominator=np.linalg.norm(x.T@x)*np.linalg.norm(y.T@y)
    return float(np.linalg.norm(x.T@y)**2/denominator) if denominator>0 else None

def align_spaces(a,b):
    ma=a['train'].mean(0); mb=b['train'].mean(0)
    sa=float(np.sqrt(np.var(a['train'],axis=0,ddof=1).sum())) or 1.
    sb=float(np.sqrt(np.var(b['train'],axis=0,ddof=1).sum())) or 1.
    an={s:(x-ma)/sa for s,x in a.items()}; bn={s:(x-mb)/sb for s,x in b.items()}
    u,_,vt=np.linalg.svd(an['train'].T@bn['train'],full_matrices=False); q=u@vt
    result={}
    for s in SPLITS:
        den=float(np.square(bn[s]).sum())
        result[s]=dict(before=float(np.square(an[s]-bn[s]).sum()/den) if den else None,
            after=float(np.square(an[s]@q-bn[s]).sum()/den) if den else None,
            linear_cka=linear_cka(a[s],b[s]))
    return result,dict(mean_a=ma,mean_b=mb,scale_a=sa,scale_b=sb,rotation=q)

def unit_trace_probes(scores,d,y,names,interior=None):
    center=scores['train'].mean(0)
    scale=float(np.sqrt(np.var(scores['train'],axis=0,ddof=1).sum())) or 1.
    features={s:(a[:,:d]-center[:d])/scale for s,a in scores.items()}
    target=y['train']-y['train'].mean(0); w,b=make_inputs(d)
    arrays=dict(scale=np.array(scale),center=center); result={}
    for kind in ('linear','nonlinear'):
        design=features if kind=='linear' else {s:np.column_stack((v,np.tanh(v@w+b))) for s,v in features.items()}
        mean=design['train'].mean(0); x=design['train']-mean
        if kind=='linear': coef=np.linalg.lstsq(x,target,rcond=1e-8)[0]
        else:
            gram=x.T@x; gram.flat[::len(gram)+1]+=len(x)*1e-6
            coef=solve(gram,x.T@target,assume_a='pos')
        bias=y['train'].mean(0)-mean@coef
        result[kind]={s:errors(y[s],v@coef+bias,names) for s,v in design.items()}
        if interior is not None:
            result[kind]['interior']=errors(y['test'][interior],(design['test']@coef+bias)[interior],names)
        arrays[kind+'_weights']=coef; arrays[kind+'_bias']=bias
        arrays[kind+'_test_predictions']=design['test']@coef+bias
    return result,arrays

def main():
    OUT.mkdir(parents=True,exist_ok=True); rows=[]; probe_rows=[]; records=[]
    for ds in DATASETS:
      for group in GROUPS:
       for seed in (42,43,44):
        dest=OUT/ds/group/f'seed_{seed}'
        done=dest/'metrics.json'
        if done.exists():
            result=read_json(done)
        else:
            cp=Path('outputs/rsl_stage2')/ds/'evaluation'/('E1' if group=='E01' else group)/f'seed_{seed}'
            vp=Path('outputs/rsl_vit_v01')/ds/'formal'/group/f'seed_{seed}'/'evaluation'
            cm=read_json(cp/'metrics.json'); vm=read_json(vp/'metrics.json')
            a,af=load_embeddings(Path(cm['embedding_source'])); b,bf=load_embeddings(vp/'embeddings')
            assert af==bf
            a={s:v.astype(np.float64) for s,v in a.items()}; b={s:v.astype(np.float64) for s,v in b.items()}
            ca=np.load(cp/'plot_data.npz'); va=np.load(vp/'plot_data.npz')
            assert np.array_equal(ca['relation_indices'],va['relation_indices'])
            sample=ca['relation_indices']; y={s:ca['variables_'+s] for s in SPLITS}; names=ca['variable_names'].tolist()
            pcs={}
            for label,z,p in [('cnn',a,ca),('vit',b,va)]:
                pcs[label]={s:(x-p['pca_center'])@p['pca_axes'] for s,x in z.items()}
            cscan=np.load(Path('outputs/rsl_stage2')/ds/'scans'/('E1' if group=='E01' else group)/f'seed_{seed}'/'trajectory.npz')
            vscan=np.load(vp/'scans/trajectory.npz'); assert np.array_equal(cscan['params'],vscan['params'])
            dest.mkdir(parents=True,exist_ok=True); arrays={}; similarity={}
            for cut in ('full',1,2,3,4,8,16):
                aa=a if cut=='full' else {s:z[:,:cut] for s,z in pcs['cnn'].items()}
                bb=b if cut=='full' else {s:z[:,:cut] for s,z in pcs['vit'].items()}
                alignment,t=align_spaces(aa,bb)
                relation=relation_metrics(pdist(aa['test'][sample]),pdist(bb['test'][sample]))
                az=cscan['z'].astype(float); bz=vscan['z'].astype(float)
                if cut!='full':
                    az=((az-ca['pca_center'])@ca['pca_axes'])[:,:cut]
                    bz=((bz-va['pca_center'])@va['pca_axes'])[:,:cut]
                az=(az-t['mean_a'])/t['scale_a']; bz=(bz-t['mean_b'])/t['scale_b']
                aligned=az@t['rotation']
                scan=dict(linear_cka=linear_cka(az,bz),aligned_error=float(np.square(aligned-bz).sum()/np.square(bz).sum()))
                # Same physical lines, sampled without introducing new scan images.
                design=read_json(Path('outputs/rsl_stage2')/ds/'scans/inputs/design.json')
                scan['trajectories']=[]
                for line in design['lines']:
                    ix=line['indices']; r=relation_metrics(pdist(az[ix]),pdist(bz[ix]))
                    scan['trajectories'].append(dict(variable=line['variable'],background=line['background'],
                        pearson=r['pearson'],spearman=r['spearman'],linear_cka=linear_cka(az[ix],bz[ix])))
                similarity[str(cut)]=dict(alignment=alignment,distance=relation,scan=scan)
                for k,v in t.items():arrays[f'{cut}_{k}']=np.asarray(v)
                arrays[f'{cut}_cnn_scan_aligned']=aligned;arrays[f'{cut}_vit_scan']=bz
            interior=va['interior_test_mask'] if 'interior_test_mask' in va else None
            probes={}
            for label in ('cnn','vit'):
                probes[label]={}
                for cut in CUTS:
                    values,raw=unit_trace_probes(pcs[label],cut,y,names,interior)
                    probes[label][str(cut)]=values
                    for k,v in raw.items():arrays[f'{label}_probe_{cut}_{k}']=v
            np.savez_compressed(dest/'transforms_probes_scans.npz',**arrays)
            result=dict(dataset=ds,group=group,seed=seed,similarity=similarity,unit_trace_probes=probes,
                checkpoint_hashes=dict(cnn=cm['checkpoint_sha256'],vit=vm['checkpoint_sha256']),
                protocol=dict(procrustes='Separate training means and scalar sqrt covariance traces per cut; minimize ||XQ-Y||F; orthogonal rotation/reflection; train-only fit; before error coordinate-dependent',
                    error='sum squared error / sum squared normalized target; target ViT; by split',
                    cka='centered linear CKA ||X^T Y||F^2/(||X^T X||F ||Y^T Y||F)',
                    probe='Full 128-PC training unit trace shared scalar before truncation; no per-coordinate scaling. Same OLS cutoff1e-8 / tanh128 seed34194 ridge1e-6 per row',
                    pairs=73536,samples=384,pc_axes='Existing train-fitted axes; full means original128-dimensional embeddings'))
            write_json(done,result); print('Completed similarity/probes',ds,group,seed,flush=True)
        records.append(str(done))
        for cut,r in result['similarity'].items():
            rows.append(dict(dataset=ds,group=group,seed=seed,cut=cut,cka=r['alignment']['test']['linear_cka'],
                aligned_error=r['alignment']['test']['after'],before_error=r['alignment']['test']['before'],
                distance_pearson=r['distance']['pearson'],distance_spearman=r['distance']['spearman'],
                knn10=r['distance']['knn_retention']['10'],scan_cka=r['scan']['linear_cka'],scan_error=r['scan']['aligned_error']))
        for model,bycut in result['unit_trace_probes'].items():
          for cut,bykind in bycut.items():
           for kind,bysplit in bykind.items():
            for split,byvar in bysplit.items():
             for variable,values in byvar.items():probe_rows.append(dict(dataset=ds,group=group,seed=seed,model=model,cut=cut,kind=kind,split=split,variable=variable,**values))
    for name,values in [('similarity',rows),('unit_trace_probes',probe_rows)]:
        with (OUT/f'{name}.csv').open('w',newline='',encoding='utf-8-sig') as f:
            writer=csv.DictWriter(f,fieldnames=list(values[0]));writer.writeheader();writer.writerows(values)
    write_json(OUT/'summary.json',dict(completed=len(records),records=records,similarity=rows,
        probe_csv=str(OUT/'unit_trace_probes.csv'),note='Three seeds are paired; similarity of geometry is not discovery of explicit mathematical formulas.'))

if __name__=='__main__':main()
