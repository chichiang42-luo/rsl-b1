"""Frozen ViT evaluation reusing stage-two metrics and stored controlled scan images."""
from scripts.eval_runtime import configure
configure()
import argparse
import hashlib
from pathlib import Path
import numpy as np
import torch
from scipy.spatial.distance import pdist,squareform
from models.factory import build_encoder
from scripts.eval_io import images,indices,write_json,read_json,store_embeddings,load_embeddings,SPLITS
from scripts.evaluate_rsl import extract
from scripts.evaluate_stage2 import variables,FACTORS
from scripts.stage2_metrics import evaluate_arrays
from scripts.stage2_scan import analyze_scan

def evaluate(run):
    cfg=read_json(run/'config.json'); status=read_json(run/'status.json')
    expected=0 if cfg['group']=='A' else cfg['epochs']
    if status['status']!='finished' or status['epoch']!=expected: raise ValueError('Unfinished model')
    checkpoint=run/'checkpoints/final.pt'; digest=hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    target=run/'evaluation'
    if (target/'metrics.json').exists():
        if read_json(target/'metrics.json')['checkpoint_sha256']!=digest: raise ValueError('Checkpoint changed')
        return
    torch.set_num_threads(2)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    m=build_encoder(cfg).to(device).eval().requires_grad_(False)
    m.load_state_dict(torch.load(checkpoint,map_location=device,weights_only=True)['model'])
    root=Path(cfg['data_root']); ds=root.name; names=FACTORS[ds]
    cached=(Path('outputs/rsl_v01/formal/baselines/pixels/eval/final/embeddings') if ds=='circles_v1'
            else Path('outputs/rsl_stage2')/ds/'evaluation/baselines/pixels/eval/final/embeddings')
    if (cached/'test_files.json').exists():
        cached_x,cached_files=load_embeddings(cached)
        full={s:(cached_x[s],cached_files[s]) for s in SPLITS}
    else:
        full={s:images(root,s) for s in SPLITS}
    full_files={s:v[1] for s,v in full.items()}
    truth=variables(root,full_files,names)
    counts={'train':512,'val':128,'test':128} if cfg['phase']=='smoke' else {}
    ix={s:indices(len(v[0]),counts.get(s)) for s,v in full.items()}
    x={s:v[0][ix[s]] for s,v in full.items()}; files={s:[v[1][i] for i in ix[s]] for s,v in full.items()}
    y={s:v[ix[s]] for s,v in truth.items()}
    z={s:extract(m,v,device) for s,v in x.items()}
    sample=indices(len(x['test']),384)
    px={f'L{p}':squareform(pdist(x['test'][sample],metric)) for p,metric in ((1,'cityblock'),(2,'euclidean'))}
    interior=(y['test'][:,0]>=13)&(y['test'][:,0]<=17) if ds=='circles_radius_holdout' else None
    metrics,arrays=evaluate_arrays(z,y,names,sample,px,interior)
    store_embeddings(target/'embeddings',z,files)
    np.savez_compressed(target/'plot_data.npz',**arrays)
    scan=Path('outputs/rsl_stage2')/ds/'scans/inputs'
    design=read_json(scan/'design.json')
    pixels=np.load(scan/'images.npz')['pixels'].reshape(-1,4096).astype(np.float32)/255.
    analyze_scan(target/'scans',extract(m,pixels,device),design)
    from scripts.analyze_vit_attention import analyze
    analyze(m,x['test'][:4],target/'attention',device)
    metrics.update(dataset=ds,phase=cfg['phase'],group=cfg['group_id'],seed=cfg['seed'],
                   checkpoint_sha256=digest,relation_points=len(sample),relation_pairs=len(sample)*(len(sample)-1)//2,
                   protocol='Unmodified stage2_metrics.evaluate_arrays; indices seed 20261124; train-fitted PCA/probes',
                   pending=['unscaled supplementary probes','matched holdout full-support comparison','layerwise probes and local dimension'])
    write_json(target/'metrics.json',metrics)
    print('Evaluated',run,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--run',type=Path,required=True)
    evaluate(p.parse_args().run)
