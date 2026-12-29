"""Collect actual completed endpoints; smoke results never enter formal comparisons."""
import csv
import hashlib
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scripts.eval_io import read_json,write_json

OUT=Path('outputs/rsl_vit_v01')

def main():
    rows=[]; comparisons=[]; inventory=[]
    for path in sorted(OUT.glob('*/formal/*/seed_*/status.json'))+sorted(OUT.glob('*/smoke/*/seed_*/status.json')):
        run=path.parent; cfg=read_json(run/'config.json'); state=read_json(path)
        inventory.append(dict(run=str(run),**state))
        f=run/'evaluation/metrics.json'
        if not f.exists(): continue
        m=read_json(f); env=read_json(run/'environment.json')
        logs=[__import__('json').loads(s) for s in (run/'logs.jsonl').read_text().splitlines()]
        seconds=sum(r['seconds'] for r in logs if r['epoch']>0)
        row=dict(dataset=m['dataset'],phase=m['phase'],group=m['group'],seed=m['seed'],epoch=state['epoch'],
                 params=env['params'],L1_mse=m['relation']['L1']['normalized_mse'],L2_mse=m['relation']['L2']['normalized_mse'],
                 effective_rank=m['structure']['effective_rank'],pc1_ratio=m['structure']['pc1_ratio'],
                 seconds=seconds,images_per_second=cfg['train_count']*state['epoch']/seconds if seconds else None,
                 peak_mib=max(r['memory_mib'] or 0 for r in logs))
        rows.append(row)
        if m['phase']=='formal':
            cnn=Path('outputs/rsl_stage2')/m['dataset']/'evaluation'/('E1' if m['group']=='E01' else m['group'])/f"seed_{m['seed']}"/'metrics.json'
            if cnn.exists():
                cm=read_json(cnn)
                old_arrays=np.load(cnn.parent/'plot_data.npz')
                new_arrays=np.load(run/'evaluation/plot_data.npz')
                if not np.array_equal(old_arrays['relation_indices'],new_arrays['relation_indices']):
                    raise ValueError('CNN/ViT evaluation subset differs')
                old_files=read_json(Path(cm['embedding_source'])/'test_files.json')
                if old_files!=read_json(run/'evaluation/embeddings/test_files.json'):
                    raise ValueError('CNN/ViT evaluation images differ')
                old_arrays.close();new_arrays.close()
                comparisons.append(dict(**row,cnn_L2_mse=cm['relation']['L2']['normalized_mse'],
                    cnn_rank=cm['structure']['effective_rank'],cnn_source=str(cnn),cnn_sha256=hashlib.sha256(cnn.read_bytes()).hexdigest()))
    target=OUT/'metrics';target.mkdir(parents=True,exist_ok=True)
    for name,values in [('results',rows),('cnn_vit',comparisons)]:
        if values:
            with (target/f'{name}.csv').open('w',newline='',encoding='utf-8-sig') as f:
                w=csv.DictWriter(f,fieldnames=list(values[0]));w.writeheader();w.writerows(values)
    write_json(target/'summary.json',dict(status='partial',expected_formal_endpoints=96,
        evaluated_formal=sum(r['phase']=='formal' for r in rows),evaluated_smoke=sum(r['phase']=='smoke' for r in rows),
        inventory=inventory,results=rows,comparisons=comparisons,
        pending=(['Complete 96 formal endpoints'] if sum(r['phase']=='formal' for r in rows)<96 else [])+['unscaled probes for both CNN and ViT','layerwise structure and probes',
                 'matched heldout evaluation including duplicate exclusion','full 15-figure suite and multi-seed inference'],
        compute=dict(vit_parameters=826624,cnn_parameters=1105024,
            vit_forward_macs=64*64*128+4*(4*65*128*128+2*65*65*128+2*65*128*512)+128*128,
            method='Analytic dense linear + QK/AV matrix multiplication count per image; FLOPs approximately 2*MACs',
            exclusions='bias, softmax, GELU, normalization, loss, backward, optimizer; not measured hardware FLOPs')))
    figs=OUT/'figures';figs.mkdir(exist_ok=True)
    for phase in ('smoke','formal'):
        selected=[r for r in rows if r['phase']==phase]
        if not selected: continue
        fig,ax=plt.subplots(figsize=(9,5))
        for r in selected:
            ax.scatter(r['effective_rank'],r['L2_mse'])
            ax.annotate(r['dataset'].replace('circles_','')+':'+r['group'],(r['effective_rank'],r['L2_mse']),fontsize=6)
        ax.set(xlabel='Effective rank (not intrinsic dimension)',ylabel='L2 normalized distance MSE',title=phase)
        fig.tight_layout();fig.savefig(figs/f'{phase}_tradeoff.png',dpi=160);plt.close(fig)
    print('Collected',len(rows),'evaluated endpoints')

if __name__=='__main__': main()
