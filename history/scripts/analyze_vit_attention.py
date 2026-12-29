"""Auxiliary attention diagnostics, not causal explanation."""
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scripts.eval_io import write_json

def analyze(model,x,directory,device):
    directory.mkdir(parents=True,exist_ok=True)
    t=torch.from_numpy(x.copy()).reshape(-1,1,64,64).to(device)
    with torch.no_grad():
        normal=model(t); z,layers,weights=model.diagnose(t)
    delta=float((normal-z).abs().max())
    torch.testing.assert_close(normal,z,atol=2e-6,rtol=2e-5)
    arrays={k:v.cpu().numpy() for k,v in layers.items()}
    arrays.update({f'attention_{i+1}':w.cpu().numpy() for i,w in enumerate(weights)})
    arrays.update(images=x,output=z.cpu().numpy())
    np.savez_compressed(directory/'raw.npz',**arrays)
    fig,axes=plt.subplots(len(weights),4,figsize=(9,8))
    for i,w in enumerate(weights):
        for h in range(4):
            axes[i,h].imshow(x[0].reshape(64,64),cmap='gray',vmin=0,vmax=1)
            axes[i,h].imshow(w[0,h,0,1:].cpu().numpy().reshape(8,8),extent=(-.5,63.5,63.5,-.5),alpha=.65,cmap='magma')
            axes[i,h].set_title(f'Layer {i+1} head {h+1}'); axes[i,h].axis('off')
    fig.tight_layout(); fig.savefig(directory/'cls_attention.png',dpi=150); plt.close(fig)
    write_json(directory/'diagnostic.json',dict(max_output_difference=delta,n_images=len(x),
               caveat='Per-panel color scale. Attention is not a causal explanation. Raw files include all patch queries.'))
