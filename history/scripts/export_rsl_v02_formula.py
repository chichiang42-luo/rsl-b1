"""Export complete formulas; NumPy evaluator deliberately independent of Torch basis."""
import json
from pathlib import Path
import numpy as np
import torch
from scripts.eval_io import write_json

def export_formula(directory,h,basis,a,norm,config,history):
    directory=Path(directory); directory.mkdir(parents=True,exist_ok=True)
    coef=a.detach().cpu().numpy(); np.save(directory/'coefficients.npy',coef)
    torch.save(h.state_dict(),directory/'latent_encoder.pt')
    write_json(directory/'normalization.json',norm.as_dict())
    formula=dict(version=1,output_space='train-centered global-trace normalized representation',latent=dict(kind=h.kind,input_dim=h.d,k=h.k,architecture='Linear(d,128),GELU,Linear(128,64),GELU,Linear(64,k),Tanh' if h.kind=='mlp' else 'Linear(d,k)',weights='latent_encoder.pt'),terms=basis.terms,basis_scales=[1.]*len(basis.terms),coefficient_file='coefficients.npy',config=config)
    write_json(directory/'formula.json',formula); write_json(directory/'pruning_history.json',history)
    (directory/'formula_readable.txt').write_text('z_norm=(z-train_mean)/sqrt(train_covariance_trace+1e-12)\nu=h(z_norm); h weights: latent_encoder.pt\ng_norm(u) = '+' + '.join(f'A[{i},:]*({t["name"]})' for i,t in enumerate(basis.terms))+'\ng_raw(u)=g_norm(u)*scale+train_mean\nAll basis scales = 1. Coefficient vectors: coefficients.npy.\n',encoding='utf-8')

def evaluate_terms(terms,u,scales=None):
    u=np.asarray(u,dtype=np.float64); columns=[]
    for t,s in zip(terms,scales if scales is not None else [1.]*len(terms)):
        op=t['op']; ids=t['vars']
        if op=='constant': v=np.ones(len(u))
        elif op=='power': v=u[:,ids[0]]**t['degree']
        elif op=='product': v=u[:,ids[0]]**t['powers'][0]*u[:,ids[1]]**t['powers'][1]
        elif op=='sin': v=np.sin(t['freq']*np.pi*u[:,ids[0]])
        elif op=='cos': v=np.cos(t['freq']*np.pi*u[:,ids[0]])
        else: raise ValueError(op)
        columns.append(v/s)
    return np.column_stack(columns)

def evaluate_formula(directory,u,raw=False):
    directory=Path(directory); f=json.loads((directory/'formula.json').read_text(encoding='utf-8'))
    z=evaluate_terms(f['terms'],u,f['basis_scales'])@np.load(directory/f['coefficient_file'])
    if raw:
        n=json.loads((directory/'normalization.json').read_text(encoding='utf-8')); z=z*n['scale']+n['mean']
    return z
