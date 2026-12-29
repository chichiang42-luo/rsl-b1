"""Train-only baselines for frozen representations, with separate test inference.

Run as ``python -m scripts.rsl_v02_baselines train --help``. PCA uses
train max-absolute score scaling, without clipping extrapolated coordinates.
The AE decoder width minimizes absolute parameter-count mismatch to the
specified explicit basis coefficient budget; its complexity is a parameter
proxy, not a count of mathematical operations or retained basis functions.
"""
from scripts.eval_runtime import configure
configure()
import argparse
import copy
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from models.rsl_v02_basis import Basis
from models.rsl_v02_latent import LatentEncoder
from scripts.train_rsl_v02_structure import Normalizer, fingerprint
from scripts.evaluate_rsl_v02_structure import metrics
from scripts.eval_io import write_json

K_VALUES = (1, 2, 3, 4, 8)
METHODS = ('pca_linear', 'pca_polynomial', 'mlp_ae')


def matched_width(d, k, budget):
    """Nearest feasible one-hidden-layer decoder; ties favor smaller width."""
    ideal = (budget-d)/(k+d+1)
    candidates = {max(1, int(np.floor(ideal))), max(1, int(np.ceil(ideal)))}
    return min(candidates, key=lambda w:(abs(w*(k+d+1)+d-budget), w))


def _decoder(d, k, width):
    return nn.Sequential(nn.Linear(k,width), nn.GELU(), nn.Linear(width,d))


def _arrays(train_array, val_array, k):
    x, v = np.asarray(train_array), np.asarray(val_array)
    if (x.ndim != 2 or v.ndim != 2 or x.shape[1] != v.shape[1]
            or min(len(x),len(v)) < 21 or not np.isfinite(x).all()
            or not np.isfinite(v).all() or k > min(x.shape)):
        raise ValueError('finite matching arrays with >=21 rows and sufficient PCA dimensions required')
    return x,v


def _basis(u, k, family):
    with torch.no_grad():
        return Basis(k,family)(torch.tensor(u,dtype=torch.float64)).numpy()


def train(train_array, val_array, directory, config):
    """Fit train only, select AE epoch on val; no test or metadata argument.

    Config: method, k, seed=42, epochs=200, device=cpu,
    match_family=F2. Training uses FP32, AdamW(lr=.001, weight_decay=0),
    batch_size=256. Every AE epoch is resumable, including RNG/optimizer.
    """
    cfg = dict(seed=42, epochs=200, device='cpu', match_family='F2')
    cfg.update(config)
    if cfg.get('method') not in METHODS or cfg.get('k') not in K_VALUES:
        raise ValueError('unsupported method or k')
    if cfg['epochs'] < 1 or cfg['match_family'] not in ('F1','F2','F3'):
        raise ValueError('invalid training budget or match family')
    x0,v0 = _arrays(train_array,val_array,cfg['k'])
    directory = Path(directory); directory.mkdir(parents=True,exist_ok=True)
    identity = dict(config=cfg,train_hash=fingerprint(x0),val_hash=fingerprint(v0))
    ip = directory/'identity.json'
    if ip.exists() and json.loads(ip.read_text()) != identity:
        raise ValueError('run identity mismatch; choose a new directory')
    if not ip.exists() and any(directory.iterdir()):
        raise ValueError('nonempty output has no run identity')
    write_json(ip,identity)
    if (directory/'metrics.json').exists():
        return json.loads((directory/'metrics.json').read_text())
    norm = Normalizer.fit(x0)
    x,v = norm.apply(x0),norm.apply(v0)
    write_json(directory/'normalization.json',norm.as_dict())
    write_json(directory/'config.json',cfg)
    k,d = cfg['k'],x.shape[1]
    extra = {}
    if cfg['method'].startswith('pca_'):
        family = 'F1' if cfg['method']=='pca_linear' else 'F2'
        # Float64 PCA and least squares; both fitted exclusively on train.
        center = x.astype(float).mean(0)
        _,_,vh = np.linalg.svd(x.astype(float)-center,full_matrices=False)
        components = vh[:k].copy()
        for row in components:
            if row[np.argmax(np.abs(row))] < 0: row *= -1
        scores = (x-center)@components.T
        scale = np.maximum(np.max(np.abs(scores),axis=0),1e-6)
        u = scores/scale
        coef = np.linalg.lstsq(_basis(u,k,family),x.astype(float),rcond=1e-10)[0]
        np.savez_compressed(directory/'pca.npz',center=center,components=components,
                            score_scale=scale,coefficients=coef)
        b = Basis(k,family)
        write_json(directory/'basis.json',dict(family=family,terms=b.terms,
                   score_scaling='train_max_abs_floor_1e-6',clip=False))
        hp,cp = d*k+k,coef.size
        candidate=retained=len(b.terms)
        complexity=sum(t['degree'] for t in b.terms)
        extra.update(complexity_kind='basis_degree_sum',pca_fitted_scalars=d*k+d+k,
                     coefficient_norms=np.linalg.norm(coef,axis=1).tolist())
    else:
        extra = _train_ae(x,v,directory,cfg)
        hp,cp=extra['h_params'],extra['decoder_params']
        candidate=retained=0  # MLP has no explicit mathematical basis terms.
        complexity=cp
        extra['complexity_kind']='mlp_decoder_parameter_count_not_basis_complexity'
    zt,pt,ut=predict(directory,x0)
    zv,pv,uv=predict(directory,v0)
    result=dict(id=directory.name,path=str(directory),config=cfg,
                train=metrics(zt,pt,ut),val=metrics(zv,pv,uv),
                used_variables=k,complexity=int(complexity),h_params=int(hp),
                coefficient_params=int(cp),total_params=int(hp+cp),
                retained_terms=retained,candidate_terms=candidate,
                normalization=norm.as_dict(),**{a:b for a,b in extra.items() if a!='h_params'})
    for split,z,p,u in [('train',zt,pt,ut),('val',zv,pv,uv)]:
        np.savez_compressed(directory/f'predictions_{split}.npz',z=z,pred=p,u=u)
    np.savez_compressed(directory/'plot_data.npz',z=zv,pred=pv,u=uv)
    write_json(directory/'metrics.json',result)
    return result


def _train_ae(x,v,directory,cfg):
    seed=cfg['seed']; torch.manual_seed(seed); torch.set_num_threads(2)
    device=torch.device(cfg['device']); k=cfg['k']; d=x.shape[1]
    budget=len(Basis(k,cfg['match_family']).terms)*d
    width=matched_width(d,k,budget)
    h=LatentEncoder(d,k,'mlp').to(device); g=_decoder(d,k,width).to(device)
    optimizer=torch.optim.AdamW(list(h.parameters())+list(g.parameters()),lr=.001,weight_decay=0.)
    xt=torch.tensor(x,device=device); vt=torch.tensor(v,device=device)
    energy=xt.square().sum(1).mean()
    start=0; best=float('inf'); best_state=None; history=[]
    checkpoint=directory/'last.pt'
    if checkpoint.exists():
        state=torch.load(checkpoint,map_location=device,weights_only=False)
        h.load_state_dict(state['h']); g.load_state_dict(state['g'])
        optimizer.load_state_dict(state['optimizer']); start=state['epoch']
        best=state['best']; best_state=state['best_state']; history=state['history']
        torch.set_rng_state(state['rng'].cpu())
        if device.type=='cuda': torch.cuda.set_rng_state_all([s.cpu() for s in state['cuda_rng']])
    for epoch in range(start,cfg['epochs']):
        h.train(); g.train()
        for ids in torch.randperm(len(xt),device=device).split(256):
            optimizer.zero_grad()
            loss=(g(h(xt[ids]))-xt[ids]).square().sum(1).mean()/energy
            if not torch.isfinite(loss): raise FloatingPointError('non-finite AE loss')
            loss.backward(); optimizer.step()
        h.eval(); g.eval()
        with torch.no_grad():
            error=float((g(h(vt))-vt).square().sum()/vt.square().sum().clamp_min(1e-30))
        if not np.isfinite(error): raise FloatingPointError('non-finite AE validation')
        history.append(dict(epoch=epoch+1,val_residual=error))
        if error<best:
            best=error
            best_state=dict(h=copy.deepcopy(h.state_dict()),g=copy.deepcopy(g.state_dict()),epoch=epoch+1)
        torch.save(dict(h=h.state_dict(),g=g.state_dict(),optimizer=optimizer.state_dict(),
                        epoch=epoch+1,best=best,best_state=best_state,history=history,
                        rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all() if device.type=='cuda' else []),directory/'last.tmp')
        (directory/'last.tmp').replace(checkpoint)
    torch.save(dict(h={n:p.cpu() for n,p in best_state['h'].items()},
                    g={n:p.cpu() for n,p in best_state['g'].items()},d=d,k=k,width=width),directory/'autoencoder.pt')
    write_json(directory/'history.json',history)
    cp=sum(p.numel() for p in g.parameters())
    return dict(h_params=sum(p.numel() for p in h.parameters()),decoder_params=cp,
                decoder_width=width,explicit_coefficient_budget=budget,
                parameter_budget_delta=cp-budget,best_epoch=best_state['epoch'],
                best_val_residual=best,precision='float32',learning_rate=.001,batch_size=256)


def predict(directory,array):
    """Load frozen parameters; return normalized z, prediction and latent u."""
    directory=Path(directory)
    cfg=json.loads((directory/'config.json').read_text())
    n=json.loads((directory/'normalization.json').read_text())
    z=Normalizer(n['mean'],n['train_covariance_trace']).apply(array)
    if z.ndim!=2 or z.shape[1]!=len(n['mean']) or not np.isfinite(z).all():
        raise ValueError('invalid inference representations')
    if cfg['method'].startswith('pca_'):
        with np.load(directory/'pca.npz') as a:
            u=(z-a['center'])@a['components'].T/a['score_scale']
            family='F1' if cfg['method']=='pca_linear' else 'F2'
            pred=_basis(u,cfg['k'],family)@a['coefficients']
    else:
        state=torch.load(directory/'autoencoder.pt',map_location='cpu',weights_only=True)
        h=LatentEncoder(state['d'],state['k'],'mlp'); g=_decoder(state['d'],state['k'],state['width'])
        h.load_state_dict(state['h']); g.load_state_dict(state['g']); h.eval(); g.eval()
        with torch.no_grad():
            latent=h(torch.tensor(z)); u=latent.numpy(); pred=g(latent).numpy()
    return z,pred,u


def evaluate_test(directory,test_array):
    """Independent frozen-model test evaluation, called only after selection."""
    z,pred,u=predict(directory,test_array)
    return metrics(z,pred,u)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    subs=parser.add_subparsers(dest='action',required=True)
    tr=subs.add_parser('train')
    tr.add_argument('--train',type=Path,required=True); tr.add_argument('--val',type=Path,required=True)
    tr.add_argument('--output',type=Path,required=True)
    tr.add_argument('--method',choices=METHODS,required=True)
    tr.add_argument('--k',choices=K_VALUES,type=int,required=True)
    tr.add_argument('--epochs',type=int,default=200); tr.add_argument('--seed',type=int,default=42)
    tr.add_argument('--device',default='cpu'); tr.add_argument('--match-family',choices=['F1','F2','F3'],default='F2')
    te=subs.add_parser('evaluate-test'); te.add_argument('--model',type=Path,required=True)
    te.add_argument('--test',type=Path,required=True); te.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.action=='train':
        cfg={n:getattr(args,n) for n in ('method','k','epochs','seed','device','match_family')}
        train(np.load(args.train,allow_pickle=False),np.load(args.val,allow_pickle=False),args.output,cfg)
    else:
        if args.output.exists(): raise FileExistsError(args.output)
        write_json(args.output,evaluate_test(args.model,np.load(args.test,allow_pickle=False)))


if __name__=='__main__': main()
