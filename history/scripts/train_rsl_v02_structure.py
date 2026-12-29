"""Train frozen-array structure models. No metadata or image encoder imports."""
from scripts.eval_runtime import configure
configure()
import argparse
import copy
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from models.rsl_v02_basis import Basis
from models.rsl_v02_latent import LatentEncoder
from losses.rsl_v02_sparse import group_sparse
from scripts.eval_io import write_json
from scripts.evaluate_rsl_v02_structure import metrics
from scripts.export_rsl_v02_formula import export_formula,evaluate_formula,evaluate_terms

class Normalizer:
    def __init__(self,mean,trace):
        self.mean=np.asarray(mean,dtype=np.float64); self.trace=float(trace); self.scale=float(np.sqrt(trace+1e-12))
    @classmethod
    def fit(cls,x):
        x=np.asarray(x,dtype=np.float64)
        if x.ndim!=2 or len(x)<2 or not np.isfinite(x).all(): raise ValueError('invalid representations')
        trace=np.var(x,axis=0,ddof=1).sum()
        if trace<1e-12: raise ValueError('collapsed representation: covariance trace < 1e-12')
        return cls(x.mean(0),trace)
    def apply(self,x): return ((np.asarray(x,dtype=np.float64)-self.mean)/self.scale).astype(np.float32)
    def as_dict(self): return dict(mean=self.mean.tolist(),train_covariance_trace=self.trace,train_total_variance=self.trace,scale=self.scale,eps=1e-12,variance_ddof=1)

def pareto(rows):
    def vector(r): return (r['val']['residual'],r['val']['distance_error'],r['used_variables'],r['complexity'],r['total_params'])
    return [r for r in rows if not any(all(a<=b for a,b in zip(vector(s),vector(r))) and any(a<b for a,b in zip(vector(s),vector(r))) for s in rows)]

def select_models(rows):
    eligible=[r for r in rows if not r.get('failure') and not r['val'].get('latent_collapsed',False) and all(np.isfinite(r['val'].get(key,float('nan'))) for key in ('residual','distance_error'))]
    front=pareto(eligible); result={}
    for budget in (.001,.01,.05):
        feasible=[r for r in front if r['val']['residual']<=budget and r['val']['distance_error']<=4*budget and not r['val'].get('latent_collapsed',False)]
        result[str(budget)]=min(feasible,key=lambda r:(r['used_variables'],r['complexity'],r['total_params'],r['val']['residual']))['id'] if feasible else None
    return result

def fingerprint(x): return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()

def restore_cuda_rng(states):
    torch.cuda.set_rng_state_all([s.cpu() for s in states])

def candidate_export_error(basis,latent,coef):
    latent=latent.detach().cpu().float()
    a=torch.tensor(coef,dtype=torch.float32)
    with torch.no_grad(): deployed=(basis.cpu()(latent)@a).numpy()
    independent=evaluate_terms(basis.terms,latent.numpy())@a.numpy().astype(float)
    return float(np.max(np.abs(deployed-independent)))

def train(train_array,val_array,directory,config,*,train_pixels=None):
    """Only train/val are accepted. Last checkpoints are exact epoch-boundary resumable."""
    alpha=float(config.get('relation_alpha',0.)); relation_p=config.get('relation_p',2)
    if not np.isfinite(alpha) or alpha<0 or relation_p not in (1,2): raise ValueError('invalid relation objective')
    if (alpha>0)!=(train_pixels is not None): raise ValueError('relation alpha and train pixels must be supplied together')
    if train_pixels is not None:
        train_pixels=torch.as_tensor(train_pixels,dtype=torch.float32).detach().cpu().contiguous()
        if tuple(train_pixels.shape)!=(len(train_array),1,64,64) or not torch.isfinite(train_pixels).all() or train_pixels.min()<0 or train_pixels.max()>1: raise ValueError('invalid aligned train pixels')
    directory=Path(directory); directory.mkdir(parents=True,exist_ok=True)
    identity=dict(config=config,train_hash=fingerprint(train_array),val_hash=fingerprint(val_array))
    if train_pixels is not None: identity['train_pixels_hash']=fingerprint(train_pixels.numpy())
    identity_path=directory/'identity.json'
    if identity_path.exists() and json.loads(identity_path.read_text(encoding='utf-8'))!=identity: raise ValueError('run identity mismatch; choose new directory')
    write_json(identity_path,identity)
    if (directory/'metrics.json').exists(): return json.loads((directory/'metrics.json').read_text(encoding='utf-8'))
    seed=config.get('seed',42); torch.manual_seed(seed); np.random.seed(seed); torch.set_num_threads(2)
    device=torch.device(config.get('device','cpu')); norm=Normalizer.fit(train_array)
    x=torch.tensor(norm.apply(train_array),device=device); v=torch.tensor(norm.apply(val_array),device=device)
    h=LatentEncoder(x.shape[1],config['k'],config.get('encoder','mlp')).to(device)
    b=Basis(config['k'],config['family']).to(device)
    a=nn.Parameter(torch.randn(len(b.terms),x.shape[1],device=device)*.01)
    opt=torch.optim.AdamW(list(h.parameters())+[a],lr=.001,weight_decay=0.)
    energy=x.square().sum(1).mean(); best=float('inf'); best_state=None; history=[]; start=0
    checkpoint=directory/'last.pt'
    if checkpoint.exists():
        state=torch.load(checkpoint,map_location=device,weights_only=False)
        h.load_state_dict(state['h']); a.data.copy_(state['a']); opt.load_state_dict(state['optimizer']); start=state['epoch']; best=state['best']; best_state=state['best_state']; history=state['history']; torch.set_rng_state(state['rng'].cpu())
        if device.type=='cuda': restore_cuda_rng(state['cuda_rng'])
    for epoch in range(start,config.get('epochs',200)):
        h.train(); order=torch.randperm(len(x),device=device)
        for ids in order.split(256):
            opt.zero_grad(); pred=b(h(x[ids]))@a
            fit=(pred-x[ids]).square().sum(1).mean()/energy
            loss=fit+config['beta']*group_sparse(a,b.weights,config.get('equal_weights',False))
            if alpha:
                from scripts.rsl_v02_relation import relation_batch_loss
                loss=loss+alpha*relation_batch_loss(train_pixels[ids.cpu()].to(device),pred,p=relation_p)
            if not torch.isfinite(loss): raise FloatingPointError('non-finite objective')
            loss.backward(); opt.step()
        h.eval()
        with torch.no_grad(): val=float(((b(h(v))@a-v)**2).sum()/v.square().sum())
        if not np.isfinite(val): raise FloatingPointError('non-finite validation residual')
        history.append(dict(epoch=epoch+1,val_residual=val,loss=float(loss.detach())))
        if val<best:
            best=val; best_state=dict(h=copy.deepcopy(h.state_dict()),a=a.detach().clone())
        if (epoch+1)%10==0 or epoch+1==config.get('epochs',200):
            torch.save(dict(h=h.state_dict(),a=a.detach(),optimizer=opt.state_dict(),epoch=epoch+1,best=best,best_state=best_state,history=history,rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all() if device.type=='cuda' else []),directory/'last.tmp')
            (directory/'last.tmp').replace(checkpoint)
    h.load_state_dict(best_state['h']); a=best_state['a']; h.eval()
    with torch.no_grad(): ut=h(x); uv=h(v); bt=b(ut).cpu().numpy().astype(float); bv=b(uv).cpu().numpy().astype(float)
    target=x.cpu().numpy().astype(float); vt=v.cpu().numpy().astype(float)
    original=a.cpu().numpy().astype(float)
    def residual(coef,ids):
        with torch.no_grad(): pred=(torch.tensor(bv[:,ids],dtype=torch.float32)@torch.tensor(coef,dtype=torch.float32)).numpy()
        return float(np.sum((pred.astype(float)-vt)**2)/np.sum(vt**2))
    keep=list(range(len(b.terms))); coef=original.copy(); baseline=residual(coef,keep); threshold=baseline+max(1e-5,.01*baseline)
    prune=[]
    # Refit only coefficient vectors with fixed h, train data, same cutoff for every model.
    refit=np.linalg.lstsq(bt,target,rcond=1e-5)[0]
    refit_export_error=candidate_export_error(b,uv,refit)
    if residual(refit,keep)<=baseline and refit_export_error<=1e-5:
        coef=refit
    contribution=np.sqrt(np.mean(bt**2,axis=0))*np.linalg.norm(coef,axis=1)
    norms=np.linalg.norm(coef,axis=1)
    candidates=sorted(range(1,len(keep)),key=lambda j:(contribution[j],norms[j]))
    for j in candidates:
        ids=[i for i in keep if i!=j]; trial=np.linalg.lstsq(bt[:,ids],target,rcond=1e-5)[0]; error=residual(trial,ids)
        trial_basis=Basis(config['k'],config['family'],terms=[b.terms[i] for i in ids])
        export_error=candidate_export_error(trial_basis,uv,trial)
        accepted=error<=threshold and export_error<=1e-5
        prune.append(dict(term=b.terms[j]['name'],coefficient_norm=float(norms[j]),train_contribution=float(contribution[j]),val_residual=error,formula_max_abs_error=export_error,accepted=accepted))
        if accepted: keep=ids; coef=trial
    compact=Basis(config['k'],config['family'],terms=[b.terms[i] for i in keep]); coef_tensor=torch.tensor(coef,dtype=torch.float32)
    export_formula(directory,h.cpu(),compact,coef_tensor,norm,config,prune)
    # FP32 inference and independent float64 formula must agree on held-out validation u.
    latent=uv.cpu().numpy()
    with torch.no_grad(): expected=(compact(torch.tensor(latent))@coef_tensor).numpy()
    roundtrip=float(np.max(np.abs(evaluate_formula(directory,latent)-expected)))
    if roundtrip>1e-5: raise ValueError(f'formula roundtrip mismatch {roundtrip}')
    coeff=coef_tensor.numpy().astype(float)
    with torch.no_grad():
        pred_train=(compact(ut.cpu())@coef_tensor).numpy().astype(float)
        pred_val=(compact(uv.cpu())@coef_tensor).numpy().astype(float)
    used=set(i for t in compact.terms for i in t['vars'])
    h_params=sum(p.numel() for p in h.parameters()); term_contrib=np.sqrt(np.mean(bt[:,keep]**2,axis=0))*np.linalg.norm(coeff,axis=1)
    result=dict(id=directory.name,path=str(directory),config=config,train=metrics(target,pred_train,ut.cpu().numpy()),val=metrics(vt,pred_val,latent),candidate_terms=len(b.terms),retained_terms=len(keep),used_variables=len(used),used_variable_indices=sorted(used),latent_metrics_scope='all candidate k coordinates; active coordinates listed separately',postprocess_version=config.get('postprocess_version',3),complexity=sum(t['degree'] for t in compact.terms),penalty_weight_sum=sum(int(t['degree']>0) if config.get('equal_weights',False) else t['degree'] for t in compact.terms),h_params=h_params,coefficient_params=int(coeff.size),total_params=h_params+int(coeff.size),preprune_val_residual=baseline,postprune_val_residual=residual(coeff,keep),pruning_threshold=threshold,coefficient_norms=np.linalg.norm(coeff,axis=1).tolist(),term_contributions=term_contrib.tolist(),cancellation_ratio=float(term_contrib.sum()/max(np.sqrt(np.mean(np.sum(pred_train**2,axis=1))),1e-12)),formula_max_abs_error=roundtrip,normalization=norm.as_dict())
    np.savez_compressed(directory/'plot_data.npz',z=vt,pred=pred_val,u=latent)
    write_json(directory/'history.json',history); write_json(directory/'metrics.json',result)
    return result

def evaluate_test(directory,test_array):
    directory=Path(directory); f=json.loads((directory/'formula.json').read_text(encoding='utf-8')); n=json.loads((directory/'normalization.json').read_text(encoding='utf-8'))
    norm=Normalizer(n['mean'],n['train_covariance_trace']); h=LatentEncoder(f['latent']['input_dim'],f['latent']['k'],f['latent']['kind']); h.load_state_dict(torch.load(directory/'latent_encoder.pt',weights_only=True)); h.eval(); z=norm.apply(test_array)
    with torch.no_grad(): u=h(torch.tensor(z)).numpy()
    b=Basis(f['latent']['k'],terms=f['terms']); a=torch.from_numpy(np.load(directory/'coefficients.npy')).float()
    with torch.no_grad(): pred=(b(torch.tensor(u))@a).numpy()
    result=metrics(z,pred,u)
    result['formula_max_abs_error']=float(np.max(np.abs(evaluate_formula(directory,u)-pred)))
    result['prediction_precision']='torch_float32'
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--embeddings',type=Path,required=True); p.add_argument('--output',type=Path,required=True); p.add_argument('--k',type=int,required=True); p.add_argument('--family',default='F2',choices=['F1','F2','F3']); p.add_argument('--beta',type=float,default=.001); p.add_argument('--seed',type=int,default=42); p.add_argument('--device',default='cpu'); args=p.parse_args()
    train(np.load(args.embeddings/'train.npy'),np.load(args.embeddings/'val.npy'),args.output,dict(k=args.k,family=args.family,beta=args.beta,seed=args.seed,epochs=200,encoder='mlp',device=args.device))
