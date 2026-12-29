"""Post-freeze metrics. Fit probes, PCA axes, normalization and curves on training rows."""
import numpy as np
from scipy.linalg import solve
from scipy.spatial.distance import pdist, squareform
from scipy.stats import kendalltau, rankdata

from scripts.analyze_structure import correlation, ranked_neighbors, relation_metrics, pc3
from scripts.eval_io import ColumnSpace, indices, spectrum

CUTS = (1, 2, 3, 4, 8, 16, 32, 64, 128)


def errors(truth, pred, names):
    out = {}
    for j, name in enumerate(names):
        delta = truth[:, j] - pred[:, j]
        mse = float(np.mean(delta**2))
        variance = np.var(truth[:, j])
        out[name] = dict(mae=float(np.mean(np.abs(delta))), rmse=float(np.sqrt(mse)),
                         r2=float(1-mse/variance) if variance > 0 else None)
    return out


def make_inputs(d):
    """Fixed random feature map parameters for a nonlinear probe of width 128."""
    rng = np.random.default_rng(34194)
    return rng.normal(size=(d,128)) / np.sqrt(d), rng.uniform(-1,1,128)


def probes(scores, d, y, names, interior, arrays):
    a = scores["train"][:, :d]
    center = a.mean(axis=0)
    sd = a.std(axis=0)
    sd = np.maximum(sd, max(sd.max()*1e-6, 1e-12))
    features = {s:(v[:, :d]-center)/sd for s,v in scores.items()}
    target = y["train"] - y["train"].mean(axis=0)
    w,b = make_inputs(d)
    output = {}
    arrays[f"probe_center_{d}"], arrays[f"probe_std_{d}"] = center,sd
    for kind in ("linear","nonlinear"):
        design = features if kind=="linear" else {
            s:np.column_stack((v,np.tanh(v@w+b))) for s,v in features.items()}
        mean = design["train"].mean(axis=0)
        x = design["train"]-mean
        if kind=="linear":
            coef = np.linalg.lstsq(x,target,rcond=1e-8)[0]
        else:
            gram=x.T@x
            gram.flat[::len(gram)+1] += len(x)*1e-6
            coef=solve(gram,x.T@target,assume_a="pos")
        intercept=y["train"].mean(axis=0)-mean@coef
        arrays[f"{kind}_weights_{d}"]=coef
        arrays[f"{kind}_bias_{d}"]=intercept
        metrics={}
        for s,v in design.items():
            pred=v@coef+intercept
            metrics[s]=errors(y[s],pred,names)
            if s=="test":
                arrays[f"{kind}_test_predictions_{d}"]=pred
                if interior is not None:
                    metrics["interior"]=errors(y[s][interior],pred[interior],names)
        output[kind]=metrics
    return output


def distance_diagnostics(z, dz, center, scale, relations):
    matrix=squareform(dz)
    np.fill_diagonal(matrix,np.inf)
    nearest=matrix.min(axis=1)
    output={}
    quantiles=(0,.01,.05,.25,.5,.75,.95,.99,1.)
    for key,factor in (("raw",1.),("unit_trace",scale)):
        values=nearest/factor
        output[key]=dict(n_unique=int(len(np.unique(z,axis=0))),count=len(z),
            mean_distance=float(dz.mean()/factor),distance_unit=factor,
            nn_quantiles=dict(zip(map(str,quantiles),np.quantile(values,quantiles).tolist())),
            near_sample_fractions={str(t):float(np.mean(values<=t)) for t in (1e-5,1e-4,.001,.01)},
            near_pair_fractions={str(t):float(np.mean(dz/factor<=t)) for t in (1e-5,1e-4,.001,.01)},
            mean_norm=float(np.linalg.norm((z-center)/factor if key=="unit_trace" else z,axis=1).mean()),
            covariance_trace=float(np.var(z,axis=0,ddof=1).sum()/factor**2),
            relative_distortion={k:r["stress"] for k,r in relations.items()})
    return output


def structure(z, dz, width):
    # Only the nonzero spectrum is needed; Gram-side evaluation saves memory for raw pixels.
    a=z-z.mean(axis=0)
    gram=a@a.T if a.shape[0]<a.shape[1] else a.T@a
    eig=np.maximum(np.linalg.eigvalsh(gram)[::-1]/(len(a)-1),0)
    eig=np.pad(eig,(0,width-len(eig)))
    p=eig/max(eig.sum(),np.finfo(float).tiny)
    entropy=float(-(p[p>0]*np.log(p[p>0])).sum())
    cumulative=np.cumsum(p)
    matrix=squareform(dz)
    order,_=ranked_neighbors(matrix)
    radius=np.take_along_axis(matrix,order[:,:50],axis=1)
    positive=(radius[:,0]>0)&(radius[:,1]>radius[:,0])
    logsum=np.sum(np.log(radius[positive,1]/radius[positive,0]))
    twonn=float((positive.sum()-1)/logsum) if logsum>0 and positive.sum()>1 else None
    local,mle={},{}
    anchors=indices(len(z),96)
    for k in (5,10,20,50):
        valid=(radius[:,0]>0)&(radius[:,k-1]>radius[:,0])
        den=np.log(radius[valid,k-1:k]/radius[valid,:k-1]).sum()
        mle[str(k)]=dict(estimate=float(valid.sum()*(k-2)/den) if den>0 else None,n_valid=int(valid.sum()))
        dims=[]
        for j in anchors:
            neighbors=z[np.r_[j, order[j,:k]]]
            centered=neighbors-neighbors.mean(axis=0)
            e=np.maximum(np.linalg.eigvalsh(centered@centered.T)[::-1],0)
            if e.sum()>0: dims.append(int(np.searchsorted(e.cumsum(),.95*e.sum())+1))
        local[str(k)]=dict(mean=float(np.mean(dims)) if dims else None,
                           median=float(np.median(dims)) if dims else None,n_valid=len(dims))
    return dict(eigenvalues=eig.tolist(),cumulative_variance=cumulative.tolist(),
                spectral_entropy=entropy,effective_rank=float(np.exp(entropy)),twonn=twonn,
                twonn_n_valid=int(positive.sum()),local_pca_by_k=local,mle_by_k=mle,
                local_pca_dim=local["20"]["mean"],pc1_ratio=float(p[0]))


def summarize_curves(z, scores, y, names, interior, arrays):
    width=z["train"].shape[1]
    center=z["train"].mean(axis=0,dtype=np.float64)
    scale=float(scores["train"][:,0].std()) or 1.
    root_u={s:a[:,0]/scale for s,a in scores.items()}
    result={}
    for degree in (1,2,3,5):
        design={s:np.polynomial.polynomial.polyvander(u,degree) for s,u in root_u.items()}
        weights=np.linalg.lstsq(design["train"],z["train"]-center,rcond=1e-12)[0]
        arrays[f"curve_weights_{degree}"]=weights
        item={"parameter_count":(degree+1)*width}
        for s,v in design.items():
            pred=v@weights+center
            error=np.mean((pred-z[s])**2,axis=1)
            arrays[f"curve_residual_{s}_{degree}"]=np.sqrt(error)
            def summary(ix):
                mse=float(error[ix].mean())
                var=np.var(z[s][ix],dtype=np.float64,axis=0).mean()
                return dict(mse=mse,normalized_error=float(mse/var) if var>0 else None)
            item[s]=summary(slice(None))
            if s=="test" and interior is not None:
                item["interior"]=summary(interior)
        result[str(degree)]=item
    arrays["curve_train_center"]=center
    arrays["curve_coordinate_scale"]=scale
    order={}
    for j,n in enumerate(names):
        sign=correlation(rankdata(y["train"][:,j]),rankdata(root_u["train"]))
        for tag,ix in [("test",slice(None))]+([("interior",interior)] if interior is not None else []):
            coord=root_u["test"][ix]
            truth=y["test"][ix,j]
            rho=correlation(rankdata(coord),rankdata(truth))
            tau=kendalltau(coord,truth,variant="b").statistic
            order.setdefault(tag,{})[n]=dict(spearman=rho,
                kendall_oriented=float(tau*(-1 if sign is not None and sign<0 else 1)) if np.isfinite(tau) else None)
    return result,order


def evaluate_arrays(z, y, names, pairs, pixel_distances, interior=None):
    space=ColumnSpace(z["train"])
    train=space.project(z["train"],fit=True)
    mean=train.mean(axis=0)
    eigen,axes=spectrum(train)
    axes=axes[:,:128]
    scores={s:(train-mean if s=="train" else space.project(a)-mean)@axes for s,a in z.items()}
    width=z["train"].shape[1]
    center=z["train"].mean(axis=0,dtype=np.float64)
    centered=z["test"].astype(np.float64)-center
    dz=pdist(z["test"],"euclidean")
    ref=squareform(dz)[np.ix_(pairs,pairs)]
    def relations(matrix,mask=None):
        choose=np.arange(len(pairs)) if mask is None else np.flatnonzero(mask[pairs])
        tri=np.triu_indices(len(choose),1)
        ix=np.ix_(choose,choose)
        return {k:relation_metrics(v[ix][tri],matrix[ix][tri]) for k,v in pixel_distances.items()}
    rel=relations(ref)
    scale=float(np.sqrt(eigen.sum())) or 1.
    metrics=dict(relation=rel,structure=structure(z["test"].astype(np.float64),dz,width),
                 scales=distance_diagnostics(z["test"].astype(np.float64),dz,center,scale,rel))
    arrays={f"{s}_pc":pc3(a[:,:3]) for s,a in scores.items()}
    arrays.update({f"variables_{s}":a for s,a in y.items()})
    arrays["variable_names"]=np.array(names)
    arrays["relation_indices"]=pairs
    if interior is not None:
        metrics["relation_interior"]=relations(ref,interior)
        arrays["interior_test_mask"]=interior
    trunc={}
    # Pythagorean residual uses the full test coordinates, including out-of-fit directions.
    total=float(np.sum(centered**2))
    for d in sorted(set(min(k,axes.shape[1]) for k in CUTS)):
        cut=scores["test"][:,:d]
        retained=float(np.sum(cut**2))
        dd=squareform(pdist(cut[pairs]))
        item=dict(probes=probes(scores,d,y,names,interior,arrays),relation=relations(dd),
                  information_loss=max(0.,1-retained/total) if total else None,
                  train_variance_retained=float(eigen[:d].sum()/eigen.sum()) if eigen.sum()>0 else None)
        if interior is not None: item["relation_interior"]=relations(dd,interior)
        trunc[str(d)]=item
    metrics["truncation"]=trunc
    metrics["curves"],metrics["order"]=summarize_curves(z,scores,y,names,interior,arrays)
    # Loadings in original feature coordinates for out-of-sample transforms.
    arrays["pca_axes"]=space.map.T@axes if space.map is not None else axes
    arrays["pca_center"]=center
    return metrics,arrays
