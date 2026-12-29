"""Uniform post-freeze evaluation across RSL datasets, checkpoints and analytic baselines."""
import argparse
import csv
import hashlib
from pathlib import Path

from scripts.eval_runtime import configure
if __name__=="__main__":
    configure()

import joblib
import numpy as np
import torch
from scipy.spatial.distance import pdist,squareform

from models.rsl_encoder import RSLEncoder
from scripts.eval_io import SPLITS, indices, images, load_embeddings, read_json, store_embeddings, write_json
from scripts.evaluate_baselines import PCA_DIMS, ISOMAP_DIMS, ISOMAP_K, fit_models, transform_isomap
from scripts.evaluate_rsl import extract
from scripts.stage2_metrics import errors, evaluate_arrays

BASE=Path("outputs/rsl_stage2")
V1=Path("outputs/rsl_v01/formal")
FACTORS={"circles_v1":["radius"],"circles_v2_position":["cx","cy"],
         "circles_v3_position_radius":["cx","cy","radius"],"circles_radius_holdout":["radius"]}
GROUPS=("A","B","C","D001","D01","D1","E0","E1")


def stage2_analytic(images):
    """Analytic evaluation controls. Input is flattened or image-shaped normalized grayscale."""
    x=np.asarray(images).reshape(-1,64,64)
    axis=np.arange(64)+.5
    area=x.sum(axis=(1,2),dtype=np.float64)
    if np.any(area<=0): raise ValueError("Undefined grey centroid on an empty image")
    cx=x.sum(axis=1,dtype=np.float64)@axis/area
    cy=x.sum(axis=2,dtype=np.float64)@axis/area
    radius=np.sqrt(area/np.pi)
    return dict(gray_area=area[:,None],centroid=np.column_stack([cx,cy]),
                sqrt_area_radius=radius[:,None],analytic_geometry=np.column_stack([cx,cy,radius]))


def variables(root,files,names):
    y={}
    for s in SPLITS:
        with (root/"metadata"/f"{s}.csv").open(encoding="utf-8-sig",newline="") as f:
            rows=list(csv.DictReader(f))
        lookup={r["filename"]:r for r in rows}
        if len(lookup)!=len(rows) or set(lookup)!=set(files[s]):
            raise ValueError(f"{s}: image names differ from metadata")
        y[s]=np.array([[float(lookup[n][v]) for v in names] for n in files[s]])
    return y


def baseline_maps(dataset, directory, root, x, files):
    baseline_names=("pixels","gray_sum","gray_area","centroid","sqrt_area_radius","analytic_geometry",
                    *(f"pca_{d}" for d in PCA_DIMS),
                    *(f"isomap_k{k}_d{d}" for k in ISOMAP_K for d in ISOMAP_DIMS))
    if all((directory/name/"metrics.json").is_file() and (directory/name/"plot_data.npz").is_file()
           for name in baseline_names):
        print(f"Reusing {len(baseline_names)} completed baselines at {directory}",flush=True)
        return
    prior=V1/"baselines" if dataset=="circles_v1" else directory
    if dataset!="circles_v1":
        fit_models(directory,root,False)
    def baseline(name,z):
        orig=prior/name/"eval/final/embeddings"
        if dataset=="circles_v1" and orig.is_dir():
            z,maps=load_embeddings(orig)
            if maps!=files: raise ValueError("Original baseline file mapping differs")
            return name,z,orig
        target=directory/name/"embeddings"
        if name=="pixels": return name,x,directory/"pixels/eval/final/embeddings"
        if not (target/"test_files.json").exists():
            store_embeddings(target,z,files)
        return name,z,target
    yield baseline("pixels",x)
    yield baseline("gray_sum",{s:a.sum(axis=1,dtype=np.float64)[:,None] for s,a in x.items()})
    if dataset=="circles_v1":
        for dim in PCA_DIMS: yield baseline(f"pca_{dim}",None)
        for k in ISOMAP_K:
            for d in ISOMAP_DIMS: yield baseline(f"isomap_k{k}_d{d}",None)
    else:
        models=directory/"models"
        pca=joblib.load(models/"pca.joblib")
        pcs={s:(pca["space"].project(a,fit=s=="train")-pca["center"])@pca["axes"] for s,a in x.items()}
        for d in PCA_DIMS: yield baseline(f"pca_{d}",{s:v[:,:d] for s,v in pcs.items()})
        del pcs
        for k in ISOMAP_K:
            state=joblib.load(models/f"isomap_k{k}.joblib")
            embedded=transform_isomap(state,x)
            for d in ISOMAP_DIMS:
                yield baseline(f"isomap_k{k}_d{d}",{s:v[:,:d] for s,v in embedded.items()})
    analytic={s:stage2_analytic(v) for s,v in x.items()}
    for name in analytic["test"]:
        yield baseline(name,{s:v[name] for s,v in analytic.items()})


def evaluate(dataset,kind,groups,seeds):
    root=Path("data")/dataset
    dest=BASE/dataset/"evaluation"
    names=FACTORS[dataset]
    shared=V1/"baselines/pixels/eval/final/embeddings" if dataset=="circles_v1" else dest/"baselines/pixels/eval/final/embeddings"
    if (shared/"test_files.json").is_file():
        x,files=load_embeddings(shared)
    else:
        pairs={s:images(root,s) for s in SPLITS}
        x,files=({s:v[i] for s,v in pairs.items()} for i in (0,1))
        store_embeddings(shared,x,files)
    sample_ids=indices(len(x["test"]),384)
    px={f"L{p}":squareform(pdist(x["test"][sample_ids],metric)) for p,metric in ((1,"cityblock"),(2,"euclidean"))}
    y=variables(root,files,names)
    mask=(y["test"][:,0]>=13)&(y["test"][:,0]<=17) if dataset=="circles_radius_holdout" else None
    def record(path,z,embedding_path,meta):
        final=path/"metrics.json"
        if final.exists():
            old=read_json(final)
            if old.get("checkpoint_sha256")!=meta.get("checkpoint_sha256"):
                raise ValueError(f"Saved metrics belong to a different checkpoint: {final}")
            if not (path/"plot_data.npz").is_file(): raise ValueError(f"Missing raw artifact: {path}")
            print(f"Reusing {path}",flush=True)
            return
        metrics,arrays=evaluate_arrays(z,y,names,sample_ids,px,mask)
        metrics.update(meta,dataset=dataset,variables=names,embedding_width=z["train"].shape[1],
            split_counts={s:len(y[s]) for s in SPLITS},embedding_source=str(embedding_path),
            interior_count=int(mask.sum()) if mask is not None else None,
            protocol=dict(fit="training rows only",relation_points=384,relation_pairs=len(sample_ids)*(len(sample_ids)-1)//2,
                pair_seed=20261124,dz="L2",scale="subtract training mean, divide by sqrt(training covariance trace)",
                structure="spectrum of test covariance; local PCA 95% variance and finite-sample corrected neighborhood MLE",
                nonlinear="128 fixed tanh hidden features + linear skip; train-standardized PCs, seed 34194, ridge 1e-6 per sample",
                linear="OLS train-standardized PCs, relative SVD cutoff 1e-8",probe_features="first d training principal component scores",
                information_loss="test omitted squared norm divided by total squared norm about training mean",
                nn="fraction with any neighbor within threshold; pair fraction reported separately",
                curve_coordinate="PC1 from train; unit train std, degree 1/2/3/5 OLS",order="Kendall tau-b; sign from train correlation"))
        direct={"centroid":["cx","cy"],"sqrt_area_radius":["radius"],"analytic_geometry":["cx","cy","radius"]}
        if meta["group"] in direct:
            coordinates=direct[meta["group"]]
            valid=[v for v in names if v in coordinates]
            if valid:
                ix=[coordinates.index(v) for v in valid]
                iy=[names.index(v) for v in valid]
                metrics["analytic_direct"]={s:errors(y[s][:,iy],z[s][:,ix],valid) for s in SPLITS}
                if mask is not None:
                    metrics["analytic_direct"]["interior"]=errors(y["test"][mask][:,iy],z["test"][mask][:,ix],valid)
        path.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(path/"plot_data.npz",**arrays)
        write_json(final,metrics)
        print(f"Saved {final}",flush=True)
    if kind in ("all","baselines"):
        for name,z,embedding_dir in baseline_maps(dataset,dest/"baselines",root.resolve(),x,files):
            record(dest/"baselines"/name,z,embedding_dir,dict(group=name,seed=None,kind="baseline"))
    if kind in ("all","neural"):
        source=V1 if dataset=="circles_v1" else BASE/dataset/"formal"
        torch.set_num_threads(2)
        for seed in seeds:
            for group in groups:
                run=source/group/f"seed_{seed}"
                config=read_json(run/"config.json")
                status=read_json(run/"status.json")
                if status["status"]!="finished" or status["epoch"]!=(0 if group=="A" else 100):
                    raise ValueError(f"Unexpected checkpoint state: {run}")
                checkpoint=run/"checkpoints/final.pt"
                digest=hashlib.sha256(checkpoint.read_bytes()).hexdigest()
                target=dest/group/f"seed_{seed}"
                if (target/"metrics.json").is_file() and read_json(target/"metrics.json").get("checkpoint_sha256")==digest and (target/"plot_data.npz").is_file():
                    print(f"Reusing {target}",flush=True)
                    continue
                if dataset=="circles_v1":
                    embedding_dir=run/"eval/final/embeddings"
                    if read_json(run/"eval/final/metrics.json")["checkpoint_sha256"]!=digest:
                        raise ValueError(f"Prior evaluation hash mismatch: {run}")
                    z,mapping=load_embeddings(embedding_dir)
                    if mapping!=files: raise ValueError("v1 image/embedding mapping differs")
                else:
                    m=RSLEncoder(config["dim"],config["channels"],config["hidden"]).to(memory_format=torch.channels_last).eval().requires_grad_(False)
                    m.load_state_dict(torch.load(checkpoint,map_location="cpu",weights_only=True)["model"])
                    z={s:extract(m,v,"cpu") for s,v in x.items()}
                    embedding_dir=target/"embeddings"
                    store_embeddings(embedding_dir,z,files)
                record(target,z,embedding_dir,dict(group=group,seed=seed,kind="neural",epoch=status["epoch"],
                       checkpoint_sha256=digest,checkpoint=str(checkpoint)))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset",required=True,choices=FACTORS)
    ap.add_argument("--kind",choices=["all","neural","baselines"],default="all")
    ap.add_argument("--seeds",nargs="+",type=int,default=[42,43,44])
    ap.add_argument("--groups",nargs="+",choices=GROUPS,default=GROUPS)
    args=ap.parse_args()
    evaluate(args.dataset,args.kind,args.groups,args.seeds)


if __name__=="__main__":
    main()
