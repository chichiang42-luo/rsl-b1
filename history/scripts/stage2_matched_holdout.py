"""Evaluate full-support v1 checkpoints on the exact holdout test images and pairs."""
from pathlib import Path
import csv
import hashlib

from scripts.eval_runtime import configure

if __name__ == "__main__":
    configure()

import numpy as np
import torch
from scipy.spatial.distance import pdist

from models import RSLEncoder
from scripts.analyze_structure import relation_metrics
from scripts.eval_io import images, indices, read_json, write_json
from scripts.evaluate_rsl import extract
from scripts.stage2_evidence import GROUPS, SEEDS


def pixel_hashes(pixels):
    return [hashlib.sha256(np.rint(row * 255).astype(np.uint8).tobytes()).digest() for row in pixels]


def main():
    torch.set_num_threads(2)
    root=Path("data/circles_radius_holdout")
    x, names=images(root,"test")
    with (root/"metadata/test.csv").open(encoding="utf-8",newline="") as f:
        radius={row["filename"]:float(row["radius"]) for row in csv.DictReader(f)}
    train,_=images(Path("data/circles_v1"),"train")
    seen=set(pixel_hashes(train))
    del train
    overlap=np.array([key in seen for key in pixel_hashes(x)])
    sample=indices(len(names),384)
    inner=np.array([13<=radius[names[i]]<=17 for i in sample])
    masks={"test":sample,"interior":sample[inner],
           "test_v1_train_disjoint":sample[~overlap[sample]],
           "interior_v1_train_disjoint":sample[inner & ~overlap[sample]]}
    dx={s:{p:pdist(x[rows],metric) for p,metric in (("L1","cityblock"),("L2","euclidean"))}
        for s,rows in masks.items()}
    output=dict(test_dataset=root.name, fit_dataset="circles_v1", count=len(x),
                exact_v1_train_overlaps=int(overlap.sum()), pair_subset_v1_train_overlaps=int(overlap[sample].sum()),
                sample_files={s:[names[i] for i in rows] for s,rows in masks.items()},
                controls={}, holdout_models={})
    for group in GROUPS:
        for seed in SEEDS:
            path=Path("outputs/rsl_v01/formal")/group/f"seed_{seed}"
            cfg=read_json(path/"config.json")
            model=RSLEncoder(cfg["dim"],cfg["channels"],cfg["hidden"]).eval().requires_grad_(False)
            model.to(memory_format=torch.channels_last)
            ckpt=path/"checkpoints/final.pt"
            model.load_state_dict(torch.load(ckpt,map_location="cpu",weights_only=True)["model"])
            z=extract(model,x,"cpu")
            result={}
            for s,rows in masks.items():
                dz=pdist(z[rows],"euclidean")
                result[s]={p:relation_metrics(d,dz) for p,d in dx[s].items()}
            output["controls"].setdefault(group,{})[str(seed)]=result
            frozen=Path("outputs/rsl_stage2/circles_radius_holdout/evaluation")/group/f"seed_{seed}"/"embeddings"
            if (frozen/"test.npy").is_file():
                if names!=read_json(frozen/"test_files.json"):
                    raise ValueError("Unmatched test rows")
                zh=np.load(frozen/"test.npy",mmap_mode="r")
                paired={}
                for s,rows in masks.items():
                    dist=pdist(zh[rows],"euclidean")
                    paired[s]={p:relation_metrics(d,dist) for p,d in dx[s].items()}
                output["holdout_models"].setdefault(group,{})[str(seed)]=paired
    write_json(Path("outputs/rsl_stage2/metrics/matched_holdout_reference.json"),output)
    print("v1 (in-support) vs holdout on identical test rows:",len(x),
          "full-support train overlaps:",int(overlap.sum()),flush=True)


if __name__=="__main__":
    main()
