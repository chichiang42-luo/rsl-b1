"""Resolve reproducible evaluation outputs without touching image dataset contents."""
import json
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/"outputs/rsl_stage2"
DATASETS = ("circles_v1","circles_v2_position","circles_v3_position_radius","circles_radius_holdout")
TITLES = ("Radius","Position","Position + radius","Radius holdout")
CHINESE = ("同心圆半径","圆心位置","圆心与半径","半径区间留出")
FACTORS = (("radius",),("cx","cy"),("cx","cy","radius"),("radius",))
GROUPS = ("A","B","C","D001","D01","D1","E0","E1")
LABELS = ("A","B","C","D 0.01","D 0.1","D 1","E 0","E 0.1")
SEEDS = (42,43,44)
DIMS = (1,2,3,4,8,16,32,64,128)
BASELINES = {"pixels","gray_sum","gray_area","centroid","sqrt_area_radius","analytic_geometry",
             *(f"pca_{d}" for d in (1,2,4,8,16,32,64,128)),
             *(f"isomap_k{k}_d{d}" for k in (10,20) for d in (1,2,4))}


def jread(path):
    return json.loads(path.read_text(encoding="utf-8"))


def nested(value, path, default=None):
    for key in path.split("."):
        if not isinstance(value, dict) or key not in value:
            return default
        value=value[key]
    return value


def group_rows(dataset,group):
    return [dataset["models"][group][str(seed)] for seed in SEEDS if
            str(seed) in dataset["models"].get(group,{})]


def mean_field(rows,path):
    vals=[nested(row,path) for row in rows]
    finite=[x for x in vals if isinstance(x,(float,int))]
    return mean(finite) if finite else None


def summarize_vals(values):
    values=[float(v) for v in values if isinstance(v,(int,float))]
    return {"n":len(values),"mean":mean(values) if values else None,
            "sample_sd":stdev(values) if len(values)>1 else None}


def load_results(partial=False):
    datasets={}
    for ds in DATASETS:
        base=OUT/ds
        evaldir=base/"evaluation"
        models={}
        scans={}
        missing=[]
        for g in GROUPS:
            for seed in SEEDS:
                eval_file=evaldir/g/f"seed_{seed}/metrics.json"
                scan_file=base/"scans"/g/f"seed_{seed}/metrics.json"
                if eval_file.is_file():
                    models.setdefault(g,{})[str(seed)] = jread(eval_file)
                else:
                    missing.append(str(eval_file.relative_to(OUT)))
                if scan_file.is_file():
                    scans.setdefault(g,{})[str(seed)] = jread(scan_file)
                else:
                    missing.append(str(scan_file.relative_to(OUT)))
        baselines={p.parent.name:jread(p) for p in (evaldir/"baselines").glob("*/metrics.json")}
        baseline_scans={p.parent.name:jread(p) for p in (base/"scans/baselines").glob("*/metrics.json")}
        missing.extend(f"baseline evaluation {g}" for g in sorted(BASELINES-set(baselines)))
        missing.extend(f"baseline scan {g}" for g in sorted(BASELINES-set(baseline_scans)))
        if not partial and missing:
            raise RuntimeError(f"Incomplete evaluation for {ds}: {missing[:4]}, baselines={len(baselines)}")
        datasets[ds]=dict(models=models,scans=scans,baselines=baselines,baseline_scans=baseline_scans,missing=missing)
    return datasets
