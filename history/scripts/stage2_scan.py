"""Evaluate trained encoders on controlled circle trajectories and parameter derivatives."""
import argparse
import itertools
from pathlib import Path

from scripts.eval_runtime import configure

if __name__ == "__main__":
    configure()

import joblib
import numpy as np
import torch
from scipy.spatial.distance import pdist, squareform

from models.rsl_encoder import RSLEncoder
from scripts.circle_render import CircleRenderer
from scripts.eval_io import read_json, write_json
from scripts.evaluate_baselines import isomap_input, PCA_DIMS, ISOMAP_K, ISOMAP_DIMS
from scripts.evaluate_rsl import extract

OUT = Path("outputs/rsl_stage2")
GROUPS = ("A", "B", "C", "D001", "D01", "D1", "E0", "E1")
VARIABLES = ("cx", "cy", "radius")
DOMAINS = {
    "circles_v1": ((32, 32), (32, 32), (5, 24)),
    "circles_v2_position": ((16, 48), (16, 48), (10, 10)),
    "circles_v3_position_radius": ((20, 44), (20, 44), (5, 18)),
    "circles_radius_holdout": ((32, 32), (32, 32), (5, 24)),
}
STEPS = (.125, .25, .5)


def make_design(dataset):
    domain = np.array(DOMAINS[dataset], dtype=float)
    active = np.flatnonzero(domain[:, 1] > domain[:, 0])
    low, high = domain.T
    center = domain.mean(axis=1)
    params = {}

    def point_index(v):
        key = tuple(np.round(v, 10))
        if key not in params:
            params[key] = len(params)
        return params[key]

    lines = []
    for j in active:
        others = [i for i in active if i != j]
        for fractions in itertools.product((.2, .5, .8), repeat=len(others)):
            base = center.copy()
            for i, frac in zip(others, fractions):
                base[i] = low[i] + frac*(high[i]-low[i])
            line = []
            for value in np.linspace(low[j], high[j], round((high[j]-low[j])*4)+1):
                base[j] = value
                line.append(point_index(base))
            lines.append(dict(variable=VARIABLES[j], background={
                VARIABLES[i]:float(base[i]) for i in range(3) if i!=j}, indices=line))
    anchor_values = [np.linspace(low[i]+1, high[i]-1, 5) for i in active]
    if dataset=="circles_radius_holdout":
        anchor_values = [[6, 10, 11.5, 12, 13, 15, 17, 18, 18.5, 20, 23]]
    anchors, pairs = [], []
    for values in itertools.product(*anchor_values):
        base = center.copy()
        base[active] = values
        anchors.append(base.tolist())
        by_step = []
        for h in STEPS:
            diff = []
            for i in active:
                plus, minus = base.copy(), base.copy()
                minus[i] -= h
                plus[i] += h
                diff.append([point_index(minus), point_index(plus)])
            by_step.append(diff)
        pairs.append(by_step)
    return dict(dataset=dataset, variable_names=[VARIABLES[i] for i in active], domain=domain.tolist(), 
                parameter_order=list(VARIABLES), params=list(map(list,params)), lines=lines,
                anchors=anchors, pairs=pairs, derivative_steps_px=list(STEPS),
                line_step_px=.25, far_value_separation_fraction=.2, near_embedding_fraction_of_line_diameter=.01)


def input_images(dataset):
    directory = OUT / dataset / "scans" / "inputs"
    directory.mkdir(parents=True, exist_ok=True)
    design = make_design(dataset)
    path = directory/"images.npz"
    if path.exists():
        with np.load(path) as f:
            if not np.array_equal(f["params"], design["params"]):
                raise ValueError("Existing scan input parameter design differs")
            return design, f["pixels"]
    if dataset in ("circles_v1", "circles_radius_holdout"):
        renderer = CircleRenderer(64)
        pixels = np.stack([renderer.render(r) for _, _, r in design["params"]])
    else:
        from scripts.stage2_data import render_circle
        pixels = np.stack([render_circle(x,y,r) for x,y,r in design["params"]])
    tmp = directory/"images.tmp.npz"
    np.savez_compressed(tmp, pixels=pixels, params=np.array(design["params"]))
    write_json(directory/"design.json", design)
    tmp.replace(path)
    return design, pixels


def quantiles(array):
    vals = np.asarray(array)
    vals = vals[np.isfinite(vals)]
    if not vals.size:
        return dict(p05=None, median=None, p95=None)
    return dict(zip(("p05","median","p95"),np.quantile(vals,[.05,.5,.95]).tolist()))


def line_metrics(z, params):
    delta = np.diff(z,axis=0)
    speeds = np.linalg.norm(delta,axis=1) / np.diff(params)
    d = squareform(pdist(z))
    diameter = float(d.max())
    far = np.abs(params[:,None]-params[None,:]) >= .2*(params[-1]-params[0])
    far_pair = d[np.triu(far,1)]
    chord = z[-1]-z[0]
    chord_len = np.linalg.norm(chord)
    signed_chord = (z-z[0]) @ chord / chord_len if chord_len else np.zeros(len(z))
    adjacent = np.linalg.norm(delta,axis=1)
    signs = np.einsum("ij,ij->i",delta[1:],delta[:-1])
    nonzero = adjacent[1:]*adjacent[:-1]>0
    # A reversal along a chord or a sharp local turn alone is not a global self-intersection.
    return dict(diameter=diameter, speed_per_px=quantiles(speeds), zero_steps=int((adjacent==0).sum()),
                max_step_fraction=float(adjacent.max()/diameter) if diameter else None,
                separated_close_fraction=float(np.mean(far_pair <= .01*diameter)),
                far_min_distance_fraction=float(far_pair.min()/diameter) if diameter else None,
                reverse_chord_step_fraction=float(np.mean(np.diff(signed_chord)<0)) if chord_len else None,
                obtuse_turn_fraction=float(np.mean(signs[nonzero]<0)) if nonzero.any() else None,
                arc_to_chord=float(adjacent.sum()/chord_len) if chord_len else None)


def analyze_scan(directory, z, design):
    directory.mkdir(parents=True,exist_ok=True)
    params = np.asarray(design["params"])
    if not np.isfinite(z).all():
        raise ValueError(f"Nonfinite controlled scan: {directory}")
    lines = []
    for line in design["lines"]:
        ids = line["indices"]
        axis = VARIABLES.index(line["variable"])
        values = params[ids,axis]
        line_z = z[ids].astype(np.float64)
        stats = line_metrics(line_z, values)
        if design.get("dataset") == "circles_radius_holdout":
            stats["radius_intervals"] = {}
            for name, low, high in (("left",5,12), ("held_out",12,18), ("interior",13,17), ("right",18,24)):
                mask = (values>=low) & (values<=high)
                stats["radius_intervals"][name] = line_metrics(line_z[mask], values[mask])
            speeds = np.linalg.norm(np.diff(line_z, axis=0),axis=1) / np.diff(values)
            stats["boundary_speed_per_px"] = {}
            for boundary in (12, 18):
                index = np.flatnonzero(values==boundary)[0]
                stats["boundary_speed_per_px"][str(boundary)] = {
                    "left":float(speeds[index-1]),"right":float(speeds[index])}
        lines.append(dict(variable=line["variable"],background=line["background"],**stats))
    np.savez_compressed(directory/"trajectory.npz", z=z, params=params)
    pairs = np.asarray(design["pairs"])
    names = design["variable_names"]
    # shape: [anchor, half-step size, output coordinates, input factors]
    jac = (z[pairs[:,:,:,1]].astype(np.float64)-z[pairs[:,:,:,0]].astype(np.float64))
    jac = (jac/(2*np.array(STEPS)[None,:,None,None])).swapaxes(2,3)
    singular = np.linalg.svd(jac, compute_uv=False)
    singular = np.pad(singular,((0,0),(0,0),(0,len(names)-singular.shape[-1])))
    norm = np.linalg.norm(jac,axis=2)
    gram = jac.swapaxes(2,3) @ jac
    denom = norm[:,:,:,None]*norm[:,:,None,:]
    cosines = np.divide(gram,denom,out=np.full_like(gram,np.nan),where=denom>0)
    np.savez_compressed(directory/"jacobian.npz", anchors=design["anchors"], steps=STEPS,
                        variable_names=names, jacobian=jac.astype(np.float32),
                        singular=singular, cosine=cosines, sensitivity=norm)
    by_step = {}
    for j,h in enumerate(STEPS):
        sg = singular[:,j]
        ratio = np.divide(sg[:,-1],sg[:,0],out=np.zeros(len(sg)),where=sg[:,0]>0)
        by_step[str(h)] = dict(singular=[quantiles(sg[:,i]) for i in range(len(names))],
            relative_weakest=quantiles(ratio), zero_jacobian_fraction=float(np.mean(sg[:,0]==0)),
            sensitivities={k:quantiles(norm[:,j,i]) for i,k in enumerate(names)},
            absolute_direction_cosines={f"{a}/{b}":quantiles(np.abs(cosines[:,j,i,l]))
                for i,a in enumerate(names) for l,b in enumerate(names) if l>i})
    write_json(directory/"metrics.json",dict(variables=names, n_images=len(z), n_anchors=len(pairs),
               n_trajectories=len(lines), trajectories=lines, derivative=by_step))


def baseline_maps(flat, dataset):
    from scripts.evaluate_stage2 import stage2_analytic
    yield "pixels", flat
    analytic = stage2_analytic(flat)
    yield "gray_sum", analytic["gray_area"]
    for name, values in analytic.items():
        yield name, np.asarray(values).reshape(len(flat),-1)
    directory = (Path("outputs/rsl_v01/formal/baselines/models") if dataset=="circles_v1"
                 else OUT/dataset/"evaluation/baselines/models")
    pca = joblib.load(directory/"pca.joblib")
    pcs = (pca["space"].project(flat)-pca["center"]) @ pca["axes"]
    for dim in PCA_DIMS:
        yield f"pca_{dim}",pcs[:,:dim]
    for k in ISOMAP_K:
        state = joblib.load(directory/f"isomap_k{k}.joblib")
        vals = []
        for start in range(0,len(flat),128):
            block = isomap_input(state["space"],flat[start:start+128])
            vals.append(state["model"].transform(block))
        iso = np.concatenate(vals)
        for dim in ISOMAP_DIMS:
            yield f"isomap_k{k}_d{dim}",iso[:,:dim]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",choices=DOMAINS,required=True)
    p.add_argument("--groups",nargs="+",choices=GROUPS,default=GROUPS)
    p.add_argument("--seeds",nargs="+",type=int,default=(42,43,44))
    p.add_argument("--baseline-only",action="store_true")
    p.add_argument("--include-baselines",action="store_true")
    a=p.parse_args()
    torch.set_num_threads(2)
    design, pixels=input_images(a.dataset)
    flat=pixels.reshape(len(pixels),-1).astype(np.float32)/255.
    root=OUT/a.dataset
    if not a.baseline_only:
        train_root = Path("outputs/rsl_v01/formal") if a.dataset=="circles_v1" else root/"formal"
        for seed,group in itertools.product(a.seeds,a.groups):
            run=train_root/group/f"seed_{seed}"
            target=root/"scans"/group/run.name
            if (target/"metrics.json").exists():
                continue
            cfg=read_json(run/"config.json")
            state=read_json(run/"status.json")
            if state["status"]!="finished":
                raise ValueError(f"Awaiting frozen checkpoint: {run}")
            encoder=RSLEncoder(cfg["dim"],cfg["channels"],cfg["hidden"]).eval().requires_grad_(False)
            encoder.load_state_dict(torch.load(run/"checkpoints/final.pt",map_location="cpu",weights_only=True)["model"])
            z=extract(encoder,flat,"cpu")
            analyze_scan(target,z,design)
            print(f"Scan complete: {target}",flush=True)
    if a.include_baselines or a.baseline_only:
        for name, z in baseline_maps(flat,a.dataset):
            target=root/"scans/baselines"/name
            if not (target/"metrics.json").exists():
                analyze_scan(target,z,design)
            print(f"Baseline scan: {target}",flush=True)


if __name__=="__main__":
    main()
