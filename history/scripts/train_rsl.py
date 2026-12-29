"""Image-only RSL training, with fixed validation batches and restartable checkpoints."""
import argparse
import json
import math
import os
import platform
import random
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from filelock import FileLock
from scipy.spatial.distance import pdist, squareform

from datasets.circles import CircleDataset
from losses import complexity_loss, objective, relation_loss
from models.rsl_encoder import RSLEncoder
from models.factory import build_encoder

GROUPS = {
    "A": ("A", 0., 2), "B": ("B", 0., 2), "C": ("C", 1., 2),
    "D001": ("D", .01, 2), "D01": ("D", .1, 2), "D1": ("D", 1., 2),
    "E0": ("E0", 0., 1), "E1": ("E1", .1, 1)
}


def dump(path: Path, data: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    os.replace(tmp, path)


def checkpoint(path: Path, data: dict) -> None:
    tmp = path.with_suffix(".tmp")
    torch.save(data, tmp)
    os.replace(tmp, path)


def load_images(root: Path, split: str, count: int) -> torch.Tensor:
    ds = CircleDataset(root, split)
    if count < 2 or count > len(ds):
        raise ValueError(f"{split}: sample count {count} outside [2,{len(ds)}]")
    ids = (range(len(ds)) if count == len(ds) else
           sorted(np.random.default_rng(20261124).choice(len(ds), count, replace=False)))
    images = torch.empty((count, 1, 64, 64), dtype=torch.float32)
    for i, idx in enumerate(ids):
        images[i] = ds[idx]
    return images


def select_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def diagnostics(z: torch.Tensor, previous: dict | None) -> dict:
    # Diagnostics use full fixed validation images; detach is outside the training graph.
    a = z.detach().cpu().double().numpy()
    center = a-a.mean(axis=0)
    covariance = center.T @ center / (len(a)-1)
    eigen = np.maximum(np.linalg.eigvalsh(covariance)[::-1], 0)
    trace = float(eigen.sum())
    prob = eigen / max(trace, 1e-8)
    entropy = float(-(prob * np.log(prob+1e-8)).sum())
    distance = pdist(a)
    mean_distance = float(distance.mean())
    std = np.sqrt(np.maximum(covariance.diagonal(), 0))
    threshold = max(1e-8, .001 * (previous["mean_distance"] if previous else mean_distance))
    neighbors = squareform(distance)
    np.fill_diagonal(neighbors, np.inf)
    norm = float(np.linalg.norm(a, axis=1).mean())
    result = dict(trace=trace, max_ratio=float(prob.max()), effective_rank=math.exp(entropy),
                  spectral_entropy=entropy, mean_distance=mean_distance, std_mean=float(std.mean()),
                  mean_norm=norm, eigenvalues=eigen.tolist(), std_by_dim=std.tolist(),
                  unique=len(np.unique(a, axis=0)), all_identical=bool(np.all(a==a[0])),
                  zero_distance_fraction=float(np.mean(distance==0)), near_threshold=threshold,
                  near_neighbor_fraction=float(np.mean(neighbors.min(axis=1)<=threshold)),
                  near_pair_fraction=float(np.mean(distance<=threshold)), finite=bool(np.isfinite(a).all()))
    for key in ("mean_distance","trace","mean_norm","std_mean"):
        val = (previous or result)[key]
        result[key+"_relative_initial"] = result[key]/val if val > 0 else None
    return result


def batch_ids(order: torch.Tensor, batch_size: int):
    batches = list(order.split(batch_size))
    if len(batches[-1]) == 1:
        batches[-2:] = [torch.cat(batches[-2:])]
    return batches


def run_epoch(model, cache, cfg, optimizer, epoch, reference=None, evaluate=False):
    train = optimizer is not None
    model.train(train)
    n = len(cache)
    order = (torch.randperm(n, generator=torch.Generator().manual_seed(cfg["seed"]+epoch))
             if train else torch.arange(n))
    device = next(model.parameters()).device
    stats = np.zeros(4)
    grad_max = 0.
    outputs = []
    for ids in batch_ids(order, cfg["batch_size"]):
        x = cache[ids].to(device, memory_format=torch.channels_last)
        if train:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(train):
            z = model(x)
            with torch.set_grad_enabled(train and cfg["group"] != "C"):
                rel = relation_loss(x, z, p=cfg["p"], eps=cfg["eps"])
            with torch.set_grad_enabled(train and cfg["group"] in ("C","D","E1")):
                ent = complexity_loss(z, eps=cfg["eps"])
            loss = objective(cfg["group"], rel, ent, cfg["alpha"])
            grad = z.new_zeros(())
            if train:
                loss.backward()
                grad = torch.linalg.vector_norm(torch.stack(
                    [p.grad.norm() for p in model.parameters() if p.grad is not None]))
            values = torch.stack([rel, ent, loss, grad]).detach().cpu().double().numpy()
            if not np.isfinite(values).all() or not torch.isfinite(z).all().item():
                raise FloatingPointError(f"epoch={epoch}, first batch index={ids[0]}, values={values}")
            if train:
                optimizer.step()
        stats += len(ids)*values
        grad_max = max(grad_max, float(values[-1]))
        if evaluate:
            outputs.append(z.detach().cpu())
    stats /= n
    summary = dict(zip(("relation","complexity","total","grad_norm"),stats.tolist()))
    summary["grad_norm_max"] = grad_max
    if evaluate:
        summary.update(diagnostics(torch.cat(outputs), reference))
    return summary


def run(cfg: dict, run_dir: Path, train_images, validation, resume: bool) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    with FileLock(str(run_dir / "run.lock"), timeout=0):
        train_locked(cfg, run_dir, train_images, validation, resume)


def train_locked(cfg, directory, images, validation, resume):
    cdir = directory / "checkpoints"
    cdir.mkdir(exist_ok=True)
    config_file = directory / "config.json"
    log = directory / "logs.jsonl"
    budget=0 if cfg["group"]=="A" else cfg["epochs"]
    if config_file.exists():
        if json.loads(config_file.read_text(encoding="utf-8")) != cfg:
            raise ValueError(f"Config differs; choose a separate --output: {directory}")
        if not resume:
            raise FileExistsError(f"Existing run; use --resume: {directory}")
        if (cdir/"final.pt").exists():
            status_file=directory/"status.json"
            status=json.loads(status_file.read_text()) if status_file.exists() else {}
            if status.get("status")!="finished" or status.get("epoch")!=budget:
                final=torch.load(cdir/"final.pt",map_location="cpu",weights_only=False)
                if final["epoch"] != budget:
                    raise ValueError("Final checkpoint does not match configured epoch budget")
                dump(status_file,dict(status="finished",epoch=budget,recovered=True))
            return
    else:
        dump(config_file,cfg)
    device = select_device(cfg["device"])
    torch.set_num_threads(cfg["threads"])
    random.seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    if device.type == "cuda":
        torch.cuda.manual_seed_all(cfg["seed"])
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.cuda.reset_peak_memory_stats()
    model = build_encoder(cfg).to(
        device=device,memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    dump(directory/"environment.json", dict(python=sys.version,platform=platform.platform(),
        torch=torch.__version__,cuda_runtime=torch.version.cuda,numpy=np.__version__,device=str(device),
        device_name=torch.cuda.get_device_name(device) if device.type=="cuda" else platform.processor(),
        params=sum(p.numel() for p in model.parameters()),dtype="float32",threads=cfg["threads"],
        tf32=False,cudnn_version=torch.backends.cudnn.version(),python_executable=sys.executable,
        torch_location=torch.__file__))
    epoch = 0
    def state():
        return dict(epoch=epoch, model=model.state_dict(),optimizer=opt.state_dict())
    if not (cdir/"initial.pt").exists():
        checkpoint(cdir/"initial.pt",state())
    saved = sorted(cdir.glob("epoch_*.pt"))
    next_epoch = 0
    if saved:
        snapshot = torch.load(saved[-1],map_location=device,weights_only=False)
        model.load_state_dict(snapshot["model"])
        opt.load_state_dict(snapshot["optimizer"])
        next_epoch = snapshot["epoch"]+1
        if "best" in snapshot:
            checkpoint(cdir/"best.pt",snapshot["best"])
    if log.exists():
        # Retain the entire prior attempt; replay only from the last durable boundary.
        old = log.with_name("logs_before_resume_"+str(time.time_ns())+".jsonl")
        log.rename(old)
        with log.open("w",encoding="utf-8") as f:
            for line in old.read_text(encoding="utf-8").splitlines():
                try:
                    row=json.loads(line)
                except json.JSONDecodeError:
                    continue
                if row["epoch"] < next_epoch:
                    f.write(line+"\n")
    previous_rows=[json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
    reference=previous_rows[0]["val"] if previous_rows else None
    best_score=min((row["val"]["total"] for row in previous_rows if row["epoch"]>0),default=float("inf"))
    if next_epoch==budget+1 and previous_rows and previous_rows[-1]["epoch"]==budget:
        checkpoint(cdir/"final.pt",dict(epoch=budget,model=model.state_dict(),optimizer=opt.state_dict()))
        dump(directory/"status.json",dict(status="finished",epoch=budget,recovered=True))
        return
    try:
        for epoch in range(next_epoch,budget+1):
            start=time.perf_counter()
            train_stats=run_epoch(model,images,cfg,opt if epoch else None,epoch)
            val=run_epoch(model,validation,cfg,None,epoch,reference,evaluate=True)
            if reference is None:
                reference=val
            row=dict(epoch=epoch,train=train_stats,val=val,grad_norm=train_stats["grad_norm"],
                     lr=opt.param_groups[0]["lr"],seconds=time.perf_counter()-start,
                     memory_mib=torch.cuda.max_memory_allocated()/2**20 if device.type=="cuda" else None)
            with log.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row,allow_nan=False)+"\n")
            if (epoch and val["total"]<best_score) or budget==0:
                best_score=val["total"]
                checkpoint(cdir/"best.pt",state())
            if epoch>0 and epoch % cfg["checkpoint_every"]==0:
                best=torch.load(cdir/"best.pt",map_location="cpu",weights_only=False)
                checkpoint(cdir/f"epoch_{epoch:04}.pt",dict(state(),best={
                    "epoch":best["epoch"],"model":best["model"]}))
            if epoch==budget:
                checkpoint(cdir/"final.pt",state())
            status=dict(status="finished" if epoch==budget else "running",epoch=epoch,
                        time=datetime.now().isoformat(),epoch_seconds=row["seconds"])
            dump(directory/"status.json",status)
            if epoch in (0,1,budget) or epoch%10==0:
                print(f"{directory} epoch {epoch}/{budget}: val {val['total']:.6g}, "
                      f"rank {val['effective_rank']:.4g}, {row['seconds']:.2f}s",flush=True)
    except BaseException as exc:
        checkpoint(cdir/f"failure_{epoch:04}_{time.time_ns()}.pt",state())
        dump(directory/"status.json",dict(status="failed",epoch=epoch,error=repr(exc)))
        raise


def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",type=Path,default=Path("configs/rsl_v01.json"))
    parser.add_argument("--groups",nargs="+",choices=GROUPS,default=list(GROUPS))
    parser.add_argument("--seeds",nargs="+",type=int)
    parser.add_argument("--smoke",action="store_true")
    parser.add_argument("--resume",action="store_true")
    parser.add_argument("--device",choices=("auto","cpu","cuda","mps"))
    parser.add_argument("--output")
    parser.add_argument("--data-root",help="Independent image-only root for a separately defined protocol")
    parser.add_argument("--alpha",type=float,help="Override joint weight for a single selected D/E1 group")
    args=parser.parse_args()
    base=json.loads(args.config.read_text(encoding="utf-8"))
    for key in ("device","output","data_root"):
        if getattr(args,key) is not None:
            base[key]=getattr(args,key)
    if args.alpha is not None and (len(args.groups)!=1 or GROUPS[args.groups[0]][0] not in ("D","E1")):
        parser.error("--alpha requires one joint group")
    if args.smoke:
        base.update(epochs=3,train_count=512,val_count=128)
    root=Path(base["data_root"]).resolve()
    base["data_root"]=str(root)
    phase="smoke" if args.smoke else "formal"
    train_images=load_images(root,"train",base["train_count"])
    validation=load_images(root,"val",base["val_count"])
    failures=[]
    for seed in (args.seeds or base["seeds"]):
        for name in args.groups:
            group,alpha,p=GROUPS[name]
            if name in ("D01","E1"):
                alpha=base["alpha"]
            if args.alpha is not None:
                alpha=args.alpha
            cfg=dict(base,group=group,group_id=name,alpha=alpha,p=p,seed=seed,phase=phase)
            path=Path(base["output"])/phase/name/f"seed_{seed}"
            try:
                run(cfg,path,train_images,validation,args.resume)
            except (FloatingPointError, RuntimeError) as error:
                if not (path/"status.json").exists() or json.loads((path/"status.json").read_text()).get("status")!="failed":
                    raise
                print(f"Recorded failed run {path}: {error}",flush=True)
                failures.append(str(path))
    if failures:
        raise SystemExit("Failed runs: "+", ".join(failures))


if __name__=="__main__":
    main()
