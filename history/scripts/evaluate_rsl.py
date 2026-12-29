"""Extract frozen neural embeddings and run the independent post-selection evaluation."""
import argparse
import hashlib
import json
from pathlib import Path

from scripts.eval_runtime import configure
if __name__ == "__main__":
    configure()

import numpy as np
import torch

from models.rsl_encoder import RSLEncoder
from scripts.analyze_structure import analyze, collapse_metrics, distances
from scripts.eval_io import SPLITS, images, load_embeddings, read_json, store_embeddings, write_json


def extract(model, inputs, device):
    batches = []
    with torch.inference_mode():
        for lo in range(0, len(inputs), 128):
            batch = torch.from_numpy(np.array(inputs[lo:lo + 128], copy=True))
            batch = batch.reshape(-1, 1, 64, 64).to(device=device, memory_format=torch.channels_last)
            batches.append(model(batch).cpu().numpy())
    return np.concatenate(batches)


def longest_run(mask):
    best = current = 0
    for valid in mask:
        current = current + 1 if valid else 0
        best = max(best, current)
    return best


def trajectory(run, epoch):
    rows = [json.loads(line) for line in (run / "logs.jsonl").read_text().splitlines()]
    rows = [r for r in rows if 0 < r["epoch"] <= epoch]
    gradients = np.array([r["grad_norm"] for r in rows])
    if not rows:
        return dict(trained_epochs=0)
    med = np.median(gradients)
    result = dict(trained_epochs=len(rows), zero_gradient_longest_streak=longest_run(gradients == 0),
                  grad_min=float(gradients.min()), grad_max=float(gradients.max()),
                  grad_median=float(med), epochs_grad_over_100x_median=int((gradients > 100 * med).sum()),
                  epochs_with_nonfinite_gradient=int((~np.isfinite(gradients)).sum()))
    for key in ("trace", "mean_distance", "mean_norm"):
        values = np.array([r["val"][key] for r in rows])
        change = np.diff(values)
        result[key] = dict(min=float(values.min()), max=float(values.max()),
                           longest_increasing_transitions=longest_run(change > 0),
                           longest_decreasing_transitions=longest_run(change < 0))
    return result


def evaluate(run, checkpoint, device):
    cfg = read_json(run / "config.json")
    status = read_json(run / "status.json")
    expected_epoch = 0 if cfg["group"] == "A" else cfg["epochs"]
    if status["status"] != "finished" or status["epoch"] != expected_epoch:
        raise ValueError(f"Run has no frozen final model: {run}")
    root = Path(cfg["data_root"]).resolve()
    counts = dict(train=cfg["train_count"], val=cfg["val_count"], test=128) if cfg["phase"] == "smoke" else {}
    cached = run.parents[1] / "baselines/pixels/eval/final"
    if (cached / "analysis_input.json").exists() and Path(read_json(cached / "analysis_input.json")["data_root"]) == root:
        inputs, files = load_embeddings(cached / "embeddings")
        from datasets.circles import CircleDataset
        from scripts.eval_io import indices
        for s in SPLITS:
            ds = CircleDataset(root, s)
            if files[s] != [ds.files[i].name for i in indices(len(ds), counts.get(s))]:
                raise ValueError("Baseline pixel cache sample map does not match neural evaluation")
    else:
        pairs = {s: images(root, s, counts.get(s)) for s in SPLITS}
        inputs, files = ({s: pairs[s][i] for s in SPLITS} for i in (0, 1))
    model = RSLEncoder(dim=cfg["dim"], channels=cfg["channels"], hidden=cfg["hidden"])
    model.to(device=device, memory_format=torch.channels_last).eval().requires_grad_(False)
    cdir = run / "checkpoints"
    model.load_state_dict(torch.load(cdir / "initial.pt", map_location="cpu", weights_only=True)["model"])
    init_z = extract(model, inputs["test"], device)
    initial = collapse_metrics(init_z, distances(init_z, 2))
    for chosen in (("final", "best") if checkpoint == "both" else (checkpoint,)):
        path = cdir / f"{chosen}.pt"
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        target = run / "eval" / chosen
        if (target / "metrics.json").exists():
            old = read_json(target / "metrics.json")
            if old.get("checkpoint_sha256") == digest and old.get("status") == "ok":
                print(f"Already analyzed {target}", flush=True)
                continue
        state = torch.load(path, map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"])
        z = {s: extract(model, inputs[s], device) for s in SPLITS}
        store_embeddings(target / "embeddings", z, files)
        epoch = state["epoch"]
        metadata = dict(identifier=f"{cfg['group_id']}_seed_{cfg['seed']}_{chosen}", group=cfg["group_id"],
                        seed=cfg["seed"], alpha=cfg["alpha"], checkpoint=chosen, epoch=epoch,
                        checkpoint_sha256=digest, phase=cfg["phase"], p=cfg["p"],
                        training_trajectory=trajectory(run, epoch))
        write_json(target / "analysis_input.json", dict(data_root=str(root), metadata=metadata, initial=initial))
        result = analyze(target, root, inputs["test"], metadata, initial)
        print(f"{target}: {result['status']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True, nargs="+")
    parser.add_argument("--checkpoint", choices=("final", "best", "both"), default="both")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="cpu")
    args = parser.parse_args()
    device = args.device
    if device == "auto":
        device = ("cuda" if torch.cuda.is_available() else
                  "mps" if torch.backends.mps.is_available() else "cpu")
    torch.set_num_threads(2)
    for run in args.run_dir:
        evaluate(run, args.checkpoint, device)


if __name__ == "__main__":
    main()
