"""Small B1.9 two-disk bridge, fit and rescore kept separate.

Call run(seed, out, mode="train") or run(seed, out, mode="rescore").
Uses the original CNN and the existing train autocorrelations. Neither
test-time autocorrelations nor test-time batch statistics enter a network.
"""
from __future__ import annotations

from hashlib import sha256
import json
import math
from pathlib import Path
import time

import numpy as np
from scipy import ndimage
import torch
from torch import nn

from models.rsl_encoder import RSLEncoder

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "B19" / "data"
GROUPS = ("SUP", "SSL", "RSL")
N, N_PROBE, EPOCHS, BATCH = 1024, 512, 10, 32
STEPS = N * EPOCHS // BATCH
RIDGE = 1.0


def _load(split, suffix=""):
    path = DATA / f"b19_two_obj_{split}{suffix}.npy"
    key = path.relative_to(ROOT).as_posix()
    expected = json.loads((DATA.parent / "manifest.json").read_text("utf-8"))["files"]
    if sha256(path.read_bytes()).hexdigest() != expected[key]["sha256"]:
        raise ValueError(f"B19 source mismatch: {key}")
    return np.load(path, allow_pickle=False)


def _images(x):
    return torch.from_numpy(x[:, None]).float().div_(255.0)


def _law():
    return nn.Sequential(nn.Linear(1, 16), nn.Tanh(), nn.Linear(16, 1))


class _Bridge(nn.Module):
    def __init__(self, group):
        super().__init__()
        self.enc = RSLEncoder(dim=128, channels=(16, 32, 64), hidden=256)
        self.bn = nn.BatchNorm1d(128, affine=False)
        if group == "SSL":
            self.head = nn.Linear(128, 16 * 16)
        else:
            self.head = nn.Linear(128, 4)
            nn.init.zeros_(self.head.weight)
            with torch.no_grad():
                self.head.bias.copy_(torch.tensor([0., 0., 1., 0.]))
        if group == "RSL":
            self.self_law, self.cross_law = _law(), _law()
            a = torch.arange(8) * (math.pi / 8)
            s = torch.arange(32, dtype=torch.float32)
            self.register_buffer("s", s[None, None, :])
            self.register_buffer("x", a.cos()[:, None] * s)
            self.register_buffer("y", a.sin()[:, None] * s)

    @staticmethod
    def distance(raw):
        return (20.0 + 6.0 * raw[:, 1]).clamp(5.0, 40.0)

    def curves(self, raw):
        r = (math.log(6.5) + 0.4 * raw[:, 0]).clamp(0.5, 3.0).exp()[:, None, None]
        d = self.distance(raw)[:, None, None]
        a = 0.5 * torch.atan2(raw[:, 3], raw[:, 2] + 1.e-6)[:, None, None]
        dx, dy = d * a.cos(), d * a.sin()

        def cross(x, y):
            q = (x.square() + y.square() + 1.e-4).sqrt() / r
            return torch.sigmoid(3.0 * self.cross_law(q[..., None]).squeeze(-1))

        primary = torch.sigmoid(3.0 * self.self_law((self.s / r)[..., None]).squeeze(-1))
        # Autocorrelation is even. Both signs share a single cross-peak law.
        return primary + 0.5 * (cross(self.x - dx, self.y - dy) +
                                cross(self.x + dx, self.y + dy))


def _digest(tensors):
    h = sha256()
    for t in tensors:
        h.update(t.detach().contiguous().numpy().tobytes())
    return h.hexdigest()


@torch.no_grad()
def _encode(net, x):
    net.eval()
    return torch.cat([net.enc(b) for b in x.split(64)])


def _fit_probe(z, d):
    # Exact ridge solution standardized on the 512 training examples only.
    z, d = z.double(), d.double()
    mu, sd = z.mean(0), z.std(0, unbiased=False).clamp_min(1.e-8)
    x = (z - mu) / sd
    gram = x.T @ x + RIDGE * torch.eye(x.shape[1], dtype=x.dtype)
    w = torch.linalg.solve(gram, x.T @ (d - d.mean()))
    return {"mu": mu, "sd": sd, "w": w, "intercept": d.mean()}


def _fit(seed, group, x, code_digest):
    torch.manual_seed(seed)
    model = _Bridge(group)
    initial = _digest(model.enc.parameters())
    gen = torch.Generator().manual_seed(seed + 19795)
    batches = torch.stack([torch.randperm(N, generator=gen) for _ in range(EPOCHS)])
    start = time.perf_counter()
    if group == "SUP":
        target = torch.from_numpy(_load("train", "_meta")[:, 2]).float()
    elif group == "SSL":
        target = torch.nn.functional.avg_pool2d(x, 4).flatten(1)
    else:
        target = torch.from_numpy(_load("train", "_16ray")[:, ::2, :].copy())
        sv = target.std(unbiased=False).clamp_min(1.e-6)

    opt = torch.optim.AdamW(model.parameters(), lr=1.e-3, weight_decay=1.e-4)
    status, step = "ok", 0
    for step, ix in enumerate(batches.view(-1, BATCH), start=1):
        ratio = step / 25 if step <= 25 else 0.55 + 0.45 * math.cos(
            math.pi * (step - 25) / (STEPS - 25))
        opt.param_groups[0]["lr"] = 1.e-3 * ratio
        out = model.head(model.bn(model.enc(x[ix])))
        if group == "SUP":
            loss = ((model.distance(out) - target[ix]) / 6.0).square().mean()
        elif group == "SSL":
            loss = (out - target[ix]).square().mean()
        else:
            loss = ((model.curves(out) - target[ix]) / sv).square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        norm = nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if not torch.isfinite(norm) or not torch.isfinite(loss):
            status = "nonfinite_train"
            break
        opt.step()
    seconds = time.perf_counter() - start
    probe_start = time.perf_counter()
    probe = None
    if status == "ok":
        z = _encode(model, x[:N_PROBE])
        if torch.isfinite(z).all():
            d = torch.from_numpy(_load("train", "_meta")[:N_PROBE, 2])
            probe = _fit_probe(z, d)
        else:
            status = "nonfinite_encoder"
    return dict(seed=seed, group=group, model=model.state_dict(), probe=probe,
                status=status, seconds=seconds, probe_seconds=time.perf_counter() - probe_start,
                init_sha=initial, order_sha=_digest([batches]), code_sha=code_digest,
                steps=step, fit_params=sum(p.numel() for p in model.parameters()),
                encoder_params=sum(p.numel() for p in model.enc.parameters()))


def _centroid_distance(im):
    """Intensity-weighted centers of 4-connected components, no learned state."""
    labels, n = ndimage.label(im > 0)
    if n == 2:
        c1, c2 = np.asarray(ndimage.center_of_mass(im, labels, [1, 2]))
        return float(np.linalg.norm(c1 - c2)), 0
    # Never drop a difficult image. Deterministic two-cluster fallback.
    points = np.argwhere(im > 0).astype(float)
    w = im[im > 0].astype(float)
    centered = points - np.average(points, axis=0, weights=w)
    axis = np.linalg.eigh((centered * w[:, None]).T @ centered)[1][:, -1]
    mask = (centered @ axis) >= 0
    for _ in range(10):
        c1 = np.average(points[mask], axis=0, weights=w[mask])
        c2 = np.average(points[~mask], axis=0, weights=w[~mask])
        mask = np.sum((points - c1)**2, axis=1) <= np.sum((points - c2)**2, axis=1)
    return float(np.linalg.norm(c1 - c2)), 1


def _metrics(pred, y, prefix):
    keys = [prefix + "_" + name for name in ("rmse", "mae", "pred_sd", "bias", "pearson")]
    if pred is None or not np.isfinite(pred).all():
        return dict.fromkeys(keys, None)
    err = pred - y
    vals = [float(np.sqrt(np.mean(err**2))), float(np.abs(err).mean()),
            float(pred.std()), float(err.mean()),
            float(np.corrcoef(pred, y)[0, 1]) if pred.std() > 1.e-12 else None]
    return dict(zip(keys, vals))


@torch.no_grad()
def _score(rec, x, y):
    group = rec["group"]
    model = _Bridge(group)
    model.load_state_dict(rec["model"], strict=True)
    z = _encode(model, x)
    p = rec["probe"]
    direct, probe, saturated = None, None, None
    status = rec["status"]
    if p is not None:
        probe = (((z.double() - p["mu"]) / p["sd"]) @ p["w"] + p["intercept"]).numpy()
        if group != "SSL":
            direct = model.distance(model.head(model.bn(z))).numpy().astype(float)
            saturated = float(np.mean((direct <= 5) | (direct >= 40)))
        if not np.isfinite(probe).all() or (direct is not None and not np.isfinite(direct).all()):
            status = "nonfinite_eval"
    row = {k: rec[k] for k in ("seed", "group", "steps", "seconds", "probe_seconds",
                              "fit_params", "encoder_params", "init_sha", "order_sha")}
    row.update(status=status, n_train_labels=min(N, rec["steps"] * BATCH) if group == "SUP" else 0,
               n_probe_labels=N_PROBE if p is not None else 0, n_train_images=N, n_fallback=0,
               n_train_draws=rec["steps"] * BATCH, direct_at_bound_rate=saturated)
    row.update(_metrics(probe, y, "probe"))
    row.update(_metrics(direct, y, "direct"))
    row["rmse"] = row["probe_rmse"]
    return row


def run(seed, out, mode="train"):
    """Return three paired networks and one deterministic analytical reference.

    Training resumes only identical checkpoints. Use a fresh output directory
    for a genuine from-scratch run. Rescore never writes files or refits probes.
    """
    seed, out = int(seed), Path(out)
    if mode not in ("train", "rescore"):
        raise ValueError(mode)
    if mode == "train":
        out.mkdir(parents=True, exist_ok=True)
    split = "val" if seed == 31900 else "test"
    code_digest = sha256(Path(__file__).read_bytes()).hexdigest()
    train = _load("train")
    if train.shape != (N, 64, 64):
        raise ValueError("unexpected two-disk train set")
    checkpoints = []
    for group in GROUPS:
        path = out / f"bridge_{seed}_{group}.pt"
        if mode == "train" and not path.exists():
            record = _fit(seed, group, _images(train), code_digest)
            pending = path.with_suffix(".tmp")
            torch.save(record, pending)
            pending.replace(path)
        rec = torch.load(path, map_location="cpu", weights_only=True)
        if (rec["seed"], rec["group"], rec["code_sha"]) != (seed, group, code_digest):
            raise ValueError(f"checkpoint provenance mismatch: {path}")
        checkpoints.append(rec)
    if len({(r["init_sha"], r["order_sha"]) for r in checkpoints}) != 1:
        raise ValueError("unpaired initialization or order")
    # No evaluation images or labels until all training and readouts are locked.
    images = _load(split)
    hashes = {sha256(im).digest() for block in (train, images) for im in block}
    if len(hashes) != N + len(images):
        raise ValueError("duplicate bridge images")
    x, y = _images(images), _load(split, "_meta")[:, 2]
    rows = [_score(rec, x, y) for rec in checkpoints]
    distances, fallback = zip(*[_centroid_distance(i) for i in images])
    baseline = dict(seed=seed, group="ANALYTIC", status="ok", steps=0, seconds=0.0,
                    probe_seconds=0.0, fit_params=0, encoder_params=0, init_sha=None, order_sha=None,
                    n_train_labels=0, n_probe_labels=0, n_train_images=0, n_train_draws=0,
                    n_fallback=sum(fallback), direct_at_bound_rate=None)
    baseline.update(_metrics(None, y, "probe"))
    baseline.update(_metrics(np.asarray(distances), y, "direct"))
    baseline["rmse"] = baseline["direct_rmse"]
    rows.append(baseline)
    for row in rows:
        row.update(split=f"b19_two_obj_{split}", n_test_labels=len(y) if split == "test" else 0,
                   n_val_labels=len(y) if split == "val" else 0, n_select_labels=0,
                   n_law_select_labels=0, n_calib_labels=0,
                   n_physical_map_labels=row["n_probe_labels"],
                   n_unique_train_and_probe_labels=max(row["n_train_labels"], row["n_probe_labels"]))
    return rows
