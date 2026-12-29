"""Shared utilities, data loaders, head builders, and frozen scoring for RSL v0.2 Stage B1.5.

Never imports B14/data.py, B14/train.py, or B14/score.py (which have side effects or write to B14/).
Historical directories are strictly read-only.
"""
from __future__ import annotations

import datetime
import hashlib
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from scripts.stage_b1_1.metrics import (
    diff,
    probe,
    radii,
    recall,
    retrieve,
    rms,
    stats,
)
from scripts.stage_b1_2 import base as old
from scripts.stage_b1_2.stats import S as DIAG_S, corr
from scripts.stage_b1_2.visual import encoder as load_d01_encoder
from scripts.stage_b1_3.design import ARCH, BUDGET, SEEDS, SH, SPARSE
from scripts.stage_b1_3.train import Extension, l, make

ROOT = Path(__file__).resolve().parents[1]
B14_DIR = Path("B14")
B14_DATA = B14_DIR / "data"
B14_W = B14_DIR / "weights"
B14_EVAL = B14_DIR / "eval"

B15_DIR = Path("B15")
B15_DATA = B15_DIR / "data"
B15_W = B15_DIR / "weights"
B15_RES = B15_DIR / "results"
B15_FIG = B15_DIR / "figures"
B15_LOG = B15_DIR / "logs"
B15_OUT = B15_DIR / "output"

for _d in (B15_DIR, B15_DATA, B15_W, B15_RES, B15_FIG, B15_LOG, B15_OUT):
    _d.mkdir(parents=True, exist_ok=True)

ID = old.ID
OOD = old.OOD
VISUAL = ["disk", "background", "foreground", "contrast", "position", "aa", "gradient", "mixed"]
TESTS = ["fresh", "shift", "gap"] + VISUAL


def sha(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fp:
        for chunk in iter(lambda: fp.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def digest(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def read_json(path: str | Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_json(path: str | Path, obj) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(p)


def save_csv(path: str | Path, rows) -> pd.DataFrame:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    df = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
    tmp = p.with_suffix(p.suffix + ".tmp")
    df.to_csv(tmp, index=False)
    tmp.replace(p)
    return df


def now_iso() -> str:
    return datetime.datetime.now().astimezone().isoformat()


def load_cp(path: str | Path) -> dict:
    return torch.load(path, map_location="cpu", weights_only=True)


def normalize_features(z: np.ndarray, norm_dict: dict) -> torch.Tensor:
    mean = np.asarray(norm_dict["mean"], dtype=np.float64)
    scale = float(norm_dict["scale"])
    return torch.tensor((z - mean) / scale, dtype=torch.float32)


def raw_curve_batch(images_uint8: np.ndarray) -> np.ndarray:
    """Compute raw (no border subtraction) 64-point axial autocorrelation normalized by zero-lag."""
    out = []
    for i in range(0, len(images_uint8), 64):
        x = images_uint8[i : i + 64].astype(np.float64) / 255.0
        q = corr(x)
        q00 = np.maximum(q[:, 0, 0, None], 1e-12)
        out.append(((q[:, 0, :64] + q[:, :64, 0]) / 2.0) / q00)
    return np.concatenate(out, axis=0)


def border_curve_batch(images_uint8: np.ndarray) -> np.ndarray:
    """Compute border-median-subtracted 64-point axial autocorrelation normalized by zero-lag."""
    out = []
    for i in range(0, len(images_uint8), 64):
        z = images_uint8[i : i + 64].astype(np.float64) / 255.0
        border = np.concatenate([z[:, 0], z[:, -1], z[:, 1:-1, 0], z[:, 1:-1, -1]], axis=1)
        b = np.median(border, axis=1)
        q = corr(z - b[:, None, None])
        q00 = np.maximum(q[:, 0, 0, None], 1e-12)
        out.append(((q[:, 0, :64] + q[:, :64, 0]) / 2.0) / q00)
    return np.concatenate(out, axis=0)


def marginals_batch(images_uint8: np.ndarray) -> np.ndarray:
    """Compute row-mean (64) + col-mean (64) = 128-dim marginal profile per image in [0, 1]."""
    x = images_uint8.astype(np.float32) / 255.0
    row_m = x.mean(axis=2)  # (N, 64)
    col_m = x.mean(axis=1)  # (N, 64)
    return np.concatenate([row_m, col_m], axis=1)


def b14_arr(k: str, ext: str = "") -> np.ndarray:
    return np.load(B14_DATA / f"{k}{ext}.npy")


def b14_attr(k: str) -> np.ndarray:
    return b14_arr(k, "_meta")


@lru_cache(maxsize=None)
def b14_dataset(k: str):
    """Read-only loader matching B14/score.py dataset(k)."""
    im = b14_arr(k)
    r = b14_attr(k)[:, 0]
    c = b14_arr(k, "_curve")
    obs = []
    for start in range(0, len(im), 64):
        x = im[start : start + 64] / 255.0
        q = corr(x)
        obs.append(np.c_[(q[:, 0, :64] + q[:, :64, 0]) / 2.0, q[:, DIAG_S, DIAG_S]] / q[:, 0, 0, None])
    with np.load(B14_DATA / f"{k}_pairs.npz") as z:
        return r, z["quad"], z["cand"], np.concatenate(obs, axis=0), c


def strata(r: np.ndarray, q: np.ndarray) -> dict[str, np.ndarray]:
    a, b, c, d = q.T
    mag = abs(r[b] - r[a])
    gap = (r >= 12) & (r <= 18)
    base = ~gap[a] & ~gap[b]
    return dict(
        small=mag < 2,
        medium=(mag >= 2) & (mag <= 3),
        large=mag > 3,
        positive=r[b] > r[a],
        negative=r[b] < r[a],
        edge=(r[d] <= 6) | (r[d] >= 23),
        low=r[c] < 12,
        mid=gap[c],
        high=r[c] > 18,
        deep=((r[q] >= 13) & (r[q] <= 17)).all(1),
        C_only=base & gap[c] & ~gap[d],
        D_only=base & gap[d] & ~gap[c],
        cross=((r[c] < 12) & (r[d] > 18)) | ((r[d] < 12) & (r[c] > 18)),
    )


def error_stats(e: np.ndarray) -> dict:
    v = np.abs(e)
    p = np.percentile(v, [50, 90, 95, 99])
    return dict(
        n=len(e),
        rmse=rms(e),
        mae=float(v.mean()),
        p50=float(p[0]),
        p90=float(p[1]),
        p95=float(p[2]),
        p99=float(p[3]),
        worst=float(v.max()),
        failure=float((v > 0.5).mean()),
    )


def grade_rows(base: dict, x: np.ndarray, u: np.ndarray, train: np.ndarray, positive: bool):
    """Exact replica of B14/score.py grade() without writing any files."""
    k = base["test"]
    r, q, cand, _, _ = b14_dataset(k)
    a, b, c, d = q.T
    x = np.asarray(x, dtype=float)
    u = np.asarray(u, dtype=float)
    if x.ndim == 1:
        x = x[:, None]
    if u.ndim == 1:
        u = u[:, None]
    decode = probe(x, train, True)
    rank = retrieve(u, diff, q, cand)
    delta = u[b] - u[a]
    out = u[c] + delta
    pred = decode(out)
    e = pred - r[d]
    single = decode(u) - r
    rev = decode(u[d] - delta) - r[c]

    g = np.random.default_rng(763)
    i, j = g.integers(len(x), size=(2, 4096))
    qt = x[j] - x[i]
    g = np.random.default_rng(65)
    other = u[c] + g.normal(size=delta.shape) * qt.std(0) + qt.mean(0)
    null = [rms(decode(z) - r[d]) for z in (u[c], other, u[c] + delta[g.permutation(len(q))])]

    groups = strata(r, q)
    worst = 0.0
    detail = []
    for name, ix in groups.items():
        if ix.any():
            detail.append(dict(**base, subset=name, **error_stats(e[ix]), **recall(rank[ix]), point=rms(single[d[ix]])))
            worst = max(worst, rms(e[ix]))

    metric = dict(
        **base,
        **error_stats(e),
        **recall(rank),
        reverse=rms(rev),
        single=rms(single),
        point=rms(single[d]),
        linear=rms(probe(x, train, False)(u) - r),
        train_var=float(x.var(0).sum()),
        invalid=float((out <= 0).mean()) if positive else 0.0,
        zero=null[0],
        random=null[1],
        shuffle=null[2],
        worst_group=worst,
        match=rms(r[c] + r[b] - r[a] - r[d]),
    )

    comp = []
    if k == "fresh":
        dr = r[b] - r[a]
        last = r[c] + 16 * dr
        common = (last >= 5) & (last <= 24)
        order = r.argsort()
        assert common.sum() > 0
        for L0 in [1, 2, 4, 8, 16]:
            exact = r[c] + L0 * dr
            h = u[c] + L0 * delta
            estimate = decode(h)
            idx = r[order].searchsorted(exact).clip(1, len(r) - 1)
            z = order[idx - (np.abs(exact - r[order[idx - 1]]) < np.abs(exact - r[order[idx]])).astype(int)]
            for label, ix in [("all", (exact >= 5) & (exact <= 24)), ("common", common)]:
                comp.append(
                    dict(
                        **base,
                        length=L0,
                        cohort=label,
                        **error_stats((estimate - exact)[ix]),
                        quant=rms((r[z] - exact)[ix]),
                        matched=rms((estimate - r[z])[ix]),
                        invalid=float((h[ix] <= 0).mean()) if positive else 0.0,
                    )
                )
    return metric, detail, comp


def probes_rows(base: dict, z_train: np.ndarray, z_test: np.ndarray) -> list[dict]:
    """Fit OLS & tanh32 probes on B14 mixtrain (2048) -> evaluate on B14 mixed (512)."""
    y = b14_attr("mixtrain")
    v = b14_attr("mixed")
    z_train = np.asarray(z_train, dtype=float)
    z_test = np.asarray(z_test, dtype=float)
    if z_train.ndim == 1:
        z_train = z_train[:, None]
    if z_test.ndim == 1:
        z_test = z_test[:, None]
    rows = []
    for j, name in enumerate(["radius", "x", "y", "fg", "bg", "contrast"]):
        for non in [False, True]:
            out = probe(z_train, y[:, j], non)(z_test)
            rows.append(
                dict(
                    **base,
                    attribute=name,
                    probe="tanh32" if non else "OLS",
                    rmse=rms(out - v[:, j]),
                    r2=float(1.0 - ((out - v[:, j]) ** 2).mean() / v[:, j].var()),
                )
            )
    return rows


def fit_scale_k(a_train: np.ndarray, r_train: np.ndarray) -> tuple[float, float]:
    """Fit linear slope k and intercept b: a ≈ k * r + b on training rows."""
    a = np.asarray(a_train, dtype=np.float64).ravel()
    r = np.asarray(r_train, dtype=np.float64).ravel()
    k, b = np.polyfit(r, a, 1)
    return float(k), float(b)


class Alt(Extension):
    """Exact copy of B14/train.py Alt plus B1.5 head families."""

    def __init__(self, n: str, s: int):
        base_name = "PositiveFree" if n in ("Free49", "Free64") else n
        super().__init__(base_name, s)
        self.name = n
        self.ratio = n not in ("Free49", "Free64")
        if n == "RatioLinear":
            torch.manual_seed(s)
            self.h = nn.Linear(128, 1)
            self.ratio = True

    def pred(self, u: torch.Tensor, sc: torch.Tensor) -> torch.Tensor:
        if self.name in ("Free49", "Free64"):
            sc_safe = sc.clamp(min=0.25)
            inp = torch.stack(
                [u.expand(-1, len(sc)), (torch.log2(sc_safe) / 2.0 - 1.0).expand(len(u), -1)],
                dim=-1,
            )
            return self.F(inp)
        if self.name in ("Log", "Log64"):
            return self.F((torch.log(sc) - torch.log(self.scale(u))).unsqueeze(-1))
        if self.name == "Additive64":
            return self.F(((sc - self.scale(u)) / 8.0).unsqueeze(-1))
        # RatioLinear or default ratio
        return self.F((sc / self.scale(u)).unsqueeze(-1))

    def loss(self, x: torch.Tensor, y: torch.Tensor, sc: torch.Tensor) -> torch.Tensor:
        return (self.pred(self.h(x), sc) - y).square().mean()


def build_head(n: str, s: int) -> nn.Module:
    if n in ("Free49", "Log", "RatioLinear", "Log64", "Additive64", "Free64"):
        return Alt(n, s)
    return make(n, s)


def shifts_for(n: str) -> list[int]:
    if n in ("Dense64", "RatioLinear", "Additive64", "Free64", "Rand64"):
        return list(range(64))
    if n == "Log64":
        return list(range(1, 64))
    if n in ("Scale", "Log", "Free49"):
        return list(SPARSE)
    return list(SH.get(n, SPARSE))


def d01_train_ids(tag: str) -> np.ndarray | slice:
    if tag == "LowRadius":
        return np.load(B14_DATA / "low.npy")
    mapped = {"DownstreamGap": "Gap", "FullGap": "gap"}.get(tag, tag)
    return l.ids(mapped)


def ds_for_tag(tag: str) -> str:
    return OOD if tag == "FullGap" else ID


def model_coord(m: nn.Module, z_norm: torch.Tensor) -> np.ndarray:
    with torch.no_grad():
        h = m.h(z_norm)
        out = m.scale(h) if getattr(m, "ratio", True) else h
    return out.cpu().numpy()
