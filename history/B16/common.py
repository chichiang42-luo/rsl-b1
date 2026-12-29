"""Shared utilities, analytical disk law, gradient/plane background estimators, and frozen scoring for B1.6.

Strictly read-only access to B14/, B15/, outputs/, data/, scripts/. All outputs go under B16/.
"""
from __future__ import annotations

import datetime
import hashlib
import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from B15.common import (
    ARCH,
    B14_DATA,
    B14_DIR,
    B14_EVAL,
    B14_W,
    B15_DATA,
    B15_DIR,
    B15_RES,
    B15_W,
    ID,
    OOD,
    SEEDS,
    SPARSE,
    TESTS,
    VISUAL,
    b14_arr,
    b14_attr,
    b14_dataset,
    border_curve_batch,
    build_head,
    digest,
    error_stats,
    fit_scale_k,
    grade_rows,
    l,
    load_cp,
    load_d01_encoder,
    marginals_batch,
    now_iso,
    old,
    probes_rows,
    radii,
    raw_curve_batch,
    read_json,
    save_csv,
    save_json,
    sha,
    strata,
)
from B15.e2e import E2EModel, build_e2e, e2e_key
from scripts.stage_b1_1.metrics import diff, probe, recall, retrieve, rms, stats, trials
from scripts.stage_b1_2.stats import corr

B16_DIR = Path("B16")
B16_DATA = B16_DIR / "data"
B16_W = B16_DIR / "weights"
B16_RES = B16_DIR / "results"
B16_FIG = B16_DIR / "figures"
B16_LOG = B16_DIR / "logs"
B16_OUT = B16_DIR / "output"

for _d in (B16_DIR, B16_DATA, B16_W, B16_RES, B16_FIG, B16_LOG, B16_OUT):
    _d.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Background correction & gradient-domain curve extractors (Section IX Item 2)
# ---------------------------------------------------------------------------

def _border_mask_64() -> tuple[np.ndarray, np.ndarray]:
    """Boolean mask and design matrix [1, x, y] for the 252 border pixels of a 64x64 image."""
    yy, xx = np.mgrid[0:64, 0:64]
    mask = np.zeros((64, 64), dtype=bool)
    mask[0, :] = True
    mask[-1, :] = True
    mask[:, 0] = True
    mask[:, -1] = True
    X_b = np.stack([np.ones(mask.sum()), xx[mask].astype(np.float64), yy[mask].astype(np.float64)], axis=1)
    X_all = np.stack([np.ones(4096), xx.ravel().astype(np.float64), yy.ravel().astype(np.float64)], axis=1)
    pinv = np.linalg.pinv(X_b)
    return mask, (X_all, pinv)


_BMASK, (_X_ALL_64, _PINV_B_64) = _border_mask_64()


def plane_curve_batch(images_uint8: np.ndarray) -> np.ndarray:
    """Subtract least-squares plane b0 + gx*x + gy*y fitted on 252 border pixels, then axial autocorr."""
    out = []
    for i in range(0, len(images_uint8), 64):
        z = images_uint8[i : i + 64].astype(np.float64) / 255.0
        bvals = z[:, _BMASK]  # (B, 252)
        coef = bvals @ _PINV_B_64.T  # (B, 3)
        plane = (coef @ _X_ALL_64.T).reshape(-1, 64, 64)
        zc = z - plane
        q = corr(zc)
        q00 = np.maximum(q[:, 0, 0, None], 1e-12)
        out.append(((q[:, 0, :64] + q[:, :64, 0]) / 2.0) / q00)
    return np.concatenate(out, axis=0)


def grad_curve_batch(images_uint8: np.ndarray, subtract_border: bool = False) -> np.ndarray:
    """First-order finite-difference gradient autocorrelation (demonstrating constant offset on ramps)."""
    out = []
    for i in range(0, len(images_uint8), 64):
        z = images_uint8[i : i + 64].astype(np.float64) / 255.0
        gx = z[:, :, 1:] - z[:, :, :-1]  # (B, 64, 63)
        gy = z[:, 1:, :] - z[:, :-1, :]  # (B, 63, 64)
        if subtract_border:
            # Subtract border median of gx and gy to remove constant ramp slope
            bx = np.median(np.concatenate([gx[:, 0], gx[:, -1]], axis=1), axis=1)
            by = np.median(np.concatenate([gy[:, :, 0], gy[:, :, -1]], axis=1), axis=1)
            gx = gx - bx[:, None, None]
            gy = gy - by[:, None, None]
        # Pad back to 64x64 with zeros and sum directional autocorrelations
        gx_p = np.pad(gx, ((0, 0), (0, 0), (0, 1)))
        gy_p = np.pad(gy, ((0, 0), (0, 1), (0, 0)))
        q = corr(gx_p) + corr(gy_p)
        q00 = np.maximum(q[:, 0, 0, None], 1e-12)
        out.append(((q[:, 0, :64] + q[:, :64, 0]) / 2.0) / q00)
    return np.concatenate(out, axis=0)


def laplacian_curve_batch(images_uint8: np.ndarray) -> np.ndarray:
    """2nd-order interior Laplacian autocorrelation (eliminates constant & linear ramps on interior)."""
    out = []
    for i in range(0, len(images_uint8), 64):
        z = images_uint8[i : i + 64].astype(np.float64) / 255.0
        lap = np.zeros_like(z)
        lap[:, 1:-1, 1:-1] = (
            z[:, :-2, 1:-1] + z[:, 2:, 1:-1] + z[:, 1:-1, :-2] + z[:, 1:-1, 2:] - 4.0 * z[:, 1:-1, 1:-1]
        )
        q = corr(lap)
        q00 = np.maximum(q[:, 0, 0, None], 1e-12)
        out.append(((q[:, 0, :64] + q[:, :64, 0]) / 2.0) / q00)
    return np.concatenate(out, axis=0)


def axial_xy_curves_batch(images_uint8: np.ndarray, border_correct: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Return separate horizontal (x) and vertical (y) 64-point autocorrelation curves (for 2D ellipses)."""
    cx_list, cy_list = [], []
    for i in range(0, len(images_uint8), 64):
        z = images_uint8[i : i + 64].astype(np.float64) / 255.0
        if border_correct:
            border = np.concatenate([z[:, 0], z[:, -1], z[:, 1:-1, 0], z[:, 1:-1, -1]], axis=1)
            b = np.median(border, axis=1)
            z = z - b[:, None, None]
        q = corr(z)
        q00 = np.maximum(q[:, 0, 0, None], 1e-12)
        cx_list.append(q[:, 0, :64] / q00)
        cy_list.append(q[:, :64, 0] / q00)
    return np.concatenate(cx_list, axis=0), np.concatenate(cy_list, axis=0)


# ---------------------------------------------------------------------------
# Analytical ideal solid-disk overlap law F0(s / a) (Section IX Item 4)
# ---------------------------------------------------------------------------

def analytical_disk_law(a: torch.Tensor, sc: torch.Tensor) -> torch.Tensor:
    """Exact normalized overlap of an ideal continuous solid disk of radius a at lag s.

    F0(t) = (2/pi) * (arccos(t/2) - (t/2)*sqrt(1 - (t/2)^2)) for 0 <= t < 2, else 0.
    Differentiable everywhere on a > 0 (clamped away from singularities for safe autograd).
    Returns unstandardized curve in [0, 1] of shape (N, |S|).
    """
    # a: (N, 1), sc: (|S|,)
    u = (sc[None, :] / (2.0 * a.clamp(min=1e-4))).clamp(0.0, 1.0 - 1e-6)
    val = (2.0 / math.pi) * (torch.acos(u) - u * torch.sqrt((1.0 - u * u).clamp(min=1e-12)))
    mask = (sc[None, :] < 2.0 * a).to(val.dtype)
    return val * mask


def make_unstd_law(head: nn.Module, mean: float, sd: float, kind: str = "ratio"):
    """Wrap a learned head's F into an unstandardized differentiable law f(a_col, sc_1d) -> (N, |S|)."""
    mean_f, sd_f = float(mean), float(sd)
    if kind == "analytic":
        return analytical_disk_law
    if kind == "log":
        def fn(a: torch.Tensor, sc: torch.Tensor) -> torch.Tensor:
            t = (torch.log(sc[None, :].clamp(min=1e-4)) - torch.log(a.clamp(min=1e-4))).unsqueeze(-1)
            return head.F(t).squeeze(-1) * sd_f + mean_f
        return fn
    if kind == "additive":
        def fn(a: torch.Tensor, sc: torch.Tensor) -> torch.Tensor:
            t = ((sc[None, :] - a) / 8.0).unsqueeze(-1)
            return head.F(t).squeeze(-1) * sd_f + mean_f
        return fn
    # Default ratio: F(s / a)
    def fn(a: torch.Tensor, sc: torch.Tensor) -> torch.Tensor:
        t = (sc[None, :] / a.clamp(min=1e-4)).unsqueeze(-1)
        return head.F(t).squeeze(-1) * sd_f + mean_f
    return fn


# ---------------------------------------------------------------------------
# Fast 1D iterative self-correction solvers (GD-raw, GD-log, GN-log)
# ---------------------------------------------------------------------------

def solve_gd_raw(
    law_fn,
    a0: torch.Tensor,
    Y: torch.Tensor,
    sc: torch.Tensor,
    steps: int = 20,
    lr: float = 5.0,
    record_traj: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor] | None]:
    """Gradient descent directly on raw scale a > 0."""
    a = a0.detach().clone().clamp(min=0.5, max=200.0)
    traj = [a.clone()] if record_traj else None
    for _ in range(steps):
        a_req = a.detach().requires_grad_(True)
        pred = law_fn(a_req, sc)
        loss_per = (pred - Y).square().mean(dim=1)
        grad = torch.autograd.grad(loss_per.sum(), a_req)[0]
        step_a = (lr * grad).clamp(-2.0, 2.0)
        a = (a - step_a).clamp(min=0.5, max=200.0)
        if record_traj:
            traj.append(a.clone())
    with torch.no_grad():
        resid = (law_fn(a, sc) - Y).square().mean(dim=1)
    return a.detach(), resid.detach(), traj


def solve_gd_log(
    law_fn,
    a0: torch.Tensor,
    Y: torch.Tensor,
    sc: torch.Tensor,
    steps: int = 20,
    lr: float = 1.5,
    record_traj: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor] | None]:
    """Scale-invariant gradient descent on u = log(a)."""
    u = a0.detach().clamp(min=0.5, max=200.0).log()
    traj = [u.exp().clone()] if record_traj else None
    for _ in range(steps):
        u_req = u.detach().requires_grad_(True)
        pred = law_fn(u_req.exp(), sc)
        loss_per = (pred - Y).square().mean(dim=1)
        grad = torch.autograd.grad(loss_per.sum(), u_req)[0]
        u = (u - (lr * grad).clamp(-0.5, 0.5)).clamp(math.log(0.5), math.log(200.0))
        if record_traj:
            traj.append(u.exp().clone())
    a = u.exp()
    with torch.no_grad():
        resid = (law_fn(a, sc) - Y).square().mean(dim=1)
    return a.detach(), resid.detach(), traj


def solve_gn_log(
    law_fn,
    a0: torch.Tensor,
    Y: torch.Tensor,
    sc: torch.Tensor,
    steps: int = 5,
    damping: float = 1e-3,
    max_step: float = 0.6,
    record_traj: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor] | None]:
    """Damped 1D Gauss-Newton (Levenberg-Marquardt) in u = log(a) with monotonic acceptance.

    For 1D u, J = d(pred)/du has shape (N, |S|), computed cleanly by central finite difference
    in u (zero autograd overhead, exact to ~1e-7, works inside no_grad!).
    """
    u = a0.detach().clamp(min=0.5, max=200.0).log()
    eps = 1e-3
    traj = [u.exp().clone()] if record_traj else None
    with torch.no_grad():
        pred = law_fn(u.exp(), sc)
        r = pred - Y
        cur_mse = r.square().mean(dim=1)
        lam = torch.full_like(cur_mse, damping)
        for _ in range(steps):
            p_hi = law_fn((u + eps).exp(), sc)
            p_lo = law_fn((u - eps).exp(), sc)
            J = (p_hi - p_lo) / (2.0 * eps)  # (N, |S|)
            jtj = (J * J).mean(dim=1)  # (N,)
            jtr = (J * r).mean(dim=1)  # (N,)
            du = -(jtr / (jtj + lam)).clamp(-max_step, max_step)
            u_try = (u + du[:, None]).clamp(math.log(0.5), math.log(200.0))
            p_try = law_fn(u_try.exp(), sc)
            r_try = p_try - Y
            mse_try = r_try.square().mean(dim=1)
            accept = mse_try < cur_mse
            u = torch.where(accept[:, None], u_try, u)
            r = torch.where(accept[:, None], r_try, r)
            cur_mse = torch.where(accept, mse_try, cur_mse)
            lam = torch.where(accept, (lam * 0.5).clamp(min=1e-6), (lam * 5.0).clamp(max=10.0))
            if record_traj:
                traj.append(u.exp().clone())
    return u.exp().detach(), cur_mse.detach(), traj


# ---------------------------------------------------------------------------
# Generic dataset scoring (works on B14 datasets AND new B16 gap_left / gap_right)
# ---------------------------------------------------------------------------

@lru_cache(maxsize=None)
def load_any_test(name: str):
    """Load test split from B14/data or B16/data: returns (r, quad, cand, raw_curve, corr_curve, imgs)."""
    if (B16_DATA / f"{name}.npy").exists():
        imgs = np.load(B16_DATA / f"{name}.npy")
        r = np.load(B16_DATA / f"{name}_meta.npy")[:, 0]
        raw_c = np.load(B16_DATA / f"{name}_raw_curve.npy")
        corr_c = np.load(B16_DATA / f"{name}_corr_curve.npy")
        with np.load(B16_DATA / f"{name}_pairs.npz") as z:
            return r, z["quad"], z["cand"], raw_c, corr_c, imgs
    r, quad, cand, obs, corr_c = b14_dataset(name)
    return r, quad, cand, obs[:, :64], corr_c, b14_arr(name)


def grade_any(base: dict, x_tr: np.ndarray, u_te: np.ndarray, r_tr: np.ndarray, positive: bool = True):
    """Unified scoring for both B14 and B16 test sets (no files written)."""
    k = base["test"]
    r, q, cand, _, _, _ = load_any_test(k)
    a, b, c, d = q.T
    x = np.asarray(x_tr, dtype=float)
    u = np.asarray(u_te, dtype=float)
    if x.ndim == 1:
        x = x[:, None]
    if u.ndim == 1:
        u = u[:, None]
    decode = probe(x, r_tr, True)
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
        linear=rms(probe(x, r_tr, False)(u) - r),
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
        for L0 in [1, 2, 4, 8, 16]:
            exact = r[c] + L0 * dr
            h = u[c] + L0 * delta
            estimate = decode(h)
            idx = r[order].searchsorted(exact).clip(1, len(r) - 1)
            z_idx = order[idx - (np.abs(exact - r[order[idx - 1]]) < np.abs(exact - r[order[idx]])).astype(int)]
            for label, ix in [("all", (exact >= 5) & (exact <= 24)), ("common", common)]:
                comp.append(
                    dict(
                        **base,
                        length=L0,
                        cohort=label,
                        **error_stats((estimate - exact)[ix]),
                        quant=rms((r[z_idx] - exact)[ix]),
                        matched=rms((estimate - r[z_idx])[ix]),
                        invalid=float((h[ix] <= 0).mean()) if positive else 0.0,
                    )
                )
    return metric, detail, comp
