"""Shared utilities, models, probes, multi-ray extractors, adaptive gate, and statistics for RSL v0.2 Stage B1.7.

Strictly read-only access to B14/, B15/, B16/, outputs/, data/, scripts/. All outputs go under B17/.
"""
from __future__ import annotations

import datetime
import math
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import stats as sp_stats
from sklearn.linear_model import Ridge
from torch import nn
from torch.nn.functional import softplus

from B16.common import (
    ARCH,
    B14_DATA,
    B14_DIR,
    B15_DATA,
    B15_W,
    B16_DATA,
    B16_W,
    OOD,
    SPARSE,
    TESTS,
    VISUAL,
    analytical_disk_law,
    b14_arr,
    b14_attr,
    b14_dataset,
    border_curve_batch,
    build_head,
    digest,
    e2e_key,
    error_stats,
    fit_scale_k,
    grade_any,
    l,
    load_any_test,
    load_cp,
    make_unstd_law,
    marginals_batch,
    now_iso,
    old,
    plane_curve_batch,
    probe,
    probes_rows,
    radii,
    raw_curve_batch,
    read_json,
    recall,
    retrieve,
    rms,
    save_csv,
    save_json,
    sha,
    solve_gn_log,
    stats,
    strata,
    trials,
)
from models.factory import build_encoder
from models.rsl_encoder import RSLEncoder
from models.rsl_vit_encoder import RSLViTEncoder
from scripts.final_vit_holdout import locations
from scripts.stage_b1_2.stats import corr

B17_DIR = Path("B17")
B17_AUDIT = B17_DIR / "audit"
B17_DATA = B17_DIR / "data"
B17_W = B17_DIR / "weights"
B17_RES = B17_DIR / "results"
B17_FIG = B17_DIR / "figures"
B17_LOG = B17_DIR / "logs"
B17_OUT = B17_DIR / "output"

for _d in (B17_DIR, B17_AUDIT, B17_DATA, B17_W, B17_RES, B17_FIG, B17_LOG, B17_OUT):
    _d.mkdir(parents=True, exist_ok=True)

SEEDS5 = [42, 43, 44, 45, 46]
SEEDS3 = [42, 43, 44]
SC64 = torch.arange(64, dtype=torch.float32)
EVEN_IDX = torch.arange(0, 64, 2, dtype=torch.long)
ODD_IDX = torch.arange(1, 64, 2, dtype=torch.long)


# ---------------------------------------------------------------------------
# Standard & Quotient-Factorized E2E Models (strictly raw complete image input)
# ---------------------------------------------------------------------------

class StandardB17Model(nn.Module):
    """Standard CNN/ViT E2E model with optional training-only relational/correction auxiliary heads.

    At test time, ONLY enc -> bn -> head.h -> scale is used (all aux heads and law F are discarded).
    """

    def __init__(self, enc: nn.Module, head: nn.Module, seed: int = 42, with_marg: bool = False):
        super().__init__()
        self.enc = enc
        self.bn = nn.BatchNorm1d(128, affine=False, momentum=0.01)
        self.head = head
        torch.manual_seed(seed + 17100)
        # Training-only pure linear log-scale projection on zb (for RSL-Relation / RSL-Unified)
        self.lin_rel = nn.Linear(128, 1)
        # Training-only local mathematical correction/energy probe head (for RSL-Correction / RSL-Unified)
        self.corr_head = nn.Sequential(nn.Linear(129, 32), nn.Tanh(), nn.Linear(32, 2))
        if with_marg:
            torch.manual_seed(seed + 17303)
            self.marg = nn.Sequential(nn.Linear(128, 64), nn.Tanh(), nn.Linear(64, 128))
        else:
            self.marg = None

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.enc(x)
        return z, self.bn(z)

    def coord(self, x: torch.Tensor) -> torch.Tensor:
        _, zb = self.encode(x)
        u = self.head.h(zb)
        return self.head.scale(u) if getattr(self.head, "ratio", True) else u

    def pure_forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z, zb = self.encode(x)
        u = self.head.h(zb)
        a = self.head.scale(u) if getattr(self.head, "ratio", True) else u
        return z, a


def affine_quotient_view(x: torch.Tensor, detrend_linear: bool = False, eps: float = 1e-4) -> tuple[torch.Tensor, torch.Tensor]:
    """Invertible affine-quotient standardization of raw image x [B, 1, 64, 64].

    Returns:
      x_tilde: [B, 1, 64, 64] invariant to constant background b0 and multiplicative scale alpha > 0
               (and if detrend_linear=True, also invariant to linear ramp g_x*x + g_y*y via orthogonal 2D plane removal)
      stats_vec: [B, 4] containing (mean, std, gx, gy) fiber coordinates so zero information is lost.
    """
    B = x.shape[0]
    mu = x.mean(dim=(2, 3), keepdim=True)
    xc = x - mu
    gx_c = torch.zeros((B, 1), device=x.device, dtype=x.dtype)
    gy_c = torch.zeros((B, 1), device=x.device, dtype=x.dtype)
    if detrend_linear:
        # Orthogonal linear coordinates on [-1, 1] with zero mean
        grid = torch.linspace(-1.0, 1.0, 64, device=x.device, dtype=x.dtype)
        yy, xx = torch.meshgrid(grid, grid, indexing="ij")
        denom = (xx * xx).sum()  # same for yy
        gx = (xc[:, 0] * xx[None]).sum(dim=(1, 2)) / denom  # (B,)
        gy = (xc[:, 0] * yy[None]).sum(dim=(1, 2)) / denom  # (B,)
        plane = gx[:, None, None, None] * xx[None, None] + gy[:, None, None, None] * yy[None, None]
        xc = xc - plane
        gx_c = gx[:, None]
        gy_c = gy[:, None]
    sd = torch.sqrt(xc.square().mean(dim=(2, 3), keepdim=True) + eps)
    x_tilde = xc / sd
    fiber = torch.cat([mu.view(B, 1), sd.view(B, 1), gx_c, gy_c], dim=1)
    return x_tilde, fiber


def local_contrast_view(x: torch.Tensor, k: int = 15, eps: float = 1e-3) -> torch.Tensor:
    """Local mean-std contrast normalization (suppresses nonlinear/local illumination)."""
    pad = k // 2
    loc_mean = torch.nn.functional.avg_pool2d(x, kernel_size=k, stride=1, padding=pad)
    loc_var = torch.nn.functional.avg_pool2d((x - loc_mean).square(), kernel_size=k, stride=1, padding=pad)
    return (x - loc_mean) / torch.sqrt(loc_var + eps)


class QuotientFactorizedEncoder(nn.Module):
    """Unified affine-quotient + appearance fiber-bundle encoder (total z dim = 128, matched parameter budget).

    - Struct stream (dim=64): operates on affine-quotient view of raw complete image I -> mathematically
      invariant to (alpha > 0, b0) and spatial translation (and optionally linear ramps).
    - Appearance/spatial stream (dim=64): operates directly on raw complete image I -> preserves
      bg, fg, contrast, x, y, and global photometry without polluting z_struct.
    """

    def __init__(self, arch: str, seed: int = 42, detrend_linear: bool = False):
        super().__init__()
        self.arch = arch
        self.detrend_linear = detrend_linear
        torch.manual_seed(seed + 17500)
        if arch == "cnn":
            # Parameter-matched dual stream (~555k + ~555k ≈ 1.11M vs 1.105M standard CNN!)
            self.enc_struct = RSLEncoder(dim=64, channels=(12, 24, 48), hidden=176)
            self.enc_app = RSLEncoder(dim=64, channels=(12, 24, 48), hidden=176)
        elif arch == "vit":
            # Parameter-matched dual stream (~415k + ~415k ≈ 830k vs 826k standard ViT!)
            self.enc_struct = RSLViTEncoder(patch_size=8, hidden_dim=96, num_layers=4, num_heads=4, mlp_dim=320, embedding_dim=64, pooling_type="cls")
            self.enc_app = RSLViTEncoder(patch_size=8, hidden_dim=96, num_layers=4, num_heads=4, mlp_dim=320, embedding_dim=64, pooling_type="cls")
        else:
            raise ValueError(arch)

    def forward_split(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x_tilde, fiber = affine_quotient_view(x, detrend_linear=self.detrend_linear)
        z_s = self.enc_struct(x_tilde)
        z_a = self.enc_app(x)
        return z_s, z_a, fiber

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z_s, z_a, _ = self.forward_split(x)
        return torch.cat([z_s, z_a], dim=1)


class QuotientB17Model(nn.Module):
    """Quotient-factorized model: scale head H reads ONLY z_struct (64-dim), self-supervised marginal head reads z_app."""

    def __init__(self, arch: str, seed: int = 42, detrend_linear: bool = False):
        super().__init__()
        self.enc = QuotientFactorizedEncoder(arch, seed=seed, detrend_linear=detrend_linear)
        self.bn_s = nn.BatchNorm1d(64, affine=False, momentum=0.01)
        self.bn_a = nn.BatchNorm1d(64, affine=False, momentum=0.01)
        torch.manual_seed(seed + 17600)
        self.h = nn.Sequential(nn.Linear(64, 16), nn.Tanh(), nn.Linear(16, 1))
        self.F = nn.Sequential(nn.Linear(1, 16), nn.Tanh(), nn.Linear(16, 1))
        self.lin_rel = nn.Linear(64, 1)
        self.marg_app = nn.Sequential(nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 132))  # 128 marginals + 4 fiber stats

    def scale(self, u: torch.Tensor) -> torch.Tensor:
        return 8.0 * softplus(1.0 + u) + 1e-5

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        z_s, z_a, fiber = self.enc.forward_split(x)
        zbs = self.bn_s(z_s)
        zba = self.bn_a(z_a)
        return torch.cat([z_s, z_a], dim=1), zbs, zba, fiber

    def coord(self, x: torch.Tensor) -> torch.Tensor:
        _, zbs, _, _ = self.encode(x)
        return self.scale(self.h(zbs))

    def law_unstd(self, a: torch.Tensor, sc: torch.Tensor, mv: float, sv: float) -> torch.Tensor:
        t = (sc[None, :] / a.clamp(min=1e-4)).unsqueeze(-1)
        return self.F(t).squeeze(-1) * sv + mv


def build_standard_model(arch: str, seed: int, with_marg: bool = False) -> StandardB17Model:
    """Build standard CNN or ViT E2E model for ANY seed (42..46+), matching B1.5/B1.6 architecture exactly."""
    cfg_path = locations(arch, OOD, "D01", 42)[0] / "config.json"
    cfg = read_json(cfg_path)
    torch.manual_seed(seed)
    enc = build_encoder(cfg)
    enc.train()
    enc.requires_grad_(True)
    head = build_head("Dense64", seed)
    return StandardB17Model(enc, head, seed=seed, with_marg=with_marg)


def count_params(mod: nn.Module) -> int:
    return sum(p.numel() for p in mod.parameters())


def lr_cos(step: int, total: int, warmup: int = 50) -> float:
    if step <= warmup:
        return max(1, step) / float(warmup)
    if total <= warmup:
        return 1.0
    prog = min(1.0, (step - warmup) / float(total - warmup))
    return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))


# ---------------------------------------------------------------------------
# Local mathematical probing (curvatures, GN steps, adaptive multi-signal gate)
# ---------------------------------------------------------------------------

@torch.no_grad()
def probe_local_math(law_fn, q_center: torch.Tensor, Y: torch.Tensor, sc: torch.Tensor, delta: float = 0.15, eps: float = 1e-3, lam: float = 1e-3):
    """Evaluate exact mathematical energy, curvature h_I, and single-step GN correction at q_center + d.

    Returns dict of tensors without gradients (purely from learned F_phi and unlabeled curves Y).
    """
    q_c = q_center.detach().clamp(math.log(0.5), math.log(200.0))
    res_map = {}
    gn_map = {}
    curv_map = {}
    for tag, d in [("neg", -delta), ("zero", 0.0), ("pos", +delta)]:
        q = (q_c + d).clamp(math.log(0.5), math.log(200.0))
        p = law_fn(q.exp(), sc)
        r = p - Y
        mse = r.square().mean(dim=1)
        J = (law_fn((q + eps).exp(), sc) - law_fn((q - eps).exp(), sc)) / (2.0 * eps)
        jtj = (J * J).mean(dim=1)
        jtr = (J * r).mean(dim=1)
        du = -(jtr / (jtj + lam)).clamp(-0.6, 0.6)
        res_map[tag] = mse
        gn_map[tag] = du
        curv_map[tag] = jtj
    return res_map, gn_map, curv_map


@torch.no_grad()
def adaptive_multi_signal_gate(
    law_fn,
    a0: torch.Tensor,
    Y: torch.Tensor,
    sc: torch.Tensor = SC64,
    tau_val: float = 0.0008,
    max_split_diff: float = 0.05,
    min_curv: float = 1e-3,
    steps: int = 5,
) -> dict[str, torch.Tensor]:
    """Independent-lag cross-validated adaptive gate (Direction D2).

    Uses EVEN lags to solve q*_fit, evaluates held-out ODD lags E_val, solves q*_odd on ODD lags
    to check split consistency |q*_fit - q*_odd|, checks local curvature h_I(q*) > min_curv,
    and checks monotonic energy reduction vs initial a0. Zero ground-truth labels!
    """
    sc_fit = sc[EVEN_IDX]
    sc_val = sc[ODD_IDX]
    Y_fit = Y[:, EVEN_IDX]
    Y_val = Y[:, ODD_IDX]

    a_fit, res_fit, _ = solve_gn_log(law_fn, a0, Y_fit, sc_fit, steps=steps)
    a_odd, _, _ = solve_gn_log(law_fn, a0, Y_val, sc_val, steps=steps)
    a_full, res_full, _ = solve_gn_log(law_fn, a0, Y, sc, steps=steps)

    # Independent held-out lag residual (evaluated on ODD lags NOT used by a_fit!)
    res_val_holdout = (law_fn(a_fit, sc_val) - Y_val).square().mean(dim=1)
    res0_val = (law_fn(a0.detach().clamp(0.5, 200.0), sc_val) - Y_val).square().mean(dim=1)
    split_diff = (a_fit.log() - a_odd.log()).abs().squeeze(-1)

    # Local curvature h_I at a_full
    q_s = a_full.log()
    eps = 1e-3
    J = (law_fn((q_s + eps).exp(), sc) - law_fn((q_s - eps).exp(), sc)) / (2.0 * eps)
    curv = (J * J).mean(dim=1)

    accept = (
        (res_val_holdout < res0_val + 1e-5)
        & (res_val_holdout < tau_val)
        & (split_diff < max_split_diff)
        & (curv > min_curv)
    )
    return dict(
        a_star=a_full,
        res_full=res_full,
        res_val=res_val_holdout,
        split_diff=split_diff,
        curv=curv,
        accept=accept.float(),
    )


# ---------------------------------------------------------------------------
# 4-Ray 2D Autocorrelation & 2nd-Order Central Image Moments (Direction E)
# ---------------------------------------------------------------------------

def _border_plane_subtract(z: np.ndarray) -> np.ndarray:
    """Subtract OLS plane fitted on 252 border pixels of (B, 64, 64) float64 images."""
    from B16.common import _BMASK, _PINV_B_64, _X_ALL_64
    bvals = z[:, _BMASK]
    coef = bvals @ _PINV_B_64.T
    plane = (coef @ _X_ALL_64.T).reshape(-1, 64, 64)
    return z - plane


def four_ray_curves_batch(images_uint8: np.ndarray, border_mode: str = "plane") -> tuple[np.ndarray, np.ndarray]:
    """Compute normalized 2D autocorrelation along 4 rays: 0°, 90° (s=0..31) and 45°, 135° (s=0..31 * sqrt(2)).

    Returns:
      curves: (N, 4, 32) float32 along rays [0°, 45°, 90°, 135°]
      lags: (4, 32) float32 physical displacement lengths s_k(m) in pixels (m for 0°/90°, m*sqrt(2) for 45°/135°).
    """
    idx = np.arange(32)
    idx_neg = (-idx) % 128  # wait: corr() returns full 64x64 non-negative lags? Let's use FFT full shift cleanly!
    out = []
    for i in range(0, len(images_uint8), 64):
        z = images_uint8[i : i + 64].astype(np.float64) / 255.0
        if border_mode == "plane":
            z = _border_plane_subtract(z)
        elif border_mode == "median":
            border = np.concatenate([z[:, 0], z[:, -1], z[:, 1:-1, 0], z[:, 1:-1, -1]], axis=1)
            z = z - np.median(border, axis=1)[:, None, None]
        # Zero-padded 128x128 FFT autocorrelation gives exact non-circular autocorrelation for ALL (dx, dy) in [-63..63]!
        F = np.fft.rfft2(z, s=(128, 128))
        ac = np.fft.irfft2(F * np.conj(F), s=(128, 128))  # (B, 128, 128), ac[:, dy%128, dx%128]
        ac0 = np.maximum(ac[:, 0, 0, None], 1e-12)
        c0 = ac[:, 0, idx] / ac0                          # 0°: (dx=m, dy=0)
        c45 = ac[:, idx, idx] / ac0                       # 45°: (dx=m, dy=m)
        c90 = ac[:, idx, 0] / ac0                         # 90°: (dx=0, dy=m)
        c135 = ac[:, idx, (-idx) % 128] / ac0             # 135°: (dx=-m, dy=m)
        out.append(np.stack([c0, c45, c90, c135], axis=1).astype(np.float32))
    lags = np.stack([
        idx.astype(np.float32),
        (idx * math.sqrt(2.0)).astype(np.float32),
        idx.astype(np.float32),
        (idx * math.sqrt(2.0)).astype(np.float32),
    ], axis=0)
    return np.concatenate(out, axis=0), lags


def image_moments_2nd_ellipse(images_uint8: np.ndarray, border_mode: str = "plane") -> dict[str, np.ndarray]:
    """Exact analytical 2nd-order central image moments baseline for solid ellipses.

    For a uniform solid ellipse with semi-axes (rx, ry) and angle theta:
      4 * Cov(x, y) = R(theta) diag(rx^2, ry^2) R(theta)^T = Q^{-1}.
    Returns cx, cy, r_major, r_minor, theta (in [0, pi)), Q_inv (N, 2, 2), Q (N, 2, 2), and 3-vector (q11, q12, q22).
    """
    yy, xx = np.mgrid[0:64, 0:64]
    xx = xx.astype(np.float64) + 0.5
    yy = yy.astype(np.float64) + 0.5
    N = len(images_uint8)
    cx = np.zeros(N); cy = np.zeros(N)
    rmaj = np.zeros(N); rmin = np.zeros(N); theta = np.zeros(N)
    Q_all = np.zeros((N, 2, 2))
    S_all = np.zeros((N, 2, 2))

    for i in range(0, N, 128):
        z = images_uint8[i : i + 128].astype(np.float64) / 255.0
        if border_mode == "plane":
            z = _border_plane_subtract(z)
        elif border_mode == "median":
            border = np.concatenate([z[:, 0], z[:, -1], z[:, 1:-1, 0], z[:, 1:-1, -1]], axis=1)
            z = z - np.median(border, axis=1)[:, None, None]
        w = np.clip(z, 0.0, None)
        m00 = np.maximum(w.sum(axis=(1, 2)), 1e-8)
        mx = (w * xx[None]).sum(axis=(1, 2)) / m00
        my = (w * yy[None]).sum(axis=(1, 2)) / m00
        dx = xx[None] - mx[:, None, None]
        dy = yy[None] - my[:, None, None]
        sxx = 4.0 * (w * dx * dx).sum(axis=(1, 2)) / m00
        syy = 4.0 * (w * dy * dy).sum(axis=(1, 2)) / m00
        sxy = 4.0 * (w * dx * dy).sum(axis=(1, 2)) / m00

        sl = slice(i, i + len(z))
        cx[sl], cy[sl] = mx, my
        for j in range(len(z)):
            S = np.array([[sxx[j], sxy[j]], [sxy[j], syy[j]]], dtype=np.float64)
            eigvals, eigvecs = np.linalg.eigh(S)
            eigvals = np.clip(eigvals, 1e-4, None)
            # eigvals[1] >= eigvals[0] -> major, minor
            idx_loc = i + j
            rmin[idx_loc] = math.sqrt(eigvals[0])
            rmaj[idx_loc] = math.sqrt(eigvals[1])
            v_maj = eigvecs[:, 1]
            ang = math.atan2(v_maj[1], v_maj[0]) % math.pi
            theta[idx_loc] = ang
            S_all[idx_loc] = S
            Q_all[idx_loc] = eigvecs @ np.diag(1.0 / eigvals) @ eigvecs.T

    return dict(cx=cx, cy=cy, r_major=rmaj, r_minor=rmin, theta=theta, S=S_all, Q=Q_all)


# ---------------------------------------------------------------------------
# Independent Frozen-Encoder Probes (Linear Ridge + Constrained Nonlinear MLP)
# ---------------------------------------------------------------------------

def fit_select_ridge(z_tr: np.ndarray, y_tr: np.ndarray, z_va: np.ndarray, y_va: np.ndarray):
    """Select Ridge regularization STRICTLY on validation split (never test!)."""
    mu = z_tr.mean(axis=0, keepdims=True)
    sd = np.clip(z_tr.std(axis=0, keepdims=True), 1e-6, None)
    X_tr = (z_tr - mu) / sd
    X_va = (z_va - mu) / sd
    best_reg, best_err = None, 1e18
    for alpha in (0.01, 0.1, 1.0, 10.0, 100.0):
        reg = Ridge(alpha=alpha).fit(X_tr, y_tr)
        err = rms(reg.predict(X_va) - y_va)
        if err < best_err:
            best_err, best_reg = err, reg
    return mu, sd, best_reg


def fit_constrained_mlp_probe(
    z_tr: np.ndarray, y_tr: np.ndarray, z_va: np.ndarray, y_va: np.ndarray, seed: int = 17001, hidden: int = 16
):
    """Parameter-constrained nonlinear probe (dim -> 16 tanh -> 1, weight decay, val early stop)."""
    mu = z_tr.mean(axis=0, keepdims=True)
    sd = np.clip(z_tr.std(axis=0, keepdims=True), 1e-6, None)
    X_tr = torch.tensor((z_tr - mu) / sd, dtype=torch.float32)
    X_va = torch.tensor((z_va - mu) / sd, dtype=torch.float32)
    ymu, ysd = float(y_tr.mean()), float(max(y_tr.std(), 1e-6))
    Y_tr = torch.tensor((y_tr - ymu) / ysd, dtype=torch.float32)[:, None]
    Y_va = torch.tensor((y_va - ymu) / ysd, dtype=torch.float32)[:, None]

    torch.manual_seed(seed)
    mlp = nn.Sequential(nn.Linear(z_tr.shape[1], hidden), nn.Tanh(), nn.Linear(hidden, 1))
    opt = torch.optim.AdamW(mlp.parameters(), lr=1e-2, weight_decay=1e-2)
    best_state, best_val = None, 1e18
    for ep in range(150):
        mlp.train()
        loss = (mlp(X_tr) - Y_tr).square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if (ep + 1) % 10 == 0:
            mlp.eval()
            with torch.no_grad():
                vl = float((mlp(X_va) - Y_va).square().mean())
            if vl < best_val:
                best_val = vl
                best_state = {k: v.clone() for k, v in mlp.state_dict().items()}
    mlp.load_state_dict(best_state)
    mlp.eval()

    def predict(z_te: np.ndarray) -> np.ndarray:
        X = torch.tensor((z_te - mu) / sd, dtype=torch.float32)
        with torch.no_grad():
            return (mlp(X).squeeze(-1).numpy() * ysd + ymu)

    return predict


# ---------------------------------------------------------------------------
# Seed-level paired statistical summaries & image-cluster bootstrap
# ---------------------------------------------------------------------------

def paired_seed_stats(a: np.ndarray, b: np.ndarray) -> dict:
    """Paired statistics comparing method a vs baseline b across independent seeds (lower is better)."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    d = a - b  # negative means a improves over b
    n = len(d)
    mean_a, sd_a = float(a.mean()), float(a.std(ddof=1)) if n > 1 else 0.0
    mean_b, sd_b = float(b.mean()), float(b.std(ddof=1)) if n > 1 else 0.0
    mean_d = float(d.mean())
    sd_d = float(d.std(ddof=1)) if n > 1 else 0.0
    se_d = sd_d / math.sqrt(n) if n > 1 else 0.0
    t_crit = float(sp_stats.t.ppf(0.975, df=n - 1)) if n > 1 else 0.0
    ci_lo, ci_hi = mean_d - t_crit * se_d, mean_d + t_crit * se_d
    rel_imp = float((mean_b - mean_a) / max(abs(mean_b), 1e-12))
    p_val = float(sp_stats.ttest_rel(a, b).pvalue) if (n > 1 and sd_d > 1e-12) else 1.0
    return dict(
        n_seeds=n,
        mean=mean_a,
        std=sd_a,
        ref_mean=mean_b,
        paired_diff=mean_d,
        ci95_lo=ci_lo,
        ci95_hi=ci_hi,
        rel_improvement=rel_imp,
        p_value=p_val,
        wins=int((a < b).sum()),
    )


def image_cluster_rmse_ci(e_quad: np.ndarray, quad: np.ndarray, n_boot: int = 200, seed: int = 17999) -> tuple[float, float]:
    """Image-cluster bootstrap 95% CI accounting for repeated image reuse across 2,048 quads."""
    rng = np.random.default_rng(seed)
    n_imgs = int(quad.max()) + 1
    e2 = np.asarray(e_quad, dtype=np.float64) ** 2
    # Assign each quad to its target image d (or cluster weights by unique images participating)
    img_d = quad[:, 3]
    # Pre-group squared errors by target image d
    groups = [e2[img_d == i] for i in range(n_imgs)]
    non_empty = [g for g in groups if len(g) > 0]
    m = len(non_empty)
    boots = []
    for _ in range(n_boot):
        ix = rng.integers(0, m, size=m)
        s = sum(float(non_empty[j].sum()) for j in ix)
        c = sum(len(non_empty[j]) for j in ix)
        boots.append(math.sqrt(s / max(c, 1)))
    return float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))
