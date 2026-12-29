"""Shared infrastructure, native readout heads, quotient models, 3-tier evaluators, compute tracker, and statistical helpers for RSL v0.2 Stage B1.8.

Strictly read-only access to B14/, B15/, B16/, B17/, outputs/, scripts/, data/.
All B1.8 outputs are written strictly under B18/.
"""
from __future__ import annotations

import datetime
import json
import math
import time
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
    trials,
)
from B17.common import (
    B17_DATA,
    B17_DIR,
    B17_RES,
    B17_W,
    EVEN_IDX,
    ODD_IDX,
    QuotientFactorizedEncoder,
    SC64,
    SEEDS3 as SEEDS3_B17,
    SEEDS5 as SEEDS5_B17,
    StandardB17Model,
    adaptive_multi_signal_gate,
    affine_quotient_view,
    build_standard_model,
    count_params,
    fit_constrained_mlp_probe,
    fit_select_ridge,
    four_ray_curves_batch,
    image_moments_2nd_ellipse,
    lr_cos,
)
from B17.dir_ab import load_b17_or_old_test
from models.factory import build_encoder
from models.rsl_encoder import RSLEncoder
from models.rsl_vit_encoder import RSLViTEncoder
from scripts.final_vit_holdout import locations
from scripts.stage_b1.metrics import diff

B18_DIR = Path("B18")
B18_AUDIT = B18_DIR / "audit"
B18_DATA = B18_DIR / "data"
B18_W = B18_DIR / "weights"
B18_RES = B18_DIR / "results"
B18_FIG = B18_DIR / "figures"
B18_LOG = B18_DIR / "logs"
B18_OUT = B18_DIR / "output"

for _d in (B18_DIR, B18_AUDIT, B18_DATA, B18_W, B18_RES, B18_FIG, B18_LOG, B18_OUT):
    _d.mkdir(parents=True, exist_ok=True)

PILOT_SEEDS = [42, 43]
SEEDS5_FRESH = [101, 102, 103, 104, 105]
SEEDS3_FRESH = [101, 102, 103]


# ---------------------------------------------------------------------------
# Unified Test Set Loader (B14 + B16 + B17 + B18) with Additive & Ratio Trials
# ---------------------------------------------------------------------------

@lru_cache(maxsize=None)
def load_circle_test(name: str):
    """Return dict(r, quad_add, cand_add, quad_mul, cand_mul, corr_curve, plane_curve, imgs)."""
    if (B18_DATA / f"{name}.npy").exists():
        imgs = np.load(B18_DATA / f"{name}.npy")
        r = np.load(B18_DATA / f"{name}_meta.npy")[:, 0]
        cc = np.load(B18_DATA / f"{name}_corr_curve.npy")
        pc = np.load(B18_DATA / f"{name}_plane_curve.npy")
        with np.load(B18_DATA / f"{name}_pairs.npz") as z:
            qa, ca = z["quad"], z["cand"]
    else:
        r, qa, ca, cc, pc, imgs = load_b17_or_old_test(name)

    rp = B18_DATA / f"{name}_ratio_pairs.npz"
    if rp.exists():
        with np.load(rp) as z:
            qm, cm = z["quad"], z["cand"]
    else:
        qm, cm = trials(r, kind="mul", seed=18568 + (abs(hash(name)) % 997))
    return dict(r=r, quad_add=qa, cand_add=ca, quad_mul=qm, cand_mul=cm, corr_curve=cc, plane_curve=pc, imgs=imgs)


# ---------------------------------------------------------------------------
# Prediction Head Readout Families (H0 - H5) for Direction A
# ---------------------------------------------------------------------------

class ReadoutHead(nn.Module):
    """Unified prediction head interface supporting H0..H5 with explicit transparency on parameter counts."""

    def __init__(self, kind: str, in_dim: int, seed: int = 42):
        super().__init__()
        self.kind = kind
        self.in_dim = in_dim
        torch.manual_seed(seed + 18100)
        if kind == "H0_HistTanh":
            self.net = nn.Sequential(nn.Linear(in_dim, 16), nn.Tanh(), nn.Linear(16, 1))
        elif kind == "H1_RawAffine":
            self.net = nn.Linear(in_dim, 1)
            nn.init.zeros_(self.net.weight)
            nn.init.constant_(self.net.bias, 12.0)
        elif kind == "H2_LogAffine":
            self.net = nn.Linear(in_dim, 1)
            nn.init.zeros_(self.net.weight)
            nn.init.constant_(self.net.bias, math.log(12.0))
        elif kind == "H3_Softplus":
            self.net = nn.Linear(in_dim, 1)
            nn.init.zeros_(self.net.weight)
            nn.init.constant_(self.net.bias, 0.5)
        elif kind == "H4_Monotone":
            # Strictly monotone 1D projection: u = w^T z + b, then positive-weighted softplus spline
            self.proj = nn.Linear(in_dim, 1)
            nn.init.zeros_(self.proj.weight)
            nn.init.constant_(self.proj.bias, 0.0)
            self.raw_w = nn.Parameter(torch.tensor([0.5, 0.2, 0.2, 0.2], dtype=torch.float32))
            self.knots = nn.Parameter(torch.tensor([-1.5, -0.3, 0.5, 1.5], dtype=torch.float32))
            self.base = nn.Parameter(torch.tensor(2.0, dtype=torch.float32))
        elif kind in ("H5_NativeCoord", "H5_NativeLogCoord"):
            # Zero extra trainable head parameters! Directly reads z[:, 0:1] via fixed constant mapping.
            # Note: In from-scratch training, encoder's own final Linear layer row 0 learns to output scale directly.
            self.net = None
        else:
            raise ValueError(f"Unknown head kind: {kind}")

    def extra_param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward_raw(self, z: torch.Tensor) -> torch.Tensor:
        """Return predicted scale coordinate a (shape [B, 1]) WITHOUT silent clamping/deletion of illegal <= 0 values."""
        if self.kind == "H0_HistTanh":
            u = self.net(z)
            return 8.0 * softplus(1.0 + u) + 1e-5
        if self.kind == "H1_RawAffine":
            return self.net(z)
        if self.kind == "H2_LogAffine":
            return torch.exp(self.net(z).clamp(-4.0, 5.5))
        if self.kind == "H3_Softplus":
            return 8.0 * softplus(self.net(z)) + 1e-5
        if self.kind == "H4_Monotone":
            u = self.proj(z)  # [B, 1]
            w = softplus(self.raw_w) + 1e-4  # strictly positive weights -> strictly monotone in u!
            sp = softplus(u - self.knots[None, :])  # [B, 4]
            return softplus(self.base) + (sp * w[None, :]).sum(dim=1, keepdim=True)
        if self.kind == "H5_NativeCoord":
            # Direct encoder coordinate 0 (fixed constant shift +12.0, 0 extra trainable params)
            return z[:, 0:1] + 12.0
        if self.kind == "H5_NativeLogCoord":
            # Direct encoder coordinate 0 in log-scale (fixed exp(0.5*z_0 + log(12)), 0 extra trainable params, strictly >0)
            return torch.exp((0.5 * z[:, 0:1] + math.log(12.0)).clamp(-4.0, 5.5))
        raise ValueError(self.kind)

    def forward_for_law(self, z: torch.Tensor) -> torch.Tensor:
        """Safe positive scale for querying F_phi(s/a) during training only (evaluation uses forward_raw!)."""
        return self.forward_raw(z).clamp(min=0.5, max=120.0)


# ---------------------------------------------------------------------------
# Native End-to-End Models (Standard & Quotient) for Directions A, B, C, D
# ---------------------------------------------------------------------------

class NativeRSLModel(nn.Module):
    """Clean, transparent B1.8 model supporting Standard or Quotient encoder + H0..H5 readout + 49-param F_phi."""

    def __init__(
        self,
        arch: str,
        seed: int = 101,
        use_quotient: bool = False,
        detrend_linear: bool = True,
        head_kind: str = "H1_RawAffine",
        with_app_head: bool = True,
        law_kind: str = "ratio",
    ):
        super().__init__()
        self.arch = arch
        self.use_quotient = use_quotient
        self.detrend_linear = detrend_linear
        self.head_kind = head_kind
        self.law_kind = law_kind

        torch.manual_seed(seed + 18000)
        if use_quotient:
            self.enc = QuotientFactorizedEncoder(arch, seed=seed, detrend_linear=detrend_linear)
            self.bn_s = nn.BatchNorm1d(64, affine=False, momentum=0.01)
            self.bn_a = nn.BatchNorm1d(64, affine=False, momentum=0.01)
            self.readout_in_dim = 64
            if with_app_head:
                self.marg_app = nn.Sequential(nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 132))
            else:
                self.marg_app = None
        else:
            cfg = read_json(locations(arch, OOD, "D01", 42)[0] / "config.json")
            torch.manual_seed(seed)
            self.enc = build_encoder(cfg)
            self.bn_s = nn.BatchNorm1d(128, affine=False, momentum=0.01)
            self.bn_a = None
            self.readout_in_dim = 128
            self.marg_app = None

        self.readout = ReadoutHead(head_kind, self.readout_in_dim, seed=seed)
        torch.manual_seed(seed + 18200)
        self.F = nn.Sequential(nn.Linear(1, 16), nn.Tanh(), nn.Linear(16, 1))

    def encode(self, x: torch.Tensor):
        if self.use_quotient:
            z_s, z_a, fiber = self.enc.forward_split(x)
            zbs = self.bn_s(z_s)
            zba = self.bn_a(z_a)
            return torch.cat([z_s, z_a], dim=1), zbs, zba, fiber
        z = self.enc(x)
        zb = self.bn_s(z)
        return z, zb, None, None

    def predict_raw(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns (full_z, z_struct_bn, raw_scale_a)."""
        z, zbs, _, _ = self.encode(x)
        if self.head_kind in ("H5_NativeCoord", "H5_NativeLogCoord"):
            # For H5, read directly from un-normalized encoder coordinate z_s[:, 0] (NO extra trainable head, NO BN clipping!)
            z_src = z[:, : self.readout_in_dim]
            a = self.readout.forward_raw(z_src)
        else:
            a = self.readout.forward_raw(zbs)
        return z, zbs, a

    def law_unstd(self, a: torch.Tensor, sc: torch.Tensor, mv: float, sv: float) -> torch.Tensor:
        a_safe = a.clamp(min=0.25, max=200.0)
        if self.law_kind == "log":
            t = (torch.log(sc[None, :].clamp(min=1e-4)) - torch.log(a_safe)).unsqueeze(-1)
        elif self.law_kind == "additive":
            t = ((sc[None, :] - a_safe) / 8.0).unsqueeze(-1)
        elif self.law_kind == "area":
            # Equivalent parametrization u = a^2 -> t = s / sqrt(u)
            t = (sc[None, :] / torch.sqrt(a_safe.clamp(min=1e-4))).unsqueeze(-1)
        elif self.law_kind == "inverse":
            # Equivalent parametrization v = 1/a -> t = s * v
            t = (sc[None, :] * a_safe).unsqueeze(-1)
        else:
            t = (sc[None, :] / a_safe).unsqueeze(-1)
        return self.F(t).squeeze(-1) * sv + mv

    def transparent_param_breakdown(self) -> dict[str, int]:
        """Explicitly report encoder, extra head, AND effective last-layer readout weights (never hide H5 last-layer row!)."""
        enc_p = count_params(self.enc)
        extra_head_p = self.readout.extra_param_count()
        law_p = count_params(self.F)
        app_p = count_params(self.marg_app) if self.marg_app is not None else 0
        # For H5_NativeCoord / H5_NativeLogCoord, row 0 of encoder's final linear layer acts as native readout
        if self.head_kind in ("H5_NativeCoord", "H5_NativeLogCoord"):
            if self.arch == "cnn":
                last_in = 176 if self.use_quotient else 256
            else:
                last_in = 96 if self.use_quotient else 128
            eff_readout_p = last_in + 1
        else:
            eff_readout_p = extra_head_p
        return dict(
            enc_params=enc_p,
            extra_head_params=extra_head_p,
            effective_readout_params=eff_readout_p,
            law_params=law_p,
            aux_app_params=app_p,
            inference_params=enc_p + extra_head_p,
        )


@torch.no_grad()
def forward_native(model: NativeRSLModel, imgs: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    zs, zss, cs = [], [], []
    for i in range(0, len(imgs), 128):
        xb = torch.from_numpy(imgs[i : i + 128, None]).float() / 255.0
        z, zbs, a = model.predict_raw(xb)
        zs.append(z.numpy()); zss.append(zbs.numpy()); cs.append(a.numpy())
    return np.concatenate(zs, 0), np.concatenate(zss, 0), np.concatenate(cs, 0)


# ---------------------------------------------------------------------------
# Unified 3-Tier Evaluation Protocol (A5 + Constraint #14)
# ---------------------------------------------------------------------------

def local_gap_bulge_metric(pred_r: np.ndarray, true_r: np.ndarray, n_bins: int = 6) -> float:
    """Measure local non-linear bulge (max absolute residual of binned mean bias vs linear fit inside test range)."""
    order = np.argsort(true_r)
    r_s = true_r[order]
    p_s = pred_r[order]
    edges = np.linspace(r_s.min(), r_s.max() + 1e-6, n_bins + 1)
    bx, by = [], []
    for i in range(n_bins):
        m = (r_s >= edges[i]) & (r_s < edges[i + 1])
        if m.sum() >= 5:
            bx.append(float(r_s[m].mean()))
            by.append(float((p_s[m] - r_s[m]).mean()))
    if len(bx) < 3:
        return float(np.abs(p_s - r_s).mean())
    bx_a = np.array(bx); by_a = np.array(by)
    # Second finite difference of binned bias measures genuine local bulge/curvature
    d2 = np.diff(by_a, n=2)
    return float(np.sqrt(np.mean(d2 ** 2)))


def evaluate_predictions_3tier(
    a_cal: np.ndarray,
    r_cal: np.ndarray,
    a_te: np.ndarray,
    test_dict: dict,
    is_log_native: bool = False,
    supervised_calibration_only: bool = True,
) -> dict:
    """Strictly separate:
      Tier 1: Label-free native relational metrics (MRR, Spearman, scale-free ratio consistency, illegal rate)
      Tier 2: Physical-unit affine calibration fitted ONLY on training-support calibration split (single RMSE,
              additive 4-tuple transfer RMSE, multiplicative ratio 4-tuple transfer RMSE, composition L=16, local bulge).
    Never deletes illegal predictions (a <= 0); records exact illegal_rate!
    """
    a_cal = np.asarray(a_cal, dtype=np.float64).reshape(-1, 1)
    a_te = np.asarray(a_te, dtype=np.float64).reshape(-1, 1)
    r_cal = np.asarray(r_cal, dtype=np.float64).reshape(-1)
    r_te = test_dict["r"]
    qa, qb, qc, qd = test_dict["quad_add"].T
    qma, qmb, qmc, qmd = test_dict["quad_mul"].T

    illegal_single = float((a_te[:, 0] <= 0).mean())
    out_add_raw = a_te[qc] + (a_te[qb] - a_te[qa])
    illegal_add_transfer = float((out_add_raw[:, 0] <= 0).mean())

    # Tier 1: Label-free native metrics (ZERO labels!)
    mrr_add = float(recall(retrieve(a_te, diff, test_dict["quad_add"], test_dict["cand_add"]))["mrr"])
    # For log/ratio retrieval, operate in log-space on safe clamped positive values (still reporting illegal rate!)
    log_a_te = np.log(np.clip(a_te, 1e-4, None))
    mrr_mul = float(recall(retrieve(log_a_te, diff, test_dict["quad_mul"], test_dict["cand_mul"]))["mrr"])
    spear = float(sp_stats.spearmanr(a_te[:, 0], r_te).statistic) if np.std(a_te) > 1e-10 else 0.0
    # Label-free scale-invariant ratio consistency: |(a_c * a_b / (a_a * a_d)) - 1|
    if illegal_single == 0.0:
        ratio_pred = (a_te[qmc, 0] * a_te[qmb, 0]) / np.clip(a_te[qma, 0] * a_te[qmd, 0], 1e-6, None)
        ratio_free_err = float(rms(ratio_pred - 1.0))
    else:
        ratio_free_err = float(rms((np.clip(a_te[qmc, 0], 1e-4, None) * np.clip(a_te[qmb, 0], 1e-4, None)) /
                                   np.clip(np.clip(a_te[qma, 0], 1e-4, None) * np.clip(a_te[qmd, 0], 1e-4, None), 1e-6, None) - 1.0))

    # Tier 2: Physical-unit calibration strictly on training-support calibration split (NEVER test!)
    # (a) Additive affine calibration r ≈ alpha * a + beta
    dec_lin = probe(a_cal, r_cal, False)
    pred_single = dec_lin(a_te)
    e_single = pred_single - r_te
    single_rmse = float(rms(e_single))

    pred_add = dec_lin(out_add_raw)
    e_add = pred_add - r_te[qd]
    add_transfer_rmse = float(rms(e_add))
    add_failure_rate = float((np.abs(e_add) > 0.5).mean())

    # (b) Multiplicative ratio calibration (pure scale factor k: r ≈ k * a, zero intercept bias, compatible with ratio law!)
    # If a is already positive ratio scale, fit k = median(r_cal / a_cal) on calibration support
    valid_cal = a_cal[:, 0] > 1e-4
    if valid_cal.any():
        k_ratio = float(np.median(r_cal[valid_cal] / a_cal[valid_cal, 0]))
    else:
        k_ratio = 1.0
    pred_mul_raw = k_ratio * (a_te[qmc, 0] * a_te[qmb, 0]) / np.where(np.abs(a_te[qma, 0]) > 1e-4, a_te[qma, 0], 1e-4)
    e_mul = pred_mul_raw - r_te[qmd]
    mul_transfer_rmse = float(rms(e_mul))

    # Also log-linear calibration for strictly log-native readouts: log(r) ≈ c1 * log(a) + c0
    if valid_cal.any():
        dec_log = probe(np.log(a_cal[valid_cal]), np.log(r_cal[valid_cal]), False)
        out_log = log_a_te[qmc] + (log_a_te[qmb] - log_a_te[qma])
        pred_mul_log = np.exp(np.clip(dec_log(out_log), -4.0, 5.5))
        mul_log_transfer_rmse = float(rms(pred_mul_log - r_te[qmd]))
    else:
        mul_log_transfer_rmse = float("nan")

    # (c) Multi-step composition L=16 on additive trials (when within valid support [5, 24] or test range)
    dr = r_te[qb] - r_te[qa]
    r_lo, r_hi = float(r_te.min()), float(r_te.max())
    last = r_te[qc] + 16.0 * dr
    common = (last >= r_lo) & (last <= r_hi)
    if common.sum() >= 10:
        h16 = a_te[qc] + 16.0 * (a_te[qb] - a_te[qa])
        comp_l16 = float(rms((dec_lin(h16) - last)[common]))
    else:
        # Try L=4 for narrow gap bands
        last4 = r_te[qc] + 4.0 * dr
        c4 = (last4 >= r_lo) & (last4 <= r_hi)
        if c4.sum() >= 10:
            h4 = a_te[qc] + 4.0 * (a_te[qb] - a_te[qa])
            comp_l16 = float(rms((dec_lin(h4) - last4)[c4]))
        else:
            comp_l16 = float("nan")

    bulge = local_gap_bulge_metric(pred_single, r_te)

    return dict(
        single_rmse=single_rmse,
        add_transfer_rmse=add_transfer_rmse,
        mul_transfer_rmse=mul_transfer_rmse,
        mul_log_transfer_rmse=mul_log_transfer_rmse,
        add_failure_rate=add_failure_rate,
        mrr_add=mrr_add,
        mrr_mul=mrr_mul,
        spearman=spear,
        ratio_free_err=ratio_free_err,
        comp_multi_rmse=comp_l16,
        local_bulge_curv=bulge,
        illegal_single_rate=illegal_single,
        illegal_add_rate=illegal_add_transfer,
        var_a_cal=float(a_cal.var()),
        collapse=bool(float(a_cal.var()) <= 1e-6 or not np.all(np.isfinite(a_te))),
        e_add_vec=e_add,  # kept in-memory for hierarchical bootstrap, dropped before CSV save
    )


# ---------------------------------------------------------------------------
# Proper Paired Seed Stats & True Two-Level Hierarchical Bootstrap CI
# ---------------------------------------------------------------------------

def paired_seed_summary(a: np.ndarray, b: np.ndarray) -> dict:
    """Seed-level paired statistics (lower is better). Clearly separates numerical, stability, and p-value."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    d = a - b
    n = len(d)
    ma, sa = float(a.mean()), float(a.std(ddof=1)) if n > 1 else 0.0
    mb, sb = float(b.mean()), float(b.std(ddof=1)) if n > 1 else 0.0
    md = float(d.mean())
    sd = float(d.std(ddof=1)) if n > 1 else 0.0
    se = sd / math.sqrt(n) if n > 1 else 0.0
    t_crit = float(sp_stats.t.ppf(0.975, df=n - 1)) if n > 1 else 0.0
    t_p = float(sp_stats.ttest_rel(a, b).pvalue) if (n > 1 and sd > 1e-12) else 1.0
    try:
        w_p = float(sp_stats.wilcoxon(a, b).pvalue) if (n > 1 and np.any(d != 0)) else 1.0
    except Exception:
        w_p = 1.0
    wins = int((a < b).sum())
    rel_imp = float((mb - ma) / max(abs(mb), 1e-12))
    se_a = sa / math.sqrt(n) if n > 1 else 0.0
    return dict(
        n_seeds=n,
        mean=ma,
        std=sa,
        interseed_ci95_lo=ma - t_crit * se_a,
        interseed_ci95_hi=ma + t_crit * se_a,
        ref_mean=mb,
        ref_std=sb,
        paired_diff=md,
        paired_ci95_lo=md - t_crit * se,
        paired_ci95_hi=md + t_crit * se,
        rel_improvement=rel_imp,
        paired_t_p=t_p,
        wilcoxon_p=w_p,
        wins=wins,
    )


def hierarchical_bootstrap_ci(per_seed_errors: list[np.ndarray], quad: np.ndarray, n_boot: int = 1000, seed: int = 18999) -> tuple[float, float]:
    """True two-level hierarchical bootstrap 95% CI (vectorized NumPy, exact same math):
      Level 1: resample independent training seeds with replacement
      Level 2: resample target images with replacement (preserving 4-tuple image clustering).
    NEVER averages per-seed bootstrap bounds!
    """
    rng = np.random.default_rng(seed)
    n_seeds = len(per_seed_errors)
    qd = np.asarray(quad[:, 3], dtype=np.int64)
    uniq_imgs, inv = np.unique(qd, return_inverse=True)
    m_imgs = len(uniq_imgs)
    cnt = np.bincount(inv, minlength=m_imgs).astype(np.float64)
    sum_e2 = np.empty((n_seeds, m_imgs), dtype=np.float64)
    for s_i, e in enumerate(per_seed_errors):
        e2 = np.asarray(e, dtype=np.float64) ** 2
        sum_e2[s_i] = np.bincount(inv, weights=e2, minlength=m_imgs)
    # Vectorized over all n_boot resamples
    s_ix = rng.integers(0, n_seeds, size=(n_boot, n_seeds))       # (B, S)
    im_ix = rng.integers(0, m_imgs, size=(n_boot, m_imgs))        # (B, M)
    denom = np.maximum(cnt[im_ix].sum(axis=1, keepdims=True), 1.0)  # (B, 1)
    # Gather sum_e2[s_ix, im_ix] -> compute per-(b, s) image-resampled sum via bincount weights
    boots = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        w_img = np.bincount(im_ix[b], minlength=m_imgs).astype(np.float64)
        ss = sum_e2[s_ix[b]] @ w_img                              # (S,)
        boots[b] = float(np.mean(np.sqrt(ss / denom[b, 0])))
    return float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


# ---------------------------------------------------------------------------
# Nested Label Budget Sampler (Direction B)
# ---------------------------------------------------------------------------

def nested_label_indices(n_total: int, seed: int) -> dict[int, np.ndarray]:
    """Generate strictly nested labeled subsets (0%, 1%, 5%, 10%, 100%) from training support ONLY."""
    rng = np.random.default_rng(seed + 18400)
    perm = rng.permutation(n_total)
    return {
        0: np.array([], dtype=np.int64),
        1: perm[: max(1, int(round(0.01 * n_total)))],
        5: perm[: max(1, int(round(0.05 * n_total)))],
        10: perm[: max(1, int(round(0.10 * n_total)))],
        100: perm[:n_total],
    }


# ---------------------------------------------------------------------------
# Analytical FLOPs Helpers for B1.8 Compute Tracking
# ---------------------------------------------------------------------------

def enc_macs(arch: str, use_quotient: bool) -> int:
    if arch == "cnn":
        if use_quotient:
            # 2 streams of (12, 24, 48), hidden=176, dim=64
            macs = (12 * 1 * 9 * 32 * 32 + 24 * 12 * 9 * 16 * 16 + 48 * 24 * 9 * 8 * 8 + 48 * 64 * 176 + 176 * 64)
            return 2 * macs
        return 16 * 1 * 9 * 32 * 32 + 32 * 16 * 9 * 16 * 16 + 64 * 32 * 9 * 8 * 8 + 64 * 64 * 256 + 256 * 128
    if arch == "vit":
        if use_quotient:
            n_tok, d, mlp = 65, 96, 320
            one = 64 * 64 * d + 4 * (4 * n_tok * d * d + 2 * n_tok * n_tok * d + 2 * n_tok * d * mlp) + d * 64
            return 2 * one
        n_tok, d, mlp = 65, 128, 512
        return 64 * 64 * d + 4 * (4 * n_tok * d * d + 2 * n_tok * n_tok * d + 2 * n_tok * d * mlp) + d * 128
    raise ValueError(arch)


def gflops_proxy(arch: str, use_quotient: bool, enc_fwds: int, enc_bwds: int, law_lag_evals: int) -> float:
    em = enc_macs(arch, use_quotient)
    enc_flops = 2.0 * (enc_fwds * em + 2.0 * enc_bwds * em)
    law_flops = 2.0 * law_lag_evals * 32.0
    return round((enc_flops + law_flops) / 1e9, 4)


def atomic_torch_save(obj: dict, path: Path) -> None:
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def cached_marginals(key: str, imgs: np.ndarray) -> np.ndarray:
    """Cache marginals_batch(imgs) under B18/data/marg_<key>.npy for instant startup across resumable runs."""
    p = B18_DATA / f"marg_{key}.npy"
    if p.exists():
        return np.load(p)
    arr = marginals_batch(imgs).astype(np.float32)
    tmp = p.with_suffix(".tmp.npy")
    np.save(tmp, arr)
    tmp.replace(p)
    return arr


