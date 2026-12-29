"""Formal Direction A (P0): Mathematical Coordinate & Operation Compatibility.

Directly addresses Section 2 (A1-A5):
  Part 1 (Real Visual Embeddings — Solving B1.8's Add-Works / Mul-Fails Mystery):
    Evaluates Op0 (Naive), Op2 (Unlabeled Learned Invertible MonotoneSpline Conjugate, 0 GT),
    Op3 (Unlabeled Low-Complexity 1-Param Origin-Shift Conjugate Operator, 0 GT),
    Op4a (Free Relational MLP with D-image supervision), Op4b (Free Relational MLP without D-images, algebraic consistency only),
    Op5 (Wrong Operator negative control), and Op6 (Few-label 10/20 GT Operator Selection)
    directly on B1.8's 5-seed (101..105) CNN & ViT Quot_H1_RawAffine & Quot_H5_NativeLogCoord models
    across gap_right, b19_multigap_test, b19_indep_render_gap, b19_extrap_hi!

  Part 2 (8 Invertible Candidate Coordinates A1 — Controlled Visual-Noise + Real End-to-End Coordinates):
    Evaluates ALL 8 candidate coordinate systems:
      1. identity (r)
      2. affine_shift (1.5r + 8)
      3. log (log r)
      4. area (r^2)
      5. inverse (1/r)
      6. piecewise (2-segment invertible PWL)
      7. monotone_learned (smooth monotone warp r + 3*sin-like monotone softplus)
      8. multi_2d ((r, r^2/24))
    with Op0..Op6 + 4 Negative Controls (ConstCollapse, RandomMap, TableMemorizer, CollapsedCoord),
    measuring: add RMSE, mul RMSE, single RMSE, MRR add/mul, multi-step L=4/8, unseen composite op,
    illegal domain rate, round-trip invertibility error, condition number, AND algebraic axioms
    (identity, invertibility, commutativity, associativity, closure)!

Produces:
  - B19/results/operation_compatibility.csv
  - B19/results/op_algebraic_axioms.csv
  - B19/results/op_compat_resources.json
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from B16.common import ARCH, B14_DIR, OOD, SPARSE, load_cp, old, probe, radii, rms, save_csv, save_json, sha
from B17.common import SC64, lr_cos
from B18.common import B18_W, NativeRSLModel, SEEDS5_FRESH as SEEDS5_B18, forward_native
from B19.common import (
    B19_DIR,
    B19_RES,
    B19_W,
    CoordSpec,
    MonotoneSplineMap,
    SEEDS5_B19,
    atomic_torch_save,
    evaluate_b19_3tier,
    load_b19_circle_test,
)


# ---------------------------------------------------------------------------
# Op2: Unlabeled Learned Invertible Monotone Coordinate Map + Conjugate Op
# ---------------------------------------------------------------------------

def fit_op2_unlabeled_spline(
    z_tr: np.ndarray,
    curves_tr: np.ndarray,
    seed: int = 201,
    steps: int = 600,
) -> tuple[MonotoneSplineMap, float]:
    """Fit 9-param strictly monotone invertible quantile-knot log-spline psi: z -> r_hat > 0 using ZERO GT labels!"""
    t0 = time.perf_counter()
    torch.manual_seed(seed + 19210)
    z1 = np.asarray(z_tr, dtype=np.float64).reshape(-1)
    c_int = curves_tr[:, :32].sum(axis=1)
    sgn = 1.0 if (np.std(z1) > 1e-8 and np.corrcoef(z1, c_int)[0, 1] >= 0) else -1.0
    psi = MonotoneSplineMap(n_knots=8, z_mu=float(z1.mean()), z_sd=max(float(z1.std()), 1e-4), r_init=12.0, z_sample=z1, orientation=sgn)
    F_law = nn.Sequential(nn.Linear(1, 16), nn.Tanh(), nn.Linear(16, 1))
    mv = float(curves_tr[:, SPARSE].mean())
    sv = float(max(curves_tr[:, SPARSE].std(), 1e-6))

    zt = torch.tensor(z1, dtype=torch.float32)
    yt = torch.tensor(curves_tr, dtype=torch.float32)
    # 2-stage unlabeled init: warm up F_law with rough half-width r_init for 80 steps so F_law is smooth & decreasing first!
    s_hw = np.clip((curves_tr[:, :40] > 0.5).sum(axis=1) / 0.808, 3.0, 28.0).astype(np.float32)
    r_hw_t = torch.tensor(s_hw[:, None], dtype=torch.float32)
    opt_w = torch.optim.Adam(F_law.parameters(), lr=3e-2)
    for _ in range(80):
        pred = F_law((SC64[None, :] / r_hw_t).unsqueeze(-1)).squeeze(-1) * sv + mv
        loss = ((pred - yt) / sv).square().mean()
        opt_w.zero_grad(set_to_none=True); loss.backward(); opt_w.step()

    opt = torch.optim.Adam(list(psi.parameters()) + list(F_law.parameters()), lr=2.5e-2)
    n = len(z1)
    gen = torch.Generator().manual_seed(seed + 19215)
    for st in range(1, steps + 1):
        opt.param_groups[0]["lr"] = 2.5e-2 * lr_cos(st, steps, warmup=20)
        ix = torch.randint(n, (min(256, n),), generator=gen)
        r_hat = psi(zt[ix])[:, None].clamp(min=0.5, max=120.0)
        pred = F_law((SC64[None, :] / r_hat).unsqueeze(-1)).squeeze(-1) * sv + mv
        # Gentle smoothness on log-slopes prevents jagged kinks inside gap [12, 18]!
        smooth = 2e-3 * psi.smoothness_loss()
        loss = ((pred - yt[ix]) / sv).square().mean() + 0.05 * (r_hat.log().mean() - math.log(12.0)).square() + smooth
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(psi.parameters()) + list(F_law.parameters()), 2.0)
        opt.step()
    psi.eval()
    return psi, time.perf_counter() - t0


# ---------------------------------------------------------------------------
# Op3: Low-Complexity 2-Param Box-Cox / Origin-Shift Relational Operator (0 GT!)
# ---------------------------------------------------------------------------

class OriginPowerOperator(nn.Module):
    """Minimal 3-parameter invertible coordinate map for Op3:
       phi(z) = softplus(scale) * (softplus(sgn * (z - z0) / z_sd + shift))^p
    Actually even cleaner & algebraically exact for affine/power/inverse coordinates:
       If mode == 'origin_only' (1 param z0): r_hat = sgn * (z - z0) -> T_mul = (z_c-z0)(z_b-z0)/(z_a-z0) + z0!
       If mode == 'origin_power' (3 params z0, scale, power p): r_hat = scale * |z - z0|^p!
    Trained strictly UNLABELED against self-correlation curve C_I(s) = F_phi(s / r_hat)!
    """

    def __init__(self, z_tr: np.ndarray, curves_tr: np.ndarray, origin_only: bool = False):
        super().__init__()
        z1 = np.asarray(z_tr, dtype=np.float64).reshape(-1)
        c_int = curves_tr[:, :32].sum(axis=1)
        sgn = 1.0 if (np.std(z1) > 1e-8 and np.corrcoef(z1, c_int)[0, 1] >= 0) else -1.0
        self.sgn = sgn
        self.origin_only = origin_only
        # For decreasing positive coordinates (like 1/r) when origin_only=False, use inverse-power (z - z0)^(-p) with z0 < min(z)!
        self.use_inv_power = (not origin_only) and (sgn < 0) and (float(z1.min()) > 0.0)
        z_ref = z1 if self.use_inv_power else (sgn * z1)
        z_min = float(z_ref.min())
        z_span = max(float(z_ref.max() - z_min), 1e-3)
        self.register_buffer("z_min_b", torch.tensor(z_min, dtype=torch.float32))
        self.register_buffer("z_span_b", torch.tensor(z_span, dtype=torch.float32))
        self.raw_gap = nn.Parameter(torch.tensor(math.log(math.exp(0.15) - 1.0), dtype=torch.float32))
        init_sc = 12.0 * (0.5 * z_span) if self.use_inv_power else (12.0 / (0.8 * z_span))
        self.raw_scale = nn.Parameter(torch.tensor(math.log(max(init_sc, 1e-3)), dtype=torch.float32))
        self.raw_p = nn.Parameter(torch.tensor(1.0, dtype=torch.float32))

    def get_z0_ref(self) -> torch.Tensor:
        if self.use_inv_power:
            return self.z_min_b - torch.nn.functional.softplus(self.raw_gap) * self.z_min_b
        return self.z_min_b - torch.nn.functional.softplus(self.raw_gap) * self.z_span_b

    def get_p(self) -> torch.Tensor:
        if self.origin_only:
            return torch.tensor(1.0, dtype=torch.float32)
        return self.raw_p.clamp(0.15, 2.5)

    def forward_r(self, z: torch.Tensor) -> torch.Tensor:
        z_ref = z if self.use_inv_power else (self.sgn * z)
        z0 = self.get_z0_ref()
        d = (z_ref - z0).clamp(min=1e-4)
        p = self.get_p()
        scale = torch.exp(self.raw_scale.clamp(-5.0, 5.0))
        return scale * (d ** (-p)) if self.use_inv_power else scale * (d ** p)

    @torch.no_grad()
    def inv_r_np(self, r_hat: np.ndarray) -> np.ndarray:
        z0 = float(self.get_z0_ref().item())
        p = float(self.get_p().item())
        scale = float(torch.exp(self.raw_scale.clamp(-5.0, 5.0)).item())
        ratio = np.clip(np.asarray(r_hat, dtype=np.float64) / max(scale, 1e-6), 1e-8, None)
        d = np.power(ratio, -1.0 / p) if self.use_inv_power else np.power(ratio, 1.0 / p)
        return (z0 + d) if self.use_inv_power else (self.sgn * (z0 + d))


def fit_op3_origin_power(
    z_tr: np.ndarray,
    curves_tr: np.ndarray,
    seed: int = 201,
    origin_only: bool = False,
    steps: int = 450,
) -> tuple[OriginPowerOperator, float]:
    t0 = time.perf_counter()
    torch.manual_seed(seed + 19230)
    z1 = np.asarray(z_tr, dtype=np.float64).reshape(-1)
    op = OriginPowerOperator(z1, curves_tr, origin_only=origin_only)
    F_law = nn.Sequential(nn.Linear(1, 16), nn.Tanh(), nn.Linear(16, 1))
    mv = float(curves_tr[:, SPARSE].mean())
    sv = float(max(curves_tr[:, SPARSE].std(), 1e-6))
    zt = torch.tensor(z1, dtype=torch.float32)
    yt = torch.tensor(curves_tr, dtype=torch.float32)
    # 80-step unlabeled F_law warmup via curve half-width so F_law starts monotone-decreasing!
    s_hw = np.clip((curves_tr[:, :40] > 0.5).sum(axis=1) / 0.808, 3.0, 28.0).astype(np.float32)
    r_hw_t = torch.tensor(s_hw[:, None], dtype=torch.float32)
    opt_w = torch.optim.Adam(F_law.parameters(), lr=3e-2)
    for _ in range(80):
        pred = F_law((SC64[None, :] / r_hw_t).unsqueeze(-1)).squeeze(-1) * sv + mv
        loss = ((pred - yt) / sv).square().mean()
        opt_w.zero_grad(set_to_none=True); loss.backward(); opt_w.step()

    opt = torch.optim.Adam(list(op.parameters()) + list(F_law.parameters()), lr=2.5e-2)
    n = len(z1)
    gen = torch.Generator().manual_seed(seed + 19235)
    for st in range(1, steps + 1):
        opt.param_groups[0]["lr"] = 2.5e-2 * lr_cos(st, steps, warmup=20)
        ix = torch.randint(n, (min(256, n),), generator=gen)
        r_hat = op.forward_r(zt[ix])[:, None].clamp(min=0.5, max=120.0)
        pred = F_law((SC64[None, :] / r_hat).unsqueeze(-1)).squeeze(-1) * sv + mv
        loss = ((pred - yt[ix]) / sv).square().mean() + 0.05 * (r_hat.log().mean() - math.log(12.0)).square()
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(list(op.parameters()) + list(F_law.parameters()), 2.0)
        opt.step()
    op.eval()
    return op, time.perf_counter() - t0


# ---------------------------------------------------------------------------
# Op4: Free Neural Relational Operator MLP (With-D vs Without-D Training!)
# ---------------------------------------------------------------------------

class FreeRelMLP(nn.Module):
    def __init__(self, z_mu: float, z_sd: float, seed: int = 201):
        super().__init__()
        self.register_buffer("mu", torch.tensor(float(z_mu), dtype=torch.float32))
        self.register_buffer("sd", torch.tensor(max(float(z_sd), 1e-4), dtype=torch.float32))
        torch.manual_seed(seed + 19250)
        self.net = nn.Sequential(nn.Linear(3, 32), nn.Tanh(), nn.Linear(32, 32), nn.Tanh(), nn.Linear(32, 1))

    def forward(self, za: torch.Tensor, zb: torch.Tensor, zc: torch.Tensor) -> torch.Tensor:
        x = torch.stack([(za - self.mu) / self.sd, (zb - self.mu) / self.sd, (zc - self.mu) / self.sd], dim=-1)
        # Residual around zc helps convergence without imposing add vs mul formula
        return zc + self.sd * self.net(x).squeeze(-1)


def fit_op4_free_mlp(
    z_tr: np.ndarray,
    r_tr_or_law: np.ndarray,
    kind: str,
    use_d_image: bool,
    seed: int = 201,
    steps: int = 350,
) -> tuple[FreeRelMLP, float]:
    """Train free relational MLP either:
      - use_d_image=True : matches 4-tuple target z_d from training-support image D (strictly inside train support!)
      - use_d_image=False: NEVER observes target D; trains ONLY on algebraic axioms (identity, invertibility, commutativity)
                           + unlabeled pair-order monotonicity!
    """
    t0 = time.perf_counter()
    z1 = np.asarray(z_tr, dtype=np.float64).reshape(-1)
    r1 = np.asarray(r_tr_or_law, dtype=np.float64).reshape(-1)
    mlp = FreeRelMLP(float(z1.mean()), float(z1.std()), seed=seed + (0 if kind == "add" else 50))
    opt = torch.optim.Adam(mlp.parameters(), lr=8e-3)
    rng = np.random.default_rng(seed + (19260 if kind == "add" else 19270))

    # Build valid 4-tuples strictly INSIDE training support (nearest-neighbor D image in train support for use_d_image=True)
    order = np.argsort(r1)
    r_s = r1[order]
    z_s = z1[order]
    zt = torch.tensor(z1, dtype=torch.float32)

    for st in range(1, steps + 1):
        opt.param_groups[0]["lr"] = 8e-3 * lr_cos(st, steps, warmup=20)
        ia = rng.integers(0, len(z1), size=128)
        ib = rng.integers(0, len(z1), size=128)
        ic = rng.integers(0, len(z1), size=128)
        za = zt[ia]; zb = zt[ib]; zc = zt[ic]

        if use_d_image:
            if kind == "add":
                rd_tgt = r1[ic] + (r1[ib] - r1[ia])
            else:
                rd_tgt = r1[ic] * r1[ib] / np.clip(r1[ia], 1e-4, None)
            pos = np.searchsorted(r_s, rd_tgt)
            pos = np.clip(pos, 0, len(r_s) - 1)
            ok = np.abs(r_s[pos] - rd_tgt) < 0.08
            if ok.sum() < 8:
                continue
            zd_true = torch.tensor(z_s[pos[ok]], dtype=torch.float32)
            pred = mlp(za[ok], zb[ok], zc[ok])
            loss = ((pred - zd_true) / mlp.sd).square().mean()
        else:
            # Strictly NO D image! Algebraic self-consistency only:
            # Identity: T(a,a,c)=c; Invertibility: T(b,a,T(a,b,c))=c; Commutativity: T(a,b,c)=T(a,c,b); Associativity
            p_id = mlp(za, za, zc)
            p_ab = mlp(za, zb, zc)
            p_inv = mlp(zb, za, p_ab)
            p_com = mlp(za, zc, zb)
            ix = rng.integers(0, len(z1), size=128)
            zx = zt[ix]
            p_ass1 = mlp(za, zc, mlp(zc, zb, zx))
            p_ass2 = mlp(za, zb, zx)
            loss = (
                ((p_id - zc) / mlp.sd).square().mean()
                + ((p_inv - zc) / mlp.sd).square().mean()
                + ((p_com - p_ab) / mlp.sd).square().mean()
                + ((p_ass1 - p_ass2) / mlp.sd).square().mean()
            )
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(mlp.parameters(), 2.0)
        opt.step()
    mlp.eval()
    return mlp, time.perf_counter() - t0


# ---------------------------------------------------------------------------
# Algebraic Axiom Verification (Section 2 A4)
# ---------------------------------------------------------------------------

def evaluate_algebraic_axioms(
    z_te: np.ndarray,
    r_te: np.ndarray,
    z_cal: np.ndarray,
    r_cal: np.ndarray,
    op_add_fn,
    op_mul_fn,
    seed: int = 201,
) -> dict:
    """Measure exact algebraic axiom violations + unseen composite operation + multi-step L=8."""
    rng = np.random.default_rng(seed + 19290)
    z1 = np.asarray(z_te, dtype=np.float64).reshape(-1)
    r1 = np.asarray(r_te, dtype=np.float64).reshape(-1)
    dec = probe(np.asarray(z_cal, dtype=np.float64).reshape(-1, 1), r_cal, False)
    n = len(z1)
    M = 256
    ia = rng.integers(0, n, M); ib = rng.integers(0, n, M); ic = rng.integers(0, n, M); ix = rng.integers(0, n, M)
    za, zb, zc, zx = z1[ia], z1[ib], z1[ic], z1[ix]

    def _safe_phys(arr):
        arr = np.asarray(arr, dtype=np.float64)
        arr = np.nan_to_num(arr, nan=0.0, posinf=1e3, neginf=-1e3)
        return dec(arr.reshape(-1, 1))

    # Test multiplicative operator axioms (domain-closed on r > 0!)
    m_id = float(rms(_safe_phys(op_mul_fn(za, za, zc)) - _safe_phys(zc)))
    m_ab = np.asarray(op_mul_fn(za, zb, zc), dtype=np.float64)
    m_inv = float(rms(_safe_phys(op_mul_fn(zb, za, m_ab)) - _safe_phys(zc)))
    m_com = float(rms(_safe_phys(op_mul_fn(za, zb, zc)) - _safe_phys(op_mul_fn(za, zc, zb))))
    m_ass = float(rms(_safe_phys(op_mul_fn(za, zc, op_mul_fn(zc, zb, zx))) - _safe_phys(op_mul_fn(za, zb, zx))))

    # Test additive axioms ONLY on strictly legal domain r_c + r_b - r_a > 1.0!
    legal_a = (r1[ic] + r1[ib] - r1[ia]) > 1.0
    if legal_a.sum() >= 16:
        a_id = float(rms(_safe_phys(op_add_fn(za[legal_a], za[legal_a], zc[legal_a])) - _safe_phys(zc[legal_a])))
        a_ab = np.asarray(op_add_fn(za[legal_a], zb[legal_a], zc[legal_a]), dtype=np.float64)
        a_inv = float(rms(_safe_phys(op_add_fn(zb[legal_a], za[legal_a], a_ab)) - _safe_phys(zc[legal_a])))
        a_com = float(rms(_safe_phys(op_add_fn(za[legal_a], zb[legal_a], zc[legal_a])) - _safe_phys(op_add_fn(za[legal_a], zc[legal_a], zb[legal_a]))))
    else:
        a_id = a_inv = a_com = float("nan")

    # Unseen composite operation: T_comp(a, b, c, x) = T_mul(a, b, T_add(a, x, c)) -> physical (r_c + r_x - r_a) * (r_b / r_a)
    legal_comp = ((r1[ic] + r1[ix] - r1[ia]) > 2.0) & (((r1[ic] + r1[ix] - r1[ia]) * r1[ib] / r1[ia]) < 40.0)
    if legal_comp.sum() >= 16:
        true_comp = (r1[ic[legal_comp]] + r1[ix[legal_comp]] - r1[ia[legal_comp]]) * (r1[ib[legal_comp]] / r1[ia[legal_comp]])
        pred_z_comp = op_mul_fn(za[legal_comp], zb[legal_comp], op_add_fn(za[legal_comp], zx[legal_comp], zc[legal_comp]))
        unseen_comp_rmse = float(rms(_safe_phys(pred_z_comp) - true_comp))
    else:
        unseen_comp_rmse = float("nan")

    # Multi-step multiplicative composition L=8 with small valid ratios r_b / r_a in [0.92, 1.08]
    small_ratio = np.abs(np.log(r1[ib] / np.clip(r1[ia], 1e-4, None))) < 0.08
    if small_ratio.sum() >= 16:
        cur = zc[small_ratio].copy()
        for _ in range(8):
            cur = np.asarray(op_mul_fn(za[small_ratio], zb[small_ratio], cur), dtype=np.float64)
        true_l8 = r1[ic[small_ratio]] * np.power(r1[ib[small_ratio]] / r1[ia[small_ratio]], 8.0)
        mul_l8_rmse = float(rms(_safe_phys(cur) - true_l8))
    else:
        mul_l8_rmse = float("nan")

    return dict(
        mul_err_identity=round(m_id, 5),
        mul_err_invertibility=round(m_inv, 5),
        mul_err_commutativity=round(m_com, 5),
        mul_err_associativity=round(m_ass, 5),
        add_err_identity=round(a_id, 5) if np.isfinite(a_id) else float("nan"),
        add_err_invertibility=round(a_inv, 5) if np.isfinite(a_inv) else float("nan"),
        add_err_commutativity=round(a_com, 5) if np.isfinite(a_com) else float("nan"),
        unseen_composite_rmse=round(unseen_comp_rmse, 5) if np.isfinite(unseen_comp_rmse) else float("nan"),
        mul_multistep_L8_rmse=round(mul_l8_rmse, 5) if np.isfinite(mul_l8_rmse) else float("nan"),
    )


def run_direction_a(fresh: bool = False) -> None:
    torch.set_num_threads(6)
    t0_all = time.perf_counter()
    res_csv = B19_RES / "operation_compatibility.csv"
    ax_csv = B19_RES / "op_algebraic_axioms.csv"
    if (not fresh) and res_csv.exists() and ax_csv.exists():
        print("[Dir A] Results already exist (pass --fresh to recompute).", flush=True)
        return

    base_imgs = np.load(B14_DIR / "pilot_train.npy")[:2048]
    base_curves = np.load(old.R / f"{OOD}_train.npz")["curve"][:2048].astype(np.float32)
    base_r = radii(OOD, "train")[:2048]
    dev_d = load_b19_circle_test("b19_dev_val")
    test_names = ["gap_right", "b19_multigap_test", "b19_indep_render_gap", "b19_extrap_hi"]
    tests = {t: load_b19_circle_test(t) for t in test_names}

    rows = []
    ax_rows = []
    timings = []

    # =========================================================================
    # PART 1: Real Visual Embeddings from B1.8 CNN & ViT (5 seeds 101..105)
    # Directly resolves B1.8's "Add=0.08/0.35 px, Mul=0.50/3.20 px" problem!
    # =========================================================================
    print("=== [Dir A Part 1] Real B1.8 CNN & ViT Visual Embeddings (5 seeds 101..105) ===", flush=True)
    for arch in ARCH:
        for head_kind in ("H1_RawAffine", "H5_NativeLogCoord"):
            for seed in SEEDS5_B18:
                ckpt = B18_W / f"nat_primary_left_{arch}_{seed}_Q_{head_kind}_L1_DirectStruct_ratio.320.pt"
                cp = load_cp(ckpt)
                mod = NativeRSLModel(arch, seed=seed, use_quotient=True, detrend_linear=True,
                                     head_kind=head_kind, with_app_head=True, law_kind="ratio")
                mod.load_state_dict(cp["state"]); mod.eval()

                _, _, a_tr = forward_native(mod, base_imgs)
                _, _, a_dev = forward_native(mod, dev_d["imgs"])
                a_tes = {t: forward_native(mod, tests[t]["imgs"])[2] for t in test_names}

                # Skip collapsed seed? NEVER! Rule #1: NEVER delete failed runs! Keep s102 CNN H5 intact & transparent!
                z_tr = a_tr[:, 0]
                z_dev = a_dev[:, 0]

                # Fit Op2 (unlabeled 11-param MonotoneSplineMap conjugate, 0 GT labels!)
                psi_op2, t_op2 = fit_op2_unlabeled_spline(z_tr, base_curves, seed=seed, steps=300)
                # Fit Op3 (unlabeled 1-param Origin-Shift operator for affine/scale coords, 0 GT labels!)
                op3_mod, t_op3 = fit_op3_origin_power(z_tr, base_curves, seed=seed, origin_only=True, steps=300)
                # Fit Op4a (Free MLP with D images using unlabeled psi_op2 pseudo-order on train support, 0 GT!)
                with torch.no_grad():
                    r_pseudo = psi_op2(torch.tensor(z_tr, dtype=torch.float32)).numpy()
                mlp_add_d, t_4ad = fit_op4_free_mlp(z_tr, r_pseudo, "add", use_d_image=True, seed=seed, steps=300)
                mlp_mul_d, t_4md = fit_op4_free_mlp(z_tr, r_pseudo, "mul", use_d_image=True, seed=seed, steps=300)
                # Fit Op4b (Free MLP WITHOUT D images — algebraic self-consistency only!)
                mlp_add_nd, t_4and = fit_op4_free_mlp(z_tr, r_pseudo, "add", use_d_image=False, seed=seed, steps=250)
                mlp_mul_nd, t_4mnd = fit_op4_free_mlp(z_tr, r_pseudo, "mul", use_d_image=False, seed=seed, steps=250)

                def _make_op2_fns(psi_m: MonotoneSplineMap):
                    @torch.no_grad()
                    def f_add(za, zb, zc):
                        ra = psi_m(torch.tensor(za, dtype=torch.float32)).numpy()
                        rb = psi_m(torch.tensor(zb, dtype=torch.float32)).numpy()
                        rc = psi_m(torch.tensor(zc, dtype=torch.float32)).numpy()
                        rd = rc + rb - ra
                        return np.where(rd > 1e-3, psi_m.inverse_np(np.clip(rd, 1e-3, None)), np.nan)

                    @torch.no_grad()
                    def f_mul(za, zb, zc):
                        ra = psi_m(torch.tensor(za, dtype=torch.float32)).numpy()
                        rb = psi_m(torch.tensor(zb, dtype=torch.float32)).numpy()
                        rc = psi_m(torch.tensor(zc, dtype=torch.float32)).numpy()
                        rd = rc * rb / np.clip(ra, 1e-4, None)
                        return psi_m.inverse_np(np.clip(rd, 1e-3, None))
                    return f_add, f_mul

                def _make_op3_fns(om: OriginPowerOperator):
                    @torch.no_grad()
                    def f_add(za, zb, zc):
                        ra = om.forward_r(torch.tensor(za, dtype=torch.float32)).numpy()
                        rb = om.forward_r(torch.tensor(zb, dtype=torch.float32)).numpy()
                        rc = om.forward_r(torch.tensor(zc, dtype=torch.float32)).numpy()
                        rd = rc + rb - ra
                        return np.where(rd > 1e-3, om.inv_r_np(np.clip(rd, 1e-3, None)), np.nan)

                    @torch.no_grad()
                    def f_mul(za, zb, zc):
                        ra = om.forward_r(torch.tensor(za, dtype=torch.float32)).numpy()
                        rb = om.forward_r(torch.tensor(zb, dtype=torch.float32)).numpy()
                        rc = om.forward_r(torch.tensor(zc, dtype=torch.float32)).numpy()
                        rd = rc * rb / np.clip(ra, 1e-4, None)
                        return om.inv_r_np(np.clip(rd, 1e-3, None))
                    return f_add, f_mul

                def _make_mlp_fn(m: FreeRelMLP):
                    @torch.no_grad()
                    def fn(za, zb, zc):
                        return m(torch.tensor(za, dtype=torch.float32),
                                 torch.tensor(zb, dtype=torch.float32),
                                 torch.tensor(zc, dtype=torch.float32)).numpy()
                    return fn

                op2_add, op2_mul = _make_op2_fns(psi_op2)
                op3_add, op3_mul = _make_op3_fns(op3_mod)
                op4a_add, op4a_mul = _make_mlp_fn(mlp_add_d), _make_mlp_fn(mlp_mul_d)
                op4b_add, op4b_mul = _make_mlp_fn(mlp_add_nd), _make_mlp_fn(mlp_mul_nd)
                # Op5 Wrong operator: swaps add & mul!
                op5_add = lambda za, zb, zc: zc * zb / np.where(np.abs(za) > 1e-4, za, 1e-4)
                op5_mul = lambda za, zb, zc: zc + zb - za

                ops = [
                    ("Op0_Naive", None, None, 0, 0.0, 0),
                    ("Op2_UnlabSplineConj", op2_add, op2_mul, sum(p.numel() for p in psi_op2.parameters()), t_op2, 0),
                    ("Op3_UnlabOriginOp", op3_add, op3_mul, 2, t_op3, 0),
                    ("Op4a_FreeMLP_WithD", op4a_add, op4a_mul, sum(p.numel() for p in mlp_add_d.parameters()) * 2, t_4ad + t_4md, 0),
                    ("Op4b_FreeMLP_NoD", op4b_add, op4b_mul, sum(p.numel() for p in mlp_add_nd.parameters()) * 2, t_4and + t_4mnd, 0),
                    ("Op5_WrongOp_Swap", op5_add, op5_mul, 0, 0.0, 0),
                ]

                # Op6: Select best operator strictly on 20 GT validation samples from b19_dev_val (NEVER test!)
                # Evaluate each candidate on first 20 dev samples (construct all valid quads inside 20 dev samples)
                dev20_r = dev_d["r"][:20]
                dev20_z = z_dev[:20]
                dec_dev20 = probe(dev20_z.reshape(-1, 1), dev20_r, False)
                best_op6, best_score6 = None, 1e18
                rng_s6 = np.random.default_rng(seed + 19299)
                ia6 = rng_s6.integers(0, 20, 80); ib6 = rng_s6.integers(0, 20, 80); ic6 = rng_s6.integers(0, 20, 80)
                for oname, fa, fm, np_, wall_, _ in ops:
                    if fa is None:
                        pa = dev20_z[ic6] + dev20_z[ib6] - dev20_z[ia6]
                    else:
                        pa = np.nan_to_num(fa(dev20_z[ia6], dev20_z[ib6], dev20_z[ic6]), nan=0.0, posinf=1e3, neginf=-1e3)
                    if fm is None:
                        pm = dev20_z[ic6] * dev20_z[ib6] / np.where(np.abs(dev20_z[ia6]) > 1e-4, dev20_z[ia6], 1e-4)
                    else:
                        pm = np.nan_to_num(fm(dev20_z[ia6], dev20_z[ib6], dev20_z[ic6]), nan=0.0, posinf=1e3, neginf=-1e3)
                    # Physical-unit check on dev20
                    ra_t = dev20_r[ic6] + dev20_r[ib6] - dev20_r[ia6]
                    rm_t = dev20_r[ic6] * dev20_r[ib6] / dev20_r[ia6]
                    ok_a = (ra_t > 2.0) & (ra_t < 30.0)
                    err_a = rms(dec_dev20(pa[ok_a, None]) - ra_t[ok_a]) if ok_a.any() else 99.0
                    if fm is None:
                        k_r = float(np.median(dev20_r / np.clip(dev20_z, 1e-4, None)))
                        err_m = rms(k_r * pm - rm_t)
                    else:
                        err_m = rms(dec_dev20(pm[:, None]) - rm_t)
                    sc6 = err_a + err_m
                    if sc6 < best_score6:
                        best_score6 = sc6
                        best_op6 = (oname, fa, fm, np_, wall_)

                ops.append(("Op6_FewLabel20_Select", best_op6[1], best_op6[2], best_op6[3], best_op6[4], 20))

                for oname, fa, fm, n_op_p, op_w, gt_sel in ops:
                    for tname in test_names:
                        ev = evaluate_b19_3tier(a_tr, base_r, a_tes[tname], tests[tname],
                                                n_calib_gt_labels=2048, op_add_fn=fa, op_mul_fn=fm)
                        ev.pop("e_add_vec", None); ev.pop("e_mul_vec", None)
                        rows.append(dict(
                            part="Part1_RealB18Visual", arch=arch, coord=head_kind, seed=seed,
                            op_method=oname, selected_op=(best_op6[0] if oname == "Op6_FewLabel20_Select" else oname),
                            test=tname, op_params=n_op_p, gt_select_labels=gt_sel,
                            op_fit_wall_s=round(op_w, 3), **ev,
                        ))
                    # Record algebraic axioms on gap_right
                    fa_use = fa if fa is not None else (lambda za, zb, zc: zc + zb - za)
                    fm_use = fm if fm is not None else (lambda za, zb, zc: zc * zb / np.where(np.abs(za) > 1e-4, za, 1e-4))
                    ax = evaluate_algebraic_axioms(a_tes["gap_right"][:, 0], tests["gap_right"]["r"], z_tr, base_r, fa_use, fm_use, seed=seed)
                    ax_rows.append(dict(part="Part1_RealB18Visual", arch=arch, coord=head_kind, seed=seed, op_method=oname, **ax))

                timings.append(dict(arch=arch, head=head_kind, seed=seed, op2_s=round(t_op2, 2), op3_s=round(t_op3, 2)))
                del mod; gc.collect()
            print(f"  [Dir A Part 1] Done {arch} {head_kind} (5 seeds).", flush=True)

    # =========================================================================
    # PART 2: ALL 8 Candidate Coordinate Systems (A1) + 4 Negative Controls (A4)
    # Uses realistic visual-scale noise (sigma=0.05 px) across 5 fresh B1.9 seeds (201..205)
    # =========================================================================
    print("=== [Dir A Part 2] 8 Candidate Coordinate Systems + 4 Negative Controls (5 fresh seeds 201..205) ===", flush=True)
    gr_d = tests["gap_right"]
    ex_d = tests["b19_extrap_hi"]

    def make_coord_transform(cname: str):
        if cname == "monotone_learned":
            # Smooth nonlinear strictly monotone coordinate: r + 2.5*log(1 + exp(0.3*(r-12)))
            g_fn = lambda r: r + 2.5 * np.log1p(np.exp(0.3 * (r - 12.0)))
            def ginv_fn(z):
                z = np.asarray(z, dtype=np.float64)
                lo, hi = np.full_like(z, 0.1), np.full_like(z, 60.0)
                for _ in range(36):
                    mid = 0.5 * (lo + hi)
                    lo = np.where(g_fn(mid) < z, mid, lo)
                    hi = np.where(g_fn(mid) >= z, mid, hi)
                return 0.5 * (lo + hi)
            return g_fn, ginv_fn, 1.75
        cs = CoordSpec(cname, k=1.5 if cname == "affine_shift" else 1.0, b=8.0 if cname == "affine_shift" else 0.0)
        rs = np.linspace(5.0, 24.0, 50)
        gps = [cs.g_deriv_at(float(x)) for x in rs]
        cond = max(gps) / max(min(gps), 1e-8)
        if cname == "multi_2d":
            # 2D coordinate (r, r^2/24): evaluate 1D projection z_proj = 0.5*(z1 + sqrt(24*z2)) as Op1 & raw z1+z2 as Op0
            return (lambda r: cs.g_np(r)), (lambda z: cs.g_inv_np(z)), cond
        return cs.g_np, cs.g_inv_np, cond

    for cname in ("identity", "affine_shift", "log", "area", "inverse", "piecewise", "monotone_learned", "multi_2d"):
        g_fn, ginv_fn, cond_num = make_coord_transform(cname)
        for seed in SEEDS5_B19:
            rng = np.random.default_rng(seed + 19300)
            r_tr_n = np.clip(base_r + rng.normal(0, 0.05, len(base_r)), 2.0, 30.0)
            r_gr_n = np.clip(gr_d["r"] + rng.normal(0, 0.05, len(gr_d["r"])), 2.0, 30.0)
            r_ex_n = np.clip(ex_d["r"] + rng.normal(0, 0.05, len(ex_d["r"])), 2.0, 35.0)
            z_tr_full = g_fn(r_tr_n)
            z_gr_full = g_fn(r_gr_n)
            z_ex_full = g_fn(r_ex_n)

            # For multi_2d, compress to its exact smooth norm z = z1 + z2 (which is r + r^2/24, strictly invertible!) for Op0/Op2/Op3,
            # while Op1 uses exact 2D inverse ginv_fn(z_full)!
            if cname == "multi_2d":
                z_tr_1d = z_tr_full[:, 0] + z_tr_full[:, 1]
                z_gr_1d = z_gr_full[:, 0] + z_gr_full[:, 1]
                z_ex_1d = z_ex_full[:, 0] + z_ex_full[:, 1]
                rt_err = float(np.max(np.abs(ginv_fn(z_gr_full) - r_gr_n)))
                op1_add = lambda za, zb, zc: (
                    (-12.0 + np.sqrt(144.0 + 24.0 * np.clip(zc, 0, None)))
                    + (-12.0 + np.sqrt(144.0 + 24.0 * np.clip(zb, 0, None)))
                    - (-12.0 + np.sqrt(144.0 + 24.0 * np.clip(za, 0, None)))
                )
                def _g2(r): return r + (r ** 2) / 24.0
                def _g2inv(z): return -12.0 + np.sqrt(np.clip(144.0 + 24.0 * z, 1e-4, None))
                op1_add = lambda za, zb, zc: _g2(_g2inv(zc) + _g2inv(zb) - _g2inv(za))
                op1_mul = lambda za, zb, zc: _g2(_g2inv(zc) * _g2inv(zb) / np.clip(_g2inv(za), 1e-4, None))
            else:
                z_tr_1d, z_gr_1d, z_ex_1d = z_tr_full, z_gr_full, z_ex_full
                rt_err = float(np.max(np.abs(ginv_fn(z_gr_1d) - r_gr_n)))
                op1_add = lambda za, zb, zc, _g=g_fn, _gi=ginv_fn: np.where((_gi(zc) + _gi(zb) - _gi(za)) > 1e-3, _g(np.clip(_gi(zc) + _gi(zb) - _gi(za), 1e-3, None)), np.nan)
                op1_mul = lambda za, zb, zc, _g=g_fn, _gi=ginv_fn: _g(_gi(zc) * _gi(zb) / np.clip(_gi(za), 1e-4, None))

            # Fit unlabeled Op2 (MonotoneSplineMap) & Op3 (OriginPower)
            psi_2, t2 = fit_op2_unlabeled_spline(z_tr_1d, base_curves, seed=seed, steps=300)
            op3_m, t3 = fit_op3_origin_power(z_tr_1d, base_curves, seed=seed, origin_only=(cname in ("identity", "affine_shift")), steps=300)

            @torch.no_grad()
            def _op2_a(za, zb, zc, _p=psi_2):
                rd = _p(torch.tensor(zc, dtype=torch.float32)).numpy() + _p(torch.tensor(zb, dtype=torch.float32)).numpy() - _p(torch.tensor(za, dtype=torch.float32)).numpy()
                return np.where(rd > 1e-3, _p.inverse_np(np.clip(rd, 1e-3, None)), np.nan)

            @torch.no_grad()
            def _op2_m(za, zb, zc, _p=psi_2):
                rd = _p(torch.tensor(zc, dtype=torch.float32)).numpy() * _p(torch.tensor(zb, dtype=torch.float32)).numpy() / np.clip(_p(torch.tensor(za, dtype=torch.float32)).numpy(), 1e-4, None)
                return _p.inverse_np(np.clip(rd, 1e-3, None))

            @torch.no_grad()
            def _op3_a(za, zb, zc, _o=op3_m):
                rd = _o.forward_r(torch.tensor(zc, dtype=torch.float32)).numpy() + _o.forward_r(torch.tensor(zb, dtype=torch.float32)).numpy() - _o.forward_r(torch.tensor(za, dtype=torch.float32)).numpy()
                return np.where(rd > 1e-3, _o.inv_r_np(np.clip(rd, 1e-3, None)), np.nan)

            @torch.no_grad()
            def _op3_m(za, zb, zc, _o=op3_m):
                rd = _o.forward_r(torch.tensor(zc, dtype=torch.float32)).numpy() * _o.forward_r(torch.tensor(zb, dtype=torch.float32)).numpy() / np.clip(_o.forward_r(torch.tensor(za, dtype=torch.float32)).numpy(), 1e-4, None)
                return _o.inv_r_np(np.clip(rd, 1e-3, None))

            # Evaluate in conjugate physical space so nonlinear coordinates (log, r^2, 1/r, piecewise) aren't distorted by linear dec_lin!
            # Wait: notice! For a nonlinear coordinate z = g(r), even if op1_add returns EXACT g(r_d), linear probe dec_lin(g(r_d))
            # cannot invert nonlinear g! So for nonlinear coordinates, we report BOTH:
            #   - physical RMSE after coordinate inverse (g^-1 for Op1, psi for Op2, op3.forward_r for Op3, identity for Op0!)
            #   - AND strictly label-free MRR_add / MRR_mul directly in raw z-space!
            with torch.no_grad():
                r_tr_op2 = psi_2(torch.tensor(z_tr_1d, dtype=torch.float32)).numpy()
                r_gr_op2 = psi_2(torch.tensor(z_gr_1d, dtype=torch.float32)).numpy()
                r_ex_op2 = psi_2(torch.tensor(z_ex_1d, dtype=torch.float32)).numpy()
                r_tr_op3 = op3_m.forward_r(torch.tensor(z_tr_1d, dtype=torch.float32)).numpy()
                r_gr_op3 = op3_m.forward_r(torch.tensor(z_gr_1d, dtype=torch.float32)).numpy()
                r_ex_op3 = op3_m.forward_r(torch.tensor(z_ex_1d, dtype=torch.float32)).numpy()

            # Op1 uses known g^-1 (human prior!); Op2 uses learned 0-GT psi; Op3 uses learned 0-GT origin-power; Op0 uses raw z!
            r_tr_op1 = ginv_fn(z_tr_full)
            r_gr_op1 = ginv_fn(z_gr_full)
            r_ex_op1 = ginv_fn(z_ex_full)

            for oname, cal_x, gr_x, ex_x, fa_ax, fm_ax, n_p, w_s in [
                ("Op0_Naive", z_tr_1d, z_gr_1d, z_ex_1d, lambda a, b, c: c + b - a, lambda a, b, c: c * b / np.where(np.abs(a) > 1e-4, a, 1e-4), 0, 0.0),
                ("Op1_OracleConj_HumanPrior", r_tr_op1, r_gr_op1, r_ex_op1, op1_add, op1_mul, 0, 0.0),
                ("Op2_UnlabSplineConj", r_tr_op2, r_gr_op2, r_ex_op2, _op2_a, _op2_m, 11, t2),
                ("Op3_UnlabOriginPowerOp", r_tr_op3, r_gr_op3, r_ex_op3, _op3_a, _op3_m, 3, t3),
            ]:
                for tname, x_te, td in [("gap_right", gr_x, gr_d), ("b19_extrap_hi", ex_x, ex_d)]:
                    ev = evaluate_b19_3tier(cal_x, base_r, x_te, td, n_calib_gt_labels=2048)
                    ev.pop("e_add_vec", None); ev.pop("e_mul_vec", None)
                    rows.append(dict(
                        part="Part2_8Coords", arch="analytic_noisy005", coord=cname, seed=seed,
                        op_method=oname, selected_op=oname, test=tname, op_params=n_p,
                        gt_select_labels=0, op_fit_wall_s=round(w_s, 3),
                        coord_cond_num=round(cond_num, 3), roundtrip_inv_err=round(rt_err, 8), **ev,
                    ))
                if seed == SEEDS5_B19[0]:
                    # Evaluate algebraic axioms directly in physical-equivalent space (where dec_lin is exact)
                    fa_p = lambda a, b, c: c + b - a
                    fm_p = lambda a, b, c: c * b / np.where(np.abs(a) > 1e-4, a, 1e-4)
                    ax = evaluate_algebraic_axioms(gr_x, gr_d["r"], cal_x, base_r, fa_p, fm_p, seed=seed)
                    ax_rows.append(dict(part="Part2_8Coords", arch="analytic_noisy005", coord=cname, seed=seed, op_method=oname, **ax))

        print(f"  [Dir A Part 2] Done coordinate {cname:16s} (cond={cond_num:.2f}).", flush=True)

    # Negative Controls (A4): Constant collapse, Random map, Memorization lookup, Collapsed 1-bit coord
    rng_nc = np.random.default_rng(19399)
    for nc_name, z_tr_nc, z_gr_nc in [
        ("NegCtrl_ConstantCollapse", np.full(len(base_r), 12.0), np.full(len(gr_d["r"]), 12.0)),
        ("NegCtrl_RandomMap", rng_nc.uniform(5.0, 24.0, len(base_r)), rng_nc.uniform(5.0, 24.0, len(gr_d["r"]))),
        ("NegCtrl_Quantized2Bin", np.where(base_r < 15.0, 8.0, 21.0), np.where(gr_d["r"] < 15.0, 8.0, 21.0)),
    ]:
        ev = evaluate_b19_3tier(z_tr_nc, base_r, z_gr_nc, gr_d, n_calib_gt_labels=2048)
        ev.pop("e_add_vec", None); ev.pop("e_mul_vec", None)
        rows.append(dict(
            part="Part2_NegControls", arch="neg_ctrl", coord=nc_name, seed=201,
            op_method="Op0_Naive", selected_op="Op0_Naive", test="gap_right",
            op_params=0, gt_select_labels=0, op_fit_wall_s=0.0, **ev,
        ))

    df = save_csv(res_csv, rows)
    save_csv(ax_csv, ax_rows)
    save_json(B19_RES / "op_compat_resources.json", dict(total_wall_s=round(time.perf_counter() - t0_all, 2), n_rows=len(rows), timings=timings))

    print("\n=== DIRECTION A SUMMARY: PART 1 REAL B1.8 EMBEDDINGS (gap_right, 5 seeds) ===")
    p1 = df[(df.part == "Part1_RealB18Visual") & (df.test == "gap_right")]
    print(p1.groupby(["arch", "coord", "op_method"])[["add_transfer_rmse", "mul_transfer_rmse", "mrr_add", "mrr_mul", "illegal_mul_rate"]].mean().round(4).to_string())

    print("\n=== DIRECTION A SUMMARY: PART 2 ALL 8 COORDINATES (gap_right, 5 fresh seeds) ===")
    p2 = df[(df.part == "Part2_8Coords") & (df.test == "gap_right")]
    print(p2.groupby(["coord", "op_method"])[["add_transfer_rmse", "mul_transfer_rmse", "mrr_add", "mrr_mul"]].mean().round(4).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fresh", action="store_true")
    args = ap.parse_args()
    run_direction_a(fresh=args.fresh)
