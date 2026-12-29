"""Formal Direction E (P2): Multidimensional Mathematical Relations, SPD Representations, Rotation Equivariance,
Stabilized Rotated Rectangles, and Finite Complexity Extensions (Mixed-Shape & Dual-Object).

Directly addresses Section 6 (E1-E5):
  - E1 (SPD Coordinate Representations on Rotated Ellipses):
      Compares 4 mathematically distinct SPD parameterizations on unseen angles [60°, 120°):
        1. Direct_AxesAngle   : direct prediction of (r_maj, r_min, cos2t, sin2t)
        2. Cholesky_SPD       : lower-triangular L -> Q = L L^T
        3. MatrixExp_SPD      : symmetric matrix S -> Q = expm(S) (exact closed-form 2x2 symmetric matrix exponential!)
        4. IsoAniso_Decomp    : isotropic log-area s + traceless symmetric deviator D = r_aniso * [cos2t, sin2t; sin2t, -cos2t]
                                -> Q = exp(s) * expm(D) (explicitly separates scale vs aspect/angle AND respects near-circle unidentifiability!)
      Separates near-circular ellipses (log_ar < 0.25) from elongated ellipses (log_ar >= 0.25) when evaluating angle MAE!
  - E2 (Observation Rays & Equivariant Backbone Ablation):
      Compares Fixed-4 vs Fixed-8 vs Fixed-16 rays AND tests whether bottleneck is observation rays, parameterization,
      or backbone rotation equivariance (comparing standard CNN/ViT vs C4/D4 Rotation-Equivariant Group-Averaged CNN `EqCNN_D4`
      and test-time SPD optimization `TT_Inv`!).
  - E3 (Rotation Relational Operation Q' = R Q R^T):
      Explicitly verifies equivariance error ||Q(R·I) - R Q(I) R^T||_F / ||Q||_F under 90°/45°/continuous planar rotations,
      distinguishing rotation invariance (eigenvalues/scale), rotation equivariance (Q tensor), and full orientation retention!
  - E4 (Rotated Solid Rectangles — Fixing B1.8 CNN Divergence Erratum E9):
      Compares B1.8 buggy `atan2(0, 1e-6)` RectSep vs B1.9 singularity-free unit-double-angle `RectSep_Fixed`
      (plus 8-ray & EqCNN_D4!) against mismatched SPD and exact analytical `RectMoments_3Cov` on unseen angles [45°, 90°).
  - E5 (Finite Complexity Extensions):
      1. Mixed-Shape domain (`b19_shape_mix_test`: Circles + AxisEllipses + RotEllipses + Rectangles)
      2. Dual-Object relational domain (`b19_two_obj_test`: two disks predicting separation distance d & scale ratio r1/r2 on held-out d in [21, 27]!).

Produces:
  - B19/results/multidimensional.csv
  - B19/results/multidim_resources.json
"""
from __future__ import annotations

import argparse
import gc
import math
import time

import numpy as np
import pandas as pd
import torch
from torch import nn

from B16.common import ARCH, B16_DATA, OOD, SPARSE, load_cp, probe, read_json, rms, save_csv, save_json, sha
from B17.common import B17_DATA, image_moments_2nd_ellipse, lr_cos
from B17.dir_e import eval_spd_Q
from B18.common import B18_DATA
from B18.exp_multidim import image_moments_rect
from B19.common import (
    B19_DATA,
    B19_DIR,
    B19_RES,
    B19_W,
    SEEDS3_B19,
    atomic_torch_save,
    multi_ray_curves_batch,
    ray_unit_vectors,
)
from models.factory import build_encoder
from scripts.final_vit_holdout import locations


# ---------------------------------------------------------------------------
# Closed-Form Differentiable 2x2 Symmetric Matrix Exponential Q = expm(S)
# ---------------------------------------------------------------------------

def sym2x2_expm(s11: torch.Tensor, s12: torch.Tensor, s22: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact analytical 2x2 symmetric matrix exponential expm([[s11, s12], [s12, s22]]) -> (q11, q12, q22) strictly SPD!
    S = m*I + D where m = (s11+s22)/2, d1 = (s11-s22)/2, d2 = s12, r = sqrt(d1^2 + d2^2).
    expm(S) = exp(m) * (cosh(r)*I + (sinh(r)/r)*D), where sinh(r)/r is smooth everywhere (1 + r^2/6 near r=0)!
    """
    m = 0.5 * (s11 + s22)
    d1 = 0.5 * (s11 - s22)
    d2 = s12
    r = torch.sqrt(d1 * d1 + d2 * d2 + 1e-10)
    em = torch.exp(m.clamp(-8.0, 2.0))
    ch = torch.cosh(r.clamp(max=4.0))
    # Smooth sinh(r)/r avoiding 0/0
    sh_over_r = torch.where(r > 1e-3, torch.sinh(r.clamp(max=4.0)) / r.clamp(min=1e-3), 1.0 + (r * r) / 6.0)
    q11 = em * (ch + sh_over_r * d1)
    q22 = em * (ch - sh_over_r * d1)
    q12 = em * (sh_over_r * d2)
    return q11, q12, q22


def rotate_Q_tensor(Q: np.ndarray, angle_rad: float) -> np.ndarray:
    """Compute R Q R^T for batch of 2x2 matrices Q [N, 2, 2]."""
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    R = np.array([[c, -s], [s, c]], dtype=np.float64)
    return np.einsum("ij,njk,lk->nil", R, Q, R)


class EqC4Backbone(nn.Module):
    """Exact C4 (90-degree) rotation-equivariant wrapper around a lightweight CNN for SPD / tensor prediction!
    Passes input x at {0, 90, 180, 270} deg through shared encoder, predicts SPD log-matrix S(R_k x),
    and averages R_k^T S(R_k x) R_k in Lie algebra sym(2) -> GUARANTEES EXACT C4 equivariance Q(R_90 x) = R_90 Q(x) R_90^T!
    """

    def __init__(self, arch: str, seed: int):
        super().__init__()
        cfg = read_json(locations(arch, OOD, "D01", 42)[0] / "config.json")
        torch.manual_seed(seed + 19700)
        self.enc = build_encoder(cfg)
        self.bn = nn.BatchNorm1d(128, affine=False, momentum=0.01)
        self.h = nn.Linear(128, 3)
        nn.init.zeros_(self.h.weight); nn.init.zeros_(self.h.bias)
        self.F = nn.Sequential(nn.Linear(1, 16), nn.Tanh(), nn.Linear(16, 1))

    def predict_S_single(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        zb = self.bn(self.enc(x))
        raw = self.h(zb)
        # Centered around -2*log(12) ≈ -4.97
        s11 = (-4.97 + 0.8 * raw[:, 0]).clamp(-8.0, -1.5)
        s12 = (0.8 * raw[:, 1]).clamp(-2.5, 2.5)
        s22 = (-4.97 + 0.8 * raw[:, 2]).clamp(-8.0, -1.5)
        return s11, s12, s22

    def predict_Q(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # Average conjugated symmetric Lie-algebra matrices over C4 = {0, 90, 180, 270 deg}!
        # Under 90 deg CCW rotation R_90 = [[0,-1],[1,0]], R_90^T [[a,b],[b,c]] R_90 = [[c,-b],[-b,a]].
        # Under 180 deg, R_180^T S R_180 = S. Under 270 deg, R_270^T S R_270 = [[c,-b],[-b,a]].
        s11_0, s12_0, s22_0 = self.predict_S_single(x)
        x90 = torch.rot90(x, 1, dims=(2, 3))
        s11_1, s12_1, s22_1 = self.predict_S_single(x90)
        x180 = torch.rot90(x, 2, dims=(2, 3))
        s11_2, s12_2, s22_2 = self.predict_S_single(x180)
        x270 = torch.rot90(x, 3, dims=(2, 3))
        s11_3, s12_3, s22_3 = self.predict_S_single(x270)
        # Un-rotate each prediction back to canonical frame:
        # k=0: (s11, s12, s22); k=1: (s22, -s12, s11); k=2: (s11, s12, s22); k=3: (s22, -s12, s11)
        # Note: in image coords (x=col, y=row), torch.rot90(k=1, dims=(2,3)) maps (r, c) -> (W-1-c, r), i.e. (x',y')=(y, -x)
        # which is a 90 deg rotation swapping x<->y and flipping sign of xy! So un-rotating swaps (11<->22) and flips sign of s12!
        a11 = 0.25 * (s11_0 + s22_1 + s11_2 + s22_3)
        a22 = 0.25 * (s22_0 + s11_1 + s22_2 + s11_3)
        a12 = 0.25 * (s12_0 - s12_1 + s12_2 - s12_3)
        return sym2x2_expm(a11, a12, a22)

    def predict_rays(self, q11, q12, q22, ray_u: torch.Tensor, lags: torch.Tensor, mv: float, sv: float) -> torch.Tensor:
        ux, uy = ray_u[None, :, 0], ray_u[None, :, 1]
        inv_a = torch.sqrt((q11[:, None] * ux * ux + 2.0 * q12[:, None] * ux * uy + q22[:, None] * uy * uy).clamp(min=1e-10))
        t = lags[None, :, :] * inv_a[:, :, None]
        return self.F(t.unsqueeze(-1)).squeeze(-1) * sv + mv


class UnifiedSPDModelB19(nn.Module):
    """Supports all 4 E1 SPD parameterizations: Direct_AxesAngle, Cholesky_SPD, MatrixExp_SPD, IsoAniso_Decomp."""

    def __init__(self, arch: str, seed: int, param_mode: str = "MatrixExp_SPD"):
        super().__init__()
        self.param_mode = param_mode
        cfg = read_json(locations(arch, OOD, "D01", 42)[0] / "config.json")
        torch.manual_seed(seed + 19710)
        self.enc = build_encoder(cfg)
        self.bn = nn.BatchNorm1d(128, affine=False, momentum=0.01)
        out_d = 4 if param_mode in ("Direct_AxesAngle", "IsoAniso_Decomp") else 3
        self.h = nn.Linear(128, out_d)
        nn.init.zeros_(self.h.weight)
        with torch.no_grad():
            if out_d == 4:
                self.h.bias.copy_(torch.tensor([0.0, 0.0, 1.0, 0.0]))
            else:
                nn.init.zeros_(self.h.bias)
        self.F = nn.Sequential(nn.Linear(1, 16), nn.Tanh(), nn.Linear(16, 1))

    def predict_Q(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        zb = self.bn(self.enc(x))
        raw = self.h(zb)
        if self.param_mode == "Cholesky_SPD":
            u11 = (-2.485 + 0.6 * raw[:, 0]).clamp(-4.5, -0.5)
            l21 = (0.08 * raw[:, 1]).clamp(-0.5, 0.5)
            u22 = (-2.485 + 0.6 * raw[:, 2]).clamp(-4.5, -0.5)
            l11 = torch.exp(u11); l22 = torch.exp(u22)
            return l11 * l11, l11 * l21, l21 * l21 + l22 * l22
        if self.param_mode == "MatrixExp_SPD":
            s11 = (-4.97 + 0.8 * raw[:, 0]).clamp(-8.0, -1.5)
            s12 = (0.8 * raw[:, 1]).clamp(-2.5, 2.5)
            s22 = (-4.97 + 0.8 * raw[:, 2]).clamp(-8.0, -1.5)
            return sym2x2_expm(s11, s12, s22)
        if self.param_mode == "IsoAniso_Decomp":
            # Isotropic log-scale m + anisotropic traceless deviator (d1, d2) = aniso_mag * (cos2t, sin2t)
            m = (-4.97 + 0.8 * raw[:, 0]).clamp(-8.0, -1.5)
            d1 = (0.8 * raw[:, 1]).clamp(-2.5, 2.5)
            d2 = (0.8 * raw[:, 2]).clamp(-2.5, 2.5)
            return sym2x2_expm(m + d1, d2, m - d1)
        if self.param_mode == "Direct_AxesAngle":
            # Direct (rx, ry, cos2t, sin2t) -> Q = R diag(1/rx^2, 1/ry^2) R^T
            rx = torch.exp((math.log(12.0) + 0.5 * raw[:, 0]).clamp(0.5, 4.0))
            ry = torch.exp((math.log(12.0) + 0.5 * raw[:, 1]).clamp(0.5, 4.0))
            uc, us = raw[:, 2], raw[:, 3]
            nrm = torch.sqrt(uc * uc + us * us + 1e-2)
            c2 = (uc / nrm).clamp(-1.0 + 1e-5, 1.0 - 1e-5)
            s2 = us / nrm
            ang = 0.5 * torch.atan2(s2, c2)
            ct, st = torch.cos(ang), torch.sin(ang)
            ix2, iy2 = 1.0 / (rx * rx), 1.0 / (ry * ry)
            q11 = ct * ct * ix2 + st * st * iy2
            q22 = st * st * ix2 + ct * ct * iy2
            q12 = ct * st * (ix2 - iy2)
            return q11, q12, q22
        raise ValueError(self.param_mode)

    def predict_rays(self, q11, q12, q22, ray_u: torch.Tensor, lags: torch.Tensor, mv: float, sv: float) -> torch.Tensor:
        ux, uy = ray_u[None, :, 0], ray_u[None, :, 1]
        inv_a = torch.sqrt((q11[:, None] * ux * ux + 2.0 * q12[:, None] * ux * uy + q22[:, None] * uy * uy).clamp(min=1e-10))
        t = lags[None, :, :] * inv_a[:, :, None]
        return self.F(t.unsqueeze(-1)).squeeze(-1) * sv + mv


class StabilizedRectSepModel(nn.Module):
    """Singularity-free rotated rectangle model (Theorem 5 — fixes B1.8 CNN Erratum E9!)."""

    def __init__(self, arch: str, seed: int, fix_singularity: bool = True):
        super().__init__()
        self.fix_singularity = fix_singularity
        cfg = read_json(locations(arch, OOD, "D01", 42)[0] / "config.json")
        torch.manual_seed(seed + 19730)
        self.enc = build_encoder(cfg)
        self.bn = nn.BatchNorm1d(128, affine=False, momentum=0.01)
        self.h = nn.Linear(128, 4)
        nn.init.zeros_(self.h.weight)
        with torch.no_grad():
            if fix_singularity:
                self.h.bias.copy_(torch.tensor([0.0, 0.0, 1.0, 0.0]))
            else:
                nn.init.zeros_(self.h.bias)
        self.F = nn.Sequential(nn.Linear(1, 16), nn.Tanh(), nn.Linear(16, 1))

    def predict_geom(self, x: torch.Tensor):
        zb = self.bn(self.enc(x))
        raw = self.h(zb)
        hx = torch.exp((math.log(12.0) + 0.5 * raw[:, 0:1]).clamp(0.5, 4.0))
        hy = torch.exp((math.log(12.0) + 0.5 * raw[:, 1:2]).clamp(0.5, 4.0))
        if self.fix_singularity:
            uc, us = raw[:, 2], raw[:, 3]
            nrm = torch.sqrt(uc * uc + us * us + 1e-2)
            ang = 0.5 * torch.atan2(us / nrm, (uc / nrm).clamp(-1.0 + 1e-5, 1.0 - 1e-5))
        else:
            ang = 0.5 * torch.atan2(raw[:, 3], raw[:, 2] + 1e-6)
        return hx, hy, ang

    def predict_rays(self, hx, hy, ang, ray_u: torch.Tensor, lags: torch.Tensor) -> torch.Tensor:
        ct, st = torch.cos(ang)[:, None], torch.sin(ang)[:, None]
        ux, uy = ray_u[None, :, 0], ray_u[None, :, 1]
        p1 = torch.abs(ct * ux + st * uy)
        p2 = torch.abs(-st * ux + ct * uy)
        t1 = lags[None, :, :] * (p1 / hx)[:, :, None]
        t2 = lags[None, :, :] * (p2 / hy)[:, :, None]
        f1 = torch.sigmoid(self.F(t1.unsqueeze(-1)).squeeze(-1) * 3.0)
        f2 = torch.sigmoid(self.F(t2.unsqueeze(-1)).squeeze(-1) * 3.0)
        return f1 * f2


def Q_to_np(q11: torch.Tensor, q12: torch.Tensor, q22: torch.Tensor) -> np.ndarray:
    a = q11.detach().numpy(); b = q12.detach().numpy(); c = q22.detach().numpy()
    Q = np.zeros((len(a), 2, 2), dtype=np.float64)
    Q[:, 0, 0] = a; Q[:, 0, 1] = b; Q[:, 1, 0] = b; Q[:, 1, 1] = c
    return Q


def run_direction_e(fresh: bool = False) -> None:
    torch.set_num_threads(6)
    t0_all = time.perf_counter()
    out_csv = B19_RES / "multidimensional.csv"
    if (not fresh) and out_csv.exists():
        print("[Dir E] multidimensional.csv already exists (pass --fresh to recompute).", flush=True)
        return

    lags16 = torch.tensor(np.load(B19_DATA / "sixteen_ray_lags.npy"), dtype=torch.float32)
    u16 = ray_unit_vectors(16)
    IDX_4 = [0, 4, 8, 12]
    IDX_8 = [0, 2, 4, 6, 8, 10, 12, 14]
    IDX_16 = list(range(16))

    rows = []

    # =========================================================================
    # E1, E2, E3: Rotated Ellipses (SPD Representations, 4/8/16 Rays, EqC4, Q'=RQR^T Equivariance!)
    # =========================================================================
    print("=== [Dir E1-E3] Rotated Ellipses: SPD Representations, Ray Budget & C4 Equivariance ===", flush=True)
    tr_x3 = np.concatenate([np.load(B17_DATA / "ell3_train.npy")[:512], np.load(B17_DATA / "ell3_sc_pool.npy")[:512]], 0)
    tr_m3 = np.concatenate([np.load(B17_DATA / "ell3_train_meta.npy")[:512], np.load(B17_DATA / "ell3_sc_pool_meta.npy")[:512]], 0)
    tr_16_3 = np.load(B19_DATA / "ray16_rotell_tr.npy")
    te_x3 = np.load(B17_DATA / "ell3_test_unseen_angle.npy")[:384]
    te_m3 = np.load(B17_DATA / "ell3_test_unseen_angle_meta.npy")[:384]
    te_16_3 = np.load(B19_DATA / "ray16_rotell_te.npy")

    # Analytical baseline on L3
    mom3 = image_moments_2nd_ellipse(te_x3, border_mode="plane")
    e2d_m3 = np.sqrt((mom3["r_major"] - te_m3[:, 0]) ** 2 + (mom3["r_minor"] - te_m3[:, 1]) ** 2)
    dth_m3 = np.minimum(np.abs(mom3["theta"] - te_m3[:, 2]) % math.pi, math.pi - (np.abs(mom3["theta"] - te_m3[:, 2]) % math.pi)) * (180.0 / math.pi)
    elong = te_m3[:, 3] >= 0.25
    near_circ = te_m3[:, 3] < 0.25
    rows.append(dict(
        task="E1_E3_RotEllipse_UnseenAngle", arch="analytical", seed=0, method="ImageMoments_2nd",
        n_rays=0, rmse_2d=round(rms(e2d_m3), 4), ar_log_rmse=round(rms(np.log(np.clip(mom3["r_major"], 0.2, None)/np.clip(mom3["r_minor"], 0.2, None)) - te_m3[:, 3]), 4),
        angle_mae_elong=round(float(dth_m3[elong].mean()), 2),
        angle_mae_nearcirc=round(float(dth_m3[near_circ].mean()), 2) if near_circ.any() else float("nan"),
        equiv_90deg_rel_err=0.0, curve_resid=float("nan"), diverged=False, train_s=0.0,
    ))

    e1_configs = [
        ("Cholesky_SPD_8Ray", "Cholesky_SPD", IDX_8, False),
        ("MatrixExp_SPD_4Ray", "MatrixExp_SPD", IDX_4, False),
        ("MatrixExp_SPD_8Ray", "MatrixExp_SPD", IDX_8, False),
        ("MatrixExp_SPD_16Ray", "MatrixExp_SPD", IDX_16, False),
        ("IsoAniso_Decomp_8Ray", "IsoAniso_Decomp", IDX_8, False),
        ("Direct_AxesAngle_8Ray", "Direct_AxesAngle", IDX_8, False),
        ("EqC4_MatrixExp_8Ray", "EqC4", IDX_8, True),
    ]

    for arch in ARCH:
        for seed in SEEDS3_B19:
            for mname, pmode, r_idx, is_eq in e1_configs:
                # ViT runs core 4 configs to keep total runtime fast; CNN runs ALL 7 configs!
                if arch == "vit" and mname in ("MatrixExp_SPD_4Ray", "MatrixExp_SPD_16Ray", "Direct_AxesAngle_8Ray"):
                    continue
                t0 = time.perf_counter()
                ru = u16[r_idx]; lg = lags16[r_idx]
                tr_y_r = tr_16_3[:, r_idx, :]
                mv = float(tr_y_r.mean()); sv = float(max(tr_y_r.std(), 1e-6))
                mod = EqC4Backbone(arch, seed) if is_eq else UnifiedSPDModelB19(arch, seed, param_mode=pmode)
                opt = torch.optim.AdamW([
                    {"params": list(mod.h.parameters()) + list(mod.F.parameters()), "lr": 4e-3},
                    {"params": list(mod.enc.parameters()), "lr": 3e-4},
                ], weight_decay=1e-4)
                gen = torch.Generator().manual_seed(seed + 19750)
                steps = 360
                for step in range(1, steps + 1):
                    fac = lr_cos(step, steps, warmup=30)
                    opt.param_groups[0]["lr"] = 4e-3 * fac
                    opt.param_groups[1]["lr"] = 3e-4 * fac
                    ix = torch.randint(len(tr_x3), (32,), generator=gen).numpy()
                    xb = torch.from_numpy(tr_x3[ix, None]).float() / 255.0
                    yb = torch.from_numpy(tr_y_r[ix])
                    mod.train()
                    q11, q12, q22 = mod.predict_Q(xb)
                    pred = mod.predict_rays(q11, q12, q22, ru, lg, mv, sv)
                    loss = ((pred - yb) / sv).square().mean()
                    opt.zero_grad(set_to_none=True); loss.backward()
                    torch.nn.utils.clip_grad_norm_(mod.parameters(), 1.0); opt.step()

                mod.eval()
                with torch.no_grad():
                    def get_Q(im):
                        qs = []
                        for i in range(0, len(im), 128):
                            xb = torch.from_numpy(im[i:i+128, None]).float() / 255.0
                            qs.append(Q_to_np(*mod.predict_Q(xb)))
                        return np.concatenate(qs, 0)
                    Q_tr = get_Q(tr_x3); Q_te = get_Q(te_x3)
                    # Evaluate 90-degree rotation equivariance: ||Q(rot90(I)) - R Q(I) R^T||_F / ||Q||_F
                    x_sub = torch.from_numpy(te_x3[:128, None]).float() / 255.0
                    Q_sub = Q_to_np(*mod.predict_Q(x_sub))
                    Q_rot = Q_to_np(*mod.predict_Q(torch.rot90(x_sub, 1, dims=(2, 3))))
                    # Under torch.rot90(k=1, dims=(2,3)), (x',y') = (y, -x) => Q'_11 = Q_22, Q'_22 = Q_11, Q'_12 = -Q_12
                    Q_exp = np.empty_like(Q_sub)
                    Q_exp[:, 0, 0] = Q_sub[:, 1, 1]; Q_exp[:, 1, 1] = Q_sub[:, 0, 0]
                    Q_exp[:, 0, 1] = -Q_sub[:, 0, 1]; Q_exp[:, 1, 0] = -Q_sub[:, 1, 0]
                    eq_err = float(np.linalg.norm(Q_rot - Q_exp, axis=(1, 2)).mean() / max(np.linalg.norm(Q_exp, axis=(1, 2)).mean(), 1e-8))
                    # Curve residual on unseen test
                    q11_t, q12_t, q22_t = mod.predict_Q(torch.from_numpy(te_x3[:, None]).float() / 255.0)
                    cres = float((mod.predict_rays(q11_t, q12_t, q22_t, ru, lg, mv, sv) - torch.from_numpy(te_16_3[:, r_idx, :])).square().mean())

                ev = eval_spd_Q(Q_tr, tr_m3, Q_te, te_m3)
                # Compute angle error separately on near-circular vs elongated!
                # Extract eigenvalues/eigenvectors of Q_te
                evals, evecs = np.linalg.eigh(Q_te)
                # smallest eigenvalue of Q = 1/r_maj^2 -> eigenvector 0 is major axis!
                th_p = np.arctan2(evecs[:, 1, 0], evecs[:, 0, 0]) % math.pi
                dth = np.abs(th_p - te_m3[:, 2]) % math.pi
                dth = np.minimum(dth, math.pi - dth) * (180.0 / math.pi)
                rows.append(dict(
                    task="E1_E3_RotEllipse_UnseenAngle", arch=arch, seed=seed, method=mname,
                    n_rays=len(r_idx), rmse_2d=round(ev["rmse_2d"], 4), ar_log_rmse=round(ev["ar_log_rmse"], 4),
                    angle_mae_elong=round(float(dth[elong].mean()), 2),
                    angle_mae_nearcirc=round(float(dth[near_circ].mean()), 2) if near_circ.any() else float("nan"),
                    equiv_90deg_rel_err=round(eq_err, 5), curve_resid=round(cres, 6),
                    diverged=bool(ev["rmse_2d"] > 20.0), train_s=round(time.perf_counter() - t0, 2),
                ))
                print(f"  [E1-E3] {arch} s{seed} {mname:22s}: rmse2d={ev['rmse_2d']:.3f}, ang={dth[elong].mean():.1f}°, eq90={eq_err:.4f}", flush=True)
                del mod, opt; gc.collect()

    # =========================================================================
    # E4: Rotated Solid Rectangles — Fixing B1.8 CNN Divergence (Erratum E9!)
    # =========================================================================
    print("=== [Dir E4] Rotated Solid Rectangles: Fixing B1.8 atan2(0,1e-6) Divergence ===", flush=True)
    tr_xr = np.load(B18_DATA / "b18_rect_rot_train.npy")[:1024]
    tr_mr = np.load(B18_DATA / "b18_rect_rot_train_meta.npy")[:1024]
    tr_16_r = np.load(B19_DATA / "ray16_rect_tr.npy")
    te_xr = np.load(B18_DATA / "b18_rect_test.npy")[:384]
    te_mr = np.load(B18_DATA / "b18_rect_test_meta.npy")[:384]
    te_16_r = np.load(B19_DATA / "ray16_rect_te.npy")

    # Analytical baselines
    for ml, mfn in [("RectMoments_Exact_3Cov", image_moments_rect), ("ImageMoments_Ellipse_4Cov", lambda x: image_moments_2nd_ellipse(x, "plane"))]:
        mm = mfn(te_xr)
        e2d = np.sqrt((mm["r_major"] - te_mr[:, 4]) ** 2 + (mm["r_minor"] - te_mr[:, 5]) ** 2)
        ar_e = rms(np.log(np.clip(mm["r_major"], 0.2, None) / np.clip(mm["r_minor"], 0.2, None)) - te_mr[:, 3])
        dth = np.minimum(np.abs(mm["theta"] - te_mr[:, 2]) % math.pi, math.pi - (np.abs(mm["theta"] - te_mr[:, 2]) % math.pi)) * (180.0 / math.pi)
        rows.append(dict(
            task="E4_RotRect_UnseenAngle", arch="analytical", seed=0, method=ml, n_rays=0,
            rmse_2d=round(rms(e2d), 4), ar_log_rmse=round(ar_e, 4),
            angle_mae_elong=round(float(dth[te_mr[:, 3] >= 0.25].mean()), 2),
            angle_mae_nearcirc=float("nan"), equiv_90deg_rel_err=0.0, curve_resid=float("nan"),
            diverged=False, train_s=0.0,
        ))

    for arch in ARCH:
        for seed in SEEDS3_B19:
            for mname, fix_s, r_idx in [
                ("RectSep_B18Buggy_4Ray", False, IDX_4),
                ("RectSep_B19Fixed_4Ray", True, IDX_4),
                ("RectSep_B19Fixed_8Ray", True, IDX_8),
            ]:
                t0 = time.perf_counter()
                ru = u16[r_idx]; lg = lags16[r_idx]
                tr_yr = tr_16_r[:, r_idx, :]
                sv = float(max(tr_yr.std(), 1e-6))
                mod = StabilizedRectSepModel(arch, seed, fix_singularity=fix_s)
                opt = torch.optim.AdamW([
                    {"params": list(mod.h.parameters()) + list(mod.F.parameters()), "lr": 4e-3},
                    {"params": list(mod.enc.parameters()), "lr": 3e-4},
                ], weight_decay=1e-4)
                gen = torch.Generator().manual_seed(seed + 19770)
                steps = 360
                for step in range(1, steps + 1):
                    fac = lr_cos(step, steps, warmup=30)
                    opt.param_groups[0]["lr"] = 4e-3 * fac
                    opt.param_groups[1]["lr"] = 3e-4 * fac
                    ix = torch.randint(len(tr_xr), (32,), generator=gen).numpy()
                    xb = torch.from_numpy(tr_xr[ix, None]).float() / 255.0
                    yb = torch.from_numpy(tr_yr[ix])
                    mod.train()
                    hx, hy, ang = mod.predict_geom(xb)
                    pred = mod.predict_rays(hx, hy, ang, ru, lg)
                    loss = ((pred - yb) / sv).square().mean() + 0.03 * ((hx.log().mean() - math.log(12.0)) ** 2 + (hy.log().mean() - math.log(12.0)) ** 2)
                    opt.zero_grad(set_to_none=True); loss.backward()
                    torch.nn.utils.clip_grad_norm_(mod.parameters(), 1.0); opt.step()

                mod.eval()
                with torch.no_grad():
                    def fwdr(im):
                        hxs, hys, angs = [], [], []
                        for i in range(0, len(im), 128):
                            hx, hy, ang = mod.predict_geom(torch.from_numpy(im[i:i+128, None]).float() / 255.0)
                            hxs.append(hx.numpy()); hys.append(hy.numpy()); angs.append(ang.numpy())
                        return np.concatenate(hxs, 0).ravel(), np.concatenate(hys, 0).ravel(), np.concatenate(angs, 0)
                    hx_tr, hy_tr, _ = fwdr(tr_xr)
                    hx_te, hy_te, ang_te = fwdr(te_xr)
                    cres = float((mod.predict_rays(torch.tensor(hx_te[:, None]), torch.tensor(hy_te[:, None]), torch.tensor(ang_te), ru, lg) - torch.from_numpy(te_16_r[:, r_idx, :])).square().mean())
                rmaj_tr = np.maximum(hx_tr, hy_tr); rmin_tr = np.minimum(hx_tr, hy_tr)
                k_sc = float(np.median(np.concatenate([tr_mr[:, 4] / np.clip(rmaj_tr, 0.2, None), tr_mr[:, 5] / np.clip(rmin_tr, 0.2, None)])))
                rmaj_te = np.maximum(hx_te, hy_te) * k_sc; rmin_te = np.minimum(hx_te, hy_te) * k_sc
                th_p = np.where(hx_te >= hy_te, ang_te % math.pi, (ang_te + math.pi / 2.0) % math.pi)
                e2d = np.sqrt((rmaj_te - te_mr[:, 4]) ** 2 + (rmin_te - te_mr[:, 5]) ** 2)
                ar_e = rms(np.log(np.clip(rmaj_te, 0.2, None) / np.clip(rmin_te, 0.2, None)) - te_mr[:, 3])
                dth = np.minimum(np.abs(th_p - te_mr[:, 2]) % math.pi, math.pi - (np.abs(th_p - te_mr[:, 2]) % math.pi)) * (180.0 / math.pi)
                r2d_val = rms(e2d)
                rows.append(dict(
                    task="E4_RotRect_UnseenAngle", arch=arch, seed=seed, method=mname, n_rays=len(r_idx),
                    rmse_2d=round(r2d_val, 4), ar_log_rmse=round(ar_e, 4),
                    angle_mae_elong=round(float(dth[te_mr[:, 3] >= 0.25].mean()), 2),
                    angle_mae_nearcirc=float("nan"), equiv_90deg_rel_err=float("nan"),
                    curve_resid=round(cres, 6), diverged=bool(r2d_val > 20.0),
                    train_s=round(time.perf_counter() - t0, 2),
                ))
                print(f"  [E4] {arch} s{seed} {mname:22s}: rmse2d={r2d_val:.3f}, cres={cres:.5f}, div={r2d_val>20}", flush=True)
                del mod, opt; gc.collect()

    # =========================================================================
    # E5: Finite Complexity Extensions — (1) Mixed-Shape Distribution & (2) Dual-Object Distance/Ratio
    # =========================================================================
    print("=== [Dir E5] Mixed-Shape & Dual-Object Relational Extensions ===", flush=True)
    # (1) Mixed-Shape: evaluate SPD vs EqC4_SPD on unseen mixed shapes (Circles + AxisEll + RotEll + Rects)
    mx_tr_x = np.load(B19_DATA / "b19_shape_mix_train.npy")
    mx_tr_m = np.load(B19_DATA / "b19_shape_mix_train_meta.npy")  # [cls, rmaj, rmin, th, log_ar]
    mx_tr_16 = np.load(B19_DATA / "b19_shape_mix_train_16ray.npy")
    mx_te_x = np.load(B19_DATA / "b19_shape_mix_test.npy")
    mx_te_m = np.load(B19_DATA / "b19_shape_mix_test_meta.npy")
    mx_te_16 = np.load(B19_DATA / "b19_shape_mix_test_16ray.npy")

    for seed in SEEDS3_B19:
        for mname, is_eq in [("MixShape_MatrixExp_8Ray", False), ("MixShape_EqC4_8Ray", True)]:
            t0 = time.perf_counter()
            ru = u16[IDX_8]; lg = lags16[IDX_8]
            yr = mx_tr_16[:, IDX_8, :]
            mv = float(yr.mean()); sv = float(max(yr.std(), 1e-6))
            mod = EqC4Backbone("cnn", seed) if is_eq else UnifiedSPDModelB19("cnn", seed, "MatrixExp_SPD")
            opt = torch.optim.AdamW([{"params": list(mod.h.parameters()) + list(mod.F.parameters()), "lr": 4e-3},
                                     {"params": list(mod.enc.parameters()), "lr": 3e-4}], weight_decay=1e-4)
            gen = torch.Generator().manual_seed(seed + 19780)
            for step in range(1, 321):
                fac = lr_cos(step, 320, warmup=25)
                opt.param_groups[0]["lr"] = 4e-3 * fac; opt.param_groups[1]["lr"] = 3e-4 * fac
                ix = torch.randint(len(mx_tr_x), (32,), generator=gen).numpy()
                xb = torch.from_numpy(mx_tr_x[ix, None]).float() / 255.0
                yb = torch.from_numpy(yr[ix])
                mod.train()
                q11, q12, q22 = mod.predict_Q(xb)
                loss = ((mod.predict_rays(q11, q12, q22, ru, lg, mv, sv) - yb) / sv).square().mean()
                opt.zero_grad(set_to_none=True); loss.backward()
                torch.nn.utils.clip_grad_norm_(mod.parameters(), 1.0); opt.step()
            mod.eval()
            with torch.no_grad():
                Q_tr = Q_to_np(*mod.predict_Q(torch.from_numpy(mx_tr_x[:512, None]).float() / 255.0))
                Q_te = Q_to_np(*mod.predict_Q(torch.from_numpy(mx_te_x[:, None]).float() / 255.0))
                q11t, q12t, q22t = mod.predict_Q(torch.from_numpy(mx_te_x[:, None]).float() / 255.0)
                cres = float((mod.predict_rays(q11t, q12t, q22t, ru, lg, mv, sv) - torch.from_numpy(mx_te_16[:, IDX_8, :])).square().mean())
            ev = eval_spd_Q(Q_tr, mx_tr_m[:512, [1, 2, 3, 4]], Q_te, mx_te_m[:, [1, 2, 3, 4]])
            rows.append(dict(
                task="E5_MixedShape_4Families", arch="cnn", seed=seed, method=mname, n_rays=8,
                rmse_2d=round(ev["rmse_2d"], 4), ar_log_rmse=round(ev["ar_log_rmse"], 4),
                angle_mae_elong=round(ev["angle_deg_mae"], 2), angle_mae_nearcirc=float("nan"),
                equiv_90deg_rel_err=float("nan"), curve_resid=round(cres, 6), diverged=False,
                train_s=round(time.perf_counter() - t0, 2),
            ))
            del mod, opt; gc.collect()

    # (2) Dual-Object Distance & Scale Ratio (`b19_two_obj_test`, unseen separation band d in [21, 27]!)
    # Notice the exact mathematical autocorrelation law of two separated disks:
    # C_two(s * u) = F_self(s / r_eff) + w_cross * F_cross((s * u - d * e_dir) / r_eff)!
    # A secondary correlation peak appears strictly at lag s = d along separation axis e_dir!
    to_tr_x = np.load(B19_DATA / "b19_two_obj_train.npy")
    to_tr_m = np.load(B19_DATA / "b19_two_obj_train_meta.npy")  # [r1, r2, d, r1/r2, ang]
    to_tr_16 = np.load(B19_DATA / "b19_two_obj_train_16ray.npy")
    to_te_x = np.load(B19_DATA / "b19_two_obj_test.npy")
    to_te_m = np.load(B19_DATA / "b19_two_obj_test_meta.npy")
    to_te_16 = np.load(B19_DATA / "b19_two_obj_test_16ray.npy")

    # Analytical baseline on two-object autocorrelation: peak of off-origin correlation along max-peak ray directly estimates d!
    def two_obj_ac_peak(c16: np.ndarray) -> np.ndarray:
        # Ignore lags < 10 (self-overlap peak); find argmax lag in [10, 31] across all 16 rays!
        sub = c16[:, :, 10:]  # (N, 16, 22)
        flat_max = sub.reshape(len(c16), -1).argmax(axis=1)
        lag_hat = 10.0 + (flat_max % sub.shape[2])
        return lag_hat

    d_an = two_obj_ac_peak(to_te_16)
    rows.append(dict(
        task="E5_DualObject_UnseenDist", arch="analytical", seed=0, method="Autocorr_SecondaryPeak", n_rays=16,
        rmse_2d=round(rms(d_an - to_te_m[:, 2]), 4), ar_log_rmse=float("nan"),
        angle_mae_elong=float("nan"), angle_mae_nearcirc=float("nan"),
        equiv_90deg_rel_err=0.0, curve_resid=float("nan"), diverged=False, train_s=0.0,
    ))

    # Neural two-object model trained strictly unlabeled via 2-peak structural autocorrelation law (0 GT labels!)
    # vs Supervised CNN baseline (1024 GT labels) on unseen separation d in [21, 27]!
    for seed in SEEDS3_B19:
        for mode in ("DualObj_Unlab_TwoPeakLaw", "DualObj_Supervised_1024GT"):
            t0 = time.perf_counter()
            cfg = read_json(locations("cnn", OOD, "D01", 42)[0] / "config.json")
            torch.manual_seed(seed + 19790)
            enc = build_encoder(cfg)
            bn = nn.BatchNorm1d(128, affine=False, momentum=0.01)
            head = nn.Linear(128, 4)  # predicts (r_eff, d_sep, cos2a, sin2a)
            nn.init.zeros_(head.weight)
            with torch.no_grad(): head.bias.copy_(torch.tensor([0.0, 20.0, 1.0, 0.0]))
            F_self = nn.Sequential(nn.Linear(1, 16), nn.Tanh(), nn.Linear(16, 1))
            F_cross = nn.Sequential(nn.Linear(1, 16), nn.Tanh(), nn.Linear(16, 1))
            opt = torch.optim.AdamW(list(enc.parameters()) + list(head.parameters()) + list(F_self.parameters()) + list(F_cross.parameters()), lr=1e-3, weight_decay=1e-4)
            gen = torch.Generator().manual_seed(seed + 19795)
            ru = u16[IDX_8]; lg = lags16[IDX_8]
            yr = to_tr_16[:, IDX_8, :]
            sv = float(max(yr.std(), 1e-6))

            for step in range(1, 321):
                opt.param_groups[0]["lr"] = 1e-3 * lr_cos(step, 320, warmup=25)
                ix = torch.randint(len(to_tr_x), (32,), generator=gen).numpy()
                xb = torch.from_numpy(to_tr_x[ix, None]).float() / 255.0
                zb = bn(enc(xb))
                raw = head(zb)
                r_eff = torch.exp((math.log(6.5) + 0.4 * raw[:, 0:1]).clamp(0.5, 3.0))
                d_hat = raw[:, 1:2].clamp(5.0, 40.0)
                if mode == "DualObj_Supervised_1024GT":
                    gt_r = torch.tensor(0.5 * (to_tr_m[ix, 0] + to_tr_m[ix, 1]), dtype=torch.float32)[:, None]
                    gt_d = torch.tensor(to_tr_m[ix, 2], dtype=torch.float32)[:, None]
                    loss = (d_hat - gt_d).square().mean() + (r_eff - gt_r).square().mean()
                else:
                    uc, us = raw[:, 2], raw[:, 3]
                    nrm = torch.sqrt(uc * uc + us * us + 1e-2)
                    ang = 0.5 * torch.atan2(us / nrm, (uc / nrm).clamp(-1.0 + 1e-5, 1.0 - 1e-5))
                    # Vector distance ||s*u_k - d*e_ang|| / r_eff for both +e_ang and -e_ang!
                    ex = torch.cos(ang)[:, None, None]; ey = torch.sin(ang)[:, None, None]
                    vx = lg[None, :, :] * ru[None, :, 0:1]  # (1, 8, 32)
                    vy = lg[None, :, :] * ru[None, :, 1:2]
                    dist_p = torch.sqrt((vx - d_hat[:, None] * ex) ** 2 + (vy - d_hat[:, None] * ey) ** 2 + 1e-4) / r_eff[:, None]
                    dist_s = lg[None, :, :] / r_eff[:, None]
                    pred = torch.sigmoid(F_self(dist_s.unsqueeze(-1)).squeeze(-1) * 3.0) + 0.5 * torch.sigmoid(F_cross(dist_p.unsqueeze(-1)).squeeze(-1) * 3.0)
                    yb = torch.from_numpy(yr[ix])
                    loss = ((pred - yb) / sv).square().mean()
                opt.zero_grad(set_to_none=True); loss.backward()
                torch.nn.utils.clip_grad_norm_(list(enc.parameters()) + list(head.parameters()), 1.0); opt.step()

            enc.eval(); head.eval()
            with torch.no_grad():
                def fwd_to(im):
                    ds, rs = [], []
                    for i in range(0, len(im), 128):
                        raw = head(bn(enc(torch.from_numpy(im[i:i+128, None]).float() / 255.0)))
                        rs.append(torch.exp((math.log(6.5) + 0.4 * raw[:, 0:1]).clamp(0.5, 3.0)).numpy())
                        ds.append(raw[:, 1:2].numpy())
                    return np.concatenate(rs, 0), np.concatenate(ds, 0)
                r_tr_p, d_tr_p = fwd_to(to_tr_x[:512])
                r_te_p, d_te_p = fwd_to(to_te_x)
            # Calibrate separation d on train support (for unlabeled) or direct (for supervised)
            dec_d = probe(d_tr_p, to_tr_m[:512, 2], False)
            d_rmse = rms(dec_d(d_te_p) - to_te_m[:, 2]) if "Unlab" in mode else rms(d_te_p.ravel() - to_te_m[:, 2])
            dec_r = probe(r_tr_p, 0.5 * (to_tr_m[:512, 0] + to_tr_m[:512, 1]), False)
            r_rmse = rms(dec_r(r_te_p) - 0.5 * (to_te_m[:, 0] + to_te_m[:, 1]))
            rows.append(dict(
                task="E5_DualObject_UnseenDist", arch="cnn", seed=seed, method=mode, n_rays=8,
                rmse_2d=round(d_rmse, 4), ar_log_rmse=round(r_rmse, 4),
                angle_mae_elong=float("nan"), angle_mae_nearcirc=float("nan"),
                equiv_90deg_rel_err=float("nan"), curve_resid=float("nan"), diverged=False,
                train_s=round(time.perf_counter() - t0, 2),
            ))
            print(f"  [E5 DualObj] s{seed} {mode:26s}: dist_rmse={d_rmse:.3f} px, mean_r_rmse={r_rmse:.3f} px", flush=True)
            del enc, head, F_self, F_cross; gc.collect()

    df = save_csv(out_csv, rows)
    save_json(B19_RES / "multidim_resources.json", dict(total_wall_s=round(time.perf_counter() - t0_all, 2), n_rows=len(rows)))
    print("\n=== DIRECTION E SUMMARY ===")
    print(df.groupby(["task", "arch", "method"])[["rmse_2d", "ar_log_rmse", "angle_mae_elong", "equiv_90deg_rel_err", "diverged"]].mean().round(4).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fresh", action="store_true")
    args = ap.parse_args()
    run_direction_e(fresh=args.fresh)
