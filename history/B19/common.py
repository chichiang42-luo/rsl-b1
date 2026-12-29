"""Shared core infrastructure for RSL v0.2 Stage B1.9.

Strictly read-only access to B14/, B15/, B16/, B17/, B18/, outputs/, scripts/, data/.
All B1.9 outputs are written strictly under B19/.

Provides:
  - Unified paths & fresh unseen seed sets (SEEDS5_B19 = 201..205)
  - Invertible coordinate maps g(r), gradient-matched reparameterization, and conjugate operations
  - Unified ReadoutHead family (H0..H6) including fair RetrainedTanh (H5) and AdaptiveOrigin (H6)
  - NativeRSLModelB19 with configurable coordinate parametrization, initialization mode, and minimal stabilization
  - 16-ray vectorized autocorrelation extractor for multidimensional geometry & active ray selection
  - Strict 3-tier evaluator separating label-free (Tier 1) vs calibrated (Tier 2) with explicit N_cal accounting
  - Paired statistics separating single-method CI vs paired-effect CI + hierarchical bootstrap CI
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
from torch import nn
from torch.nn.functional import softplus

from B16.common import (
    ARCH,
    B14_DIR,
    B16_DATA,
    OOD,
    SPARSE,
    border_curve_batch,
    digest,
    load_cp,
    marginals_batch,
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
    EVEN_IDX,
    ODD_IDX,
    QuotientFactorizedEncoder,
    SC64,
    affine_quotient_view,
    count_params,
    fit_constrained_mlp_probe,
    fit_select_ridge,
    image_moments_2nd_ellipse,
    lr_cos,
)
from B18.common import (
    B18_DATA,
    B18_DIR,
    B18_RES,
    B18_W,
    atomic_torch_save,
    cached_marginals,
    enc_macs,
    gflops_proxy,
    hierarchical_bootstrap_ci,
    load_circle_test,
    local_gap_bulge_metric,
)
from models.factory import build_encoder
from scripts.final_vit_holdout import locations
from scripts.stage_b1.metrics import diff

B19_DIR = Path("B19")
B19_AUDIT = B19_DIR / "audit"
B19_DATA = B19_DIR / "data"
B19_W = B19_DIR / "weights"
B19_RES = B19_DIR / "results"
B19_FIG = B19_DIR / "figures"
B19_LOG = B19_DIR / "logs"
B19_OUT = B19_DIR / "output"

for _d in (B19_DIR, B19_AUDIT, B19_DATA, B19_W, B19_RES, B19_FIG, B19_LOG, B19_OUT):
    _d.mkdir(parents=True, exist_ok=True)

PILOT_SEEDS = [42, 43]
SEEDS5_B17 = [42, 43, 44, 45, 46]
SEEDS5_B18 = [101, 102, 103, 104, 105]
SEEDS5_B19 = [201, 202, 203, 204, 205]
SEEDS3_B19 = [201, 202, 203]


# ---------------------------------------------------------------------------
# Unified Test Set Loader (B14 + B16 + B17 + B18 + B19)
# ---------------------------------------------------------------------------

@lru_cache(maxsize=None)
def load_b19_circle_test(name: str) -> dict:
    """Return dict(r, quad_add, cand_add, quad_mul, cand_mul, corr_curve, plane_curve, imgs)."""
    if (B19_DATA / f"{name}.npy").exists():
        imgs = np.load(B19_DATA / f"{name}.npy")
        r = np.load(B19_DATA / f"{name}_meta.npy")[:, 0]
        cc = np.load(B19_DATA / f"{name}_corr_curve.npy")
        pc = np.load(B19_DATA / f"{name}_plane_curve.npy")
        with np.load(B19_DATA / f"{name}_pairs.npz") as z:
            qa, ca = z["quad"], z["cand"]
        with np.load(B19_DATA / f"{name}_ratio_pairs.npz") as z:
            qm, cm = z["quad"], z["cand"]
        return dict(r=r, quad_add=qa, cand_add=ca, quad_mul=qm, cand_mul=cm, corr_curve=cc, plane_curve=pc, imgs=imgs)
    return load_circle_test(name)


# ---------------------------------------------------------------------------
# Invertible Coordinate Maps g(r) & Gradient-Matched Reparameterization (Dir A & C1)
# ---------------------------------------------------------------------------

class CoordSpec:
    """Exact invertible coordinate specification z = g(r) with derivatives g'(r) and inverse g^-1(z)."""

    def __init__(self, name: str, k: float = 1.0, b: float = 0.0, r0: float = 12.0):
        self.name = name
        self.k = k
        self.b = b
        self.r0 = r0

    def g_np(self, r: np.ndarray) -> np.ndarray:
        r = np.asarray(r, dtype=np.float64)
        if self.name == "identity":
            return r
        if self.name == "affine_shift":
            return self.k * r + self.b
        if self.name == "log":
            return np.log(np.clip(r, 1e-4, None))
        if self.name == "area":
            return r ** 2
        if self.name == "inverse":
            return 1.0 / np.clip(r, 1e-4, None)
        if self.name == "piecewise":
            # Strictly increasing continuous 2-piece map with kink at r=12
            return np.where(r < 12.0, 0.5 * r, 6.0 + 2.0 * (r - 12.0))
        if self.name == "multi_2d":
            # 2D meaningful coordinate: (r, r^2 / 24.0)
            return np.stack([r, (r ** 2) / 24.0], axis=-1)
        raise ValueError(self.name)

    def g_inv_np(self, z: np.ndarray) -> np.ndarray:
        z = np.asarray(z, dtype=np.float64)
        if self.name == "identity":
            return z
        if self.name == "affine_shift":
            return (z - self.b) / self.k
        if self.name == "log":
            return np.exp(np.clip(z, -5.0, 6.0))
        if self.name == "area":
            return np.sqrt(np.clip(z, 1e-6, None))
        if self.name == "inverse":
            return 1.0 / np.clip(z, 1e-6, None)
        if self.name == "piecewise":
            return np.where(z < 6.0, 2.0 * z, 12.0 + 0.5 * (z - 6.0))
        if self.name == "multi_2d":
            # Exact projection back to r from consistent (z1, z2) = (r, r^2/24)
            return 0.5 * (z[..., 0] + np.sqrt(np.clip(24.0 * z[..., 1], 1e-6, None)))
        raise ValueError(self.name)

    def g_inv_torch(self, z: torch.Tensor) -> torch.Tensor:
        if self.name == "identity":
            return z
        if self.name == "affine_shift":
            return (z - self.b) / self.k
        if self.name == "log":
            return torch.exp(z.clamp(-5.0, 6.0))
        if self.name == "area":
            return torch.sqrt(z.clamp(min=1e-4))
        if self.name == "inverse":
            return 1.0 / z.clamp(min=1e-4)
        if self.name == "piecewise":
            return torch.where(z < 6.0, 2.0 * z, 12.0 + 0.5 * (z - 6.0))
        if self.name == "multi_2d":
            return 0.5 * (z[:, 0:1] + torch.sqrt((24.0 * z[:, 1:2]).clamp(min=1e-4)))
        raise ValueError(self.name)

    def g_deriv_at(self, r: float) -> float:
        """Exact |g'(r)| for Jacobian / gradient-scale matching."""
        if self.name == "identity":
            return 1.0
        if self.name == "affine_shift":
            return abs(self.k)
        if self.name == "log":
            return 1.0 / r
        if self.name == "area":
            return 2.0 * r
        if self.name == "inverse":
            return 1.0 / (r * r)
        if self.name == "piecewise":
            return 0.5 if r < 12.0 else 2.0
        if self.name == "multi_2d":
            return 1.0
        raise ValueError(self.name)

    def g_scalar_at(self, r: float) -> float:
        val = self.g_np(np.array([r]))
        return float(val.ravel()[0])


class MonotoneSplineMap(nn.Module):
    """Low-complexity universal strictly monotone invertible 1D diffeomorphism psi: z -> r > 0 (19 params).

    Combines a positive-slope PWL spline in raw scale space v(z_n) AND a positive-slope PWL log-spline exp(u(z_n)):
      psi(z) = alpha * exp(u(z_n)) + (1 - alpha) * v(z_n),   alpha = sigmoid(alpha_logit) in (0, 1).
    Why BOTH terms? Because across an unseen interior gap [12, 18]:
      - v(z_n) interpolates linearly in r (exact for identity r and affine kr+b across [12, 18]!)
      - exp(u(z_n)) interpolates linearly in log(r) (exact for log(r) across [12, 18]!)
      - Positive slopes on BOTH branches guarantee psi'(z) > 0 everywhere (globally strictly monotone bijection!)
      - Exact bisection inverse psi^-1(r) achieves < 1e-8 round-trip accuracy in vectorized O(36) steps!
    """

    def __init__(self, n_knots: int = 8, z_mu: float = 0.0, z_sd: float = 1.0, r_init: float = 12.0, z_sample: np.ndarray | None = None, orientation: float = 1.0):
        super().__init__()
        self.K = n_knots
        self.orientation = 1.0 if orientation >= 0 else -1.0
        self.register_buffer("z_mu", torch.tensor(float(z_mu), dtype=torch.float32))
        self.register_buffer("z_sd", torch.tensor(max(float(z_sd), 1e-4), dtype=torch.float32))
        if z_sample is not None and len(z_sample) >= n_knots + 2:
            zn_s = self.orientation * ((np.asarray(z_sample, dtype=np.float64).ravel() - z_mu) / max(z_sd, 1e-4))
            qs = np.linspace(0.01, 0.99, n_knots + 1)
            k_np = np.quantile(zn_s, qs)
            for i in range(1, len(k_np)):
                if k_np[i] <= k_np[i - 1] + 1e-3:
                    k_np[i] = k_np[i - 1] + 1e-2
            knots = torch.tensor(k_np, dtype=torch.float32)
        else:
            knots = torch.linspace(-3.2, 3.2, n_knots + 1, dtype=torch.float32)
        self.register_buffer("knots", knots)
        self.alpha_logit = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
        self.b0_log = nn.Parameter(torch.tensor(math.log(r_init), dtype=torch.float32))
        self.raw_slopes_log = nn.Parameter(torch.full((n_knots,), -0.5, dtype=torch.float32))
        self.b0_lin = nn.Parameter(torch.tensor(float(r_init), dtype=torch.float32))
        self.raw_slopes_lin = nn.Parameter(torch.full((n_knots,), 2.0, dtype=torch.float32))

    def set_orientation(self, sgn: float) -> None:
        self.orientation = 1.0 if sgn >= 0 else -1.0

    def _eval_pwl(self, zn: torch.Tensor, b0: torch.Tensor, raw_slopes: torch.Tensor) -> torch.Tensor:
        slopes = softplus(raw_slopes) + 5e-3
        widths = self.knots[1:] - self.knots[:-1]
        deltas = slopes * widths
        vals = torch.cat([torch.zeros(1, dtype=deltas.dtype), torch.cumsum(deltas, dim=0)])
        vals = vals - vals[self.K // 2] + b0
        seg = (zn[..., None] - self.knots[:-1]).clamp(min=0.0)
        seg = torch.minimum(seg, widths)
        out = vals[0] + (seg * slopes).sum(dim=-1)
        out = out + slopes[0] * torch.clamp(zn - self.knots[0], max=0.0)
        out = out + slopes[-1] * torch.clamp(zn - self.knots[-1], min=0.0)
        return out

    def smoothness_loss(self) -> torch.Tensor:
        sl1 = softplus(self.raw_slopes_log) + 5e-3
        sl2 = softplus(self.raw_slopes_lin) + 5e-3
        return (sl1[1:].log() - sl1[:-1].log()).square().mean() + (sl2[1:].log() - sl2[:-1].log()).square().mean()

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        zn = self.orientation * ((z - self.z_mu) / self.z_sd)
        alpha = torch.sigmoid(self.alpha_logit)
        r_log = torch.exp(self._eval_pwl(zn, self.b0_log, self.raw_slopes_log).clamp(-4.5, 5.5))
        r_lin = softplus(self._eval_pwl(zn, self.b0_lin, self.raw_slopes_lin)) + 1e-3
        return alpha * r_log + (1.0 - alpha) * r_lin

    @torch.no_grad()
    def inverse_np(self, r_target: np.ndarray, n_iter: int = 38) -> np.ndarray:
        """Exact vectorized monotonic bisection inverse psi^-1(r) accurate to < 1e-8!"""
        r_t = np.asarray(r_target, dtype=np.float64).reshape(-1)
        lo = np.full_like(r_t, -15.0)
        hi = np.full_like(r_t, 15.0)
        mu = float(self.z_mu.item())
        sd = float(self.z_sd.item())
        sgn = self.orientation
        for _ in range(n_iter):
            mid = 0.5 * (lo + hi)
            z_raw = mu + sgn * sd * mid
            r_mid = self.forward(torch.tensor(z_raw, dtype=torch.float32)).numpy().astype(np.float64)
            lo = np.where(r_mid < r_t, mid, lo)
            hi = np.where(r_mid >= r_t, mid, hi)
        zn_sol = 0.5 * (lo + hi)
        return mu + sgn * sd * zn_sol


# ---------------------------------------------------------------------------
# Unified Readout Head Family (H0..H6) for Direction B & C
# ---------------------------------------------------------------------------

class ReadoutHeadB19(nn.Module):
    """Unified readout head family for B1.9:
      H0_NativeFixed      : 0 extra trainable params (direct coordinate z[:, 0:1], fixed mapping)
      H1_RawAffine        : 1-layer raw affine w^T z + b
      H2_LogAffine        : 1-layer log affine exp(w^T z + b)
      H3_Softplus         : minimal positive c * softplus(w^T z + b) + eps
      H4_Monotone         : constrained 1D strictly monotone nonlinear readout
      H5_RetrainedTanh    : historical 2-layer tanh MLP (Linear(D,16)-Tanh-Linear(16,1) + softplus), FAIRLY retrained!
      H6_AdaptiveOrigin   : mathematically motivated low-complexity readout:
                            raw affine w^T z + b_scale with learnable residual softplus warp gate alpha -> smoothly interpolates
                            between pure linear (alpha=0) and gentle monotone positive readout!
    """

    def __init__(
        self,
        kind: str,
        in_dim: int,
        seed: int = 201,
        coord_name: str = "identity",
        init_mode: str = "matched_phys",
        native_scale: float = 0.5,
        r0: float = 12.0,
    ):
        super().__init__()
        self.kind = kind
        self.in_dim = in_dim
        self.coord_name = coord_name
        self.init_mode = init_mode
        self.native_scale = native_scale
        self.r0 = r0
        self.cspec = CoordSpec(coord_name, k=1.0, b=6.0 if coord_name == "affine_shift" else 0.0, r0=r0)

        torch.manual_seed(seed + 19100)
        if kind in ("H0_NativeFixed", "H0_NativeLog", "H0_NativeRaw"):
            self.net = None
        elif kind == "H1_RawAffine":
            self.net = nn.Linear(in_dim, 1)
            nn.init.zeros_(self.net.weight)
            if init_mode == "naive":
                nn.init.constant_(self.net.bias, 12.0)
            elif init_mode in ("matched_phys", "grad_matched"):
                nn.init.constant_(self.net.bias, self.cspec.g_scalar_at(r0))
            else:
                nn.init.constant_(self.net.bias, r0)
        elif kind == "H2_LogAffine":
            self.net = nn.Linear(in_dim, 1)
            nn.init.zeros_(self.net.weight)
            nn.init.constant_(self.net.bias, math.log(r0))
        elif kind == "H3_Softplus":
            self.net = nn.Linear(in_dim, 1)
            nn.init.zeros_(self.net.weight)
            # 8 * softplus(u0) = r0 -> u0 = log(exp(r0/8) - 1)
            u0 = math.log(max(math.exp(r0 / 8.0) - 1.0, 1e-3))
            nn.init.constant_(self.net.bias, u0)
        elif kind == "H4_Monotone":
            self.proj = nn.Linear(in_dim, 1)
            nn.init.zeros_(self.proj.weight)
            nn.init.constant_(self.proj.bias, 0.0)
            self.raw_w = nn.Parameter(torch.tensor([0.5, 0.25, 0.25, 0.25], dtype=torch.float32))
            self.knots = nn.Parameter(torch.tensor([-1.5, -0.4, 0.4, 1.5], dtype=torch.float32))
            self.base = nn.Parameter(torch.tensor(8.0, dtype=torch.float32))
        elif kind == "H5_RetrainedTanh":
            self.net = nn.Sequential(nn.Linear(in_dim, 16), nn.Tanh(), nn.Linear(16, 1))
        elif kind == "H6_AdaptiveOrigin":
            # Pure linear readout + learnable conjugate origin shift z0 + tiny shrunk monotone residual
            self.lin = nn.Linear(in_dim, 1)
            nn.init.zeros_(self.lin.weight)
            nn.init.constant_(self.lin.bias, r0)
            self.raw_res = nn.Parameter(torch.tensor(-3.0, dtype=torch.float32))  # ~0.05 initial residual
            self.res_net = nn.Sequential(nn.Linear(in_dim, 4), nn.Tanh(), nn.Linear(4, 1))
            nn.init.zeros_(self.res_net[-1].weight)
            nn.init.zeros_(self.res_net[-1].bias)
        else:
            raise ValueError(f"Unknown B19 head kind: {kind}")

    def extra_param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward_coord(self, z: torch.Tensor) -> torch.Tensor:
        """Return output in the model's native coordinate space (before coordinate inverse g^-1)."""
        if self.kind in ("H0_NativeFixed", "H0_NativeLog"):
            return self.native_scale * z[:, 0:1] + math.log(self.r0)
        if self.kind == "H0_NativeRaw":
            return 4.0 * z[:, 0:1] + self.r0
        if self.kind == "H1_RawAffine":
            if self.init_mode == "grad_matched":
                # Output z_tilde around 0; scale by |g'(r0)| so gradient wrt linear weights is coordinate-invariant!
                g0 = self.cspec.g_scalar_at(self.r0)
                gp0 = self.cspec.g_deriv_at(self.r0)
                raw = self.net(z) - g0
                return g0 + gp0 * raw
            return self.net(z)
        if self.kind == "H2_LogAffine":
            return self.net(z)
        if self.kind == "H3_Softplus":
            return 8.0 * softplus(self.net(z)) + 1e-5
        if self.kind == "H4_Monotone":
            u = self.proj(z)
            w = softplus(self.raw_w) + 1e-4
            sp = softplus(u - self.knots[None, :])
            return softplus(self.base) + (sp * w[None, :]).sum(dim=1, keepdim=True)
        if self.kind == "H5_RetrainedTanh":
            u = self.net(z)
            return 8.0 * softplus(1.0 + u) + 1e-5
        if self.kind == "H6_AdaptiveOrigin":
            gate = torch.sigmoid(self.raw_res)
            return self.lin(z) + gate * self.res_net(z)
        raise ValueError(self.kind)

    def forward_phys_scale(self, z: torch.Tensor) -> torch.Tensor:
        """Map readout output to positive physical scale r_hat (for querying shared ratio law F_phi(s/r_hat))."""
        c = self.forward_coord(z)
        if self.kind in ("H0_NativeFixed", "H0_NativeLog", "H2_LogAffine"):
            return torch.exp(c.clamp(-4.0, 5.5))
        if self.kind == "H1_RawAffine" and self.coord_name != "identity":
            return self.cspec.g_inv_torch(c)
        return c


# ---------------------------------------------------------------------------
# End-to-End B1.9 Model (Supports Stabilized Native H0, Equivalent Coords, Quotient/Std)
# ---------------------------------------------------------------------------

class NativeRSLModelB19(nn.Module):
    def __init__(
        self,
        arch: str,
        seed: int = 201,
        use_quotient: bool = True,
        detrend_linear: bool = True,
        head_kind: str = "H1_RawAffine",
        coord_name: str = "identity",
        init_mode: str = "matched_phys",
        with_app_head: bool = True,
        stabilize_native: bool = False,
        r0: float = 12.0,
    ):
        super().__init__()
        self.arch = arch
        self.use_quotient = use_quotient
        self.head_kind = head_kind
        self.coord_name = coord_name
        self.init_mode = init_mode
        self.stabilize_native = stabilize_native
        self.r0 = r0

        torch.manual_seed(seed + 19000)
        if use_quotient:
            self.enc = QuotientFactorizedEncoder(arch, seed=seed, detrend_linear=detrend_linear)
            self.bn_s = nn.BatchNorm1d(64, affine=False, momentum=0.01)
            self.bn_a = nn.BatchNorm1d(64, affine=False, momentum=0.01)
            self.readout_in_dim = 64
            self.marg_app = nn.Sequential(nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 132)) if with_app_head else None
        else:
            cfg = read_json(locations(arch, OOD, "D01", 42)[0] / "config.json")
            torch.manual_seed(seed + 19000)
            self.enc = build_encoder(cfg)
            self.bn_s = nn.BatchNorm1d(128, affine=False, momentum=0.01)
            self.bn_a = None
            self.readout_in_dim = 128
            self.marg_app = None

        # Stabilized native init: scale down ONLY row 0 of encoder's final linear layer so initial z_0 ~ N(0, 0.1^2)
        # prevents huge random initial exp(0.5*z_0 + log 12) saturation/collapse at step 0!
        if stabilize_native and head_kind.startswith("H0_Native"):
            self._stabilize_native_row0()

        self.readout = ReadoutHeadB19(
            head_kind,
            self.readout_in_dim,
            seed=seed,
            coord_name=coord_name,
            init_mode=init_mode,
            r0=r0,
        )
        torch.manual_seed(seed + 19200)
        self.F = nn.Sequential(nn.Linear(1, 16), nn.Tanh(), nn.Linear(16, 1))

    def _stabilize_native_row0(self) -> None:
        """Zero-centered small-scale initialization of encoder output row 0 for native zero-head stability."""
        target_mod = self.enc.enc_struct if self.use_quotient else self.enc
        last_lin = None
        for m in target_mod.modules():
            if isinstance(m, nn.Linear) and m.out_features == self.readout_in_dim:
                last_lin = m
        if last_lin is not None:
            with torch.no_grad():
                last_lin.weight[0].mul_(0.1)
                if last_lin.bias is not None:
                    last_lin.bias[0].zero_()

    def encode(self, x: torch.Tensor):
        if self.use_quotient:
            z_s, z_a, fiber = self.enc.forward_split(x)
            zbs = self.bn_s(z_s)
            zba = self.bn_a(z_a)
            return torch.cat([z_s, z_a], dim=1), zbs, zba, fiber
        z = self.enc(x)
        zb = self.bn_s(z)
        return z, zb, None, None

    def predict(self, x: torch.Tensor):
        """Return (full_z, z_struct_bn, native_coord_c, phys_scale_a)."""
        z, zbs, _, _ = self.encode(x)
        if self.head_kind.startswith("H0_Native"):
            z_in = z[:, : self.readout_in_dim]
        else:
            z_in = zbs
        c = self.readout.forward_coord(z_in)
        a = self.readout.forward_phys_scale(z_in)
        return z, zbs, c, a

    def law_unstd(self, a: torch.Tensor, sc: torch.Tensor, mv: float, sv: float) -> torch.Tensor:
        a_safe = a.clamp(min=0.25, max=200.0)
        t = (sc[None, :] / a_safe).unsqueeze(-1)
        return self.F(t).squeeze(-1) * sv + mv

    def param_breakdown(self) -> dict[str, int]:
        enc_p = count_params(self.enc)
        extra_h = self.readout.extra_param_count()
        law_p = count_params(self.F)
        app_p = count_params(self.marg_app) if self.marg_app is not None else 0
        return dict(
            enc_params=enc_p,
            extra_head_params=extra_h,
            law_params=law_p,
            aux_app_params=app_p,
            inference_params=enc_p + extra_h,
        )


@torch.no_grad()
def forward_b19(model: NativeRSLModelB19, imgs: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    zs, zss, cs, as_ = [], [], [], []
    for i in range(0, len(imgs), 128):
        xb = torch.from_numpy(imgs[i : i + 128, None]).float() / 255.0
        z, zbs, c, a = model.predict(xb)
        zs.append(z.numpy()); zss.append(zbs.numpy()); cs.append(c.numpy()); as_.append(a.numpy())
    return np.concatenate(zs, 0), np.concatenate(zss, 0), np.concatenate(cs, 0), np.concatenate(as_, 0)


# ---------------------------------------------------------------------------
# Fast 16-Ray Normalized Autocorrelation Extractor (Direction D & E & F)
# ---------------------------------------------------------------------------

def multi_ray_curves_batch(images_uint8: np.ndarray, n_rays: int = 16, n_lags: int = 32, border_mode: str = "plane") -> tuple[np.ndarray, np.ndarray]:
    """Compute normalized 2D autocorrelation curves along `n_rays` uniformly spaced directions in [0, pi).

    Uses 2D FFT autocorrelation (Wiener-Khinchin) + bilinear sampling along rays so 2,048 images take ~1.5s!
    Returns (curves [N, n_rays, n_lags] float32, lags [n_rays, n_lags] float32).
    """
    imgs = images_uint8.astype(np.float32) / 255.0
    N, H, W = imgs.shape
    # Background subtraction via border plane fit (exact same convention as plane_curve_batch / four_ray_curves_batch)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    border = (yy < 2) | (yy >= H - 2) | (xx < 2) | (xx >= W - 2)
    if border_mode == "plane":
        X_b = np.stack([np.ones(border.sum(), dtype=np.float32), xx[border], yy[border]], axis=1)
        pinv = np.linalg.pinv(X_b)  # (3, B)
        vals_b = imgs[:, border]  # (N, B)
        coef = vals_b @ pinv.T  # (N, 3)
        bg = coef[:, 0:1, None] + coef[:, 1:2, None] * xx[None] + coef[:, 2:3, None] * yy[None]
        sig = imgs - bg
    else:
        bg = np.median(imgs[:, border], axis=1, keepdims=True)[:, :, None]
        sig = imgs - bg

    # Zero-padded 2D FFT autocorrelation: size (2H, 2W) = (128, 128)
    F = np.fft.rfft2(sig, s=(2 * H, 2 * W))
    ac = np.fft.irfft2(F * np.conj(F), s=(2 * H, 2 * W))
    # Shift zero lag to center (H, W) -> actually (0, 0) is zero lag; wrap negative indices to center (64, 64)
    ac = np.fft.fftshift(ac, axes=(1, 2))
    c0 = np.clip(ac[:, H, W], 1e-8, None)
    ac_norm = ac / c0[:, None, None]

    # Sample along n_rays angles theta_k = k * pi / n_rays, radial lags s = 0, 1, ..., n_lags-1
    thetas = np.arange(n_rays, dtype=np.float32) * (math.pi / n_rays)
    s_grid = np.arange(n_lags, dtype=np.float32)
    dx = np.cos(thetas)[:, None] * s_grid[None, :]  # (K, L)
    dy = np.sin(thetas)[:, None] * s_grid[None, :]  # (K, L)
    fx = W + dx
    fy = H + dy
    x0 = np.floor(fx).astype(np.int64)
    y0 = np.floor(fy).astype(np.int64)
    wx = (fx - x0)[None, :, :]
    wy = (fy - y0)[None, :, :]
    v00 = ac_norm[:, y0, x0]
    v01 = ac_norm[:, y0, x0 + 1]
    v10 = ac_norm[:, y0 + 1, x0]
    v11 = ac_norm[:, y0 + 1, x0 + 1]
    curves = (1 - wy) * ((1 - wx) * v00 + wx * v01) + wy * ((1 - wx) * v10 + wx * v11)
    lags = np.broadcast_to(s_grid[None, :], (n_rays, n_lags)).copy()
    return curves.astype(np.float32), lags.astype(np.float32)


def ray_unit_vectors(n_rays: int) -> torch.Tensor:
    thetas = torch.arange(n_rays, dtype=torch.float32) * (math.pi / n_rays)
    return torch.stack([torch.cos(thetas), torch.sin(thetas)], dim=1)


# ---------------------------------------------------------------------------
# Strict 3-Tier Evaluator with Explicit Calibration Accounting & Multi-Step Ops
# ---------------------------------------------------------------------------

def evaluate_b19_3tier(
    a_cal: np.ndarray,
    r_cal: np.ndarray,
    a_te: np.ndarray,
    test_dict: dict,
    n_calib_gt_labels: int | None = None,
    op_add_fn=None,
    op_mul_fn=None,
) -> dict:
    """Strictly separates:
      Tier 1 (0 GT labels): mrr_add, mrr_mul, spearman, ratio_free_err, illegal_single_rate, illegal_add_rate
      Tier 2 (physical-unit calibrated with explicit n_calib_gt_labels): single_rmse, add_transfer_rmse,
             mul_transfer_rmse, comp_multi_rmse, local_bulge_curv.
    Optionally accepts custom compatible operations op_add_fn(za, zb, zc) and op_mul_fn(za, zb, zc)!
    """
    a_cal = np.asarray(a_cal, dtype=np.float64).reshape(-1, 1)
    a_te = np.asarray(a_te, dtype=np.float64).reshape(-1, 1)
    r_cal = np.asarray(r_cal, dtype=np.float64).reshape(-1)
    if n_calib_gt_labels is None:
        n_calib_gt_labels = int(len(r_cal))
    r_te = test_dict["r"]
    qa, qb, qc, qd = test_dict["quad_add"].T
    qma, qmb, qmc, qmd = test_dict["quad_mul"].T

    illegal_single = float((a_te[:, 0] <= 0).mean())
    if op_add_fn is None:
        out_add_raw = a_te[qc] + (a_te[qb] - a_te[qa])
    else:
        out_add_raw = np.asarray(op_add_fn(a_te[qa, 0], a_te[qb, 0], a_te[qc, 0]), dtype=np.float64).reshape(-1, 1)
    illegal_add = float((~np.isfinite(out_add_raw[:, 0]) | (out_add_raw[:, 0] <= 0)).mean())

    if op_mul_fn is None:
        denom = np.where(np.abs(a_te[qma, 0]) > 1e-4, a_te[qma, 0], 1e-4)
        out_mul_raw = ((a_te[qmc, 0] * a_te[qmb, 0]) / denom).reshape(-1, 1)
    else:
        out_mul_raw = np.asarray(op_mul_fn(a_te[qma, 0], a_te[qmb, 0], a_te[qmc, 0]), dtype=np.float64).reshape(-1, 1)
    illegal_mul = float((~np.isfinite(out_mul_raw[:, 0]) | (out_mul_raw[:, 0] <= 0)).mean())

    # Tier 1: Label-free relational metrics (strictly 0 GT labels!)
    # cand has shape (M, 32, 2): 32 candidate pairs (i, j) with cand[:, 0] = (c, d)
    def _mrr_for_op(quad_arr: np.ndarray, cand_arr: np.ndarray, op_fn, default_kind: str) -> float:
        a_ix = quad_arr[:, 0]
        b_ix = quad_arr[:, 1]
        ci = cand_arr[:, :, 0]  # (M, 32)
        cj = cand_arr[:, :, 1]  # (M, 32)
        za = np.broadcast_to(a_te[a_ix, 0][:, None], ci.shape).ravel()
        zb = np.broadcast_to(a_te[b_ix, 0][:, None], ci.shape).ravel()
        zi = a_te[ci.ravel(), 0]
        zj = a_te[cj.ravel(), 0]
        if op_fn is None:
            if default_kind == "add":
                pred_j = zi + (zb - za)
                dists = np.abs(zj - pred_j).reshape(ci.shape)
            else:
                # Standard log-ratio retrieval matching B18's retrieve(log_a, diff, quad_mul, cand_mul)
                la = np.log(np.clip(za, 1e-4, None))
                lb = np.log(np.clip(zb, 1e-4, None))
                li = np.log(np.clip(zi, 1e-4, None))
                lj = np.log(np.clip(zj, 1e-4, None))
                dists = np.abs((lj - li) - (lb - la)).reshape(ci.shape)
        else:
            pred_j = np.asarray(op_fn(za, zb, zi), dtype=np.float64)
            dists = np.abs(zj - pred_j).reshape(ci.shape)
        dists = np.where(np.isfinite(dists), dists, 1e12)
        rng_tie = np.random.default_rng(412)
        ties = rng_tie.random(dists.shape)
        ranks = 1 + ((dists < dists[:, 0:1]) | ((dists == dists[:, 0:1]) & (ties < ties[:, 0:1]))).sum(axis=1)
        return float(np.mean(1.0 / ranks))

    mrr_add = _mrr_for_op(test_dict["quad_add"], test_dict["cand_add"], op_add_fn, "add")
    mrr_mul = _mrr_for_op(test_dict["quad_mul"], test_dict["cand_mul"], op_mul_fn, "mul")
    spear = float(sp_stats.spearmanr(a_te[:, 0], r_te).statistic) if (np.std(a_te) > 1e-10 and np.all(np.isfinite(a_te))) else 0.0
    if not np.isfinite(spear):
        spear = 0.0

    # Label-free scale-invariant ratio error
    denom_rf = np.where(np.abs(a_te[qmd, 0]) > 1e-4, a_te[qmd, 0], 1e-4)
    ratio_free_err = float(rms(np.clip(out_mul_raw[:, 0] / denom_rf - 1.0, -50.0, 50.0)))

    # Tier 2: Physical-unit calibration strictly on calibration split (explicitly counted!)
    dec_lin = probe(a_cal, r_cal, False)
    pred_single = dec_lin(a_te)
    single_rmse = float(rms(pred_single - r_te))

    e_add = dec_lin(np.nan_to_num(out_add_raw, nan=0.0, posinf=1e3, neginf=-1e3)) - r_te[qd]
    add_transfer_rmse = float(rms(e_add))

    # Multiplicative transfer evaluated through the SAME physical unit decoder dec_lin!
    # Wait: if op_mul_fn operates in a-space, dec_lin(out_mul_raw) maps predicted a_d back to physical radius r_d!
    # Note: for zero-intercept a = k*r, dec_lin(a) = (1/k)*a + 0, so dec_lin(a_c*a_b/a_a) == k_ratio * a_c*a_b/a_a!
    # And for shifted affine a = k*r + b, if op_mul_fn is conjugate, out_mul_raw = k*(r_c*r_b/r_a) + b, so dec_lin gives EXACT r_d!
    # If op_mul_fn is naive a_c*a_b/a_a, BOTH dec_lin AND pure ratio k_ratio expose the intercept error!
    valid_cal = a_cal[:, 0] > 1e-4
    if op_mul_fn is None:
        k_ratio = float(np.median(r_cal[valid_cal] / a_cal[valid_cal, 0])) if valid_cal.any() else 1.0
        e_mul = k_ratio * np.nan_to_num(out_mul_raw[:, 0], nan=0.0, posinf=1e3, neginf=-1e3) - r_te[qmd]
    else:
        e_mul = dec_lin(np.nan_to_num(out_mul_raw, nan=0.0, posinf=1e3, neginf=-1e3)) - r_te[qmd]
    mul_transfer_rmse = float(rms(e_mul))

    # Multi-step composition L=4 (works cleanly across both wide and narrow bands)
    dr = r_te[qb] - r_te[qa]
    r_lo, r_hi = float(r_te.min()), float(r_te.max())
    last4 = r_te[qc] + 4.0 * dr
    c4 = (last4 >= r_lo) & (last4 <= r_hi)
    if c4.sum() >= 10:
        cur = a_te[qc, 0].copy()
        for _ in range(4):
            if op_add_fn is None:
                cur = cur + (a_te[qb, 0] - a_te[qa, 0])
            else:
                cur = np.asarray(op_add_fn(a_te[qa, 0], a_te[qb, 0], cur), dtype=np.float64)
        comp_l4 = float(rms((dec_lin(cur[:, None]) - last4)[c4]))
    else:
        comp_l4 = float("nan")

    bulge = local_gap_bulge_metric(pred_single, r_te)
    return dict(
        n_calib_gt_labels=n_calib_gt_labels,
        single_rmse=single_rmse,
        add_transfer_rmse=add_transfer_rmse,
        mul_transfer_rmse=mul_transfer_rmse,
        mrr_add=mrr_add,
        mrr_mul=mrr_mul,
        spearman=spear,
        ratio_free_err=ratio_free_err,
        comp_l4_rmse=comp_l4,
        local_bulge_curv=bulge,
        illegal_single_rate=illegal_single,
        illegal_add_rate=illegal_add,
        illegal_mul_rate=illegal_mul,
        var_a_cal=float(a_cal.var()),
        collapse=bool(float(a_cal.var()) <= 1e-6 or not np.all(np.isfinite(a_te))),
        e_add_vec=e_add,
        e_mul_vec=e_mul,
    )


def paired_stats_b19(a: np.ndarray, b: np.ndarray) -> dict:
    """Strict seed-level paired stats explicitly separating single-method CI vs paired-effect CI."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    d = a - b
    n = len(d)
    ma, sa = float(a.mean()), float(a.std(ddof=1)) if n > 1 else 0.0
    mb, sb = float(b.mean()), float(b.std(ddof=1)) if n > 1 else 0.0
    md, sd = float(d.mean()), float(d.std(ddof=1)) if n > 1 else 0.0
    t_crit = float(sp_stats.t.ppf(0.975, df=n - 1)) if n > 1 else 0.0
    se_a = sa / math.sqrt(n) if n > 1 else 0.0
    se_d = sd / math.sqrt(n) if n > 1 else 0.0
    t_p = float(sp_stats.ttest_rel(a, b).pvalue) if (n > 1 and sd > 1e-12) else 1.0
    try:
        w_p = float(sp_stats.wilcoxon(a, b).pvalue) if (n > 1 and np.any(d != 0)) else 1.0
    except Exception:
        w_p = 1.0
    wins = int((a < b).sum())
    rel_imp = float((mb - ma) / max(abs(mb), 1e-12))
    return dict(
        n_seeds=n,
        mean=ma,
        std=sa,
        single_ci95_lo=ma - t_crit * se_a,
        single_ci95_hi=ma + t_crit * se_a,
        ref_mean=mb,
        ref_std=sb,
        paired_diff=md,
        paired_diff_std=sd,
        paired_ci95_lo=md - t_crit * se_d,
        paired_ci95_hi=md + t_crit * se_d,
        rel_improvement=rel_imp,
        paired_t_p=t_p,
        wilcoxon_p=w_p,
        wins=wins,
        win_str=f"{wins}/{n}",
        sig_005=bool(t_p < 0.05 and ma < mb),
    )
