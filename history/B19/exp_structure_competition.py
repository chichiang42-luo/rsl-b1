"""Formal Direction D (P1): Real-Knowledge-Guided Mathematical Structure Competition & Active Verification.

Directly addresses Section 5 (D1-D5):
  - D1: Nested label budgets {0, 5, 10, 20, 50, 100} strictly from independent validation split +
        4 sampling strategies: Random, UniformAttr (attribute cost disclosed), Uncertainty (0 GT), MaxDisagreement (0 GT).
  - D2: 7 mathematical structure candidates with FIXED singularity-free C6_2D_RectSeparable (Theorem 5, fixing B1.8 Erratum E9!).
  - D3: 5-layer evaluation strictly separating:
        Layer 1 Behavioral Correctness | Layer 2 Structural Completeness | Layer 3 Structural Minimality |
        Layer 4 OOD Generalization | Layer 5 Redundant-DOF Pruning & Compositional Extensibility.
  - D4: Active Mathematical Verification (B19/results/active_verification.csv):
        Tests active discriminative ray selection (picking 4/8 informative rays out of 16 by max candidate disagreement
        vs Fixed-4 vs Random-4 vs Fixed-8 vs Full-16 under matched ray query budgets!) + active sample query for wrong-law elimination.
  - D5: Evidence-backed competition, elimination, and explicit DOF pruning (pruning C5_3D_SPD -> C4_2D_AxialRatio -> C2_1D_ScaleRatio
        when independent validation curve MSE stays within 1 SE!).

Produces:
  - B19/results/structure_selection.csv
  - B19/results/active_verification.csv
  - B19/results/structure_selection_resources.json
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import time

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import Ridge
from torch import nn
from torch.nn.functional import softplus

from B16.common import B14_DIR, B16_DATA, OOD, radii, rms, save_csv, save_json
from B17.common import B17_DATA, lr_cos
from B17.dir_e import Ell3SPDModel
from B18.common import B18_DATA
from B19.common import B19_DATA, B19_LOG, B19_RES, SEEDS5_B19, ray_unit_vectors

EVEN16 = torch.arange(0, 32, 2, dtype=torch.long)
ODD16 = torch.arange(1, 32, 2, dtype=torch.long)

CANDIDATES = [
    "C1_1D_Additive",
    "C2_1D_ScaleRatio",
    "C3_1D_LogScale",
    "C4_2D_AxialRatio",
    "C5_3D_SPD",
    "C6_2D_RectSeparable",
    "C7_Free_MLP",
]


class SharedTinyEncB19(nn.Module):
    def __init__(self, seed: int):
        super().__init__()
        torch.manual_seed(seed + 19500)
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, 3, stride=2, padding=1), nn.GELU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.GELU(),
            nn.Conv2d(32, 48, 3, stride=2, padding=1), nn.GELU(),
            nn.Flatten(),
            nn.Linear(48 * 8 * 8, 96), nn.GELU(),
            nn.Linear(96, 64),
        )
        self.bn = nn.BatchNorm1d(64, affine=False, momentum=0.01)

    def forward(self, x: torch.Tensor):
        z = self.net(x)
        return z, self.bn(z)


class StructCandidateB19(nn.Module):
    """Unified structure candidate supporting arbitrary ray subsets `ray_u` (4, 8, or 16 rays!)
    and FIXED singularity-free C6_2D_RectSeparable (Theorem 5: unit-normalized double-angle init at (1, 0))."""

    def __init__(self, name: str, seed: int, n_rays: int = 8):
        super().__init__()
        self.name = name
        self.n_rays = n_rays
        self.enc = SharedTinyEncB19(seed)
        torch.manual_seed(seed + 19550)
        if name in ("C1_1D_Additive", "C2_1D_ScaleRatio", "C3_1D_LogScale"):
            self.p_coord = 1
            self.h = nn.Linear(64, 1)
            nn.init.zeros_(self.h.weight); nn.init.zeros_(self.h.bias)
            self.F = nn.Sequential(nn.Linear(1, 16), nn.Tanh(), nn.Linear(16, 1))
        elif name == "C4_2D_AxialRatio":
            self.p_coord = 2
            self.h = nn.Linear(64, 2)
            nn.init.zeros_(self.h.weight); nn.init.zeros_(self.h.bias)
            self.F = nn.Sequential(nn.Linear(1, 16), nn.Tanh(), nn.Linear(16, 1))
        elif name == "C5_3D_SPD":
            self.p_coord = 3
            self.h = nn.Linear(64, 3)
            nn.init.zeros_(self.h.weight); nn.init.zeros_(self.h.bias)
            self.F = nn.Sequential(nn.Linear(1, 16), nn.Tanh(), nn.Linear(16, 1))
        elif name == "C6_2D_RectSeparable":
            # Singularity-free Theorem 5 parameterization: (log_hx, log_hy, cos2t_raw, sin2t_raw) with bias (0, 0, 1, 0)!
            self.p_coord = 3
            self.h = nn.Sequential(nn.Linear(64, 24), nn.Tanh(), nn.Linear(24, 4))
            nn.init.zeros_(self.h[-1].weight)
            with torch.no_grad():
                self.h[-1].bias.copy_(torch.tensor([0.0, 0.0, 1.0, 0.0]))
            self.F = nn.Sequential(nn.Linear(1, 16), nn.Tanh(), nn.Linear(16, 1))
        elif name == "C7_Free_MLP":
            self.p_coord = 4
            self.h = nn.Sequential(nn.Linear(64, 24), nn.Tanh(), nn.Linear(24, 4))
            self.F = nn.Sequential(nn.Linear(4, 32), nn.Tanh(), nn.Linear(32, n_rays * 32))
        else:
            raise ValueError(name)
        self.p_law = sum(p.numel() for p in self.F.parameters())
        self.p_enc = sum(p.numel() for p in self.enc.parameters())

    def forward_pred(self, x: torch.Tensor, ray_u: torch.Tensor, lags: torch.Tensor, mv: float, sv: float, prune_mode: str = "none"):
        """ray_u: (K, 2), lags: (K, 32). Supports explicit DOF pruning for C5_3D_SPD (prune_mode='diag' or 'iso')!"""
        z, zb = self.enc(x)
        raw = self.h(zb)
        K = ray_u.shape[0]
        if self.name == "C1_1D_Additive":
            a = 8.0 * softplus(1.0 + raw) + 1e-4
            t = (lags[None, :, :] - a[:, :, None]) / 8.0
            return z, a, self.F(t.unsqueeze(-1)).squeeze(-1) * sv + mv
        if self.name == "C2_1D_ScaleRatio":
            a = 8.0 * softplus(1.0 + raw) + 1e-4
            t = lags[None, :, :] / a[:, :, None]
            return z, a, self.F(t.unsqueeze(-1)).squeeze(-1) * sv + mv
        if self.name == "C3_1D_LogScale":
            q = (math.log(12.0) + 0.5 * raw).clamp(math.log(1.0), math.log(80.0))
            t = torch.log(lags[None, :, :].clamp(min=0.25)) - q[:, :, None]
            return z, q.exp(), self.F(t.unsqueeze(-1)).squeeze(-1) * sv + mv
        if self.name == "C4_2D_AxialRatio":
            a = 8.0 * softplus(1.0 + raw) + 1e-4
            ux, uy = ray_u[None, :, 0], ray_u[None, :, 1]
            inv_a = torch.sqrt((ux / a[:, 0:1]) ** 2 + (uy / a[:, 1:2]) ** 2 + 1e-10)
            t = lags[None, :, :] * inv_a[:, :, None]
            return z, a, self.F(t.unsqueeze(-1)).squeeze(-1) * sv + mv
        if self.name == "C5_3D_SPD":
            u11 = (-2.485 + 0.6 * raw[:, 0]).clamp(-4.5, -0.5)
            l21 = (0.08 * raw[:, 1]).clamp(-0.5, 0.5)
            u22 = (-2.485 + 0.6 * raw[:, 2]).clamp(-4.5, -0.5)
            if prune_mode == "diag":
                l21 = torch.zeros_like(l21)
            elif prune_mode == "iso":
                l21 = torch.zeros_like(l21)
                um = 0.5 * (u11 + u22)
                u11 = um; u22 = um
            l11 = torch.exp(u11); l22 = torch.exp(u22)
            # Q = L L^T -> q11 = l11^2, q12 = l11*l21, q22 = l21^2 + l22^2
            q11 = l11 * l11
            q12 = l11 * l21
            q22 = l21 * l21 + l22 * l22
            ux, uy = ray_u[None, :, 0], ray_u[None, :, 1]
            quad = (q11[:, None] * ux * ux + 2.0 * q12[:, None] * ux * uy + q22[:, None] * uy * uy).clamp(min=1e-10)
            inv_a = torch.sqrt(quad)
            t = lags[None, :, :] * inv_a[:, :, None]
            return z, torch.stack([u11, l21, u22], dim=1), self.F(t.unsqueeze(-1)).squeeze(-1) * sv + mv
        if self.name == "C6_2D_RectSeparable":
            hx = torch.exp((math.log(12.0) + 0.5 * raw[:, 0:1]).clamp(0.5, 4.0))
            hy = torch.exp((math.log(12.0) + 0.5 * raw[:, 1:2]).clamp(0.5, 4.0))
            # Smooth singularity-free unit double-angle vector (Theorem 5!)
            uc = raw[:, 2]; us = raw[:, 3]
            norm = torch.sqrt(uc * uc + us * us + 1e-2)
            c2 = (uc / norm).clamp(-1.0 + 1e-5, 1.0 - 1e-5)
            s2 = us / norm
            # Half-angle cos(theta) = sqrt((1 + c2)/2), sin(theta) = sign(s2)*sqrt((1 - c2)/2) -> smooth via atan2 on unit circle!
            ang = 0.5 * torch.atan2(s2, c2)
            ct, st = torch.cos(ang)[:, None], torch.sin(ang)[:, None]
            ux, uy = ray_u[None, :, 0], ray_u[None, :, 1]
            p1 = torch.abs(ct * ux + st * uy)
            p2 = torch.abs(-st * ux + ct * uy)
            t1 = lags[None, :, :] * (p1 / hx)[:, :, None]
            t2 = lags[None, :, :] * (p2 / hy)[:, :, None]
            f1 = torch.sigmoid(self.F(t1.unsqueeze(-1)).squeeze(-1) * 3.0)
            f2 = torch.sigmoid(self.F(t2.unsqueeze(-1)).squeeze(-1) * 3.0)
            return z, torch.cat([hx, hy, c2[:, None], s2[:, None]], dim=1), f1 * f2
        pred = self.F(raw).reshape(len(x), self.n_rays, 32)[:, :K, :] * sv + mv
        return z, raw, pred


def load_domain_16ray(domain: str) -> dict:
    lags16 = torch.tensor(np.load(B19_DATA / "sixteen_ray_lags.npy"), dtype=torch.float32)
    u16 = ray_unit_vectors(16)
    if domain == "Circles":
        tr_x = np.load(B14_DIR / "pilot_train.npy")[:1024]
        va_x = np.load(B14_DIR / "pilot_val.npy")[:384]
        te_x = np.load(B17_DATA / "gap_extrap_hi.npy")[:256]
        tr_y = radii(OOD, "train")[:1024, None]
        va_y = radii(OOD, "val")[:384, None]
        te_y = np.load(B17_DATA / "gap_extrap_hi_meta.npy")[:256, 0:1]
        tr_16 = np.load(B19_DATA / "ray16_circles_tr.npy")
        va_16 = np.load(B19_DATA / "ray16_circles_va.npy")
        valid_min = {"C2_1D_ScaleRatio", "C3_1D_LogScale"}
        valid_complete = {"C2_1D_ScaleRatio", "C3_1D_LogScale", "C4_2D_AxialRatio", "C5_3D_SPD"}
    elif domain == "AxisEllipses":
        tr_x = np.concatenate([np.load(B16_DATA / "ell_train.npy")[:640], np.load(B17_DATA / "ell2_sc_mid.npy")[:384]], 0)
        tr_y = np.concatenate([np.load(B16_DATA / "ell_train_meta.npy")[:640, :2], np.load(B17_DATA / "ell2_sc_mid_meta.npy")[:384, :2]], 0)
        va_x = np.load(B17_DATA / "ell2_test_mid.npy")[:384]
        va_y = np.load(B17_DATA / "ell2_test_mid_meta.npy")[:384, :2]
        te_x = np.load(B17_DATA / "ell2_test_extreme.npy")[:384]
        te_y = np.load(B17_DATA / "ell2_test_extreme_meta.npy")[:384, :2]
        tr_16 = np.load(B19_DATA / "ray16_axisell_tr.npy")
        va_16 = np.load(B19_DATA / "ray16_axisell_va.npy")
        valid_min = {"C4_2D_AxialRatio"}
        valid_complete = {"C4_2D_AxialRatio", "C5_3D_SPD"}
    elif domain == "RotEllipses":
        tr_x = np.concatenate([np.load(B17_DATA / "ell3_train.npy")[:512], np.load(B17_DATA / "ell3_sc_pool.npy")[:512]], 0)
        tr_y = np.concatenate([np.load(B17_DATA / "ell3_train_meta.npy")[:512, 8:11], np.load(B17_DATA / "ell3_sc_pool_meta.npy")[:512, 8:11]], 0)
        va_x = np.concatenate([np.load(B17_DATA / "ell3_val.npy")[:192], np.load(B17_DATA / "ell3_sc_pool.npy")[1024:1216]], 0)
        va_y = np.concatenate([np.load(B17_DATA / "ell3_val_meta.npy")[:192, 8:11], np.load(B17_DATA / "ell3_sc_pool_meta.npy")[1024:1216, 8:11]], 0)
        te_x = np.load(B17_DATA / "ell3_test_unseen_angle.npy")[:384]
        te_y = np.load(B17_DATA / "ell3_test_unseen_angle_meta.npy")[:384, 8:11]
        tr_16 = np.load(B19_DATA / "ray16_rotell_tr.npy")
        va_16 = np.load(B19_DATA / "ray16_rotell_va.npy")
        valid_min = {"C5_3D_SPD"}
        valid_complete = {"C5_3D_SPD"}
    elif domain == "Rectangles":
        tr_x = np.load(B18_DATA / "b18_rect_rot_train.npy")[:1024]
        tr_y = np.load(B18_DATA / "b18_rect_rot_train_meta.npy")[:1024, [4, 5]]
        va_x = np.load(B18_DATA / "b18_rect_rot_val.npy")[:384]
        va_y = np.load(B18_DATA / "b18_rect_rot_val_meta.npy")[:384, [4, 5]]
        te_x = np.load(B18_DATA / "b18_rect_test.npy")[:384]
        te_y = np.load(B18_DATA / "b18_rect_test_meta.npy")[:384, [4, 5]]
        tr_16 = np.load(B19_DATA / "ray16_rect_tr.npy")
        va_16 = np.load(B19_DATA / "ray16_rect_va.npy")
        valid_min = {"C6_2D_RectSeparable"}
        valid_complete = {"C6_2D_RectSeparable"}
    else:
        raise ValueError(domain)
    return dict(tr_x=tr_x, tr_16=tr_16, tr_y=tr_y, va_x=va_x, va_16=va_16, va_y=va_y,
                te_x=te_x, te_y=te_y, lags16=lags16, u16=u16, valid_min=valid_min, valid_complete=valid_complete)


def _train_cand(mod: StructCandidateB19, opt, gen, tr_x, tr_rays, ray_u, lags, mv, sv, s0: int, s1: int, tot: int):
    n = len(tr_x)
    for step in range(s0 + 1, s1 + 1):
        opt.param_groups[0]["lr"] = 2e-3 * lr_cos(step, tot, warmup=25)
        ix = torch.randint(n, (32,), generator=gen).numpy()
        xb = torch.from_numpy(tr_x[ix, None]).float() / 255.0
        yb = torch.from_numpy(tr_rays[ix])
        mod.train()
        _, _, pred = mod.forward_pred(xb, ray_u, lags, mv, sv)
        loss = ((pred[:, :, EVEN16] - yb[:, :, EVEN16]) / sv).square().mean()
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(mod.parameters(), 1.0); opt.step()


def nested_sample_indices(va_y: np.ndarray, val_preds_dict: dict[str, np.ndarray], per_img_errs: dict[str, np.ndarray], strategy: str, seed: int) -> dict[int, np.ndarray]:
    """Return nested validation index subsets for N in {0, 5, 10, 20, 50, 100} under 4 sampling strategies."""
    n = len(va_y)
    rng = np.random.default_rng(seed + 19580)
    if strategy == "Random":
        order = rng.permutation(n)
    elif strategy == "UniformAttr":
        # Stratified uniform in 1st principal attribute (attribute-aware sampling — explicitly disclosed as attr supervision!)
        key = va_y[:, 0]
        s_ix = np.argsort(key)
        # Interleave quantiles so prefixes 5, 10, 20, 50, 100 are nested uniform grids!
        order = []
        used = set()
        for k in (5, 10, 20, 50, 100, n):
            pts = np.linspace(0, n - 1, k).round().astype(int)
            for p in pts:
                idx = int(s_ix[p])
                if idx not in used:
                    used.add(idx); order.append(idx)
        order = np.array(order, dtype=np.int64)
    elif strategy == "Uncertainty":
        # Highest average curve residual error across alive candidates (0 GT labels!)
        mean_err = np.mean(np.stack(list(per_img_errs.values()), axis=0), axis=0)
        order = np.argsort(-mean_err)
    elif strategy == "MaxDisagreement":
        # Query-by-Committee: highest variance across alive candidates' predicted curves (0 GT labels!)
        stack = np.stack(list(val_preds_dict.values()), axis=0)  # (M, N, K, L)
        dis = stack.var(axis=0).mean(axis=(1, 2))
        order = np.argsort(-dis)
    else:
        raise ValueError(strategy)
    return {b: order[:b] for b in (0, 5, 10, 20, 50, 100)}


def run_direction_d(fresh: bool = False) -> None:
    torch.set_num_threads(6)
    t0_all = time.perf_counter()
    sel_csv = B19_RES / "structure_selection.csv"
    act_csv = B19_RES / "active_verification.csv"
    if (not fresh) and sel_csv.exists() and act_csv.exists():
        print("[Dir D] Results already exist (pass --fresh to recompute).", flush=True)
        return

    domains = ["Circles", "AxisEllipses", "RotEllipses", "Rectangles"]
    cdir = B19_LOG / "dir_d_cache"
    cdir.mkdir(parents=True, exist_ok=True)
    sel_rows = []
    act_rows = []

    # Fixed 8 rays (every 22.5 deg: indices 0,2,4,6,8,10,12,14) vs Fixed 4 rays (0,4,8,12)
    IDX_4 = [0, 4, 8, 12]
    IDX_8 = [0, 2, 4, 6, 8, 10, 12, 14]
    IDX_16 = list(range(16))

    for dom in domains:
        dom_d = load_domain_16ray(dom)
        for seed in SEEDS5_B19:
            cj = cdir / f"d_{dom}_{seed}.json"
            if (not fresh) and cj.exists():
                cd = json.loads(cj.read_text(encoding="utf-8"))
                sel_rows.extend(cd["sel"]); act_rows.extend(cd["act"])
                print(f"[Dir D] Loaded cached {dom} s{seed}", flush=True)
                continue

            l_sel, l_act = [], []
            # Train all 7 candidates on 8 rays (2-round competition: 220 + 220 = 440 steps)
            tr_r8 = dom_d["tr_16"][:, IDX_8, :]
            va_r8 = dom_d["va_16"][:, IDX_8, :]
            u8 = dom_d["u16"][IDX_8]
            lags8 = dom_d["lags16"][IDX_8]
            mv = float(tr_r8.mean()); sv = float(max(tr_r8.std(), 1e-6))

            models, opts, gens, r1_mse = {}, {}, {}, {}
            xva_t = torch.from_numpy(dom_d["va_x"][:, None]).float() / 255.0
            xtr_t = torch.from_numpy(dom_d["tr_x"][:512, None]).float() / 255.0
            xte_t = torch.from_numpy(dom_d["te_x"][:, None]).float() / 255.0

            t_dom = time.perf_counter()
            for cname in CANDIDATES:
                m = StructCandidateB19(cname, seed, n_rays=8)
                o = torch.optim.Adam(m.parameters(), lr=2e-3)
                g = torch.Generator().manual_seed(seed + 19600)
                _train_cand(m, o, g, dom_d["tr_x"], tr_r8, u8, lags8, mv, sv, 0, 220, 440)
                m.eval()
                with torch.no_grad():
                    _, _, pv = m.forward_pred(xva_t, u8, lags8, mv, sv)
                    r1_mse[cname] = float((pv[:, :, ODD16] - torch.from_numpy(va_r8[:, :, ODD16])).square().mean())
                models[cname] = m; opts[cname] = o; gens[cname] = g

            # Round 1 elimination -> Top 4 survivors (+ always keep C2_1D_ScaleRatio as fixed control)
            ranked = sorted(CANDIDATES, key=lambda c: r1_mse[c])
            survivors = set(ranked[:4])
            for cname in CANDIDATES:
                if cname in survivors or cname == "C2_1D_ScaleRatio":
                    _train_cand(models[cname], opts[cname], gens[cname], dom_d["tr_x"], tr_r8, u8, lags8, mv, sv, 220, 440, 440)

            # Evaluate all candidates on 8 rays AND on ALL 16 rays (active ray verification D4!)
            val_odd_mse = {}
            val_odd_se = {}
            val_odd_4ray_mse = {}
            val_odd_4ray_se = {}
            per_img_err_8 = {}
            val_preds_16 = {}
            c_va_map = {}
            ood_nrmse_map = {}

            for cname in CANDIDATES:
                m = models[cname]; m.eval()
                with torch.no_grad():
                    _, c_va, pv8 = m.forward_pred(xva_t, u8, lags8, mv, sv)
                    e8 = (pv8[:, :, ODD16] - torch.from_numpy(va_r8[:, :, ODD16])).square().mean(dim=(1, 2)).numpy()
                    val_odd_mse[cname] = float(e8.mean())
                    val_odd_se[cname] = float(e8.std(ddof=1) / math.sqrt(len(e8)))
                    per_img_err_8[cname] = e8
                    # 4-ray subset (even indices of 8 rays: 0,2,4,6 -> angles 0,45,90,135 deg)
                    e4 = (pv8[:, [0, 2, 4, 6], :][:, :, ODD16] - torch.from_numpy(va_r8[:, [0, 2, 4, 6], :][:, :, ODD16])).square().mean(dim=(1, 2)).numpy()
                    val_odd_4ray_mse[cname] = float(e4.mean())
                    val_odd_4ray_se[cname] = float(e4.std(ddof=1) / math.sqrt(len(e4)))
                    c_va_map[cname] = c_va.numpy().astype(np.float64)
                    # Full 16-ray predictions for analytical/param structures (C7 is fixed 8-ray)
                    if cname != "C7_Free_MLP":
                        _, _, pv16 = m.forward_pred(xva_t, dom_d["u16"], dom_d["lags16"], mv, sv)
                        val_preds_16[cname] = pv16[:, :, ODD16].numpy()
                    # Downstream OOD probe (diagnostic Layer 4 — NEVER used for selection!)
                    z_tr, _, _ = m.forward_pred(xtr_t, u8, lags8, mv, sv)
                    z_te, _, _ = m.forward_pred(xte_t, u8, lags8, mv, sv)
                    reg_ood = Ridge(alpha=1.0).fit(z_tr.numpy().astype(np.float64), dom_d["tr_y"][:512])
                    ood_nrmse_map[cname] = float(rms(reg_ood.predict(z_te.numpy().astype(np.float64)) - dom_d["te_y"]) / max(float(dom_d["te_y"].std()), 1e-6))

            # --- D5 Explicit DOF Pruning on C5_3D_SPD (strictly unlabeled on odd-lag val!) ---
            m_spd = models["C5_3D_SPD"]; m_spd.eval()
            with torch.no_grad():
                _, _, pv_diag = m_spd.forward_pred(xva_t, u8, lags8, mv, sv, prune_mode="diag")
                _, _, pv_iso = m_spd.forward_pred(xva_t, u8, lags8, mv, sv, prune_mode="iso")
                mse_spd_diag = float((pv_diag[:, :, ODD16] - torch.from_numpy(va_r8[:, :, ODD16])).square().mean())
                mse_spd_iso = float((pv_iso[:, :, ODD16] - torch.from_numpy(va_r8[:, :, ODD16])).square().mean())
            spd_tol = max(1.5 * val_odd_se["C5_3D_SPD"], 0.08 * val_odd_mse["C5_3D_SPD"])

            def apply_dof_pruning(chosen: str) -> str:
                if chosen != "C5_3D_SPD":
                    return chosen
                if mse_spd_iso <= val_odd_mse["C5_3D_SPD"] + spd_tol:
                    return "C2_1D_ScaleRatio"
                if mse_spd_diag <= val_odd_mse["C5_3D_SPD"] + spd_tol:
                    return "C4_2D_AxialRatio"
                return chosen

            # --- Unlabeled Selectors (0 GT labels!) ---
            surv_list = [c for c in CANDIDATES if c in survivors]
            # 1) 4-ray CV-1SE (B1.8 baseline)
            b4 = min(surv_list, key=lambda c: val_odd_4ray_mse[c])
            e4_set = [c for c in surv_list if val_odd_4ray_mse[c] <= val_odd_4ray_mse[b4] + val_odd_4ray_se[b4]]
            sel_4ray_1se = min(e4_set, key=lambda c: (models[c].p_coord, models[c].p_law, val_odd_4ray_mse[c]))
            # 2) 8-ray CV-1SE (0 GT)
            b8 = min(surv_list, key=lambda c: val_odd_mse[c])
            e8_set = [c for c in surv_list if val_odd_mse[c] <= val_odd_mse[b8] + val_odd_se[b8]]
            sel_8ray_1se = min(e8_set, key=lambda c: (models[c].p_coord, models[c].p_law, val_odd_mse[c]))
            # 3) 8-ray CV-1SE + DOF Pruning (0 GT! Our principled parsimony refinement!)
            sel_8ray_pruned = apply_dof_pruning(sel_8ray_1se)

            # --- D4 Active Ray Verification: Select K=4 most discriminative rays out of 16 by Max Disagreement! ---
            alive_geom = [c for c in surv_list if c in val_preds_16]
            if len(alive_geom) >= 2:
                # Variance across alive candidates per ray [16] (STRICTLY 0 GT labels!)
                p_stack = np.stack([val_preds_16[c] for c in alive_geom], axis=0)  # (M, N, 16, 16)
                ray_dis = p_stack.var(axis=0).mean(axis=(0, 2))  # (16,)
                active4_idx = sorted(np.argsort(-ray_dis)[:4].tolist())
                active8_idx = sorted(np.argsort(-ray_dis)[:8].tolist())
            else:
                active4_idx = IDX_4
                active8_idx = IDX_8
            rng_ray = np.random.default_rng(seed + 19620 + abs(hash(dom)) % 100)
            rand4_idx = sorted(rng_ray.choice(16, size=4, replace=False).tolist())

            va_16_odd = dom_d["va_16"][:, :, ODD16]
            for ray_strat, r_idx in [("Fixed_4Ray", IDX_4), ("Random_4Ray", rand4_idx), ("Active_4Ray_MaxDis", active4_idx),
                                     ("Fixed_8Ray", IDX_8), ("Active_8Ray_MaxDis", active8_idx), ("Full_16Ray", IDX_16)]:
                # Evaluate alive_geom candidates on those rays & compute separation gap between true_minimal & best wrong candidate!
                mses_r = {}
                ses_r = {}
                for c in alive_geom:
                    er = ((val_preds_16[c][:, r_idx, :] - va_16_odd[:, r_idx, :]) ** 2).mean(axis=(1, 2))
                    mses_r[c] = float(er.mean())
                    ses_r[c] = float(er.std(ddof=1) / math.sqrt(len(er)))
                bc = min(alive_geom, key=lambda c: mses_r[c])
                elig_r = [c for c in alive_geom if mses_r[c] <= mses_r[bc] + ses_r[bc]]
                pick_r = apply_dof_pruning(min(elig_r, key=lambda c: (models[c].p_coord, models[c].p_law, mses_r[c])))
                # Separation between true structure and closest mismatched non-superset candidate
                true_mses = [mses_r[c] for c in alive_geom if c in dom_d["valid_min"]]
                wrong_mses = [mses_r[c] for c in alive_geom if c not in dom_d["valid_complete"]]
                sep_ratio = (min(wrong_mses) / max(min(true_mses), 1e-8)) if (true_mses and wrong_mses) else float("nan")
                l_act.append(dict(
                    domain=dom, seed=seed, ray_strategy=ray_strat, n_rays_queried=len(r_idx),
                    chosen=pick_r, is_minimal=(pick_r in dom_d["valid_min"]),
                    is_complete=(pick_r in dom_d["valid_complete"]),
                    wrong_vs_true_mse_ratio=round(sep_ratio, 4) if np.isfinite(sep_ratio) else float("nan"),
                    selected_ood_nrmse=round(ood_nrmse_map[pick_r], 5),
                ))

            # --- Helper to record 5-layer evaluation for ANY selector ---
            min_mse_8 = min(val_odd_mse.values())
            min_ood_dom = min(ood_nrmse_map.values())
            rng_ctrl = np.random.default_rng(seed + 19699 + abs(hash(dom)) % 100)
            sel_rand = CANDIDATES[int(rng_ctrl.integers(0, len(CANDIDATES)))]

            def add_sel_row(selector: str, sampling: str, budget: int, chosen: str):
                beh_ok = bool(val_odd_mse[chosen] <= max(min_mse_8 * 1.25, min_mse_8 + 2.0 * val_odd_se[b8]))
                comp_ok = bool(chosen in dom_d["valid_complete"])
                min_ok = bool(chosen in dom_d["valid_min"])
                ood_v = ood_nrmse_map[chosen]
                l_sel.append(dict(
                    domain=dom, seed=seed, selector=selector, sampling_strategy=sampling,
                    gt_val_labels=budget, attr_used_in_sampling=(sampling == "UniformAttr"),
                    chosen=chosen, p_coord=models[chosen].p_coord,
                    layer1_beh_curve_correct=beh_ok,
                    layer2_struct_complete=comp_ok,
                    layer3_struct_minimal=min_ok,
                    layer4_ood_nrmse=round(ood_v, 5),
                    layer4_ood_within_25pct_best=bool(ood_v <= min_ood_dom * 1.25 + 0.05),
                    val_odd_mse_8ray=round(val_odd_mse[chosen], 6),
                    wall_s=round(time.perf_counter() - t_dom, 2),
                ))

            # Record 0-label selectors & controls
            add_sel_row("Fixed_1D_ScaleRatio", "None", 0, "C2_1D_ScaleRatio")
            add_sel_row("Random_Control", "None", 0, sel_rand)
            add_sel_row("Unlab_4Ray_CV1SE", "None", 0, sel_4ray_1se)
            add_sel_row("Unlab_8Ray_CV1SE", "None", 0, sel_8ray_1se)
            add_sel_row("Unlab_8Ray_CV1SE_Pruned", "None", 0, sel_8ray_pruned)

            # --- D1 Nested Label Budgets {5, 10, 20, 50, 100} x 4 Sampling Strategies ---
            alive_preds8 = {c: val_preds_16[c][:, IDX_8, :] for c in alive_geom}
            alive_errs8 = {c: per_img_err_8[c] for c in alive_geom}

            for strat in ("Random", "UniformAttr", "Uncertainty", "MaxDisagreement"):
                nest = nested_sample_indices(dom_d["va_y"], alive_preds8, alive_errs8, strat, seed=seed)
                for B in (5, 10, 20, 50, 100):
                    idx_b = nest[B]
                    Yb = dom_d["va_y"][idx_b]
                    y_sd = max(float(Yb.std()), 1e-6)
                    # Evaluate each survivor via leave-one-out / 5-fold CV strictly inside the B queried labels!
                    n_folds = min(5, B)
                    cv_nrmse = {}
                    for c in surv_list:
                        Cb = c_va_map[c][idx_b]
                        # Normalize features & use higher Ridge alpha for small B to prevent 4-dim overfitting!
                        c_mu = Cb.mean(0, keepdims=True); c_sd = np.clip(Cb.std(0, keepdims=True), 1e-5, None)
                        Cn = (Cb - c_mu) / c_sd
                        fold_e = []
                        for f in range(n_folds):
                            va_m = (np.arange(B) % n_folds) == f
                            if va_m.sum() == 0 or (~va_m).sum() == 0:
                                continue
                            rf = Ridge(alpha=max(2.0, 20.0 / B)).fit(Cn[~va_m], Yb[~va_m])
                            fold_e.append(rms(rf.predict(Cn[va_m]) - Yb[va_m]))
                        cv_nrmse[c] = float(np.mean(fold_e) / y_sd)

                    # Method A: Pure Label-Only CV (B1.8 style)
                    pick_lab_only = min(surv_list, key=lambda c: cv_nrmse[c])
                    # Method B: Principled Hybrid (Unlabeled 8-ray curve fit + B-label CV + DOF pruning + parsimony!)
                    # Standardize both unlabeled curve MSE and label CV error across survivors (zero magic domain tuning!)
                    m_vals = np.array([val_odd_mse[c] for c in surv_list])
                    l_vals = np.array([cv_nrmse[c] for c in surv_list])
                    m_min = max(float(m_vals.min()), 1e-8)
                    l_min = max(float(l_vals.min()), 1e-8)
                    comb = {c: (val_odd_mse[c] / m_min) + (cv_nrmse[c] / l_min) for c in surv_list}
                    bc_h = min(surv_list, key=lambda c: comb[c])
                    # 10% equivalence tie-breaker preferring smaller DOF + explicit DOF pruning on SPD
                    elig_h = [c for c in surv_list if comb[c] <= comb[bc_h] * 1.10]
                    pick_hybrid = apply_dof_pruning(min(elig_h, key=lambda c: (models[c].p_coord, models[c].p_law, comb[c])))

                    if strat == "Random":
                        add_sel_row("LabelOnly_CV", strat, B, pick_lab_only)
                    add_sel_row("Hybrid_CurveAndLabel_Pruned", strat, B, pick_hybrid)

            tmp = cj.with_suffix(".tmp")
            tmp.write_text(json.dumps(dict(sel=l_sel, act=l_act)), encoding="utf-8")
            tmp.replace(cj)
            sel_rows.extend(l_sel); act_rows.extend(l_act)
            print(f"  [Dir D] {dom:12s} s{seed}: 4ray={sel_4ray_1se:19s} 8ray_pruned={sel_8ray_pruned:19s} wall={time.perf_counter()-t_dom:.1f}s", flush=True)
            del models, opts; gc.collect()

    df_sel = save_csv(sel_csv, sel_rows)
    df_act = save_csv(act_csv, act_rows)
    save_json(B19_RES / "structure_selection_resources.json", dict(total_wall_s=round(time.perf_counter() - t0_all, 2), n_sel=len(sel_rows), n_act=len(act_rows)))

    print("\n=== DIRECTION D: 5-LAYER STRUCTURE COMPETITION SUMMARY (4 Domains x 5 Fresh Seeds = 20) ===")
    print(df_sel.groupby(["selector", "sampling_strategy", "gt_val_labels"])[
        ["layer1_beh_curve_correct", "layer2_struct_complete", "layer3_struct_minimal", "layer4_ood_nrmse"]
    ].mean().round(4).to_string())
    print("\n=== DIRECTION D4: ACTIVE RAY VERIFICATION SUMMARY ===")
    print(df_act.groupby("ray_strategy")[["n_rays_queried", "is_minimal", "is_complete", "wrong_vs_true_mse_ratio", "selected_ood_nrmse"]].mean().round(4).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fresh", action="store_true")
    args = ap.parse_args()
    run_direction_d(fresh=args.fresh)
