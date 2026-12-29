"""Formal Direction F3: Multidimensional Mathematical Structure Transfer (L2 Axis Ellipses, L3 Rotated Ellipses, L4 Pos+Rot+Illum, L5 Solid Rectangles).

Tests whether B1.8 minimal native linear readout heads (H1/H2) + Quotient factorization improve multidimensional OOD transfer
compared to historical 2-layer tanh heads (H0) and DirectStruct, while faithfully reporting strong analytical baselines
(ImageMoments_2nd for ellipses, exact RectMoments_3Cov for rectangles) and our Theorem 7 separable rectangle structure.

Produces:
  - B18/results/multidimensional.csv
  - B18/results/multidim_resources.json
  - B18/weights/md_*.pt
"""
from __future__ import annotations

import argparse
import gc
import math
import time

import numpy as np
import torch
from sklearn.linear_model import Ridge
from torch import nn
from torch.nn.functional import softplus

from B16.common import ARCH, B16_DATA, OOD, SPARSE, load_cp, probe, read_json, rms, save_csv, save_json, sha, solve_gn_log
from B16.ellipses import eval_2d
from B17.common import B17_DATA, SC64, affine_quotient_view, image_moments_2nd_ellipse, lr_cos
from B17.dir_e import Ell3SPDModel, RAY_U, eval_spd_Q, solve_gn_spd_3d
from B18.common import B18_DATA, B18_DIR, B18_RES, B18_W, SEEDS3_FRESH, SEEDS5_FRESH, atomic_torch_save
from models.factory import build_encoder
from scripts.final_vit_holdout import locations


# ---------------------------------------------------------------------------
# Analytical Rectangle Moments Baseline (3 * Cov = R diag(hx^2, hy^2) R^T)
# ---------------------------------------------------------------------------

def image_moments_rect(images_uint8: np.ndarray) -> dict[str, np.ndarray]:
    """Exact 2nd-order central moments for uniform solid rectangles: Var(u) = h^2 / 3 -> 3 * Cov."""
    mom = image_moments_2nd_ellipse(images_uint8, border_mode="plane")
    scale = math.sqrt(3.0 / 4.0)
    return dict(
        r_major=mom["r_major"] * scale,
        r_minor=mom["r_minor"] * scale,
        theta=mom["theta"],
    )


# ---------------------------------------------------------------------------
# Native Linear-Head Multidimensional Models (L2, L3/L4, L5 Separable Rect)
# ---------------------------------------------------------------------------

class NativeEll2Model(nn.Module):
    def __init__(self, arch: str, seed: int, head_kind: str = "H2_LogLin", use_quotient: bool = False):
        super().__init__()
        cfg = read_json(locations(arch, OOD, "D01", 42)[0] / "config.json")
        torch.manual_seed(seed + 18600)
        self.enc = build_encoder(cfg)
        self.bn = nn.BatchNorm1d(128, affine=False, momentum=0.01)
        self.head_kind = head_kind
        self.use_quotient = use_quotient
        if head_kind == "H0_Tanh":
            self.h = nn.Sequential(nn.Linear(128, 32), nn.Tanh(), nn.Linear(32, 2))
        else:
            self.h = nn.Linear(128, 2)
            nn.init.zeros_(self.h.weight)
            nn.init.constant_(self.h.bias, math.log(12.0) if head_kind == "H2_LogLin" else 12.0)
        self.F = nn.Sequential(nn.Linear(1, 16), nn.Tanh(), nn.Linear(16, 1))

    def encode(self, x: torch.Tensor):
        if self.use_quotient:
            x, _ = affine_quotient_view(x, detrend_linear=True)
        z = self.enc(x)
        return z, self.bn(z)

    def predict_axes(self, zb: torch.Tensor) -> torch.Tensor:
        u = self.h(zb)
        if self.head_kind == "H0_Tanh":
            return 8.0 * softplus(1.0 + u) + 1e-4
        if self.head_kind == "H2_LogLin":
            return torch.exp(u.clamp(-3.5, 5.0))
        return u  # H1_RawLin

    def law_1d(self, a_col: torch.Tensor, sc: torch.Tensor, mv: float, sv: float) -> torch.Tensor:
        return self.F((sc[None, :] / a_col.clamp(min=0.5, max=120.0)).unsqueeze(-1)).squeeze(-1) * sv + mv


class NativeEll3SPDModel(nn.Module):
    def __init__(self, arch: str, seed: int, head_kind: str = "H2_LinSPD", use_quotient: bool = False):
        super().__init__()
        cfg = read_json(locations(arch, OOD, "D01", 42)[0] / "config.json")
        torch.manual_seed(seed + 18650)
        self.enc = build_encoder(cfg)
        self.bn = nn.BatchNorm1d(128, affine=False, momentum=0.01)
        self.head_kind = head_kind
        self.use_quotient = use_quotient
        if head_kind == "H0_Tanh":
            self.h = nn.Sequential(nn.Linear(128, 32), nn.Tanh(), nn.Linear(32, 3))
        else:
            self.h = nn.Linear(128, 3)
            nn.init.zeros_(self.h.weight)
            nn.init.zeros_(self.h.bias)
        self.F = nn.Sequential(nn.Linear(1, 16), nn.Tanh(), nn.Linear(16, 1))

    def encode(self, x: torch.Tensor):
        if self.use_quotient:
            x, _ = affine_quotient_view(x, detrend_linear=True)
        z = self.enc(x)
        return z, self.bn(z)

    def raw_params(self, zb: torch.Tensor) -> torch.Tensor:
        raw = self.h(zb)
        u11 = (-2.485 + 0.6 * raw[:, 0]).clamp(-4.5, -0.5)
        l21 = (0.08 * raw[:, 1]).clamp(-0.5, 0.5)
        u22 = (-2.485 + 0.6 * raw[:, 2]).clamp(-4.5, -0.5)
        return torch.stack([u11, l21, u22], dim=1)

    def predict_4ray(self, p: torch.Tensor, lags: torch.Tensor, mv: float, sv: float) -> torch.Tensor:
        inv_a = Ell3SPDModel.params_to_ray_inv_scales(p)
        t = lags[None, :, :] * inv_a[:, :, None]
        return self.F(t.unsqueeze(-1)).squeeze(-1) * sv + mv


class NativeRectSeparableModel(nn.Module):
    """Theorem 7 Exact Separable Rotated Rectangle Structure:
       C(s * u_k) = F_phi(|e1.u_k| * s / hx) * F_phi(|e2.u_k| * s / hy) with single 49-param 1D template F_phi."""

    def __init__(self, arch: str, seed: int, head_kind: str = "H2_LinRect", use_quotient: bool = False):
        super().__init__()
        cfg = read_json(locations(arch, OOD, "D01", 42)[0] / "config.json")
        torch.manual_seed(seed + 18680)
        self.enc = build_encoder(cfg)
        self.bn = nn.BatchNorm1d(128, affine=False, momentum=0.01)
        self.use_quotient = use_quotient
        if head_kind == "H0_Tanh":
            self.h = nn.Sequential(nn.Linear(128, 32), nn.Tanh(), nn.Linear(32, 4))
        else:
            self.h = nn.Linear(128, 4)
            nn.init.zeros_(self.h.weight)
            nn.init.constant_(self.h.bias, 0.0)
        self.F = nn.Sequential(nn.Linear(1, 16), nn.Tanh(), nn.Linear(16, 1))

    def encode(self, x: torch.Tensor):
        if self.use_quotient:
            x, _ = affine_quotient_view(x, detrend_linear=True)
        z = self.enc(x)
        return z, self.bn(z)

    def predict_geom(self, zb: torch.Tensor):
        raw = self.h(zb)
        hx = torch.exp((math.log(12.0) + 0.5 * raw[:, 0:1]).clamp(0.5, 4.5))
        hy = torch.exp((math.log(12.0) + 0.5 * raw[:, 1:2]).clamp(0.5, 4.5))
        ang = 0.5 * torch.atan2(raw[:, 3], raw[:, 2] + 1e-6)  # (-pi/2, pi/2]
        return hx, hy, ang

    def predict_4ray(self, hx: torch.Tensor, hy: torch.Tensor, ang: torch.Tensor, lags: torch.Tensor) -> torch.Tensor:
        ct, st = torch.cos(ang)[:, None], torch.sin(ang)[:, None]
        ux, uy = RAY_U[None, :, 0], RAY_U[None, :, 1]
        p1 = torch.abs(ct * ux + st * uy)
        p2 = torch.abs(-st * ux + ct * uy)
        t1 = lags[None, :, :] * (p1 / hx)[:, :, None]
        t2 = lags[None, :, :] * (p2 / hy)[:, :, None]
        f1 = torch.sigmoid(self.F(t1.unsqueeze(-1)).squeeze(-1) * 3.0)
        f2 = torch.sigmoid(self.F(t2.unsqueeze(-1)).squeeze(-1) * 3.0)
        return f1 * f2


# ---------------------------------------------------------------------------
# Training & Evaluation Workers
# ---------------------------------------------------------------------------

def train_l2_job(args: tuple[str, int, str, int, int, bool]) -> dict:
    arch, seed, method, steps, threads, fresh = args
    torch.set_num_threads(threads)
    dest = B18_W / f"md_l2_{arch}_{seed}_{method}.{steps}.pt"
    if dest.exists() and not fresh:
        return dict(job=dest.stem, seconds=float(load_cp(dest)["seconds"]), skipped=True)

    t0 = time.perf_counter()
    tr_x = np.load(B16_DATA / "ell_train.npy")
    tr_cx = np.load(B16_DATA / "ell_train_cx.npy").astype(np.float32)
    tr_cy = np.load(B16_DATA / "ell_train_cy.npy").astype(np.float32)
    sc_x = np.load(B17_DATA / "ell2_sc_mid.npy")
    sc_cx = np.load(B17_DATA / "ell2_sc_mid_cx.npy").astype(np.float32)
    sc_cy = np.load(B17_DATA / "ell2_sc_mid_cy.npy").astype(np.float32)
    pooled = np.concatenate([tr_cx[:, SPARSE], tr_cy[:, SPARSE]], 0)
    mv, sv = float(pooled.mean()), float(max(pooled.std(), 1e-6))

    hkind = "H0_Tanh" if "H0" in method else ("H1_RawLin" if "H1" in method else "H2_LogLin")
    use_q = "Quot" in method
    use_sc = "SC" in method
    mod = NativeEll2Model(arch, seed, head_kind=hkind, use_quotient=use_q)
    opt = torch.optim.AdamW([
        {"params": list(mod.h.parameters()) + list(mod.F.parameters()), "lr": 4e-3},
        {"params": list(mod.enc.parameters()), "lr": 3e-4},
    ], weight_decay=1e-4)
    gen = torch.Generator().manual_seed(seed + 18610)
    law = lambda a_c, sc: mod.law_1d(a_c, sc, mv, sv)
    n_tr, n_sc = len(tr_x), len(sc_x)
    res_p = dest.with_suffix(".resume.pt")
    s0, prev_w = 0, 0.0
    if (not fresh) and res_p.exists():
        rcp = torch.load(res_p, map_location="cpu", weights_only=False)
        mod.load_state_dict(rcp["state"]); opt.load_state_dict(rcp["opt"]); gen.set_state(rcp["rng"])
        s0 = int(rcp["step"]); prev_w = float(rcp["wall_s"])
    ckpt_every = 40 if arch == "vit" else 160

    for step in range(s0 + 1, steps + 1):
        fac = lr_cos(step, steps, warmup=40)
        opt.param_groups[0]["lr"] = 4e-3 * fac
        opt.param_groups[1]["lr"] = 3e-4 * fac
        it = torch.randint(n_tr, (16,), generator=gen).numpy()
        is_ = torch.randint(n_sc, (16,), generator=gen).numpy()
        xb = torch.from_numpy(np.concatenate([tr_x[it], sc_x[is_]], 0)[:, None]).float() / 255.0
        ycx = torch.from_numpy(np.concatenate([tr_cx[it], sc_cx[is_]], 0))
        ycy = torch.from_numpy(np.concatenate([tr_cy[it], sc_cy[is_]], 0))

        mod.train()
        _, zb = mod.encode(xb)
        a_raw = mod.predict_axes(zb)
        a_safe = a_raw.clamp(min=0.5, max=120.0)
        if (not use_sc) or step <= steps // 3:
            # First third always warms up shared 49-param F_phi cleanly from scratch!
            px = law(a_safe[:, 0:1], SC64); py = law(a_safe[:, 1:2], SC64)
            loss = 0.5 * (((px - ycx) / sv).square().mean() + ((py - ycy) / sv).square().mean())
            loss = loss + 0.5 * torch.relu(0.5 - a_raw).square().mean()
            loss = loss + 0.05 * (a_safe[:16].log().mean() - math.log(12.0)).square()
        else:
            # Self-corrected minimal native loss + ongoing anchored F refinement
            with torch.no_grad():
                ax_s, rx_s, _ = solve_gn_log(law, a_safe[:, 0:1], ycx, SC64, steps=5)
                ay_s, ry_s, _ = solve_gn_log(law, a_safe[:, 1:2], ycy, SC64, steps=5)
                w = ((rx_s < 0.004) & (ry_s < 0.004)).float()
                if w.sum() < 1:
                    w = torch.ones_like(w)
                a_st = torch.cat([ax_s, ay_s], dim=1)
                shift = math.log(12.0) - a_st[:16].log().mean()
                a_anc = (a_st.log() + shift).exp()
            px = law(a_anc[:, 0:1], SC64); py = law(a_anc[:, 1:2], SC64)
            loss_f = 0.5 * (((px - ycx) / sv).square().mean() + ((py - ycy) / sv).square().mean())
            if hkind == "H1_RawLin":
                loss_eh = (w[:, None] * (a_raw - a_st).square()).sum() / (2.0 * w.sum())
            else:
                loss_eh = (w[:, None] * (a_safe.log() - a_st.log()).square()).sum() / (2.0 * w.sum())
            loss = loss_eh + 0.5 * loss_f

        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(mod.parameters(), 1.0); opt.step()
        if step % ckpt_every == 0 and step < steps:
            atomic_torch_save(dict(state=mod.state_dict(), opt=opt.state_dict(), rng=gen.get_state(),
                                   step=step, wall_s=prev_w + (time.perf_counter() - t0)), res_p)

    sec = prev_w + (time.perf_counter() - t0)
    if res_p.exists(): res_p.unlink()
    proto = sha(B18_DIR / "protocol.md") if (B18_DIR / "protocol.md").exists() else "pre"
    atomic_torch_save(dict(state=mod.state_dict(), mean=[mv], sd=[sv], seconds=sec, protocol=proto), dest)
    print(f"  [MD-L2] {dest.stem} t={sec:.1f}s", flush=True)
    del mod, opt; gc.collect()
    return dict(job=dest.stem, seconds=sec, skipped=False)


def train_l3_rect_job(args: tuple[str, str, int, str, int, int, bool]) -> dict:
    domain, arch, seed, method, steps, threads, fresh = args
    torch.set_num_threads(threads)
    dest = B18_W / f"md_{domain}_{arch}_{seed}_{method}.{steps}.pt"
    if dest.exists() and not fresh:
        return dict(job=dest.stem, seconds=float(load_cp(dest)["seconds"]), skipped=True)

    t0 = time.perf_counter()
    lags = torch.tensor(np.load(B17_DATA / "four_ray_lags.npy"), dtype=torch.float32)
    if domain == "ell3":
        tr_x = np.load(B17_DATA / "ell3_train.npy")
        tr_4 = np.load(B17_DATA / "ell3_train_4ray.npy")
        sc_x = np.load(B17_DATA / "ell3_sc_pool.npy")
        sc_4 = np.load(B17_DATA / "ell3_sc_pool_4ray.npy")
    else:
        tr_x = np.load(B18_DATA / "b18_rect_rot_train.npy")
        tr_4 = np.load(B18_DATA / "b18_rect_rot_train_4ray.npy")
        sc_x, sc_4 = tr_x, tr_4
    mv, sv = float(tr_4.mean()), float(max(tr_4.std(), 1e-6))

    is_rect_sep = "RectSep" in method
    hkind = "H0_Tanh" if "H0" in method else ("H2_LinRect" if is_rect_sep else "H2_LinSPD")
    use_q = "Quot" in method
    if is_rect_sep:
        mod = NativeRectSeparableModel(arch, seed, head_kind=hkind, use_quotient=use_q)
    else:
        mod = NativeEll3SPDModel(arch, seed, head_kind=hkind, use_quotient=use_q)

    opt = torch.optim.AdamW([
        {"params": list(mod.h.parameters()) + list(mod.F.parameters()), "lr": 4e-3},
        {"params": list(mod.enc.parameters()), "lr": 3e-4},
    ], weight_decay=1e-4)
    gen = torch.Generator().manual_seed(seed + 18660)
    n_tr, n_sc = len(tr_x), len(sc_x)
    res_p = dest.with_suffix(".resume.pt")
    s0, prev_w = 0, 0.0
    if (not fresh) and res_p.exists():
        rcp = torch.load(res_p, map_location="cpu", weights_only=False)
        mod.load_state_dict(rcp["state"]); opt.load_state_dict(rcp["opt"]); gen.set_state(rcp["rng"])
        s0 = int(rcp["step"]); prev_w = float(rcp["wall_s"])
    ckpt_every = 40 if arch == "vit" else 160

    for step in range(s0 + 1, steps + 1):
        fac = lr_cos(step, steps, warmup=40)
        opt.param_groups[0]["lr"] = 4e-3 * fac
        opt.param_groups[1]["lr"] = 3e-4 * fac
        if domain == "ell3":
            it = torch.randint(n_tr, (16,), generator=gen).numpy()
            is_ = torch.randint(n_sc, (16,), generator=gen).numpy()
            xb = torch.from_numpy(np.concatenate([tr_x[it], sc_x[is_]], 0)[:, None]).float() / 255.0
            yb = torch.from_numpy(np.concatenate([tr_4[it], sc_4[is_]], 0))
        else:
            ix = torch.randint(n_tr, (32,), generator=gen).numpy()
            xb = torch.from_numpy(tr_x[ix, None]).float() / 255.0
            yb = torch.from_numpy(tr_4[ix])

        mod.train()
        _, zb = mod.encode(xb)
        if is_rect_sep:
            hx, hy, ang = mod.predict_geom(zb)
            pred = mod.predict_4ray(hx, hy, ang, lags)
            loss = ((pred - yb) / sv).square().mean() + 0.03 * ((hx.log().mean() - math.log(12.0)) ** 2 + (hy.log().mean() - math.log(12.0)) ** 2)
        else:
            p0 = mod.raw_params(zb)
            pred = mod.predict_4ray(p0, lags, mv, sv)
            loss = ((pred - yb) / sv).square().mean()
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(mod.parameters(), 1.0); opt.step()
        if step % ckpt_every == 0 and step < steps:
            atomic_torch_save(dict(state=mod.state_dict(), opt=opt.state_dict(), rng=gen.get_state(),
                                   step=step, wall_s=prev_w + (time.perf_counter() - t0)), res_p)

    sec = prev_w + (time.perf_counter() - t0)
    if res_p.exists(): res_p.unlink()
    proto = sha(B18_DIR / "protocol.md") if (B18_DIR / "protocol.md").exists() else "pre"
    atomic_torch_save(dict(state=mod.state_dict(), mean=[mv], sd=[sv], seconds=sec, protocol=proto), dest)
    print(f"  [MD-{domain}] {dest.stem} t={sec:.1f}s", flush=True)
    del mod, opt; gc.collect()
    return dict(job=dest.stem, seconds=sec, skipped=False)


def evaluate_all_multidim(steps_l2: int = 800, steps_l3: int = 800) -> pd.DataFrame:
    torch.set_num_threads(6)
    rows = []

    # --- Level 2 Evaluation (ell2_test_extreme, 5 fresh seeds) ---
    tr_x2 = np.load(B16_DATA / "ell_train.npy")[:2048]
    tr_m2 = np.load(B16_DATA / "ell_train_meta.npy")[:2048, :2]
    te_x2 = np.load(B17_DATA / "ell2_test_extreme.npy")
    te_m2 = np.load(B17_DATA / "ell2_test_extreme_meta.npy")[:, :2]
    te_cx2 = np.load(B17_DATA / "ell2_test_extreme_cx.npy")
    te_cy2 = np.load(B17_DATA / "ell2_test_extreme_cy.npy")
    with np.load(B17_DATA / "ell2_test_extreme_pairs.npz") as z:
        q2, c2 = z["quad"], z["cand"]

    # Analytical baseline on L2
    mom2 = image_moments_2nd_ellipse(te_x2, border_mode="plane")
    # Convert r_major/r_minor/theta back to (rx, ry) for axis-aligned ellipses using S diagonal!
    rx_m2 = np.sqrt(np.clip(mom2["S"][:, 0, 0], 1e-4, None))
    ry_m2 = np.sqrt(np.clip(mom2["S"][:, 1, 1], 1e-4, None))
    mom_tr2 = image_moments_2nd_ellipse(tr_x2[:512], border_mode="plane")
    rx_tr2 = np.sqrt(np.clip(mom_tr2["S"][:, 0, 0], 1e-4, None))
    ry_tr2 = np.sqrt(np.clip(mom_tr2["S"][:, 1, 1], 1e-4, None))
    ev_m2 = eval_2d(np.stack([rx_tr2, ry_tr2], 1), tr_m2[:512], np.stack([rx_m2, ry_m2], 1), te_m2, q2, c2)
    rows.append(dict(level="L2_AxisEllipse_ExtremeOOD", arch="analytical", seed=0, method="ImageMoments_2nd", mode="analytical",
                     rmse_2d=ev_m2["rmse_2d"], ar_log_rmse=ev_m2["ar_log_rmse"], mrr=ev_m2["mrr"], angle_deg_mae=float("nan"), curve_resid=float("nan"), illegal_rate=0.0))

    for arch in ARCH:
        for seed in SEEDS5_FRESH:
            for method in ("Ell2_H0_DirectStruct", "Ell2_H2Lin_DirectStruct", "Ell2_H1Lin_SC", "Ell2_Quot_H2Lin"):
                cp = load_cp(B18_W / f"md_l2_{arch}_{seed}_{method}.{steps_l2}.pt")
                hkind = "H0_Tanh" if "H0" in method else ("H1_RawLin" if "H1" in method else "H2_LogLin")
                mod = NativeEll2Model(arch, seed, head_kind=hkind, use_quotient=("Quot" in method))
                mod.load_state_dict(cp["state"]); mod.eval()
                with torch.no_grad():
                    def fwd2(im):
                        outs = []
                        for i in range(0, len(im), 128):
                            _, zb = mod.encode(torch.from_numpy(im[i : i + 128, None]).float() / 255.0)
                            outs.append(mod.predict_axes(zb).numpy())
                        return np.concatenate(outs, 0)
                    a_tr = fwd2(tr_x2); a_te = fwd2(te_x2)
                ill = float((a_te <= 0).any(axis=1).mean())
                ev = eval_2d(a_tr, tr_m2, a_te, te_m2, q2, c2)
                rows.append(dict(level="L2_AxisEllipse_ExtremeOOD", arch=arch, seed=seed, method=method, mode="pure_forward",
                                 rmse_2d=ev["rmse_2d"], ar_log_rmse=ev["ar_log_rmse"], mrr=ev["mrr"], angle_deg_mae=float("nan"),
                                 curve_resid=float("nan"), illegal_rate=ill, train_s=float(cp["seconds"])))

    # --- Level 3 & Level 4 Evaluation (ell3_test_unseen_angle, ell4_test_pos_rot, 3 fresh seeds) ---
    lags = torch.tensor(np.load(B17_DATA / "four_ray_lags.npy"), dtype=torch.float32)
    tr_x3 = np.load(B17_DATA / "ell3_train.npy")[:1024]
    tr_m3 = np.load(B17_DATA / "ell3_train_meta.npy")[:1024]
    for tname, lvl in [("ell3_test_unseen_angle", "L3_RotEllipse_UnseenAngle"), ("ell4_test_pos_rot", "L4_Composite_PosRotIllum")]:
        te_x3 = np.load(B17_DATA / f"{tname}.npy")
        te_m3 = np.load(B17_DATA / f"{tname}_meta.npy")
        te_4 = np.load(B17_DATA / f"{tname}_4ray.npy")
        # Analytical baseline
        mom_t = image_moments_2nd_ellipse(te_x3, border_mode="plane")
        e2d = np.sqrt((mom_t["r_major"] - te_m3[:, 0]) ** 2 + (mom_t["r_minor"] - te_m3[:, 1]) ** 2)
        ar_e = rms(np.log(np.clip(mom_t["r_major"], 0.2, None) / np.clip(mom_t["r_minor"], 0.2, None)) - te_m3[:, 3])
        dth = np.abs(mom_t["theta"] - te_m3[:, 2]) % math.pi
        dth = np.minimum(dth, math.pi - dth) * (180.0 / math.pi)
        rows.append(dict(level=lvl, arch="analytical", seed=0, method="ImageMoments_2nd", mode="analytical",
                         rmse_2d=rms(e2d), ar_log_rmse=ar_e, mrr=float("nan"), angle_deg_mae=float(dth[te_m3[:, 3] >= 0.25].mean()),
                         curve_resid=float("nan"), illegal_rate=0.0))

        for arch in ARCH:
            for seed in SEEDS3_FRESH:
                for method in ("Ell3_H0_DirectStruct", "Ell3_H2Lin_DirectStruct", "Ell3_Quot_H2Lin"):
                    cp = load_cp(B18_W / f"md_ell3_{arch}_{seed}_{method}.{steps_l3}.pt")
                    mv, sv = float(cp["mean"][0]), float(cp["sd"][0])
                    mod = NativeEll3SPDModel(arch, seed, head_kind=("H0_Tanh" if "H0" in method else "H2_LinSPD"), use_quotient=("Quot" in method))
                    mod.load_state_dict(cp["state"]); mod.eval()
                    with torch.no_grad():
                        def fwd3(im):
                            outs = []
                            for i in range(0, len(im), 128):
                                _, zb = mod.encode(torch.from_numpy(im[i : i + 128, None]).float() / 255.0)
                                outs.append(mod.raw_params(zb))
                            return torch.cat(outs, 0)
                        p_tr = fwd3(tr_x3); p_te = fwd3(te_x3)
                        cres = float((mod.predict_4ray(p_te, lags, mv, sv) - torch.from_numpy(te_4)).square().mean())
                    ev = eval_spd_Q(Ell3SPDModel.params_to_Q_np(p_tr.numpy()), tr_m3, Ell3SPDModel.params_to_Q_np(p_te.numpy()), te_m3)
                    rows.append(dict(level=lvl, arch=arch, seed=seed, method=method, mode="pure_forward",
                                     rmse_2d=ev["rmse_2d"], ar_log_rmse=ev["ar_log_rmse"], mrr=float("nan"),
                                     angle_deg_mae=ev["angle_deg_mae"], curve_resid=cres, illegal_rate=0.0, train_s=float(cp["seconds"])))

    # --- Level 5 Solid Rectangles (b18_rect_test unseen [45, 90) deg, 3 fresh seeds) ---
    tr_xr = np.load(B18_DATA / "b18_rect_rot_train.npy")[:1024]
    tr_mr = np.load(B18_DATA / "b18_rect_rot_train_meta.npy")[:1024]  # [hx, hy, th, log_ar, r_maj, r_min]
    te_xr = np.load(B18_DATA / "b18_rect_test.npy")
    te_mr = np.load(B18_DATA / "b18_rect_test_meta.npy")
    te_4r = np.load(B18_DATA / "b18_rect_test_4ray.npy")

    # Analytical baselines on Rectangles: (1) mismatched Ellipse 2nd moments vs (2) exact Rectangle 3*Cov moments!
    for m_label, m_fn in [("ImageMoments_Ellipse_4Cov", lambda x: image_moments_2nd_ellipse(x, "plane")),
                          ("RectMoments_Exact_3Cov", image_moments_rect)]:
        mm = m_fn(te_xr)
        e2d = np.sqrt((mm["r_major"] - te_mr[:, 4]) ** 2 + (mm["r_minor"] - te_mr[:, 5]) ** 2)
        ar_e = rms(np.log(np.clip(mm["r_major"], 0.2, None) / np.clip(mm["r_minor"], 0.2, None)) - te_mr[:, 3])
        dth = np.abs(mm["theta"] - te_mr[:, 2]) % math.pi
        dth = np.minimum(dth, math.pi - dth) * (180.0 / math.pi)
        rows.append(dict(level="L5_SolidRectangles_UnseenAngle", arch="analytical", seed=0, method=m_label, mode="analytical",
                         rmse_2d=rms(e2d), ar_log_rmse=ar_e, mrr=float("nan"), angle_deg_mae=float(dth[te_mr[:, 3] >= 0.25].mean()),
                         curve_resid=float("nan"), illegal_rate=0.0))

    for arch in ARCH:
        for seed in SEEDS3_FRESH:
            # Compare mismatched SPD ellipse template vs exact Theorem 7 Separable Rectangle template!
            for method in ("Rect_Mismatch_SPD", "Rect_Exact_RectSep_H2Lin"):
                cp = load_cp(B18_W / f"md_rect_{arch}_{seed}_{method}.{steps_l3}.pt")
                mv, sv = float(cp["mean"][0]), float(cp["sd"][0])
                if "RectSep" in method:
                    mod = NativeRectSeparableModel(arch, seed, head_kind="H2_LinRect", use_quotient=False)
                    mod.load_state_dict(cp["state"]); mod.eval()
                    with torch.no_grad():
                        def fwdr(im):
                            hxs, hys, angs = [], [], []
                            for i in range(0, len(im), 128):
                                _, zb = mod.encode(torch.from_numpy(im[i : i + 128, None]).float() / 255.0)
                                hx, hy, ang = mod.predict_geom(zb)
                                hxs.append(hx.numpy()); hys.append(hy.numpy()); angs.append(ang.numpy())
                            return np.concatenate(hxs, 0).ravel(), np.concatenate(hys, 0).ravel(), np.concatenate(angs, 0)
                        hx_tr, hy_tr, _ = fwdr(tr_xr)
                        hx_te, hy_te, ang_te = fwdr(te_xr)
                        cres = float((mod.predict_4ray(torch.tensor(hx_te[:, None]), torch.tensor(hy_te[:, None]), torch.tensor(ang_te), lags) - torch.from_numpy(te_4r)).square().mean())
                    # Single scalar gauge calibration strictly on rect train
                    rmaj_tr = np.maximum(hx_tr, hy_tr); rmin_tr = np.minimum(hx_tr, hy_tr)
                    k_sc = float(np.median(np.concatenate([tr_mr[:, 4] / np.clip(rmaj_tr, 0.2, None), tr_mr[:, 5] / np.clip(rmin_tr, 0.2, None)])))
                    rmaj_te = np.maximum(hx_te, hy_te) * k_sc; rmin_te = np.minimum(hx_te, hy_te) * k_sc
                    # Major axis angle: if hx >= hy, angle is ang_te % pi; else (ang_te + pi/2) % pi
                    th_pred = np.where(hx_te >= hy_te, ang_te % math.pi, (ang_te + math.pi / 2.0) % math.pi)
                    e2d = np.sqrt((rmaj_te - te_mr[:, 4]) ** 2 + (rmin_te - te_mr[:, 5]) ** 2)
                    ar_e = rms(np.log(np.clip(rmaj_te, 0.2, None) / np.clip(rmin_te, 0.2, None)) - te_mr[:, 3])
                    dth = np.abs(th_pred - te_mr[:, 2]) % math.pi
                    dth = np.minimum(dth, math.pi - dth) * (180.0 / math.pi)
                    rows.append(dict(level="L5_SolidRectangles_UnseenAngle", arch=arch, seed=seed, method=method, mode="pure_forward",
                                     rmse_2d=rms(e2d), ar_log_rmse=ar_e, mrr=float("nan"), angle_deg_mae=float(dth[te_mr[:, 3] >= 0.25].mean()),
                                     curve_resid=cres, illegal_rate=0.0, train_s=float(cp["seconds"])))
                else:
                    mod = NativeEll3SPDModel(arch, seed, head_kind="H2_LinSPD", use_quotient=False)
                    mod.load_state_dict(cp["state"]); mod.eval()
                    with torch.no_grad():
                        def fwds(im):
                            outs = []
                            for i in range(0, len(im), 128):
                                _, zb = mod.encode(torch.from_numpy(im[i : i + 128, None]).float() / 255.0)
                                outs.append(mod.raw_params(zb))
                            return torch.cat(outs, 0)
                        p_tr = fwds(tr_xr); p_te = fwds(te_xr)
                        cres = float((mod.predict_4ray(p_te, lags, mv, sv) - torch.from_numpy(te_4r)).square().mean())
                    # Map rect meta to [r_maj, r_min, th, ar] columns for eval_spd_Q
                    m_tr_fmt = tr_mr[:, [4, 5, 2, 3]]
                    m_te_fmt = te_mr[:, [4, 5, 2, 3]]
                    ev = eval_spd_Q(Ell3SPDModel.params_to_Q_np(p_tr.numpy()), m_tr_fmt, Ell3SPDModel.params_to_Q_np(p_te.numpy()), m_te_fmt)
                    rows.append(dict(level="L5_SolidRectangles_UnseenAngle", arch=arch, seed=seed, method=method, mode="pure_forward",
                                     rmse_2d=ev["rmse_2d"], ar_log_rmse=ev["ar_log_rmse"], mrr=float("nan"),
                                     angle_deg_mae=ev["angle_deg_mae"], curve_resid=cres, illegal_rate=0.0, train_s=float(cp["seconds"])))

    df = save_csv(B18_RES / "multidimensional.csv", rows)
    print("\n=== DIRECTION F3: MULTIDIMENSIONAL SUMMARY ===")
    print(df.groupby(["level", "arch", "method"])[["rmse_2d", "ar_log_rmse", "angle_deg_mae", "curve_resid"]].mean().round(4).to_string())
    return df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=450)
    ap.add_argument("--arch", choices=["all", "cnn", "vit"], default="all")
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--fresh", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    t0 = time.perf_counter()

    steps_l2 = args.steps
    steps_l3 = args.steps
    jobs_l2 = [(a, s, m, steps_l2, args.threads, args.fresh)
               for a in ARCH if (args.arch == "all" or a == args.arch)
               for s in SEEDS5_FRESH
               for m in ("Ell2_H0_DirectStruct", "Ell2_H2Lin_DirectStruct", "Ell2_H1Lin_SC", "Ell2_Quot_H2Lin")]
    jobs_l3 = [("ell3", a, s, m, steps_l3, args.threads, args.fresh)
               for a in ARCH if (args.arch == "all" or a == args.arch)
               for s in SEEDS3_FRESH
               for m in ("Ell3_H0_DirectStruct", "Ell3_H2Lin_DirectStruct", "Ell3_Quot_H2Lin")]
    jobs_rect = [("rect", a, s, m, steps_l3, args.threads, args.fresh)
                 for a in ARCH if (args.arch == "all" or a == args.arch)
                 for s in SEEDS3_FRESH
                 for m in ("Rect_Mismatch_SPD", "Rect_Exact_RectSep_H2Lin")]

    res_all = []
    if not args.eval_only:
        for j in jobs_l2:
            res_all.append(train_l2_job(j))
        for j in jobs_l3 + jobs_rect:
            res_all.append(train_l3_rect_job(j))
        save_json(B18_RES / f"multidim_train_{args.arch}_resources.json", dict(total_wall_s=round(time.perf_counter() - t0, 2), n_runs=len(res_all), runs=res_all))

    if args.arch == "all" or args.eval_only:
        evaluate_all_multidim(steps_l2=steps_l2, steps_l3=steps_l3)
    print(f"[Multidim Complete] Total wall time: {(time.perf_counter()-t0)/60:.2f} min.", flush=True)


if __name__ == "__main__":
    main()
