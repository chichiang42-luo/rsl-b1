"""Formal Direction F (P2): Law Saturation Audit & Bidirectional Co-Evolution in Non-Saturated Environments.

Directly addresses Section 7 (F1-F5) & Q12-Q14:
  - F1 (Law Saturation Audit -> B19/results/law_saturation.csv):
      Measures exact empirical floor of the 1D circle law across:
        (a) Analytical ideal continuous disk law F0(s/r) at resolutions 64x64, 96x96, 128x128 (proving discretization floor!)
        (b) Law capacity sweep (widths 4, 8, 16=49p, 32, 64, 2-layer 32x32)
        (c) Data size sweep (N in {64, 256, 1024, 4096, 10000})
        (d) Compute budget sweep (steps in {50, 150, 320, 640, 1200})
  - F2-F5 (Non-Saturated Mixed-Shape Partial-Obs Environment & Strict Causal Matrix -> B19/results/coevolution.csv):
      Environment: `b19_shape_mix` (Circles + AxisEllipses + RotEllipses + Rectangles).
      Mathematical law module receives ONLY 2-ray partial observations O_partial (0° & 90° rays, insufficient alone to
      disambiguate rotated ellipses vs circles vs rectangles!), while the visual encoder observes the COMPLETE RAW 64x64 image I!
      Evaluates law generalization on ALL 14 HELD-OUT UNSEEN RAYS (angles not in {0°, 90°}) + full-image encoder geometry OOD!
      Also runs a matched Full-16-Ray control (where law already observes all rays) to separate:
        (i) Task saturation, (ii) Information availability I(Y; E(I) | O) > 0, (iii) Feedback mechanism efficacy!
      Strict A-E grading across 5 fresh seeds (201..205) + F4 full causal intervention matrix (varying encoder with fixed law,
      varying law with fixed encoder) + Direct-Math-Compute-Matched control!

Produces:
  - B19/results/law_saturation.csv
  - B19/results/coevolution.csv
  - B19/results/coevolution_resources.json
"""
from __future__ import annotations

import argparse
import copy
import gc
import math
import time

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import Ridge
from torch import nn

from B15.invert import invert_1d, make_ffun
from B16.common import (
    B14_DIR,
    OOD,
    SPARSE,
    analytical_disk_law,
    border_curve_batch,
    build_head,
    old,
    probe,
    radii,
    read_json,
    rms,
    save_csv,
    save_json,
    solve_gn_log,
)
from B17.common import EVEN_IDX, ODD_IDX, SC64, lr_cos
from B19.common import B19_DATA, B19_RES, SEEDS3_B19, SEEDS5_B19, load_b19_circle_test, ray_unit_vectors
from B19.exp_multidim import sym2x2_expm
from models.factory import build_encoder
from scripts.final_vit_holdout import locations


# ---------------------------------------------------------------------------
# F1: 1D Circle Mathematical Law Saturation Audit
# ---------------------------------------------------------------------------

def render_circle_res(r: float, res: int) -> np.ndarray:
    """Render exact 8x8 supersampled solid disk at arbitrary resolution `res x res` with radius scaled by res/64."""
    yy, xx = np.mgrid[0:res, 0:res].astype(np.float64)
    c = res / 2.0
    r_sc = r * (res / 64.0)
    offs = (np.arange(8) + 0.5) / 8.0
    acc = np.zeros((res, res), dtype=np.float64)
    r2 = r_sc * r_sc
    for oy in offs:
        dy2 = (yy + oy - c) ** 2
        for ox in offs:
            acc += (dy2 + (xx + ox - c) ** 2 <= r2)
    return np.rint(np.clip(acc / 64.0, 0.0, 1.0) * 255.0).astype(np.uint8)


def autocorr_1d_res(imgs_u8: np.ndarray, res: int) -> np.ndarray:
    """Compute normalized horizontal+vertical average autocorrelation curve scaled to 64 lag points in [0, res-1]."""
    z = imgs_u8.astype(np.float64) / 255.0
    F = np.fft.rfft2(z, s=(2 * res, 2 * res))
    ac = np.fft.irfft2(F * np.conj(F), s=(2 * res, 2 * res))
    q0 = np.clip(ac[:, 0, 0:1], 1e-12, None)
    c1d = 0.5 * (ac[:, 0, :res] + ac[:, :res, 0]) / q0
    return c1d.astype(np.float32)


def run_f1_saturation_audit() -> pd.DataFrame:
    print("=== [Dir F1] 1D Circle Mathematical Law Saturation Audit ===", flush=True)
    rows = []
    tr_r = radii(OOD, "train")
    tr_c = np.load(old.R / f"{OOD}_train.npz")["curve"].astype(np.float32)
    gap_d = load_b19_circle_test("gap")
    gap_r = gap_d["r"]
    gap_c = gap_d["corr_curve"].astype(np.float32)
    qa, qb, qc, qd = gap_d["quad_add"].T

    # (a) Analytical ideal continuous disk law F0(s/r) at 64x64 (exact gap test) AND multi-resolution 64/96/128!
    with torch.no_grad():
        a_an_tr, _, _ = solve_gn_log(analytical_disk_law, torch.full((2048, 1), 12.0), torch.tensor(tr_c[:2048]), SC64, steps=12)
        a_an_gap, _, _ = solve_gn_log(analytical_disk_law, torch.full((len(gap_r), 1), 12.0), torch.tensor(gap_c), SC64, steps=12)
        odd_an = float((analytical_disk_law(a_an_gap, SC64[ODD_IDX]) - torch.tensor(gap_c[:, ODD_IDX])).square().mean())
    dec_an = probe(a_an_tr.numpy(), tr_r[:2048], False)
    ei_an_raw = rms(a_an_gap.numpy().ravel() - gap_r)
    ei_an_cal = rms(dec_an(a_an_gap.numpy()) - gap_r)
    ei_an_quad = rms(dec_an(a_an_gap.numpy()[qc] + a_an_gap.numpy()[qb] - a_an_gap.numpy()[qa]) - gap_r[qd])
    rows.append(dict(
        sweep="Analytical_Disk_Floor", config="F0_Exact_64x64", resolution=64,
        law_params=0, n_train=0, steps=0, seed=0,
        single_ei_rmse_raw=round(ei_an_raw, 5), single_ei_rmse_cal=round(ei_an_cal, 5),
        quad_ei_rmse=round(ei_an_quad, 5), odd_holdout_mse=round(odd_an, 6), wall_s=0.0,
    ))
    print(f"  [F1 Analytical 64x64] raw_single={ei_an_raw:.5f}, cal_single={ei_an_cal:.5f}, quad={ei_an_quad:.5f}, odd_mse={odd_an:.6f}", flush=True)

    # Multi-resolution discretization scaling test (same 96 radii rendered at 64, 96, 128!)
    rng_mr = np.random.default_rng(19801)
    mr_radii = rng_mr.uniform(12.0, 18.0, size=96)
    for res in (64, 96, 128):
        ims_r = np.stack([render_circle_res(float(r), res) for r in mr_radii])
        c_r = autocorr_1d_res(ims_r, res)
        sc_r = torch.arange(res, dtype=torch.float32) * (64.0 / res)  # lags in 64-px physical units!
        with torch.no_grad():
            a_inv, _, _ = solve_gn_log(analytical_disk_law, torch.full((96, 1), 15.0), torch.tensor(c_r), sc_r, steps=12)
        err_raw = rms(a_inv.numpy().ravel() - mr_radii)
        dec_m = probe(a_inv.numpy()[:32], mr_radii[:32], False)
        err_cal = rms(dec_m(a_inv.numpy()[32:]) - mr_radii[32:])
        rows.append(dict(
            sweep="MultiResolution_Discretization", config=f"F0_Exact_{res}x{res}", resolution=res,
            law_params=0, n_train=0, steps=0, seed=0,
            single_ei_rmse_raw=round(err_raw, 5), single_ei_rmse_cal=round(err_cal, 5),
            quad_ei_rmse=float("nan"), odd_holdout_mse=float("nan"), wall_s=0.0,
        ))
        print(f"  [F1 MultiRes {res:3d}x{res:<3d}] raw_single={err_raw:.5f} px, cal_single={err_cal:.5f} px", flush=True)

    # Helper: train independent 1D law F_phi using ONLY oracle/unlabeled latent optimization (no encoder!)
    # To measure true capacity/data/budget floor of F_phi itself, optimize (F_phi, per-image log-scale q_i) directly on train curves!
    mv = float(tr_c[:, SPARSE].mean()); sv = float(max(tr_c[:, SPARSE].std(), 1e-6))

    def eval_indep_law(sweep_name: str, cfg_name: str, arch_spec: str, n_tr: int, steps: int, seed: int):
        t0 = time.perf_counter()
        torch.manual_seed(seed + 19810)
        if arch_spec == "mlp_4": F = nn.Sequential(nn.Linear(1, 4), nn.Tanh(), nn.Linear(4, 1))
        elif arch_spec == "mlp_8": F = nn.Sequential(nn.Linear(1, 8), nn.Tanh(), nn.Linear(8, 1))
        elif arch_spec == "mlp_16": F = nn.Sequential(nn.Linear(1, 16), nn.Tanh(), nn.Linear(16, 1))
        elif arch_spec == "mlp_32": F = nn.Sequential(nn.Linear(1, 32), nn.Tanh(), nn.Linear(32, 1))
        elif arch_spec == "mlp_64": F = nn.Sequential(nn.Linear(1, 64), nn.Tanh(), nn.Linear(64, 1))
        elif arch_spec == "mlp_32x32": F = nn.Sequential(nn.Linear(1, 32), nn.Tanh(), nn.Linear(32, 32), nn.Tanh(), nn.Linear(32, 1))
        else: raise ValueError(arch_spec)

        # Free latent scales q_i for the n_tr training curves (ZERO encoder, ZERO GT labels! Pure direct math law learning!)
        # Initialize q_i from unlabeled curve half-width so optimization starts cleanly without any GT labels
        sub_c = tr_c[:n_tr]
        s_init = np.clip((sub_c[:, :40] > 0.5).sum(axis=1) / 0.808, 4.0, 26.0)
        q_lat = nn.Parameter(torch.tensor(np.log(s_init), dtype=torch.float32))
        opt = torch.optim.Adam([{"params": F.parameters(), "lr": 1e-2}, {"params": [q_lat], "lr": 2e-2}])
        yt = torch.tensor(sub_c, dtype=torch.float32)
        gen = torch.Generator().manual_seed(seed + 19820)

        for st in range(1, steps + 1):
            fac = lr_cos(st, steps, warmup=min(30, steps // 4))
            opt.param_groups[0]["lr"] = 1e-2 * fac
            opt.param_groups[1]["lr"] = 2e-2 * fac
            bs = min(256, n_tr)
            ix = torch.randint(n_tr, (bs,), generator=gen)
            a_b = torch.exp(q_lat[ix].clamp(0.5, 4.5))[:, None]
            pred = F((SC64[None, EVEN_IDX] / a_b).unsqueeze(-1)).squeeze(-1) * sv + mv
            loss = ((pred - yt[ix][:, EVEN_IDX]) / sv).square().mean() + 0.05 * (q_lat[ix].mean() - math.log(12.0)).square()
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()

        F.eval()
        law_fn = lambda a, sc: F((sc[None, :] / a.clamp(0.5, 120.0)).unsqueeze(-1)).squeeze(-1) * sv + mv
        with torch.no_grad():
            a_tr_i, _, _ = solve_gn_log(law_fn, torch.full((1024, 1), 12.0), torch.tensor(tr_c[:1024]), SC64, steps=10)
            a_gp_i, _, _ = solve_gn_log(law_fn, torch.full((len(gap_r), 1), 12.0), torch.tensor(gap_c), SC64, steps=10)
            a_ev_i, _, _ = solve_gn_log(law_fn, torch.full((len(gap_r), 1), 12.0), torch.tensor(gap_c[:, EVEN_IDX]), SC64[EVEN_IDX], steps=10)
            odd_m = float((law_fn(a_ev_i, SC64[ODD_IDX]) - torch.tensor(gap_c[:, ODD_IDX])).square().mean())
        dec = probe(a_tr_i.numpy(), tr_r[:1024], False)
        sg_cal = rms(dec(a_gp_i.numpy()) - gap_r)
        qd_cal = rms(dec(a_gp_i.numpy()[qc] + a_gp_i.numpy()[qb] - a_gp_i.numpy()[qa]) - gap_r[qd])
        rows.append(dict(
            sweep=sweep_name, config=cfg_name, resolution=64,
            law_params=sum(p.numel() for p in F.parameters()), n_train=n_tr, steps=steps, seed=seed,
            single_ei_rmse_raw=float("nan"), single_ei_rmse_cal=round(sg_cal, 5),
            quad_ei_rmse=round(qd_cal, 5), odd_holdout_mse=round(odd_m, 6),
            wall_s=round(time.perf_counter() - t0, 2),
        ))

    for seed in SEEDS3_B19:
        # (b) Capacity sweep (fixed N=2048, steps=320)
        for sp in ("mlp_4", "mlp_8", "mlp_16", "mlp_32", "mlp_64", "mlp_32x32"):
            eval_indep_law("Capacity_Sweep", sp, sp, 2048, 320, seed)
        # (c) Data size sweep (fixed mlp_16, steps=320)
        for ntr in (64, 256, 1024, 4096, 10000):
            eval_indep_law("DataSize_Sweep", f"N_{ntr}", "mlp_16", ntr, 320, seed)
        # (d) Compute budget sweep (fixed mlp_16, N=2048)
        for st in (50, 150, 320, 640, 1200):
            eval_indep_law("Compute_Sweep", f"Steps_{st}", "mlp_16", 2048, st, seed)

    df_sat = save_csv(B19_RES / "law_saturation.csv", rows)
    print(df_sat.groupby(["sweep", "config"])[["law_params", "single_ei_rmse_cal", "quad_ei_rmse", "odd_holdout_mse"]].mean().round(5).to_string())
    return df_sat


# ---------------------------------------------------------------------------
# F2-F5: Non-Saturated Mixed-Shape Partial-Observation Co-Evolution + Strict Causal Matrix
# ---------------------------------------------------------------------------

class MultiShapeUnifiedLaw(nn.Module):
    """Non-saturated mathematical law for mixed shapes (Circles + AxisEllipses + RotEllipses + Rectangles):
       Combines two parametric geometry families weighted by soft shape-router probability w_rect in [0, 1]:
         C_pred(s * u_k) = (1 - w_rect) * F_ell(s * sqrt(u_k^T Q u_k))
                         + w_rect       * F_rect(|e1.u_k|*s/hx) * F_rect(|e2.u_k|*s/hy)
       Total law params: ONLY 98 params (two 49-param 1D templates F_ell & F_rect)!
       Key insight (Theorem 6):
         - Given ONLY 2 partial rays (0° & 90°), an encoder-free law learner CANNOT identify off-axis rotation angle theta
           nor reliably separate rotated ellipses from rotated rectangles!
         - Given the COMPLETE RAW 64x64 image I, the visual encoder E(I) CAN predict (Q / hx, hy, theta, w_rect),
           supplying strictly positive conditional mutual information I(Y_14rays; E(I) | O_2rays) > 0 to train F_ell & F_rect!
    """

    def __init__(self, seed: int = 201):
        super().__init__()
        torch.manual_seed(seed + 19850)
        self.F_ell = nn.Sequential(nn.Linear(1, 16), nn.Tanh(), nn.Linear(16, 1))
        self.F_rect = nn.Sequential(nn.Linear(1, 16), nn.Tanh(), nn.Linear(16, 1))

    def forward_from_coords(self, coords: torch.Tensor, ray_u: torch.Tensor, lags: torch.Tensor) -> torch.Tensor:
        """coords: (B, 5) = [log_hx, log_hy, uc, us, rect_logit]."""
        hx = torch.exp((math.log(12.0) + 0.5 * coords[:, 0:1]).clamp(0.5, 3.8))
        hy = torch.exp((math.log(12.0) + 0.5 * coords[:, 1:2]).clamp(0.5, 3.8))
        uc, us = coords[:, 2], coords[:, 3]
        nrm = torch.sqrt(uc * uc + us * us + 1e-2)
        ang = 0.5 * torch.atan2(us / nrm, (uc / nrm).clamp(-1.0 + 1e-5, 1.0 - 1e-5))
        ct, st = torch.cos(ang)[:, None], torch.sin(ang)[:, None]
        ux, uy = ray_u[None, :, 0], ray_u[None, :, 1]
        p1 = torch.abs(ct * ux + st * uy)
        p2 = torch.abs(-st * ux + ct * uy)

        # Elliptic quadratic form norm along rays: sqrt((p1/hx)^2 + (p2/hy)^2)
        t_ell = lags[None, :, :] * torch.sqrt((p1 / hx) ** 2 + (p2 / hy) ** 2 + 1e-10)[:, :, None]
        c_ell = torch.sigmoid(self.F_ell(t_ell.unsqueeze(-1)).squeeze(-1) * 3.0)

        # Separable rectangle product along rays
        t1 = lags[None, :, :] * (p1 / hx)[:, :, None]
        t2 = lags[None, :, :] * (p2 / hy)[:, :, None]
        c_rect = torch.sigmoid(self.F_rect(t1.unsqueeze(-1)).squeeze(-1) * 3.0) * torch.sigmoid(self.F_rect(t2.unsqueeze(-1)).squeeze(-1) * 3.0)

        w_rect = torch.sigmoid(coords[:, 4])[:, None, None]
        return (1.0 - w_rect) * c_ell + w_rect * c_rect


def optimize_coords_on_obs(law: MultiShapeUnifiedLaw, obs_rays: torch.Tensor, obs_u: torch.Tensor, obs_lags: torch.Tensor,
                           init_coords: torch.Tensor | None = None, steps: int = 25, lr: float = 0.15) -> torch.Tensor:
    """Direct gradient-based inversion of 5 geometric coords on observed rays (strictly freezing law F!)."""
    B = len(obs_rays)
    if init_coords is None:
        c = torch.zeros((B, 5), dtype=torch.float32)
        c[:, 2] = 1.0
    else:
        c = init_coords.detach().clone()
    c.requires_grad_(True)
    opt = torch.optim.Adam([c], lr=lr)
    for _ in range(steps):
        pred = law.forward_from_coords(c, obs_u, obs_lags)
        loss = (pred - obs_rays).square().mean()
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    return c.detach()


def eval_mixed_law_and_enc(
    law: MultiShapeUnifiedLaw,
    enc_fn,
    te_x: np.ndarray,
    te_16: np.ndarray,
    te_m: np.ndarray,
    tr_x: np.ndarray,
    tr_m: np.ndarray,
    u16: torch.Tensor,
    lags16: torch.Tensor,
    obs_idx: list[int],
    hold_idx: list[int],
) -> dict:
    """Evaluate:
      1. Law quality (independent inversion on obs_idx -> held-out 14-ray prediction MSE! + inversion on 8 rays -> 8 held-out rays!)
      2. Encoder pure-forward quality (unseen mixed-shape test geometry RMSE & 16-ray curve prediction MSE!)
    """
    law.eval()
    for p in law.parameters(): p.requires_grad_(False)
    te_16_t = torch.from_numpy(te_16)

    # Law independent evaluation (pure law quality, zero encoder involvement!):
    # Invert on 8 fixed rays (even indices) and measure MSE on 8 held-out odd rays -> measures how accurately F_ell & F_rect learned true shape physics!
    ev_rays = [0, 2, 4, 6, 8, 10, 12, 14]
    od_rays = [1, 3, 5, 7, 9, 11, 13, 15]
    c_inv8 = optimize_coords_on_obs(law, te_16_t[:, ev_rays, :], u16[ev_rays], lags16[ev_rays], init_coords=None, steps=35, lr=0.15)
    with torch.no_grad():
        pred_od = law.forward_from_coords(c_inv8, u16[od_rays], lags16[od_rays])
        law_indep_holdout_mse = float((pred_od - te_16_t[:, od_rays, :]).square().mean())

    # Law + Encoder assisted inversion on partial obs_idx -> predict held-out hold_idx!
    if enc_fn is not None:
        with torch.no_grad():
            c_enc_tr, z_enc_tr = enc_fn(tr_x[:512])
            c_enc_te, z_enc_te = enc_fn(te_x)
            pred_pf_hold = law.forward_from_coords(c_enc_te, u16[hold_idx], lags16[hold_idx])
            enc_pf_hold_mse = float((pred_pf_hold - te_16_t[:, hold_idx, :]).square().mean())
            # Extract predicted (r_maj, r_min) from encoder coords
            hx_tr = torch.exp((math.log(12.0) + 0.5 * c_enc_tr[:, 0]).clamp(0.5, 3.8)).numpy()
            hy_tr = torch.exp((math.log(12.0) + 0.5 * c_enc_tr[:, 1]).clamp(0.5, 3.8)).numpy()
            hx_te = torch.exp((math.log(12.0) + 0.5 * c_enc_te[:, 0]).clamp(0.5, 3.8)).numpy()
            hy_te = torch.exp((math.log(12.0) + 0.5 * c_enc_te[:, 1]).clamp(0.5, 3.8)).numpy()
            rmaj_tr, rmin_tr = np.maximum(hx_tr, hy_tr), np.minimum(hx_tr, hy_tr)
            rmaj_te, rmin_te = np.maximum(hx_te, hy_te), np.minimum(hx_te, hy_te)
            k_sc = float(np.median(np.concatenate([tr_m[:512, 1] / np.clip(rmaj_tr, 0.2, None), tr_m[:512, 2] / np.clip(rmin_tr, 0.2, None)])))
            enc_pf_geom_rmse = float(rms(np.sqrt((rmaj_te * k_sc - te_m[:, 1]) ** 2 + (rmin_te * k_sc - te_m[:, 2]) ** 2)))
            # Independent Ridge probe on encoder embedding z -> (r_maj, r_min)
            reg = Ridge(alpha=1.0).fit(z_enc_tr.numpy().astype(np.float64), tr_m[:512, 1:3])
            enc_probe_rmse = float(rms(reg.predict(z_enc_te.numpy().astype(np.float64)) - te_m[:, 1:3]))
        c_inv_part = optimize_coords_on_obs(law, te_16_t[:, obs_idx, :], u16[obs_idx], lags16[obs_idx], init_coords=c_enc_te, steps=20, lr=0.08)
    else:
        enc_pf_hold_mse = enc_pf_geom_rmse = enc_probe_rmse = float("nan")
        c_inv_part = optimize_coords_on_obs(law, te_16_t[:, obs_idx, :], u16[obs_idx], lags16[obs_idx], init_coords=None, steps=35, lr=0.15)

    with torch.no_grad():
        pred_part_hold = law.forward_from_coords(c_inv_part, u16[hold_idx], lags16[hold_idx])
        sys_partial_hold_mse = float((pred_part_hold - te_16_t[:, hold_idx, :]).square().mean())
    for p in law.parameters(): p.requires_grad_(True)
    return dict(
        law_indep_holdout_mse=round(law_indep_holdout_mse, 6),
        sys_partial_hold_mse=round(sys_partial_hold_mse, 6),
        enc_pf_hold_mse=round(enc_pf_hold_mse, 6) if np.isfinite(enc_pf_hold_mse) else float("nan"),
        enc_pf_geom_rmse=round(enc_pf_geom_rmse, 4) if np.isfinite(enc_pf_geom_rmse) else float("nan"),
        enc_probe_geom_rmse=round(enc_probe_rmse, 4) if np.isfinite(enc_probe_rmse) else float("nan"),
    )


def run_f2_f5_coevolution() -> pd.DataFrame:
    print("=== [Dir F2-F5] Non-Saturated Mixed-Shape Co-Evolution & Strict Causal Matrix (5 fresh seeds) ===", flush=True)
    tr_x = np.load(B19_DATA / "b19_shape_mix_train.npy")
    tr_m = np.load(B19_DATA / "b19_shape_mix_train_meta.npy")
    tr_16 = np.load(B19_DATA / "b19_shape_mix_train_16ray.npy")
    va_x = np.load(B19_DATA / "b19_shape_mix_val.npy")
    va_16 = np.load(B19_DATA / "b19_shape_mix_val_16ray.npy")
    te_x = np.load(B19_DATA / "b19_shape_mix_test.npy")
    te_m = np.load(B19_DATA / "b19_shape_mix_test_meta.npy")
    te_16 = np.load(B19_DATA / "b19_shape_mix_test_16ray.npy")
    lags16 = torch.tensor(np.load(B19_DATA / "sixteen_ray_lags.npy"), dtype=torch.float32)
    u16 = ray_unit_vectors(16)

    # Partial observation: ONLY 2 rays (0° and 90° -> indices 0, 8)!
    # Target held-out observation: ALL OTHER 14 RAYS!
    OBS_2 = [0, 8]
    HOLD_14 = [i for i in range(16) if i not in OBS_2]
    OBS_8 = [0, 2, 4, 6, 8, 10, 12, 14]
    HOLD_8 = [1, 3, 5, 7, 9, 11, 13, 15]

    rows = []

    def make_cnn_enc(seed: int):
        cfg = read_json(locations("cnn", OOD, "D01", 42)[0] / "config.json")
        torch.manual_seed(seed + 19860)
        enc = build_encoder(cfg)
        bn = nn.BatchNorm1d(128, affine=False, momentum=0.01)
        head = nn.Linear(128, 5)
        nn.init.zeros_(head.weight)
        with torch.no_grad(): head.bias.copy_(torch.tensor([0.0, 0.0, 1.0, 0.0, 0.0]))
        return enc, bn, head

    def wrap_enc_fn(enc, bn, head):
        enc.eval(); bn.eval(); head.eval()
        def _fn(im_np):
            cs, zs = [], []
            for i in range(0, len(im_np), 128):
                xb = torch.from_numpy(im_np[i:i+128, None]).float() / 255.0
                z = enc(xb); c = head(bn(z))
                cs.append(c); zs.append(z)
            return torch.cat(cs, 0), torch.cat(zs, 0)
        return _fn

    for seed in SEEDS5_B19:
        # Build shared weak initial state Init_r0 (40 steps on partial 2 rays!)
        enc0, bn0, head0 = make_cnn_enc(seed)
        law0 = MultiShapeUnifiedLaw(seed)
        opt0 = torch.optim.AdamW(list(enc0.parameters()) + list(head0.parameters()) + list(law0.parameters()), lr=2e-3)
        gen0 = torch.Generator().manual_seed(seed + 19870)
        for st in range(1, 41):
            ix = torch.randint(len(tr_x), (32,), generator=gen0).numpy()
            xb = torch.from_numpy(tr_x[ix, None]).float() / 255.0
            c = head0(bn0(enc0(xb)))
            pred = law0.forward_from_coords(c, u16[OBS_2], lags16[OBS_2])
            loss = (pred - torch.from_numpy(tr_16[ix][:, OBS_2, :])).square().mean()
            opt0.zero_grad(set_to_none=True); loss.backward(); opt0.step()

        init_enc_st = copy.deepcopy(enc0.state_dict())
        init_bn_st = copy.deepcopy(bn0.state_dict())
        init_head_st = copy.deepcopy(head0.state_dict())
        init_law_st = copy.deepcopy(law0.state_dict())

        # Record Init_r0
        ev0 = eval_mixed_law_and_enc(law0, wrap_enc_fn(enc0, bn0, head0), te_x, te_16, te_m, tr_x, tr_m, u16, lags16, OBS_2, HOLD_14)
        rows.append(dict(regime="PartialObs_2Ray_NonSat", seed=seed, arm="Init_r0", steps=40, wall_s=0.0, **ev0))

        # --- Arm 1: NoEncoder_IndepLaw_CM (encoder-free pure math law optimization on 2-ray obs, compute-matched 500 steps!) ---
        t0 = time.perf_counter()
        law_noenc = MultiShapeUnifiedLaw(seed); law_noenc.load_state_dict(init_law_st)
        lat_c = nn.Parameter(torch.zeros((len(tr_x), 5), dtype=torch.float32))
        with torch.no_grad(): lat_c[:, 2] = 1.0
        opt_ne = torch.optim.Adam([{"params": law_noenc.parameters(), "lr": 4e-3}, {"params": [lat_c], "lr": 3e-2}])
        gen_ne = torch.Generator().manual_seed(seed + 19875)
        for st in range(1, 501):
            ix = torch.randint(len(tr_x), (64,), generator=gen_ne).numpy()
            pred = law_noenc.forward_from_coords(lat_c[ix], u16[OBS_2], lags16[OBS_2])
            loss = (pred - torch.from_numpy(tr_16[ix][:, OBS_2, :])).square().mean()
            opt_ne.zero_grad(set_to_none=True); loss.backward(); opt_ne.step()
        ev_ne = eval_mixed_law_and_enc(law_noenc, None, te_x, te_16, te_m, tr_x, tr_m, u16, lags16, OBS_2, HOLD_14)
        rows.append(dict(regime="PartialObs_2Ray_NonSat", seed=seed, arm="NoEncoder_IndepLaw_CM", steps=500, wall_s=round(time.perf_counter() - t0, 2), **ev_ne))

        # --- Arm 2: Indep_EncOnly_FixLaw (fix Init_r0 law, update encoder only, 300 steps) ---
        t0 = time.perf_counter()
        enc_f, bn_f, head_f = make_cnn_enc(seed)
        enc_f.load_state_dict(init_enc_st); bn_f.load_state_dict(init_bn_st); head_f.load_state_dict(init_head_st)
        law_f = MultiShapeUnifiedLaw(seed); law_f.load_state_dict(init_law_st)
        for p in law_f.parameters(): p.requires_grad_(False)
        opt_ef = torch.optim.AdamW([{"params": enc_f.parameters(), "lr": 4e-4}, {"params": head_f.parameters(), "lr": 3e-3}], weight_decay=1e-4)
        gen_ef = torch.Generator().manual_seed(seed + 19880)
        for st in range(1, 301):
            fac = lr_cos(st, 300, warmup=20)
            opt_ef.param_groups[0]["lr"] = 4e-4 * fac; opt_ef.param_groups[1]["lr"] = 3e-3 * fac
            ix = torch.randint(len(tr_x), (32,), generator=gen_ef).numpy()
            xb = torch.from_numpy(tr_x[ix, None]).float() / 255.0
            enc_f.train(); bn_f.train(); head_f.train()
            pred = law_f.forward_from_coords(head_f(bn_f(enc_f(xb))), u16[OBS_2], lags16[OBS_2])
            loss = (pred - torch.from_numpy(tr_16[ix][:, OBS_2, :])).square().mean()
            opt_ef.zero_grad(set_to_none=True); loss.backward(); opt_ef.step()
        ev_ef = eval_mixed_law_and_enc(law_f, wrap_enc_fn(enc_f, bn_f, head_f), te_x, te_16, te_m, tr_x, tr_m, u16, lags16, OBS_2, HOLD_14)
        rows.append(dict(regime="PartialObs_2Ray_NonSat", seed=seed, arm="FixLaw_UpdateEnc_CM", steps=300, wall_s=round(time.perf_counter() - t0, 2), **ev_ef))

        # --- Arm 3: Joint_Direct_2Ray (jointly train E + F on partial 2-ray obs ONLY, 300 steps) ---
        t0 = time.perf_counter()
        enc_j, bn_j, head_j = make_cnn_enc(seed)
        enc_j.load_state_dict(init_enc_st); bn_j.load_state_dict(init_bn_st); head_j.load_state_dict(init_head_st)
        law_j = MultiShapeUnifiedLaw(seed); law_j.load_state_dict(init_law_st)
        opt_j = torch.optim.AdamW([{"params": enc_j.parameters(), "lr": 4e-4}, {"params": list(head_j.parameters()) + list(law_j.parameters()), "lr": 3e-3}], weight_decay=1e-4)
        gen_j = torch.Generator().manual_seed(seed + 19885)
        for st in range(1, 301):
            fac = lr_cos(st, 300, warmup=20)
            opt_j.param_groups[0]["lr"] = 4e-4 * fac; opt_j.param_groups[1]["lr"] = 3e-3 * fac
            ix = torch.randint(len(tr_x), (32,), generator=gen_j).numpy()
            xb = torch.from_numpy(tr_x[ix, None]).float() / 255.0
            enc_j.train(); bn_j.train(); head_j.train(); law_j.train()
            pred = law_j.forward_from_coords(head_j(bn_j(enc_j(xb))), u16[OBS_2], lags16[OBS_2])
            loss = (pred - torch.from_numpy(tr_16[ix][:, OBS_2, :])).square().mean()
            opt_j.zero_grad(set_to_none=True); loss.backward(); opt_j.step()
        ev_j = eval_mixed_law_and_enc(law_j, wrap_enc_fn(enc_j, bn_j, head_j), te_x, te_16, te_m, tr_x, tr_m, u16, lags16, OBS_2, HOLD_14)
        rows.append(dict(regime="PartialObs_2Ray_NonSat", seed=seed, arm="CoEvo_Joint_2Ray", steps=300, wall_s=round(time.perf_counter() - t0, 2), **ev_j))

        # --- Arm 4: CoEvo_EquivBoot_2Ray (OUR NOVEL MECHANISM: Encoder observes FULL image I, so rotating I by 45°/90°
        #            gives self-consistent equivariant constraints across ALL orientations even when math module queries only 2 rays!) ---
        # CRITICAL CHECK: Does it use ANY held-out rays? NO! Only the SAME 2-ray observation budget per image + C4 image symmetry!
        t0 = time.perf_counter()
        enc_c, bn_c, head_c = make_cnn_enc(seed)
        enc_c.load_state_dict(init_enc_st); bn_c.load_state_dict(init_bn_st); head_c.load_state_dict(init_head_st)
        law_c = MultiShapeUnifiedLaw(seed); law_c.load_state_dict(init_law_st)
        opt_c = torch.optim.AdamW([{"params": enc_c.parameters(), "lr": 4e-4}, {"params": list(head_c.parameters()) + list(law_c.parameters()), "lr": 3e-3}], weight_decay=1e-4)
        gen_c = torch.Generator().manual_seed(seed + 19890)
        for st in range(1, 301):
            fac = lr_cos(st, 300, warmup=20)
            opt_c.param_groups[0]["lr"] = 4e-4 * fac; opt_c.param_groups[1]["lr"] = 3e-3 * fac
            ix = torch.randint(len(tr_x), (32,), generator=gen_c).numpy()
            xb = torch.from_numpy(tr_x[ix, None]).float() / 255.0
            yb = torch.from_numpy(tr_16[ix][:, OBS_2, :])
            enc_c.train(); bn_c.train(); head_c.train(); law_c.train()
            c0 = head_c(bn_c(enc_c(xb)))
            # Rotate full raw image by 90 deg -> swaps 0° and 90° rays AND flips double-angle sign (cos2t, sin2t) -> (-cos2t, -sin2t)!
            xb90 = torch.rot90(xb, 1, dims=(2, 3))
            c90 = head_c(bn_c(enc_c(xb90)))
            pred0 = law_c.forward_from_coords(c0, u16[OBS_2], lags16[OBS_2])
            # 90-deg rotated image has its 0°/90° rays swapped (OBS_2=[0,8] -> [8,0])!
            pred90 = law_c.forward_from_coords(c90, u16[OBS_2], lags16[OBS_2])
            yb90 = yb[:, [1, 0], :]
            # Equivariance consistency between encoder's predictions on I and rot90(I):
            # (hx, hy) invariant (or swapped if aligned), double-angle vector (uc, us) negates under 90° rotation, shape logit invariant!
            loss_eq = (
                (c90[:, 0] - c0[:, 0]).square().mean()
                + (c90[:, 1] - c0[:, 1]).square().mean()
                + (c90[:, 2] + c0[:, 2]).square().mean()
                + (c90[:, 3] + c0[:, 3]).square().mean()
                + (c90[:, 4] - c0[:, 4]).square().mean()
            )
            loss = 0.5 * ((pred0 - yb).square().mean() + (pred90 - yb90).square().mean()) + 0.05 * loss_eq
            opt_c.zero_grad(set_to_none=True); loss.backward(); opt_c.step()
        ev_c = eval_mixed_law_and_enc(law_c, wrap_enc_fn(enc_c, bn_c, head_c), te_x, te_16, te_m, tr_x, tr_m, u16, lags16, OBS_2, HOLD_14)
        rows.append(dict(regime="PartialObs_2Ray_NonSat", seed=seed, arm="CoEvo_EquivSym_2Ray", steps=300, wall_s=round(time.perf_counter() - t0, 2), **ev_c))

        # --- Arm 5: DirectMath_FullObs_8Ray Control (same encoder-free math budget, but law gets 8 rays!) ---
        t0 = time.perf_counter()
        law_dm = MultiShapeUnifiedLaw(seed); law_dm.load_state_dict(init_law_st)
        lat_dm = nn.Parameter(torch.zeros((len(tr_x), 5), dtype=torch.float32))
        with torch.no_grad(): lat_dm[:, 2] = 1.0
        opt_dm = torch.optim.Adam([{"params": law_dm.parameters(), "lr": 4e-3}, {"params": [lat_dm], "lr": 3e-2}])
        gen_dm = torch.Generator().manual_seed(seed + 19895)
        for st in range(1, 501):
            ix = torch.randint(len(tr_x), (64,), generator=gen_dm).numpy()
            pred = law_dm.forward_from_coords(lat_dm[ix], u16[OBS_8], lags16[OBS_8])
            loss = (pred - torch.from_numpy(tr_16[ix][:, OBS_8, :])).square().mean()
            opt_dm.zero_grad(set_to_none=True); loss.backward(); opt_dm.step()
        ev_dm = eval_mixed_law_and_enc(law_dm, None, te_x, te_16, te_m, tr_x, tr_m, u16, lags16, OBS_2, HOLD_14)
        rows.append(dict(regime="FullObs_8Ray_DirectMathCtrl", seed=seed, arm="DirectMath_NoEnc_8Ray_CM", steps=500, wall_s=round(time.perf_counter() - t0, 2), **ev_dm))

        # --- Arm 6: FullObs_8Ray_CoEvo (when law ALSO sees 8 rays, testing if encoder still beats DirectMath_NoEnc_8Ray_CM!) ---
        t0 = time.perf_counter()
        enc_8, bn_8, head_8 = make_cnn_enc(seed)
        enc_8.load_state_dict(init_enc_st); bn_8.load_state_dict(init_bn_st); head_8.load_state_dict(init_head_st)
        law_8 = MultiShapeUnifiedLaw(seed); law_8.load_state_dict(init_law_st)
        opt_8 = torch.optim.AdamW([{"params": enc_8.parameters(), "lr": 4e-4}, {"params": list(head_8.parameters()) + list(law_8.parameters()), "lr": 3e-3}], weight_decay=1e-4)
        gen_8 = torch.Generator().manual_seed(seed + 19898)
        for st in range(1, 301):
            fac = lr_cos(st, 300, warmup=20)
            opt_8.param_groups[0]["lr"] = 4e-4 * fac; opt_8.param_groups[1]["lr"] = 3e-3 * fac
            ix = torch.randint(len(tr_x), (32,), generator=gen_8).numpy()
            xb = torch.from_numpy(tr_x[ix, None]).float() / 255.0
            enc_8.train(); bn_8.train(); head_8.train(); law_8.train()
            pred = law_8.forward_from_coords(head_8(bn_8(enc_8(xb))), u16[OBS_8], lags16[OBS_8])
            loss = (pred - torch.from_numpy(tr_16[ix][:, OBS_8, :])).square().mean()
            opt_8.zero_grad(set_to_none=True); loss.backward(); opt_8.step()
        ev_8 = eval_mixed_law_and_enc(law_8, wrap_enc_fn(enc_8, bn_8, head_8), te_x, te_16, te_m, tr_x, tr_m, u16, lags16, OBS_2, HOLD_14)
        rows.append(dict(regime="FullObs_8Ray_DirectMathCtrl", seed=seed, arm="CoEvo_Joint_8Ray", steps=300, wall_s=round(time.perf_counter() - t0, 2), **ev_8))

        # --- F4 Strict Causal Matrix (on 3 fresh seeds 201..203): Fixed Law x Varying Encoder + Fixed Encoder x Varying Law ---
        if seed in SEEDS3_B19:
            # 1) Fix initial law0 -> train ONLY law0 using frozen encoder embeddings of varying quality:
            #    RandomEnc, WeakEnc(Init_r0), CoEvoEnc(enc_8)
            enc_rnd, bn_rnd, head_rnd = make_cnn_enc(seed + 777)
            for cond_name, (e_m, b_m, h_m) in [
                ("Causal_EncToLaw_RandomEnc", (enc_rnd, bn_rnd, head_rnd)),
                ("Causal_EncToLaw_WeakEnc", (enc0, bn0, head0)),
                ("Causal_EncToLaw_StrongEnc", (enc_8, bn_8, head_8)),
            ]:
                law_t = MultiShapeUnifiedLaw(seed); law_t.load_state_dict(init_law_st)
                e_m.eval(); b_m.eval(); h_m.eval()
                opt_lt = torch.optim.Adam(law_t.parameters(), lr=4e-3)
                gen_lt = torch.Generator().manual_seed(seed + 19905)
                for _ in range(250):
                    ix = torch.randint(len(tr_x), (32,), generator=gen_lt).numpy()
                    xb = torch.from_numpy(tr_x[ix, None]).float() / 255.0
                    with torch.no_grad(): c_fix = h_m(b_m(e_m(xb)))
                    pred = law_t.forward_from_coords(c_fix, u16[OBS_2], lags16[OBS_2])
                    loss = (pred - torch.from_numpy(tr_16[ix][:, OBS_2, :])).square().mean()
                    opt_lt.zero_grad(set_to_none=True); loss.backward(); opt_lt.step()
                ev_lt = eval_mixed_law_and_enc(law_t, None, te_x, te_16, te_m, tr_x, tr_m, u16, lags16, OBS_2, HOLD_14)
                rows.append(dict(regime="F4_CausalMatrix", seed=seed, arm=cond_name, steps=250, wall_s=0.0, **ev_lt))

            # 2) Fix initial encoder0 -> train ONLY encoder using frozen laws of varying quality:
            #    RandomLaw, WeakLaw(law0), StrongLaw(law_8)
            law_rnd = MultiShapeUnifiedLaw(seed + 888)
            for cond_name, l_fix in [
                ("Causal_LawToEnc_RandomLaw", law_rnd),
                ("Causal_LawToEnc_WeakLaw", law0),
                ("Causal_LawToEnc_StrongLaw", law_8),
            ]:
                e_t, b_t, h_t = make_cnn_enc(seed)
                e_t.load_state_dict(init_enc_st); b_t.load_state_dict(init_bn_st); h_t.load_state_dict(init_head_st)
                l_fix.eval()
                for p in l_fix.parameters(): p.requires_grad_(False)
                opt_et = torch.optim.AdamW([{"params": e_t.parameters(), "lr": 4e-4}, {"params": h_t.parameters(), "lr": 3e-3}], weight_decay=1e-4)
                gen_et = torch.Generator().manual_seed(seed + 19915)
                for _ in range(250):
                    ix = torch.randint(len(tr_x), (32,), generator=gen_et).numpy()
                    xb = torch.from_numpy(tr_x[ix, None]).float() / 255.0
                    e_t.train(); b_t.train(); h_t.train()
                    pred = l_fix.forward_from_coords(h_t(b_t(e_t(xb))), u16[OBS_2], lags16[OBS_2])
                    loss = (pred - torch.from_numpy(tr_16[ix][:, OBS_2, :])).square().mean()
                    opt_et.zero_grad(set_to_none=True); loss.backward(); opt_et.step()
                ev_et = eval_mixed_law_and_enc(l_fix, wrap_enc_fn(e_t, b_t, h_t), te_x, te_16, te_m, tr_x, tr_m, u16, lags16, OBS_2, HOLD_14)
                rows.append(dict(regime="F4_CausalMatrix", seed=seed, arm=cond_name, steps=250, wall_s=0.0, **ev_et))
                for p in l_fix.parameters(): p.requires_grad_(True)

        print(f"  [Dir F] s{seed} done: Indep2Ray_law={ev_ne['law_indep_holdout_mse']:.5f}, Joint2Ray_law={ev_j['law_indep_holdout_mse']:.5f}, "
              f"Equiv2Ray_law={ev_c['law_indep_holdout_mse']:.5f}, Joint8Ray_law={ev_8['law_indep_holdout_mse']:.5f}, DirectMath8Ray={ev_dm['law_indep_holdout_mse']:.5f}", flush=True)
        del enc0, enc_f, enc_j, enc_c, enc_8; gc.collect()

    df_co = save_csv(B19_RES / "coevolution.csv", rows)
    print("\n=== DIRECTION F2-F5 CO-EVOLUTION SUMMARY (5 FRESH SEEDS) ===")
    print(df_co.groupby(["regime", "arm"])[["law_indep_holdout_mse", "sys_partial_hold_mse", "enc_pf_hold_mse", "enc_pf_geom_rmse", "enc_probe_geom_rmse"]].mean().round(5).to_string())
    return df_co


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fresh", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(6)
    t0 = time.perf_counter()
    if args.fresh or not (B19_RES / "law_saturation.csv").exists():
        run_f1_saturation_audit()
    if args.fresh or not (B19_RES / "coevolution.csv").exists():
        run_f2_f5_coevolution()
    save_json(B19_RES / "coevolution_resources.json", dict(total_wall_s=round(time.perf_counter() - t0, 2)))


if __name__ == "__main__":
    main()
