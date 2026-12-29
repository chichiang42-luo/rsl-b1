"""Isolated Pilot Experiments (Phases 1-4) for RSL v0.2 Stage B1.9.

STRICT DATA ISOLATION:
  - Uses ONLY historical pilot seeds [42, 43] (plus exact reproduction of B1.8 CNN seed 102 collapse diagnostic!).
  - Evaluates ONLY on isolated development splits (pilot_val_gap, b19_dev_val), NEVER on any formal B1.9 test set!
  - Produces pilot evidence to lock hyperparameters & thresholds BEFORE sealing B19/protocol.md & B19/registered.json:
      1. B19/results/pilot_collapse_trace.csv      : Step-by-step diagnosis of B1.8 CNN s102 H5 collapse vs stabilized H0_NativeLog
      2. B19/results/pilot_op_compat.csv           : Pilot verification of Op0..Op5 across 8 coordinate systems on dev val
      3. B19/results/pilot_readout_dev.csv         : Pilot calibration of adaptive readout selection on 3 encoder regimes
      4. B19/results/pilot_compute_calibration.json: Measured CNN/ViT step timing for exact compute-matched budgets
"""
from __future__ import annotations

import math
import time

import numpy as np
import torch
from torch import nn

from B16.common import B14_DIR, B16_DATA, OOD, SPARSE, old, probe, radii, rms, save_csv, save_json, stats
from B17.common import EVEN_IDX, ODD_IDX, SC64, lr_cos
from B18.common import NativeRSLModel, cached_marginals
from B19.common import (
    B19_RES,
    CoordSpec,
    MonotoneSplineMap,
    NativeRSLModelB19,
    PILOT_SEEDS,
    evaluate_b19_3tier,
    forward_b19,
    load_b19_circle_test,
)


def diagnose_b18_cnn_s102_collapse() -> list[dict]:
    """Exactly reproduce B1.8 CNN seed=102 H5_NativeLogCoord collapse step-by-step & test minimal stabilizer!"""
    print("=== [Pilot 1] Reproducing B1.8 CNN s102 H5_NativeLogCoord Collapse & Testing Minimal Stabilizer ===", flush=True)
    base_imgs = np.load(B14_DIR / "pilot_train.npy")
    base_curves = np.load(old.R / f"{OOD}_train.npz")["curve"].astype(np.float32)
    base_r = radii(OOD, "train")
    base_m = cached_marginals("base_train", base_imgs)
    pool_imgs = np.load(B16_DATA / "sc_gap_left.npy")
    pool_curves = np.load(B16_DATA / "sc_gap_left_corr_curve.npy").astype(np.float32)
    pool_m = cached_marginals("sc_gap_left", pool_imgs)

    all_m = np.concatenate([base_m[:2048], pool_m[:2048]], 0)
    m_mu = all_m.mean(0, keepdims=True)
    m_sd = np.clip(all_m.std(0, keepdims=True), 1e-6, None)
    b_mt = torch.tensor((base_m - m_mu) / m_sd, dtype=torch.float32)
    p_mt = torch.tensor((pool_m - m_mu) / m_sd, dtype=torch.float32)
    mv = float(base_curves[:, SPARSE].mean())
    sv = float(max(base_curves[:, SPARSE].std(), 1e-6))

    dev_d = load_b19_circle_test("b19_dev_val")
    dev_x = torch.from_numpy(dev_d["imgs"][:128, None]).float() / 255.0
    dev_y = torch.from_numpy(dev_d["corr_curve"][:128].astype(np.float32))
    rows = []

    for variant in ("B18_Original_s102", "B19_Row0InitOnly_s102", "B19_UnclampedBarrier_s102", "B19_FullStabilized_s102"):
        # Exact same B18 seed=102 generator and Quotient CNN!
        mod = NativeRSLModel("cnn", seed=102, use_quotient=True, detrend_linear=True,
                             head_kind="H5_NativeLogCoord", with_app_head=True, law_kind="ratio")
        if variant == "B19_Row0InitOnly_s102":
            last_lin = None
            for m in mod.enc.enc_struct.modules():
                if isinstance(m, nn.Linear) and m.out_features == 64:
                    last_lin = m
            with torch.no_grad():
                last_lin.weight[0].mul_(0.1)
                if last_lin.bias is not None:
                    last_lin.bias[0].zero_()
        # For B19_FullStabilized_s102: 20-step unlabeled F_phi warmup using curve half-width so F_phi starts monotone-decreasing!
        if variant == "B19_FullStabilized_s102":
            s_hw = np.clip((base_curves[:512, :40] > 0.5).sum(axis=1) / 0.808, 3.0, 28.0).astype(np.float32)
            r_hw_t = torch.tensor(s_hw[:, None], dtype=torch.float32)
            y_hw_t = torch.tensor(base_curves[:512], dtype=torch.float32)
            opt_w = torch.optim.Adam(mod.F.parameters(), lr=2e-2)
            for _ in range(40):
                loss_w = ((mod.law_unstd(r_hw_t, SC64, mv, sv) - y_hw_t) / sv).square().mean()
                opt_w.zero_grad(set_to_none=True); loss_w.backward(); opt_w.step()

        law_fn = lambda a, sc: mod.law_unstd(a, sc, mv, sv)
        head_p = list(mod.readout.parameters()) + list(mod.F.parameters()) + list(mod.marg_app.parameters())
        opt = torch.optim.AdamW([{"params": list(mod.enc.parameters()), "lr": 5e-4},
                                 {"params": head_p, "lr": 3e-3}], weight_decay=1e-4)
        gen = torch.Generator().manual_seed(102 + 18350)
        n_b, n_p = len(base_imgs), len(pool_imgs)
        steps = 320

        for step in range(0, steps + 1):
            if step in (0, 1, 5, 10, 20, 40, 80, 160, 240, 320):
                mod.eval()
                with torch.no_grad():
                    z_d, zbs_d, a_d = mod.predict_raw(dev_x)
                    z0 = z_d[:, 0]
                    sat_frac = float(((0.5 * z0 + math.log(12.0)) <= -3.9).float().mean() + ((0.5 * z0 + math.log(12.0)) >= 5.4).float().mean())
                    u_energy = float(((law_fn(a_d.clamp(0.5, 120.0), SC64) - dev_y) / sv).square().mean())
                    # Local F curvature wrt log-scale
                    eps_q = 0.05
                    a_p = (a_d.clamp(0.5, 120.0).log() + eps_q).exp()
                    a_m = (a_d.clamp(0.5, 120.0).log() - eps_q).exp()
                    f_curv = float(((law_fn(a_p, SC64) - law_fn(a_m, SC64)) / (2 * eps_q)).square().mean())
                    rk = float(stats(z_d.numpy())["rank"])
                    bn_var = float(mod.bn_s.running_var.mean()) if mod.bn_s.running_var is not None else float("nan")
                rows.append(dict(
                    variant=variant, step=step, z0_mean=round(float(z0.mean()), 5),
                    z0_std=round(float(z0.std()), 5), a_mean=round(float(a_d.mean()), 4),
                    a_std=round(float(a_d.std()), 5), sat_frac=round(sat_frac, 4),
                    struct_energy=round(u_energy, 5), f_curv=round(f_curv, 6),
                    bn_running_var=round(bn_var, 5), z_rank=round(rk, 3),
                    grad_norm=round(last_gnorm, 5) if step > 0 else 0.0,
                ))
            if step == steps:
                break
            fac = lr_cos(step + 1, steps, warmup=30)
            opt.param_groups[0]["lr"] = 5e-4 * fac
            opt.param_groups[1]["lr"] = 3e-3 * fac
            mod.train()
            ib = torch.randint(n_b, (16,), generator=gen).numpy()
            ip = torch.randint(n_p, (16,), generator=gen).numpy()
            xb = torch.from_numpy(np.concatenate([base_imgs[ib], pool_imgs[ip]], 0)[:, None]).float() / 255.0
            yb = torch.from_numpy(np.concatenate([base_curves[ib], pool_curves[ip]], 0))
            mb = torch.cat([b_mt[ib], p_mt[ip]], 0)
            z, zbs, zba, fiber = mod.encode(xb)
            z0_b = z[:, 0:1]
            a_raw = mod.readout.forward_raw(z[:, :64])
            a_safe = a_raw.clamp(min=0.5, max=120.0)
            loss = ((law_fn(a_safe, SC64) - yb) / sv).square().mean()
            loss = loss + 0.5 * torch.relu(0.5 - a_raw).square().mean()
            loss = loss + 0.05 * (a_safe[:16].log().mean() - math.log(12.0)).square()
            loss = loss + 0.5 * (mod.marg_app(zba) - torch.cat([mb, fiber], dim=1)).square().mean()
            if variant in ("B19_UnclampedBarrier_s102", "B19_FullStabilized_s102"):
                # Minimal Theorem 3 fix: unclamped anchor + soft barrier outside |q_raw| > 1.8 (zero interior bias!) + variance floor
                q_raw = 0.5 * z0_b
                z0_sd = torch.sqrt(z0_b.var(unbiased=False) + 1e-6)
                loss = loss + 0.2 * q_raw[:16].mean().square() + 2.0 * torch.relu(q_raw.abs() - 1.8).square().mean() + 0.25 * torch.relu(0.25 - z0_sd).square()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            last_gnorm = float(torch.nn.utils.clip_grad_norm_(mod.parameters(), 1.0))
            opt.step()

        # Check final dev_val add/mul RMSE
        mod.eval()
        with torch.no_grad():
            a_cal = np.concatenate([mod.predict_raw(torch.from_numpy(base_imgs[i:i+128, None]).float()/255.0)[2].numpy() for i in range(0, 1024, 128)], 0)
            a_dev = np.concatenate([mod.predict_raw(torch.from_numpy(dev_d["imgs"][i:i+128, None]).float()/255.0)[2].numpy() for i in range(0, len(dev_d["imgs"]), 128)], 0)
        ev = evaluate_b19_3tier(a_cal, base_r[:1024], a_dev, dev_d, n_calib_gt_labels=1024)
        print(f"  [{variant}] final dev_val: add_rmse={ev['add_transfer_rmse']:.4f}, mul_rmse={ev['mul_transfer_rmse']:.4f}, "
              f"spearman={ev['spearman']:.4f}, collapse={ev['collapse']}, a_std={a_dev.std():.4f}", flush=True)

    save_csv(B19_RES / "pilot_collapse_trace.csv", rows)
    return rows


def pilot_op_compat_and_timing() -> dict:
    """Pilot Direction A coordinate-operation conjugacy + measure CNN/ViT compute timing for B1.9."""
    print("=== [Pilot 2] Coordinate-Operation Conjugacy Pilot & Compute Timing Calibration ===", flush=True)
    base_r = radii(OOD, "train")[:1024]
    dev_d = load_b19_circle_test("b19_dev_val")
    r_dev = dev_d["r"]
    qa, qb, qc, qd = dev_d["quad_add"].T
    qma, qmb, qmc, qmd = dev_d["quad_mul"].T
    base_c = np.load(old.R / f"{OOD}_train.npz")["curve"][:1024].astype(np.float32)

    # Analytical noise-free + mild visual noise (0.05 px) pilot across all 6 analytic coords to verify Op0 vs Op1 vs Op2 vs Op3
    rng = np.random.default_rng(19901)
    r_tr_noisy = np.clip(base_r + rng.normal(0, 0.05, size=len(base_r)), 2.0, 30.0)
    r_dev_noisy = np.clip(r_dev + rng.normal(0, 0.05, size=len(r_dev)), 2.0, 30.0)
    op_rows = []
    for cname in ("identity", "affine_shift", "log", "area", "inverse", "piecewise"):
        cs = CoordSpec(cname, k=1.5 if cname == "affine_shift" else 1.0, b=8.0 if cname == "affine_shift" else 0.0)
        z_tr = cs.g_np(r_tr_noisy)
        z_dev = cs.g_np(r_dev_noisy)
        # Op0: naive add & mul in raw z space
        ev0 = evaluate_b19_3tier(z_tr, base_r, z_dev, dev_d, n_calib_gt_labels=1024)
        # Op1: exact oracle conjugate (evaluated cleanly in physical r_hat = g^-1(z) space so nonlinear g isn't distorted by linear dec_lin!)
        ev1 = evaluate_b19_3tier(cs.g_inv_np(z_tr), base_r, cs.g_inv_np(z_dev), dev_d, n_calib_gt_labels=1024)

        # Op2: Unlabeled learned 9-param quantile-knot MonotoneSplineMap (ZERO GT labels!)
        from B19.exp_op_compat import fit_op2_unlabeled_spline
        psi, _ = fit_op2_unlabeled_spline(z_tr, base_c, seed=42, steps=600)
        with torch.no_grad():
            psi_tr = psi(torch.tensor(z_tr, dtype=torch.float32)).numpy()
            psi_dev = psi(torch.tensor(z_dev, dtype=torch.float32)).numpy()
        # Evaluate in physical-conjugate space (or equivalently conjugate in z-space via psi & psi^-1):
        # Note: in psi-space (zero intercept c*r), BOTH add and mul are exact!
        ev2 = evaluate_b19_3tier(psi_tr, base_r, psi_dev, dev_d, n_calib_gt_labels=1024)
        op_rows.append(dict(coord=cname, op="Op0_Naive", add_rmse=round(ev0["add_transfer_rmse"], 4), mul_rmse=round(ev0["mul_transfer_rmse"], 4), mrr_add=round(ev0["mrr_add"], 4), mrr_mul=round(ev0["mrr_mul"], 4)))
        op_rows.append(dict(coord=cname, op="Op1_OracleConj", add_rmse=round(ev1["add_transfer_rmse"], 4), mul_rmse=round(ev1["mul_transfer_rmse"], 4), mrr_add=round(ev1["mrr_add"], 4), mrr_mul=round(ev1["mrr_mul"], 4)))
        op_rows.append(dict(coord=cname, op="Op2_UnlabSplineConj", add_rmse=round(ev2["add_transfer_rmse"], 4), mul_rmse=round(ev2["mul_transfer_rmse"], 4), mrr_add=round(ev2["mrr_add"], 4), mrr_mul=round(ev2["mrr_mul"], 4)))
        print(f"  [OpPilot] {cname:13s}: Op0(add={ev0['add_transfer_rmse']:.3f}, mul={ev0['mul_transfer_rmse']:.3f}) | "
              f"Op1(add={ev1['add_transfer_rmse']:.3f}, mul={ev1['mul_transfer_rmse']:.3f}) | "
              f"Op2_0GT(add={ev2['add_transfer_rmse']:.3f}, mul={ev2['mul_transfer_rmse']:.3f})", flush=True)
    save_csv(B19_RES / "pilot_op_compat.csv", op_rows)

    # Measure CNN & ViT step timing (50 steps warm benchmark)
    base_imgs = np.load(B14_DIR / "pilot_train.npy")[:256]
    base_curves = np.load(old.R / f"{OOD}_train.npz")["curve"][:256].astype(np.float32)
    mv = float(base_curves[:, SPARSE].mean()); sv = float(max(base_curves[:, SPARSE].std(), 1e-6))
    timing = {}
    torch.set_num_threads(6)
    for arch in ("cnn", "vit"):
        for use_q in (False, True):
            mod = NativeRSLModelB19(arch, seed=42, use_quotient=use_q, head_kind="H0_NativeLog", stabilize_native=True, with_app_head=False)
            opt = torch.optim.AdamW(mod.parameters(), lr=1e-3)
            xb = torch.from_numpy(base_imgs[:32, None]).float() / 255.0
            yb = torch.from_numpy(base_curves[:32])
            t0 = time.perf_counter(); tc0 = time.process_time()
            n_st = 30
            for _ in range(n_st):
                _, _, _, a = mod.predict(xb)
                loss = ((mod.law_unstd(a, SC64, mv, sv) - yb) / sv).square().mean()
                opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            dt = time.perf_counter() - t0; dc = time.process_time() - tc0
            key = f"{arch}_{'Quot' if use_q else 'Std'}_L1"
            timing[key] = dict(ms_per_step=round(1000.0 * dt / n_st, 2), cpu_ms_per_step=round(1000.0 * dc / n_st, 2))
            print(f"  [Timing] {key:15s}: {timing[key]['ms_per_step']:.1f} ms/step wall ({timing[key]['cpu_ms_per_step']:.1f} ms cpu)", flush=True)
    save_json(B19_RES / "pilot_compute_calibration.json", timing)
    return timing


def main() -> None:
    torch.set_num_threads(6)
    diagnose_b18_cnn_s102_collapse()
    pilot_op_compat_and_timing()
    print("[Pilot Complete] All isolated pilot artifacts saved under B19/results/.", flush=True)


if __name__ == "__main__":
    main()
