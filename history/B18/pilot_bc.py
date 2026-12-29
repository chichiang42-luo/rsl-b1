"""Parallel Pilot B (From-Scratch Native Heads & Minimal Mechanisms + CNN/ViT Timing Calibration)
and Pilot C (Progressive Soft-Gated Co-Evolution Burn-in & WrongLaw Rejection) on isolated dev sets ONLY.

Uses ONLY pilot seeds (42, 43) and isolated dev splits (pilot_val, pilot_val_gap, pilot_val_vis).
Produces:
  - B18/results/pilot_minimal_mech.csv
  - B18/results/pilot_compute_calibration.json
  - B18/results/pilot_coevo.csv
"""
from __future__ import annotations

import math
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import torch

from B15.invert import invert_1d, make_ffun
from B16.common import (
    ARCH,
    B14_DIR,
    B16_DATA,
    OOD,
    SPARSE,
    build_head,
    load_cp,
    make_unstd_law,
    marginals_batch,
    old,
    probe,
    radii,
    rms,
    save_csv,
    save_json,
    solve_gn_log,
)
from B17.base5 import base_ckpt_path
from B17.common import EVEN_IDX, ODD_IDX, SC64, adaptive_multi_signal_gate, lr_cos
from B17.dir_d import _load_wrong_additive_law
from B18.common import (
    B18_RES,
    PILOT_SEEDS,
    NativeRSLModel,
    evaluate_predictions_3tier,
    forward_native,
    load_circle_test,
)

PILOT_B_CONFIGS = [
    ("Std_H0_DirectStruct", False, "H0_HistTanh", "L1_DirectStruct"),
    ("Std_H1_DirectStruct", False, "H1_RawAffine", "L1_DirectStruct"),
    ("Std_H2_DirectStruct", False, "H2_LogAffine", "L1_DirectStruct"),
    ("Std_H5_NativeLog", False, "H5_NativeLogCoord", "L1_DirectStruct"),
    ("Quot_H0_DirectStruct", True, "H0_HistTanh", "L1_DirectStruct"),
    ("Quot_H1_DirectStruct", True, "H1_RawAffine", "L1_DirectStruct"),
    ("Quot_H2_DirectStruct", True, "H2_LogAffine", "L1_DirectStruct"),
    ("Quot_H5_NativeRaw", True, "H5_NativeCoord", "L1_DirectStruct"),
    ("Quot_H5_NativeLog", True, "H5_NativeLogCoord", "L1_DirectStruct"),
    ("Quot_H1_SC_Answer", True, "H1_RawAffine", "L2_SC_Answer"),
    ("Quot_H2_SC_Answer", True, "H2_LogAffine", "L2_SC_Answer"),
    ("Quot_H1_SC_Curv", True, "H1_RawAffine", "L3_SC_CurvWeight"),
    ("Quot_H1_RelCompat", True, "H1_RawAffine", "L4_RelCompat"),
    ("Quot_H2_JointScratch", True, "H2_LogAffine", "L5_JointLawScratch"),
]


def _pilot_b_worker(args: tuple[str, int, str, bool, str, str, int, int]) -> list[dict]:
    arch, seed, tag, use_q, hkind, mech, steps, threads = args
    torch.set_num_threads(threads)
    tr_imgs = np.load(B14_DIR / "pilot_train.npy")
    tr_r = radii(OOD, "train")
    tr_c = np.load(old.R / f"{OOD}_train.npz")["curve"].astype(np.float32)
    tr_m = marginals_batch(tr_imgs)
    pool_g = np.load(B16_DATA / "sc_gap_left.npy")
    pool_gc = np.load(B16_DATA / "sc_gap_left_corr_curve.npy").astype(np.float32)
    pool_gm = marginals_batch(pool_g)

    all_m = np.concatenate([tr_m[:2048], pool_gm[:2048]], 0)
    m_mu, m_sd = all_m.mean(0, keepdims=True), np.clip(all_m.std(0, keepdims=True), 1e-6, None)
    tr_mt = torch.tensor((tr_m - m_mu) / m_sd, dtype=torch.float32)
    pl_mt = torch.tensor((pool_gm - m_mu) / m_sd, dtype=torch.float32)

    base_cp = load_cp(base_ckpt_path(arch, seed))
    f_state = {k.replace("head.F.", ""): v for k, v in base_cp["state"].items() if k.startswith("head.F.")}
    bmv, bsv = float(base_cp["mean"][0]), float(base_cp["sd"][0])

    mod = NativeRSLModel(arch, seed=seed, use_quotient=use_q, detrend_linear=True, head_kind=hkind, with_app_head=use_q)
    joint_law = (mech == "L5_JointLawScratch")
    if not joint_law:
        mod.F.load_state_dict(f_state)
        for p in mod.F.parameters():
            p.requires_grad_(False)
    law_fn = lambda a, sc: mod.law_unstd(a, sc, bmv, bsv)

    head_p = list(mod.readout.parameters()) + (list(mod.marg_app.parameters()) if mod.marg_app is not None else [])
    if joint_law:
        head_p = head_p + list(mod.F.parameters())
    params_groups = [{"params": list(mod.enc.parameters()), "lr": 5e-4}]
    if head_p:
        params_groups.append({"params": head_p, "lr": 3e-3})
    opt = torch.optim.AdamW(params_groups, weight_decay=1e-4)
    gen = torch.Generator().manual_seed(seed + 18900)
    n_b, n_p = len(tr_imgs), len(pool_g)

    t0_w = time.perf_counter()
    t0_c = time.process_time()
    for step in range(1, steps + 1):
        fac = lr_cos(step, steps, warmup=25)
        opt.param_groups[0]["lr"] = 5e-4 * fac
        if len(opt.param_groups) > 1:
            opt.param_groups[1]["lr"] = 3e-3 * fac

        ib = torch.randint(n_b, (16,), generator=gen).numpy()
        ip = torch.randint(n_p, (16,), generator=gen).numpy()
        xb = torch.from_numpy(np.concatenate([tr_imgs[ib], pool_g[ip]], 0)[:, None]).float() / 255.0
        yb = torch.from_numpy(np.concatenate([tr_c[ib], pool_gc[ip]], 0))
        mb = torch.cat([tr_mt[ib], pl_mt[ip]], 0)

        mod.train()
        z, zbs, zba, fiber = mod.encode(xb)
        if hkind in ("H5_NativeCoord", "H5_NativeLogCoord"):
            a_raw = mod.readout.forward_raw(z[:, : mod.readout_in_dim])
        else:
            a_raw = mod.readout.forward_raw(zbs)
        a_safe = a_raw.clamp(min=0.5, max=120.0)

        if mech in ("L1_DirectStruct", "L5_JointLawScratch"):
            loss = ((law_fn(a_safe, SC64) - yb) / bsv).square().mean() + 0.5 * torch.relu(0.5 - a_raw).square().mean()
            if joint_law:
                # Gauge anchor on base half so joint scratch F_phi never drifts!
                loss = loss + 0.05 * (a_safe[:16].log().mean() - math.log(12.0)).square()
        else:
            with torch.no_grad():
                g_out = adaptive_multi_signal_gate(law_fn, a_safe, yb, SC64, tau_val=0.002, max_split_diff=0.08, min_curv=1e-4, steps=5)
                a_star = g_out["a_star"]
                w = g_out["accept"]
                curv = g_out["curv"]
                if w.sum() < 1:
                    w = torch.ones_like(w)
            is_log = (hkind in ("H2_LogAffine", "H5_NativeLogCoord"))
            if is_log:
                pred_s, tgt_s = a_safe.log().squeeze(-1), a_star.log().squeeze(-1)
            else:
                pred_s, tgt_s = a_raw.squeeze(-1), a_star.squeeze(-1)
            if mech == "L2_SC_Answer":
                loss = (w * (pred_s - tgt_s).square()).sum() / w.sum()
            elif mech == "L3_SC_CurvWeight":
                cw = w * (curv / curv.mean().clamp(min=1e-6)).clamp(0.25, 4.0)
                loss = (cw * (pred_s - tgt_s).square()).sum() / cw.sum().clamp(min=1e-6)
            elif mech == "L4_RelCompat":
                perm = torch.randperm(len(pred_s), generator=gen)
                wp = w * w[perm]
                if wp.sum() < 1:
                    wp = torch.ones_like(wp)
                loss = (wp * ((pred_s - pred_s[perm]) - (tgt_s - tgt_s[perm])).square()).sum() / wp.sum()
                loss = loss + 0.2 * (pred_s[:16].mean() - tgt_s[:16].mean()).square()
            else:
                raise ValueError(mech)

        if use_q and mod.marg_app is not None:
            tgt_app = torch.cat([mb, fiber], dim=1)
            loss = loss + 0.5 * (mod.marg_app(zba) - tgt_app).square().mean()

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(mod.parameters(), 1.0)
        opt.step()

    wall_s = time.perf_counter() - t0_w
    cpu_s = time.process_time() - t0_c

    dev_gap = load_circle_test("pilot_val_gap")
    dev_vis = load_circle_test("pilot_val_vis")
    _, _, a_tr = forward_native(mod, tr_imgs[:2048])
    pb = mod.transparent_param_breakdown()
    out_rows = []
    for dev_name, dev_d in [("pilot_val_gap", dev_gap), ("pilot_val_vis", dev_vis)]:
        _, _, a_te = forward_native(mod, dev_d["imgs"])
        ev = evaluate_predictions_3tier(a_tr, tr_r[:2048], a_te, dev_d)
        ev.pop("e_add_vec", None)
        out_rows.append(dict(
            arch=arch, seed=seed, config=tag, use_quot=use_q, head=hkind, mech=mech,
            dev_test=dev_name, steps=steps, wall_s=round(wall_s, 2), cpu_s=round(cpu_s, 2),
            **pb, **ev,
        ))
    print(f"  [PilotB] {arch} s{seed} {tag:22s}: gap_add={out_rows[0]['add_transfer_rmse']:.3f} vis_add={out_rows[1]['add_transfer_rmse']:.3f} t={wall_s:.1f}s", flush=True)
    return out_rows


def run_pilot_c_coevo() -> pd.DataFrame:
    """Pilot C (CNN seeds 42, 43 on isolated pilot_val): Verify Progressive Soft-Gated Co-evolution breaks VeryWeak35/Random deadlock while rejecting WrongGroup_Additive64."""
    print("\n=== [Pilot C] Progressive Soft-Gated Co-Evolution Pilot (isolated pilot_val) ===", flush=True)
    torch.set_num_threads(6)
    tr_imgs = np.load(B14_DIR / "pilot_train.npy")
    tr_r = radii(OOD, "train")
    tr_c = np.load(old.R / f"{OOD}_train.npz")["curve"].astype(np.float32)
    va_imgs = np.load(B14_DIR / "pilot_val.npy")[:256]
    va_c = np.load(old.R / f"{OOD}_val.npz")["curve"][:256].astype(np.float32)
    pool_g = np.load(B16_DATA / "sc_gap_left.npy")
    pool_gc = np.load(B16_DATA / "sc_gap_left_corr_curve.npy").astype(np.float32)
    dev_gap = load_circle_test("pilot_val_gap")
    mv, sv = float(tr_c[:, SPARSE].mean()), float(max(tr_c[:, SPARSE].std(), 1e-6))

    rows = []
    for seed in PILOT_SEEDS:
        for init_kind in ("Random0", "VeryWeak35", "WrongAdditive"):
            mod = NativeRSLModel("cnn", seed=seed, use_quotient=False, head_kind="H2_LogAffine", with_app_head=False,
                                 law_kind="additive" if init_kind == "WrongAdditive" else "ratio")
            law_mv, law_sv = mv, sv
            if init_kind == "WrongAdditive":
                ah, _, amv, asv = _load_wrong_additive_law("cnn", seed, mv, sv)
                mod.F.load_state_dict(ah.F.state_dict())
                law_mv, law_sv = amv, asv
            law_fn = lambda a, sc, _m=mod, _mv=law_mv, _sv=law_sv: _m.law_unstd(a, sc, _mv, _sv)

            # Optional 35-step pre-init for VeryWeak35
            if init_kind == "VeryWeak35":
                opt0 = torch.optim.Adam(mod.parameters(), lr=1e-3)
                g0 = torch.Generator().manual_seed(seed + 18700)
                for _ in range(35):
                    ix = torch.randint(len(tr_imgs), (32,), generator=g0).numpy()
                    xb = torch.from_numpy(tr_imgs[ix, None]).float() / 255.0
                    yb = torch.from_numpy(tr_c[ix])
                    _, _, a0 = mod.predict_raw(xb)
                    loss0 = ((law_fn(a0, SC64[EVEN_IDX]) - yb[:, EVEN_IDX]) / law_sv).square().mean()
                    opt0.zero_grad(); loss0.backward(); opt0.step()

            # Progressive Soft-Gated Co-evolution (450 total steps):
            # Stage 0 (steps 1..150): Law + encoder warm-up on EVEN_IDX with gauge anchor (zero unverified feedback!)
            # Stage 1..3 (steps 151..450): Continuous credibility gamma(I) = sigmoid((tau - E_val)/T) * I(split<0.06) * I(curv>1e-3)
            #   opens self-correction feedback smoothly ONLY when held-out ODD_IDX residual drops below tau=0.0012!
            opt_eh = torch.optim.Adam([{"params": list(mod.readout.parameters()), "lr": 3e-3},
                                       {"params": list(mod.enc.parameters()), "lr": 3e-4}])
            opt_f = torch.optim.Adam(list(mod.F.parameters()), lr=4e-3)
            gen = torch.Generator().manual_seed(seed + 18750)
            y_va_odd = torch.tensor(va_c[:, ODD_IDX])
            x_va_t = torch.from_numpy(va_imgs[:, None]).float() / 255.0

            gamma_hist = []
            for step in range(1, 451):
                ib = torch.randint(len(tr_imgs), (16,), generator=gen).numpy()
                ip = torch.randint(len(pool_g), (16,), generator=gen).numpy()
                xb = torch.from_numpy(np.concatenate([tr_imgs[ib], pool_g[ip]], 0)[:, None]).float() / 255.0
                yb = torch.from_numpy(np.concatenate([tr_c[ib], pool_gc[ip]], 0))
                mod.train()
                _, _, a0 = mod.predict_raw(xb)
                a_safe = a0.clamp(min=0.5, max=120.0)

                if step <= 150:
                    # Stage 0: Independent law growth on EVEN_IDX (no unverified GN feedback)
                    loss = ((law_fn(a_safe[:16], SC64[EVEN_IDX]) - yb[:16, EVEN_IDX]) / law_sv).square().mean()
                    loss = loss + 0.05 * (a_safe[:16].log().mean() - math.log(12.0)).square()
                    gamma_hist.append(0.0)
                else:
                    with torch.no_grad():
                        g_out = adaptive_multi_signal_gate(law_fn, a_safe, yb, SC64, tau_val=0.0012, max_split_diff=0.06, min_curv=1e-3, steps=5)
                        # Continuous soft credibility in [0, 1]
                        soft_res = torch.sigmoid((0.0012 - g_out["res_val"]) / 0.0003)
                        valid_ok = ((g_out["split_diff"] < 0.06) & (g_out["curv"] > 1e-3)).float()
                        gamma = soft_res * valid_ok
                        gamma_hist.append(float(gamma.mean()))
                        # Use self-corrected a_star (anchored) to update F_phi cleanly when credible!
                        a_for_f = torch.where(gamma[:, None] > 0.5, g_out["a_star"], a_safe.detach())
                        shift = math.log(12.0) - a_for_f[:16].log().mean()
                        a_anc = (a_for_f.log() + shift).exp()
                    loss_f = ((law_fn(a_anc, SC64[EVEN_IDX]) - yb[:, EVEN_IDX]) / law_sv).square().mean()
                    if gamma.sum() > 0.1:
                        q0 = a_safe.log().squeeze(-1)
                        qs = g_out["a_star"].log().squeeze(-1)
                        loss_eh = (gamma * (q0 - qs).square()).sum() / gamma.sum()
                        loss = loss_f + loss_eh
                    else:
                        # Still let F try to improve on base alone (testing if wrong group can ever cheat the gate!)
                        loss = loss_f

                opt_eh.zero_grad(set_to_none=True); opt_f.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(mod.parameters(), 1.0)
                opt_eh.step(); opt_f.step()

            # Evaluate held-out ODD_IDX residual on pilot_val + dev_gap transfer!
            mod.eval()
            with torch.no_grad():
                _, _, av = mod.predict_raw(x_va_t)
                a_ev, _, _ = solve_gn_log(law_fn, av, torch.tensor(va_c[:, EVEN_IDX]), SC64[EVEN_IDX], steps=8)
                odd_res = float((law_fn(a_ev, SC64[ODD_IDX]) - y_va_odd).square().mean())
            _, _, a_tr = forward_native(mod, tr_imgs[:2048])
            _, _, a_dg = forward_native(mod, dev_gap["imgs"])
            ev = evaluate_predictions_3tier(a_tr, tr_r[:2048], a_dg, dev_gap)
            rows.append(dict(
                seed=seed, init_kind=init_kind, odd_holdout_resid=round(odd_res, 6),
                gamma_late_mean=round(float(np.mean(gamma_hist[-100:])), 4),
                dev_gap_add_rmse=round(ev["add_transfer_rmse"], 4),
                dev_gap_mrr=round(ev["mrr_add"], 4),
            ))
            print(f"  [PilotC] s{seed} {init_kind:14s}: odd_res={odd_res:.5f} gamma_late={np.mean(gamma_hist[-100:]):.3f} dev_gap={ev['add_transfer_rmse']:.3f}", flush=True)

    df = save_csv(B18_RES / "pilot_coevo.csv", rows)
    return df


def main() -> None:
    t0 = time.perf_counter()
    steps = 300
    jobs = [(arch, seed, tag, uq, hk, mech, steps, 3)
            for arch in ARCH for seed in PILOT_SEEDS for (tag, uq, hk, mech) in PILOT_B_CONFIGS]
    print(f"=== [Pilot B] Launching {len(jobs)} parallel pilot runs ({steps} steps, 2 workers x 3 threads) ===", flush=True)
    all_rows = []
    with ProcessPoolExecutor(max_workers=2) as pool:
        for res in pool.map(_pilot_b_worker, jobs):
            all_rows.extend(res)

    df = save_csv(B18_RES / "pilot_minimal_mech.csv", all_rows)
    print("\n=== PILOT B SUMMARY: pilot_val_gap (2-seed mean) ===")
    print(df[df.dev_test == "pilot_val_gap"].groupby(["arch", "config"])[["single_rmse", "add_transfer_rmse", "mul_transfer_rmse", "mrr_add", "illegal_single_rate", "wall_s"]].mean().round(4).to_string())
    print("\n=== PILOT B SUMMARY: pilot_val_vis (2-seed mean) ===")
    print(df[df.dev_test == "pilot_val_vis"].groupby(["arch", "config"])[["single_rmse", "add_transfer_rmse", "mrr_add", "wall_s"]].mean().round(4).to_string())

    # Exact per-step compute timing calibration separately for CNN & ViT
    cal = {}
    for (arch, cfg), grp in df[df.dev_test == "pilot_val_gap"].groupby(["arch", "config"]):
        mw = float(grp["wall_s"].mean())
        mc = float(grp["cpu_s"].mean())
        cal[f"{arch}|{cfg}"] = dict(wall_s=round(mw, 3), cpu_s=round(mc, 3), ms_per_step=round(mw * 1000.0 / steps, 3))
    save_json(B18_RES / "pilot_compute_calibration.json", cal)

    run_pilot_c_coevo()
    print(f"\n[Pilot B & C Complete] Total wall time: {(time.perf_counter()-t0)/60:.2f} min.", flush=True)


if __name__ == "__main__":
    main()
