"""Phase 1-2 Isolated Pilot Experiments (STRICTLY isolated from all formal test sets and formal fresh seeds 101..105).

Uses ONLY pilot seeds (42, 43) and isolated dev splits:
  - B14/pilot_val ([5,12) U (18,24])
  - B17/data/pilot_val_gap ([15, 18], zero overlap with formal gap_right)
  - B17/data/pilot_val_vis (compound visual shifts, zero overlap with formal visual tests)

Produces:
  - B18/results/pilot_head_causal.csv
  - B18/results/pilot_minimal_mech.csv
  - B18/results/pilot_coevo.csv
  - B18/results/pilot_compute_calibration.json
"""
from __future__ import annotations

import math
import time

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import Ridge
from torch import nn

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
from B17.common import (
    B17_W,
    EVEN_IDX,
    ODD_IDX,
    QuotientB17Model,
    SC64,
    adaptive_multi_signal_gate,
    build_standard_model,
    fit_select_ridge,
    lr_cos,
)
from B17.dir_ab import ab_ckpt, forward_std
from B17.dir_c import forward_vis_model, vis_ckpt
from B18.common import (
    B18_RES,
    PILOT_SEEDS,
    NativeRSLModel,
    ReadoutHead,
    evaluate_predictions_3tier,
    forward_native,
    load_circle_test,
)


def fit_frozen_head_unlabeled(
    head_kind: str,
    Z_fit: np.ndarray,
    a_star: np.ndarray,
    Y_fit: np.ndarray,
    law_fn,
    sv: float,
    train_signal: str = "pseudo",
    seed: int = 42,
    steps: int = 400,
) -> ReadoutHead:
    """Train readout head H1-H4 strictly WITHOUT ground-truth labels on frozen embeddings."""
    in_dim = Z_fit.shape[1]
    head = ReadoutHead(head_kind, in_dim, seed=seed)

    # Closed-form optimal Ridge init/solution for H1 & H2 under pseudo-target regression (convex & exact!)
    if train_signal == "pseudo" and head_kind in ("H1_RawAffine", "H2_LogAffine"):
        tgt = a_star.ravel() if head_kind == "H1_RawAffine" else np.log(np.clip(a_star.ravel(), 0.25, None))
        reg = Ridge(alpha=1.0).fit(Z_fit, tgt)
        with torch.no_grad():
            head.net.weight.copy_(torch.tensor(reg.coef_[None, :], dtype=torch.float32))
            head.net.bias.copy_(torch.tensor([reg.intercept_], dtype=torch.float32))
        return head

    # Gradient optimization for H3, H4, or direct structural loss through F_phi
    Z_t = torch.tensor(Z_fit, dtype=torch.float32)
    a_t = torch.tensor(a_star.reshape(-1, 1), dtype=torch.float32)
    Y_t = torch.tensor(Y_fit, dtype=torch.float32)
    opt = torch.optim.Adam(head.parameters(), lr=1e-2)
    gen = torch.Generator().manual_seed(seed + 18800)
    n = len(Z_fit)
    for step in range(1, steps + 1):
        fac = lr_cos(step, steps, warmup=20)
        opt.param_groups[0]["lr"] = 1e-2 * fac
        ix = torch.randint(n, (64,), generator=gen)
        zb = Z_t[ix]
        if train_signal == "direct_struct":
            a_pred = head.forward_for_law(zb)
            loss = ((law_fn(a_pred, SC64) - Y_t[ix]) / sv).square().mean()
        else:
            a_pred = head.forward_raw(zb)
            if head_kind == "H2_LogAffine":
                loss = (a_pred.clamp(min=1e-4).log() - a_t[ix].clamp(min=1e-4).log()).square().mean()
            else:
                loss = (a_pred - a_t[ix]).square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 2.0)
        opt.step()
    return head


def run_pilot_head_causal() -> pd.DataFrame:
    """Pilot A: Frozen B1.7 encoder head replacement on isolated pilot_val_gap & pilot_val_vis."""
    print("=== [Pilot A] Frozen B1.7 Encoder Head Causal Intervention (dev sets only) ===", flush=True)
    tr_imgs = np.load(B14_DIR / "pilot_train.npy")
    tr_r = radii(OOD, "train")
    tr_c = np.load(old.R / f"{OOD}_train.npz")["curve"].astype(np.float32)
    va_imgs = np.load(B14_DIR / "pilot_val.npy")
    va_r = radii(OOD, "val")
    pool_g = np.load(B16_DATA / "sc_gap_left.npy")
    pool_gc = np.load(B16_DATA / "sc_gap_left_corr_curve.npy").astype(np.float32)
    pool_v = np.load(B16_DATA / "sc_vis_bp.npy")
    pool_vc = np.load(B16_DATA / "sc_vis_bp_corr_curve.npy").astype(np.float32)

    dev_gap = load_circle_test("pilot_val_gap")
    dev_vis = load_circle_test("pilot_val_vis")
    rows = []

    for arch in ARCH:
        for seed in PILOT_SEEDS:
            # 1. Standard encoders (Base, RSL-Unified) -> evaluated on pilot_val_gap
            for enc_name, ckpt_p in [
                ("Std_Base", base_ckpt_path(arch, seed)),
                ("Std_RSL-Unified", ab_ckpt("primary", arch, seed, "RSL-Unified", 800)),
            ]:
                cp = load_cp(ckpt_p)
                mv, sv = float(cp["mean"][0]), float(cp["sd"][0])
                mod = build_standard_model(arch, seed)
                mod.load_state_dict(cp["state"], strict=False)
                mod.eval()
                law = make_unstd_law(mod.head, mv, sv, kind="ratio")

                with torch.no_grad():
                    def enc_all(imgs):
                        zs, zbs, a0s = [], [], []
                        for i in range(0, len(imgs), 128):
                            xb = torch.from_numpy(imgs[i : i + 128, None]).float() / 255.0
                            z, zb = mod.encode(xb)
                            a0 = mod.head.scale(mod.head.h(zb))
                            zs.append(z.numpy()); zbs.append(zb.numpy()); a0s.append(a0.numpy())
                        return np.concatenate(zs, 0), np.concatenate(zbs, 0), np.concatenate(a0s, 0)

                    z_tr, zb_tr, a0_tr = enc_all(tr_imgs)
                    z_va, zb_va, _ = enc_all(va_imgs)
                    z_pl, zb_pl, a0_pl = enc_all(pool_g)
                    z_dv, zb_dv, a0_dv = enc_all(dev_gap["imgs"])

                # Compute unlabeled GN-log-5 pseudo-targets on base + pool_g (ZERO GT labels!)
                Z_fit = np.concatenate([zb_tr, zb_pl], 0)
                A0_fit = np.concatenate([a0_tr, a0_pl], 0)
                Y_fit = np.concatenate([tr_c, pool_gc], 0)
                a_star_all, _, _ = solve_gn_log(law, torch.tensor(A0_fit), torch.tensor(Y_fit), SC64, steps=5)
                a_star_np = a_star_all.numpy()

                def log_res(hname, sig, a_cal, a_te, sup_flag=False):
                    ev = evaluate_predictions_3tier(a_cal, tr_r, a_te, dev_gap)
                    ev.pop("e_add_vec", None)
                    rows.append(dict(arch=arch, seed=seed, encoder=enc_name, dev_test="pilot_val_gap",
                                     head=hname, train_signal=sig, uses_gt_train=sup_flag, **ev))

                # H0 historical
                log_res("H0_HistTanh", "b17_ckpt", a0_tr, a0_dv)
                # H1-H4 unlabeled pseudo & direct_struct
                for hk in ("H1_RawAffine", "H2_LogAffine", "H3_Softplus", "H4_Monotone"):
                    for sig in ("pseudo", "direct_struct"):
                        if hk in ("H3_Softplus", "H4_Monotone") and sig == "direct_struct":
                            continue  # keep pilot concise; test both for H1/H2
                        h = fit_frozen_head_unlabeled(hk, Z_fit, a_star_np, Y_fit, law, sv, train_signal=sig, seed=seed)
                        with torch.no_grad():
                            ac = h.forward_raw(torch.tensor(zb_tr)).numpy()
                            at = h.forward_raw(torch.tensor(zb_dv)).numpy()
                        log_res(hk, sig, ac, at)
                # H5a raw coord 0, H5b unsupervised PCA1, H5c B17 lin_rel
                log_res("H5a_Coord0", "none", zb_tr[:, 0:1], zb_dv[:, 0:1])
                zc = zb_tr - zb_tr.mean(0, keepdims=True)
                _, _, vh = np.linalg.svd(zc[:2048], full_matrices=False)
                pc1 = vh[0]
                p_tr = zc @ pc1
                p_dv = (zb_dv - zb_tr.mean(0, keepdims=True)) @ pc1
                if np.corrcoef(p_tr, a_star_np[: len(tr_r), 0])[0, 1] < 0:
                    p_tr, p_dv = -p_tr, -p_dv
                log_res("H5b_UnlabeledPCA1", "unlabeled_pca", p_tr[:, None], p_dv[:, None])
                if enc_name == "Std_RSL-Unified":
                    with torch.no_grad():
                        lr_tr = mod.lin_rel(torch.tensor(zb_tr)).exp().numpy()
                        lr_dv = mod.lin_rel(torch.tensor(zb_dv)).exp().numpy()
                    log_res("H5c_B17LinRel", "b17_unlabeled_linrel", lr_tr, lr_dv)
                # H6 diagnostic supervised Ridge
                mu_s, sd_s, reg_s = fit_select_ridge(z_tr, tr_r, z_va, va_r)
                log_res("H6_DiagSupRidge", "supervised_gt", reg_s.predict((z_tr - mu_s) / sd_s)[:, None],
                        reg_s.predict((z_dv - mu_s) / sd_s)[:, None], sup_flag=True)

            # 2. Quotient encoder (B1.7 RSL-Quotient) -> evaluated on BOTH pilot_val_gap AND pilot_val_vis!
            qcp = load_cp(vis_ckpt(arch, seed, "RSL-Quotient", 1200))
            mv, sv = float(qcp["mean"][0]), float(qcp["sd"][0])
            qm = QuotientB17Model(arch, seed=seed, detrend_linear=True)
            qm.load_state_dict(qcp["state"])
            qm.eval()
            law_q = lambda a, sc: qm.law_unstd(a, sc, mv, sv)
            _, zs_tr, a0_tr = forward_vis_model(qm, tr_imgs, True)
            _, zs_va, _ = forward_vis_model(qm, va_imgs, True)
            _, zs_pv, a0_pv = forward_vis_model(qm, pool_v, True)
            _, zs_dg, a0_dg = forward_vis_model(qm, dev_gap["imgs"], True)
            _, zs_dv, a0_dv = forward_vis_model(qm, dev_vis["imgs"], True)

            # Unlabeled GN-log-5 on base + sc_vis_bp (note: ZERO [12, 18] gap images in pool_v!)
            Z_qfit = np.concatenate([zs_tr, zs_pv], 0)
            A0_qfit = np.concatenate([a0_tr, a0_pv], 0)
            Y_qfit = np.concatenate([tr_c, pool_vc], 0)
            a_star_q, _, _ = solve_gn_log(law_q, torch.tensor(A0_qfit), torch.tensor(Y_qfit), SC64, steps=5)
            a_star_qnp = a_star_q.numpy()

            for dev_name, dev_d, zs_te, a0_te in [
                ("pilot_val_gap", dev_gap, zs_dg, a0_dg),
                ("pilot_val_vis", dev_vis, zs_dv, a0_dv),
            ]:
                def log_q(hname, sig, a_cal, a_te, sup_flag=False):
                    ev = evaluate_predictions_3tier(a_cal, tr_r, a_te, dev_d)
                    ev.pop("e_add_vec", None)
                    rows.append(dict(arch=arch, seed=seed, encoder="Quot_RSL-Quotient", dev_test=dev_name,
                                     head=hname, train_signal=sig, uses_gt_train=sup_flag, **ev))

                log_q("H0_HistTanh", "b17_ckpt", a0_tr, a0_te)
                for hk in ("H1_RawAffine", "H2_LogAffine", "H3_Softplus", "H4_Monotone"):
                    for sig in ("pseudo", "direct_struct"):
                        if hk in ("H3_Softplus", "H4_Monotone") and sig == "direct_struct":
                            continue
                        h = fit_frozen_head_unlabeled(hk, Z_qfit, a_star_qnp, Y_qfit, law_q, sv, train_signal=sig, seed=seed)
                        with torch.no_grad():
                            ac = h.forward_raw(torch.tensor(zs_tr)).numpy()
                            at = h.forward_raw(torch.tensor(zs_te)).numpy()
                        log_q(hk, sig, ac, at)
                with torch.no_grad():
                    lr_tr = qm.lin_rel(torch.tensor(zs_tr)).exp().numpy()
                    lr_te = qm.lin_rel(torch.tensor(zs_te)).exp().numpy()
                log_q("H5c_B17LinRel", "b17_unlabeled_linrel", lr_tr, lr_te)
                mu_s, sd_s, reg_s = fit_select_ridge(zs_tr, tr_r, zs_va, va_r)
                log_q("H6_DiagSupRidge", "supervised_gt", reg_s.predict((zs_tr - mu_s) / sd_s)[:, None],
                      reg_s.predict((zs_te - mu_s) / sd_s)[:, None], sup_flag=True)

    df = save_csv(B18_RES / "pilot_head_causal.csv", rows)
    print(df.groupby(["arch", "encoder", "dev_test", "head", "train_signal"])[["single_rmse", "add_transfer_rmse", "mul_transfer_rmse", "mrr_add", "illegal_single_rate"]].mean().round(4).to_string())
    return df


def run_pilot_minimal_and_timing() -> tuple[pd.DataFrame, dict]:
    """Pilot B: From-scratch minimal mechanism & native head pilot (500 steps, seeds 42-43) + exact CNN/ViT compute timing calibration."""
    print("\n=== [Pilot B] Minimal Mechanism & Native From-Scratch Pilot + Compute Calibration ===", flush=True)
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

    mv, sv = float(tr_c[:, SPARSE].mean()), float(max(tr_c[:, SPARSE].std(), 1e-6))
    dev_gap = load_circle_test("pilot_val_gap")
    dev_vis = load_circle_test("pilot_val_vis")

    # Test concise high-signal candidate set on pilot_val_gap & pilot_val_vis
    configs = [
        # tag, use_quot, head_kind, mech
        ("Std_H0_DirectStruct", False, "H0_HistTanh", "L1_DirectStruct"),
        ("Std_H1_DirectStruct", False, "H1_RawAffine", "L1_DirectStruct"),
        ("Std_H2_DirectStruct", False, "H2_LogAffine", "L1_DirectStruct"),
        ("Std_H5_NativeCoord", False, "H5_NativeCoord", "L1_DirectStruct"),
        ("Quot_H0_DirectStruct", True, "H0_HistTanh", "L1_DirectStruct"),
        ("Quot_H1_DirectStruct", True, "H1_RawAffine", "L1_DirectStruct"),
        ("Quot_H2_DirectStruct", True, "H2_LogAffine", "L1_DirectStruct"),
        ("Quot_H5_NativeCoord", True, "H5_NativeCoord", "L1_DirectStruct"),
        ("Quot_H1_SC_Answer", True, "H1_RawAffine", "L2_SC_Answer"),
        ("Quot_H1_SC_Curv", True, "H1_RawAffine", "L3_SC_CurvWeight"),
        ("Quot_H1_RelCompat", True, "H1_RawAffine", "L4_RelCompat"),
    ]

    rows = []
    timing = {}
    steps = 400
    n_b, n_p = len(tr_imgs), len(pool_g)

    for arch in ARCH:
        for seed in PILOT_SEEDS:
            # Share base learned F_phi for fast isolated mechanism comparison (also test joint F learning for L1/L5!)
            base_cp = load_cp(base_ckpt_path(arch, seed))
            f_state = {k.replace("head.F.", ""): v for k, v in base_cp["state"].items() if k.startswith("head.F.")}
            bmv, bsv = float(base_cp["mean"][0]), float(base_cp["sd"][0])

            for tag, use_q, hkind, mech in configs:
                mod = NativeRSLModel(arch, seed=seed, use_quotient=use_q, detrend_linear=True, head_kind=hkind, with_app_head=use_q)
                mod.F.load_state_dict(f_state)
                for p in mod.F.parameters():
                    p.requires_grad_(False)
                law_fn = lambda a, sc: mod.law_unstd(a, sc, bmv, bsv)

                head_p = list(mod.readout.parameters()) + (list(mod.marg_app.parameters()) if mod.marg_app is not None else [])
                params_groups = [{"params": list(mod.enc.parameters()), "lr": 5e-4}]
                if head_p:
                    params_groups.append({"params": head_p, "lr": 3e-3})
                opt = torch.optim.Adam(params_groups)
                gen = torch.Generator().manual_seed(seed + 18900)

                t0_wall = time.perf_counter()
                t0_cpu = time.process_time()
                for step in range(1, steps + 1):
                    fac = lr_cos(step, steps, warmup=30)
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
                    if hkind == "H5_NativeCoord":
                        a_raw = mod.readout.forward_raw(z[:, : mod.readout_in_dim])
                    else:
                        a_raw = mod.readout.forward_raw(zbs)
                    a_safe = a_raw.clamp(min=0.5, max=120.0)

                    if mech == "L1_DirectStruct":
                        loss_main = ((law_fn(a_safe, SC64) - yb) / bsv).square().mean()
                        # Tiny positivity barrier only if raw drops below 0.5 (keeps gradient alive for H1/H5!)
                        neg_pen = torch.relu(0.5 - a_raw).square().mean()
                        loss = loss_main + 0.5 * neg_pen
                    else:
                        with torch.no_grad():
                            g_out = adaptive_multi_signal_gate(law_fn, a_safe, yb, SC64, tau_val=0.002, max_split_diff=0.08, min_curv=1e-4, steps=5)
                            a_star = g_out["a_star"]
                            w = g_out["accept"]
                            curv = g_out["curv"]
                            if w.sum() < 1:
                                w = torch.ones_like(w)
                        if mech == "L2_SC_Answer":
                            loss = (w * (a_raw.squeeze(-1) - a_star.squeeze(-1)).square()).sum() / w.sum()
                        elif mech == "L3_SC_CurvWeight":
                            cw = w * (curv / curv.mean().clamp(min=1e-6)).clamp(0.25, 4.0)
                            loss = (cw * (a_raw.squeeze(-1) - a_star.squeeze(-1)).square()).sum() / cw.sum().clamp(min=1e-6)
                        elif mech == "L4_RelCompat":
                            perm = torch.randperm(len(a_raw), generator=gen)
                            wp = w * w[perm]
                            if wp.sum() < 1:
                                wp = torch.ones_like(wp)
                            da = a_raw.squeeze(-1) - a_raw.squeeze(-1)[perm]
                            da_s = a_star.squeeze(-1) - a_star.squeeze(-1)[perm]
                            l_rel = (wp * (da - da_s).square()).sum() / wp.sum()
                            l_anc = (a_raw[:16].mean() - a_star[:16].mean()).square()
                            loss = l_rel + 0.2 * l_anc
                        else:
                            raise ValueError(mech)

                    if use_q and mod.marg_app is not None:
                        tgt_app = torch.cat([mb, fiber], dim=1)
                        loss = loss + 0.5 * (mod.marg_app(zba) - tgt_app).square().mean()

                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(mod.parameters(), 1.0)
                    opt.step()

                wall_s = time.perf_counter() - t0_wall
                cpu_s = time.process_time() - t0_cpu
                timing.setdefault(f"{arch}_{tag}", []).append(dict(wall_s=wall_s, cpu_s=cpu_s))

                _, _, a_tr = forward_native(mod, tr_imgs)
                for dev_name, dev_d in [("pilot_val_gap", dev_gap), ("pilot_val_vis", dev_vis)]:
                    _, _, a_te = forward_native(mod, dev_d["imgs"])
                    ev = evaluate_predictions_3tier(a_tr, tr_r, a_te, dev_d)
                    ev.pop("e_add_vec", None)
                    pb = mod.transparent_param_breakdown()
                    rows.append(dict(arch=arch, seed=seed, config=tag, use_quot=use_q, head=hkind, mech=mech,
                                     dev_test=dev_name, steps=steps, wall_s=round(wall_s, 2), cpu_s=round(cpu_s, 2),
                                     **pb, **ev))
            print(f"  Pilot B finished {arch} seed={seed}", flush=True)

    df = save_csv(B18_RES / "pilot_minimal_mech.csv", rows)
    print(df[df.dev_test == "pilot_val_gap"].groupby(["arch", "config"])[["single_rmse", "add_transfer_rmse", "mrr_add", "illegal_single_rate", "wall_s"]].mean().round(4).to_string())

    # Summarize per-step timing calibration separately for CNN and ViT
    cal = {}
    for k, v in timing.items():
        cal[k] = dict(
            mean_wall_s=round(float(np.mean([x["wall_s"] for x in v])), 3),
            mean_cpu_s=round(float(np.mean([x["cpu_s"] for x in v])), 3),
            ms_per_step=round(float(np.mean([x["wall_s"] for x in v])) * 1000.0 / steps, 3),
        )
    save_json(B18_RES / "pilot_compute_calibration.json", cal)
    return df, cal


def main() -> None:
    torch.set_num_threads(6)
    t0 = time.perf_counter()
    run_pilot_head_causal()
    run_pilot_minimal_and_timing()
    print(f"\n[Pilot Phase 1-2 Complete] Total wall time: {(time.perf_counter()-t0)/60:.2f} min.", flush=True)


if __name__ == "__main__":
    main()
