"""Formal Direction A1-A2: Causal Prediction Head Replacement on Frozen B1.7 Encoders (CNN & ViT, 5 seeds 42..46).

Tests H0..H5 (strictly unlabeled training via F_phi / GN-log-5) + H6 (diagnostic supervised reference)
on BOTH Standard B1.7 encoders (Base, ContStruct, SC-Learned, RSL-Unified) AND Quotient B1.7 encoders (RSL-Quotient).

Produces:
  - B18/results/head_causal.csv
  - B18/results/head_causal_hier_ci.json
  - B18/results/head_causal_resources.json
  - B18/weights/hc_*.pt
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import Ridge

from B16.common import (
    ARCH,
    B14_DIR,
    B16_DATA,
    OOD,
    load_cp,
    make_unstd_law,
    old,
    radii,
    save_csv,
    save_json,
    sha,
    solve_gn_log,
)
from B17.base5 import base_ckpt_path
from B17.common import (
    QuotientB17Model,
    SC64,
    SEEDS5,
    build_standard_model,
    fit_select_ridge,
    lr_cos,
)
from B17.dir_ab import ab_ckpt
from B17.dir_c import forward_vis_model, vis_ckpt
from B18.common import (
    B18_DIR,
    B18_RES,
    B18_W,
    ReadoutHead,
    evaluate_predictions_3tier,
    hierarchical_bootstrap_ci,
    load_circle_test,
)

STD_TESTS = ["fresh", "gap_left", "gap_right", "gap", "gap_extrap_lo", "gap_extrap_hi", "indep_render_fresh"]
QUOT_TESTS = [
    "disk", "background", "foreground", "contrast", "gradient", "position", "mixed",
    "vis_nonlin_bg", "vis_local_illum", "gap_left", "gap_right", "gap", "vis_gap_combo",
]


def fit_unlabeled_head(
    head_kind: str,
    Z_fit: np.ndarray,
    a_star: np.ndarray,
    Y_fit: np.ndarray,
    law_fn,
    sv: float,
    signal: str,
    seed: int,
    steps: int = 500,
) -> tuple[ReadoutHead, float, float]:
    """Fit H1-H4 strictly WITHOUT ground-truth labels on frozen encoder embeddings."""
    t0_w = time.perf_counter()
    t0_c = time.process_time()
    in_dim = Z_fit.shape[1]
    head = ReadoutHead(head_kind, in_dim, seed=seed)

    if signal in ("pseudo_base_pool", "pseudo_base_only") and head_kind in ("H1_RawAffine", "H2_LogAffine"):
        X64 = Z_fit.astype(np.float64)
        tgt = a_star.ravel().astype(np.float64) if head_kind == "H1_RawAffine" else np.log(np.clip(a_star.ravel().astype(np.float64), 0.25, None))
        # Select Ridge alpha strictly by unlabeled internal 5-fold / 10% holdout of pseudo-targets (ZERO GT labels!)
        n_val = max(64, len(X64) // 10)
        best_reg, best_mse = None, 1e18
        for alpha in (0.1, 1.0, 10.0, 100.0):
            reg = Ridge(alpha=alpha).fit(X64[:-n_val], tgt[:-n_val])
            err = float(np.mean((reg.predict(X64[-n_val:]) - tgt[-n_val:]) ** 2))
            if err < best_mse:
                best_mse, best_reg = err, reg
        reg_final = Ridge(alpha=best_reg.alpha).fit(X64, tgt)
        with torch.no_grad():
            head.net.weight.copy_(torch.tensor(reg_final.coef_[None, :], dtype=torch.float32))
            head.net.bias.copy_(torch.tensor([reg_final.intercept_], dtype=torch.float32))
        return head, time.perf_counter() - t0_w, time.process_time() - t0_c

    # Gradient optimization for H3_Softplus, H4_Monotone, or direct_struct via F_phi
    Z_t = torch.tensor(Z_fit, dtype=torch.float32)
    a_t = torch.tensor(a_star.reshape(-1, 1), dtype=torch.float32)
    Y_t = torch.tensor(Y_fit, dtype=torch.float32)
    opt = torch.optim.Adam(head.parameters(), lr=1e-2)
    gen = torch.Generator().manual_seed(seed + 18810)
    n = len(Z_fit)
    for step in range(1, steps + 1):
        fac = lr_cos(step, steps, warmup=25)
        opt.param_groups[0]["lr"] = 1e-2 * fac
        ix = torch.randint(n, (64,), generator=gen)
        zb = Z_t[ix]
        if signal == "direct_struct":
            a_raw = head.forward_raw(zb)
            a_safe = a_raw.clamp(min=0.5, max=120.0)
            loss = ((law_fn(a_safe, SC64) - Y_t[ix]) / sv).square().mean() + 0.5 * torch.relu(0.5 - a_raw).square().mean()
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
    return head, time.perf_counter() - t0_w, time.process_time() - t0_c


def run_head_causal(fresh: bool = False) -> None:
    torch.set_num_threads(6)
    t_start = time.perf_counter()
    proto_sha = sha(B18_DIR / "protocol.md") if (B18_DIR / "protocol.md").exists() else "pre_protocol"

    tr_imgs = np.load(B14_DIR / "pilot_train.npy")
    tr_r = radii(OOD, "train")
    tr_c = np.load(old.R / f"{OOD}_train.npz")["curve"].astype(np.float32)
    va_imgs = np.load(B14_DIR / "pilot_val.npy")
    va_r = radii(OOD, "val")

    pool_g = np.load(B16_DATA / "sc_gap_left.npy")
    pool_gc = np.load(B16_DATA / "sc_gap_left_corr_curve.npy").astype(np.float32)
    pool_v = np.load(B16_DATA / "sc_vis_bp.npy")
    pool_vc = np.load(B16_DATA / "sc_vis_bp_corr_curve.npy").astype(np.float32)

    all_test_names = sorted(set(STD_TESTS + QUOT_TESTS))
    test_cache = {t: load_circle_test(t) for t in all_test_names}

    rows = []
    hier_err_store: dict[tuple, list[np.ndarray]] = {}
    run_log = []
    hc_cache_dir = B18_DIR / "logs" / "hc_seed_cache"
    hc_cache_dir.mkdir(parents=True, exist_ok=True)

    for arch in ARCH:
        for seed in SEEDS5:
            sc_path = hc_cache_dir / f"hc_{arch}_{seed}.npz"
            rj_path = hc_cache_dir / f"hc_{arch}_{seed}.json"
            if (not fresh) and sc_path.exists() and rj_path.exists():
                import json as _json
                cached = _json.loads(rj_path.read_text(encoding="utf-8"))
                rows.extend(cached["rows"])
                run_log.extend(cached["run_log"])
                with np.load(sc_path) as zerr:
                    for k_str in zerr.files:
                        hier_err_store.setdefault(tuple(k_str.split("|")), []).append(zerr[k_str])
                print(f"[HeadCausal] Loaded cached {arch} seed={seed}", flush=True)
                continue
            seed_rows = []
            seed_log = []
            seed_errs: dict[str, np.ndarray] = {}
            # --- Part 1: Frozen Standard B1.7 Encoders ---
            std_specs = [
                ("Std_Base", base_ckpt_path(arch, seed)),
                ("Std_ContStruct", ab_ckpt("primary", arch, seed, "ContStruct", 800)),
                ("Std_SC-Learned", ab_ckpt("primary", arch, seed, "SC-Learned", 800)),
                ("Std_RSL-Unified", ab_ckpt("primary", arch, seed, "RSL-Unified", 800)),
            ]
            for enc_name, ckpt_p in std_specs:
                ec_npz = hc_cache_dir / f"hc_{arch}_{seed}_{enc_name}.npz"
                ec_json = hc_cache_dir / f"hc_{arch}_{seed}_{enc_name}.json"
                if (not fresh) and ec_npz.exists() and ec_json.exists():
                    import json as _json
                    cd = _json.loads(ec_json.read_text(encoding="utf-8"))
                    rows.extend(cd["rows"]); seed_rows.extend(cd["rows"])
                    run_log.extend(cd["run_log"]); seed_log.extend(cd["run_log"])
                    with np.load(ec_npz) as zerr:
                        for k_str in zerr.files:
                            seed_errs[k_str] = zerr[k_str]
                            hier_err_store.setdefault(tuple(k_str.split("|")), []).append(zerr[k_str])
                    print(f"[HeadCausal] Loaded cached {arch} s{seed} {enc_name}", flush=True)
                    continue
                enc_rows, enc_log, enc_errs = [], [], {}
                cp = load_cp(ckpt_p)
                mv, sv = float(cp["mean"][0]), float(cp["sd"][0])
                mod = build_standard_model(arch, seed)
                mod.load_state_dict(cp["state"], strict=False)
                mod.eval()
                for p in mod.parameters():
                    p.requires_grad_(False)
                law = make_unstd_law(mod.head, mv, sv, kind="ratio")

                @torch.no_grad()
                def enc_std(imgs):
                    zs, zbs, a0s = [], [], []
                    for i in range(0, len(imgs), 128):
                        xb = torch.from_numpy(imgs[i : i + 128, None]).float() / 255.0
                        z, zb = mod.encode(xb)
                        a0 = mod.head.scale(mod.head.h(zb))
                        zs.append(z.numpy()); zbs.append(zb.numpy()); a0s.append(a0.numpy())
                    return np.concatenate(zs, 0), np.concatenate(zbs, 0), np.concatenate(a0s, 0)

                z_tr, zb_tr, a0_tr = enc_std(tr_imgs)
                z_va, zb_va, _ = enc_std(va_imgs)
                z_pl, zb_pl, a0_pl = enc_std(pool_g)

                te_embs = {t: enc_std(test_cache[t]["imgs"]) for t in STD_TESTS}

                # Unlabeled GN-log-5 pseudo-targets
                Z_bp = np.concatenate([zb_tr, zb_pl], 0)
                A0_bp = np.concatenate([a0_tr, a0_pl], 0)
                Y_bp = np.concatenate([tr_c, pool_gc], 0)
                a_star_bp, _, _ = solve_gn_log(law, torch.tensor(A0_bp), torch.tensor(Y_bp), SC64, steps=5)
                a_star_bp_np = a_star_bp.numpy()
                a_star_b_np = a_star_bp_np[: len(tr_r)]

                def record_head(head_name, signal, extra_p, a_cal, pred_fn, is_diag_sup=False, wall_s=0.0, cpu_s=0.0):
                    for t in STD_TESTS:
                        a_te = pred_fn(t)
                        ev = evaluate_predictions_3tier(a_cal, tr_r, a_te, test_cache[t])
                        e_vec = ev.pop("e_add_vec")
                        key_h = (arch, enc_name, head_name, signal, t)
                        if t in ("gap_right", "gap"):
                            seed_errs["|".join(key_h)] = e_vec.astype(np.float32)
                            enc_errs["|".join(key_h)] = e_vec.astype(np.float32)
                        hier_err_store.setdefault(key_h, []).append(e_vec)
                        r_obj = dict(
                            arch=arch, seed=seed, heldout_seed=(seed >= 44), encoder=enc_name,
                            head=head_name, train_signal=signal, is_diagnostic_supervised=is_diag_sup,
                            extra_head_params=extra_p, test=t, train_wall_s=round(wall_s, 3),
                            train_cpu_s=round(cpu_s, 3), **ev,
                        )
                        rows.append(r_obj); seed_rows.append(r_obj); enc_rows.append(r_obj)

                # H0: historical 2-layer tanh head
                record_head("H0_HistTanh", "b17_ckpt", 128 * 16 + 16 + 17, a0_tr, lambda t: te_embs[t][2])

                # H1-H4 trained strictly unlabeled
                head_jobs = [
                    ("H1_RawAffine", "pseudo_base_pool"),
                    ("H1_RawAffine", "pseudo_base_only"),
                    ("H1_RawAffine", "direct_struct"),
                    ("H2_LogAffine", "pseudo_base_pool"),
                    ("H2_LogAffine", "direct_struct"),
                    ("H3_Softplus", "pseudo_base_pool"),
                    ("H4_Monotone", "pseudo_base_pool"),
                ]
                for hk, sig in head_jobs:
                    if enc_name in ("Std_ContStruct", "Std_SC-Learned") and sig != "pseudo_base_pool":
                        continue  # full signal ablation on Std_Base and Std_RSL-Unified
                    wpath = B18_W / f"hc_{arch}_{seed}_{enc_name}_{hk}_{sig}.pt"
                    if wpath.exists() and not fresh:
                        hcp = load_cp(wpath)
                        h = ReadoutHead(hk, zb_tr.shape[1], seed=seed)
                        h.load_state_dict(hcp["state"])
                        ws, cs = float(hcp["wall_s"]), float(hcp["cpu_s"])
                    else:
                        Z_use = zb_tr if sig == "pseudo_base_only" else Z_bp
                        A_use = a_star_b_np if sig == "pseudo_base_only" else a_star_bp_np
                        Y_use = tr_c if sig == "pseudo_base_only" else Y_bp
                        h, ws, cs = fit_unlabeled_head(hk, Z_use, A_use, Y_use, law, sv, sig, seed=seed)
                        torch.save(dict(state=h.state_dict(), wall_s=ws, cpu_s=cs, protocol=proto_sha), wpath)
                    h.eval()
                    rl = dict(job=wpath.stem, wall_s=round(ws, 3), cpu_s=round(cs, 3))
                    run_log.append(rl); seed_log.append(rl); enc_log.append(rl)
                    with torch.no_grad():
                        ac = h.forward_raw(torch.tensor(zb_tr)).numpy()
                    record_head(hk, sig, h.extra_param_count(), ac,
                                lambda t, _h=h: _h.forward_raw(torch.tensor(te_embs[t][1])).detach().numpy(),
                                wall_s=ws, cpu_s=cs)

                # H5a: raw coordinate 0 (0 extra params)
                record_head("H5a_Coord0", "none", 0, zb_tr[:, 0:1], lambda t: te_embs[t][1][:, 0:1])
                # H5b: unlabeled PCA1 (0 extra neural head params)
                mu_z = zb_tr.mean(0, keepdims=True)
                _, _, vh = np.linalg.svd((zb_tr - mu_z)[:2048].astype(np.float64), full_matrices=False)
                pc1 = vh[0].astype(np.float32)
                p_tr = (zb_tr - mu_z) @ pc1
                sgn = -1.0 if np.corrcoef(p_tr, a_star_b_np[:, 0])[0, 1] < 0 else 1.0
                record_head("H5b_UnlabeledPCA1", "unlabeled_pca", 0, (sgn * p_tr)[:, None],
                            lambda t, _m=mu_z, _p=pc1, _s=sgn: (_s * ((te_embs[t][1] - _m) @ _p))[:, None])
                # H5c: B1.7's own unlabeled lin_rel (for RSL-Unified, ZERO extra training!)
                if enc_name == "Std_RSL-Unified":
                    with torch.no_grad():
                        lr_tr_raw = mod.lin_rel(torch.tensor(zb_tr)).numpy()
                        lr_tr_exp = np.exp(np.clip(lr_tr_raw, -4.0, 5.5))
                    record_head("H5c_B17LinRel_Exp", "b17_unlabeled_linrel", 0, lr_tr_exp,
                                lambda t, _m=mod: np.exp(np.clip(_m.lin_rel(torch.tensor(te_embs[t][1])).detach().numpy(), -4.0, 5.5)))
                    record_head("H5c_B17LinRel_Log", "b17_unlabeled_linrel", 0, lr_tr_raw,
                                lambda t, _m=mod: _m.lin_rel(torch.tensor(te_embs[t][1])).detach().numpy())

                # H6: Diagnostic supervised linear Ridge probe (strictly flagged!)
                mu_s, sd_s, reg_s = fit_select_ridge(z_tr.astype(np.float64), tr_r, z_va.astype(np.float64), va_r)
                sup_tr = reg_s.predict((z_tr.astype(np.float64) - mu_s) / sd_s)[:, None]
                record_head("H6_DiagSupRidge", "supervised_gt", 129, sup_tr,
                            lambda t, _mu=mu_s, _sd=sd_s, _rg=reg_s: _rg.predict((te_embs[t][0].astype(np.float64) - _mu) / _sd)[:, None],
                            is_diag_sup=True)

                import json as _json
                np.savez_compressed(ec_npz, **enc_errs)
                tmp_ej = ec_json.with_suffix(".tmp")
                tmp_ej.write_text(_json.dumps(dict(rows=enc_rows, run_log=enc_log)), encoding="utf-8")
                tmp_ej.replace(ec_json)
                print(f"[HeadCausal] Cached {arch} s{seed} {enc_name}", flush=True)

            # --- Part 2: Frozen B1.7 RSL-Quotient Encoders (z_struct 64-dim) ---
            qcp = load_cp(vis_ckpt(arch, seed, "RSL-Quotient", 1200))
            mv, sv = float(qcp["mean"][0]), float(qcp["sd"][0])
            qm = QuotientB17Model(arch, seed=seed, detrend_linear=True)
            qm.load_state_dict(qcp["state"])
            qm.eval()
            for p in qm.parameters():
                p.requires_grad_(False)
            law_q = lambda a, sc: qm.law_unstd(a, sc, mv, sv)

            _, zs_tr, a0_tr = forward_vis_model(qm, tr_imgs, True)
            _, zs_va, _ = forward_vis_model(qm, va_imgs, True)
            _, zs_pv, a0_pv = forward_vis_model(qm, pool_v, True)
            qte = {t: forward_vis_model(qm, test_cache[t]["imgs"], True) for t in QUOT_TESTS}

            # Strictly unlabeled GN-log-5 on base + sc_vis_bp (NOTE: ZERO [12,18] gap images in base or pool_v!)
            Z_qbp = np.concatenate([zs_tr, zs_pv], 0)
            A0_qbp = np.concatenate([a0_tr, a0_pv], 0)
            Y_qbp = np.concatenate([tr_c, pool_vc], 0)
            a_star_qbp, _, _ = solve_gn_log(law_q, torch.tensor(A0_qbp), torch.tensor(Y_qbp), SC64, steps=5)
            a_star_qbp_np = a_star_qbp.numpy()
            a_star_qb_np = a_star_qbp_np[: len(tr_r)]

            def record_qhead(head_name, signal, extra_p, a_cal, pred_fn, is_diag_sup=False, wall_s=0.0, cpu_s=0.0):
                # Also compute visual drift vs disk
                a_disk = pred_fn("disk")
                cal_lin = None
                from B16.common import probe as _probe
                cal_lin = _probe(a_cal, tr_r, False)
                p_disk = cal_lin(a_disk)
                for t in QUOT_TESTS:
                    a_te = pred_fn(t)
                    ev = evaluate_predictions_3tier(a_cal, tr_r, a_te, test_cache[t])
                    e_vec = ev.pop("e_add_vec")
                    drift_px = float(np.sqrt(np.mean((cal_lin(a_te) - p_disk) ** 2))) if (len(a_te) == len(a_disk) and t in ("background", "foreground", "contrast", "gradient", "position")) else float("nan")
                    key_h = (arch, "Quot_RSL-Quotient", head_name, signal, t)
                    if t in ("gap_right", "gap", "foreground", "gradient", "mixed"):
                        seed_errs["|".join(key_h)] = e_vec.astype(np.float32)
                    hier_err_store.setdefault(key_h, []).append(e_vec)
                    r_obj = dict(
                        arch=arch, seed=seed, heldout_seed=(seed >= 44), encoder="Quot_RSL-Quotient",
                        head=head_name, train_signal=signal, is_diagnostic_supervised=is_diag_sup,
                        extra_head_params=extra_p, test=t, drift_vs_disk_px=drift_px,
                        train_wall_s=round(wall_s, 3), train_cpu_s=round(cpu_s, 3), **ev,
                    )
                    rows.append(r_obj); seed_rows.append(r_obj)

            record_qhead("H0_HistTanh", "b17_ckpt", 64 * 16 + 16 + 17, a0_tr, lambda t: qte[t][2])
            for hk, sig in [
                ("H1_RawAffine", "pseudo_base_pool"),
                ("H1_RawAffine", "pseudo_base_only"),
                ("H1_RawAffine", "direct_struct"),
                ("H2_LogAffine", "pseudo_base_pool"),
                ("H2_LogAffine", "direct_struct"),
                ("H3_Softplus", "pseudo_base_pool"),
                ("H4_Monotone", "pseudo_base_pool"),
            ]:
                wpath = B18_W / f"hc_{arch}_{seed}_Quot_RSL-Quotient_{hk}_{sig}.pt"
                if wpath.exists() and not fresh:
                    hcp = load_cp(wpath)
                    h = ReadoutHead(hk, zs_tr.shape[1], seed=seed)
                    h.load_state_dict(hcp["state"])
                    ws, cs = float(hcp["wall_s"]), float(hcp["cpu_s"])
                else:
                    Z_use = zs_tr if sig == "pseudo_base_only" else Z_qbp
                    A_use = a_star_qb_np if sig == "pseudo_base_only" else a_star_qbp_np
                    Y_use = tr_c if sig == "pseudo_base_only" else Y_qbp
                    h, ws, cs = fit_unlabeled_head(hk, Z_use, A_use, Y_use, law_q, sv, sig, seed=seed)
                    torch.save(dict(state=h.state_dict(), wall_s=ws, cpu_s=cs, protocol=proto_sha), wpath)
                h.eval()
                rl = dict(job=wpath.stem, wall_s=round(ws, 3), cpu_s=round(cs, 3))
                run_log.append(rl); seed_log.append(rl)
                with torch.no_grad():
                    ac = h.forward_raw(torch.tensor(zs_tr)).numpy()
                record_qhead(hk, sig, h.extra_param_count(), ac,
                             lambda t, _h=h: _h.forward_raw(torch.tensor(qte[t][1])).detach().numpy(),
                             wall_s=ws, cpu_s=cs)

            # H5a, H5b, H5c
            record_qhead("H5a_Coord0", "none", 0, zs_tr[:, 0:1], lambda t: qte[t][1][:, 0:1])
            mu_zq = zs_tr.mean(0, keepdims=True)
            _, _, vhq = np.linalg.svd((zs_tr - mu_zq)[:2048].astype(np.float64), full_matrices=False)
            pc1q = vhq[0].astype(np.float32)
            pq_tr = (zs_tr - mu_zq) @ pc1q
            sgnq = -1.0 if np.corrcoef(pq_tr, a_star_qb_np[:, 0])[0, 1] < 0 else 1.0
            record_qhead("H5b_UnlabeledPCA1", "unlabeled_pca", 0, (sgnq * pq_tr)[:, None],
                         lambda t, _m=mu_zq, _p=pc1q, _s=sgnq: (_s * ((qte[t][1] - _m) @ _p))[:, None])
            with torch.no_grad():
                qlr_raw = qm.lin_rel(torch.tensor(zs_tr)).numpy()
                qlr_exp = np.exp(np.clip(qlr_raw, -4.0, 5.5))
            record_qhead("H5c_B17LinRel_Exp", "b17_unlabeled_linrel", 0, qlr_exp,
                         lambda t, _m=qm: np.exp(np.clip(_m.lin_rel(torch.tensor(qte[t][1])).detach().numpy(), -4.0, 5.5)))

            # H6 diagnostic supervised Ridge on z_struct
            mu_qs, sd_qs, reg_qs = fit_select_ridge(zs_tr.astype(np.float64), tr_r, zs_va.astype(np.float64), va_r)
            sup_qtr = reg_qs.predict((zs_tr.astype(np.float64) - mu_qs) / sd_qs)[:, None]
            record_qhead("H6_DiagSupRidge", "supervised_gt", 65, sup_qtr,
                         lambda t, _mu=mu_qs, _sd=sd_qs, _rg=reg_qs: _rg.predict((qte[t][1].astype(np.float64) - _mu) / _sd)[:, None],
                         is_diag_sup=True)

            import json as _json
            np.savez_compressed(sc_path, **seed_errs)
            tmp_j = rj_path.with_suffix(".tmp")
            tmp_j.write_text(_json.dumps(dict(rows=seed_rows, run_log=seed_log)), encoding="utf-8")
            tmp_j.replace(rj_path)
            print(f"[HeadCausal] Done & cached {arch} seed={seed}", flush=True)

    df = save_csv(B18_RES / "head_causal.csv", rows)

    # Compute proper two-level hierarchical bootstrap 95% CIs for key conditions
    hier_out = {}
    for key_h, errs in hier_err_store.items():
        arch, enc_name, head_name, signal, tname = key_h
        if tname in ("gap_right", "gap", "foreground", "gradient", "mixed") and len(errs) == 5:
            lo, hi = hierarchical_bootstrap_ci(errs, test_cache[tname]["quad_add"], n_boot=500, seed=18901)
            hier_out[f"{arch}|{enc_name}|{head_name}|{signal}|{tname}"] = [round(lo, 4), round(hi, 4)]
    save_json(B18_RES / "head_causal_hier_ci.json", hier_out)
    save_json(B18_RES / "head_causal_resources.json", dict(
        total_wall_s=round(time.perf_counter() - t_start, 2),
        n_heads_trained=len(run_log),
        runs=run_log,
    ))

    print("\n=== HEAD CAUSAL SUMMARY: Quot_RSL-Quotient on gap_right & foreground (5-seed mean) ===")
    sq = df[(df.encoder == "Quot_RSL-Quotient") & (df.test.isin(["gap_right", "foreground", "gradient", "mixed"]))]
    print(sq.groupby(["arch", "test", "head", "train_signal"])[["single_rmse", "add_transfer_rmse", "mul_transfer_rmse", "mrr_add", "illegal_single_rate", "local_bulge_curv"]].mean().round(4).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fresh", action="store_true")
    args = ap.parse_args()
    run_head_causal(fresh=args.fresh)
