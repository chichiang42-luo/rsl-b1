"""Phase 2: Strictly Isolated Pilot Experiments (Direction A candidate selection, Direction C quotient selection, Direction D2 gate pilot).

STRICT ISOLATION:
  - Uses ONLY seeds 42, 43 (pilot seeds; NEVER treated as formal confirmation!).
  - Evaluates ONLY on B14/pilot_val, B17/data/pilot_val_gap, and B17/data/pilot_val_vis.
  - ZERO access to any formal test set (gap_left, gap_right, fresh, B14 visual tests, B17 OOD tests).
"""
from __future__ import annotations

import math
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
from sklearn.linear_model import Ridge

from B15.evaluate import forward_e2e
from B16.common import (
    B14_DIR,
    B15_W,
    B16_DATA,
    OOD,
    SPARSE,
    build_e2e,
    build_head,
    e2e_key,
    fit_scale_k,
    l,
    load_cp,
    make_unstd_law,
    marginals_batch,
    old,
    probe,
    radii,
    recall,
    retrieve,
    rms,
    save_csv,
    save_json,
    solve_gn_log,
)
from B17.common import (
    B17_DATA,
    B17_RES,
    QuotientB17Model,
    SC64,
    StandardB17Model,
    adaptive_multi_signal_gate,
    build_standard_model,
    count_params,
    fit_select_ridge,
    lr_cos,
    probe_local_math,
)
from scripts.stage_b1.metrics import diff

GATE_TAU = 0.005


def score_pilot_split(a_tr: np.ndarray, tr_r: np.ndarray, a_va: np.ndarray, va_r: np.ndarray, quad: np.ndarray, cand: np.ndarray) -> dict:
    dec = probe(a_tr, tr_r, True)
    dec_lin = probe(a_tr, tr_r, False)
    qa, qb, qc, qd = quad.T
    out = a_va[qc] + (a_va[qb] - a_va[qa])
    e_nl = dec(out) - va_r[qd]
    e_lin = dec_lin(out) - va_r[qd]
    ranks = retrieve(a_va, diff, quad, cand)
    rec = recall(ranks)
    return dict(rmse_nl=rms(e_nl), rmse_lin=rms(e_lin), mrr=rec["mrr"], single_lin=rms(dec_lin(a_va) - va_r))


def forward_std(model: StandardB17Model, imgs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    zs, cs = [], []
    with torch.no_grad():
        for i in range(0, len(imgs), 128):
            xb = torch.from_numpy(imgs[i : i + 128, None]).float() / 255.0
            z, a = model.pure_forward(xb)
            zs.append(z.numpy()); cs.append(a.numpy())
    return np.concatenate(zs, 0), np.concatenate(cs, 0)


def forward_quot(model: QuotientB17Model, imgs: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    zs, zss, cs = [], [], []
    with torch.no_grad():
        for i in range(0, len(imgs), 128):
            xb = torch.from_numpy(imgs[i : i + 128, None]).float() / 255.0
            z_all, zbs, _, _ = model.encode(xb)
            a = model.scale(model.h(zbs))
            zs.append(z_all.numpy()); zss.append(zbs.numpy()); cs.append(a.numpy())
    return np.concatenate(zs, 0), np.concatenate(zss, 0), np.concatenate(cs, 0)


def pilot_dir_a_job(args: tuple[str, int, str, int, int]) -> dict:
    """Run one Direction A candidate on isolated pilot (400 steps) and score ONLY on pilot_val_gap & B14/pilot_val."""
    arch, seed, method, steps, threads = args
    torch.set_num_threads(threads)
    t0 = time.perf_counter()

    base_imgs = np.load(B14_DIR / "pilot_train.npy")
    base_curves = np.load(old.R / f"{OOD}_train.npz")["curve"].astype(np.float32)
    base_r = radii(OOD, "train")
    val_imgs = np.load(B14_DIR / "pilot_val.npy")
    val_r = radii(OOD, "val")

    pool_imgs = np.load(B16_DATA / "sc_gap_left.npy")
    pool_curves = np.load(B16_DATA / "sc_gap_left_corr_curve.npy").astype(np.float32)

    pvg_imgs = np.load(B17_DATA / "pilot_val_gap.npy")
    pvg_r = np.load(B17_DATA / "pilot_val_gap_meta.npy")[:, 0]
    with np.load(B17_DATA / "pilot_val_gap_pairs.npz") as z:
        pvg_q, pvg_c = z["quad"], z["cand"]

    src_cp = load_cp(B15_W / f"{e2e_key('P3', arch, seed, 'Rand-Dense64')}.3000.pt")
    mv, sv = float(src_cp["mean"][0]), float(src_cp["sd"][0])
    model = build_standard_model(arch, seed)
    model.load_state_dict(src_cp["state"], strict=False)
    for p in model.head.F.parameters():
        p.requires_grad_(False)
    law = make_unstd_law(model.head, mv, sv, kind="ratio")

    # Initialize lin_rel on base support without labels (using current a0.log()) so it starts aligned!
    model.eval()
    with torch.no_grad():
        zb_init = []
        q_init = []
        for i in range(0, 1024, 128):
            xb = torch.from_numpy(base_imgs[i : i + 128, None]).float() / 255.0
            _, zb = model.encode(xb)
            zb_init.append(zb)
            q_init.append(model.head.scale(model.head.h(zb)).log())
        Z0 = torch.cat(zb_init, 0).numpy()
        Q0 = torch.cat(q_init, 0).numpy().ravel()
        reg0 = Ridge(alpha=1.0).fit(Z0, Q0)
        model.lin_rel.weight.copy_(torch.tensor(reg0.coef_[None, :], dtype=torch.float32))
        model.lin_rel.bias.copy_(torch.tensor([reg0.intercept_], dtype=torch.float32))

    head_params = list(model.head.h.parameters()) + list(model.lin_rel.parameters()) + list(model.corr_head.parameters())
    opt = torch.optim.Adam([
        {"params": head_params, "lr": 3e-3},
        {"params": list(model.enc.parameters()), "lr": 2e-4},
    ])
    gen = torch.Generator().manual_seed(seed + 17000)
    n_b, n_p = len(base_imgs), len(pool_imgs)

    t_train0 = time.perf_counter()
    for step in range(1, steps + 1):
        fac = lr_cos(step, steps, warmup=40)
        opt.param_groups[0]["lr"] = 3e-3 * fac
        opt.param_groups[1]["lr"] = 2e-4 * fac

        ib = torch.randint(n_b, (16,), generator=gen).numpy()
        ip = torch.randint(n_p, (16,), generator=gen).numpy()
        xb = torch.from_numpy(np.concatenate([base_imgs[ib], pool_imgs[ip]], 0)[:, None]).float() / 255.0
        yb = torch.from_numpy(np.concatenate([base_curves[ib], pool_curves[ip]], 0))

        model.train()
        _, zb = model.encode(xb)
        a0 = model.head.scale(model.head.h(zb))
        q0 = a0.log().squeeze(-1)

        if method == "ContStruct":
            loss = ((law(a0, SC64) - yb) / sv).square().mean()
        else:
            with torch.no_grad():
                g_out = adaptive_multi_signal_gate(law, a0, yb, SC64, tau_val=0.002, max_split_diff=0.08, min_curv=1e-4, steps=5)
                a_star = g_out["a_star"]
                q_star = a_star.log().squeeze(-1)
                w = g_out["accept"]
                curv = g_out["curv"]
                if w.sum() < 1:
                    w = torch.ones_like(w)

            if method == "SC-Learned":
                loss = (w * (q0 - q_star).square()).sum() / w.sum()
            elif method == "RSL-Relation":
                # Pairwise gauge-invariant log-scale ratios + direct linear relation inside encoder zb!
                # Pair i with shifted j = (i + 1..B-1) via random permutation in batch
                perm = torch.randperm(len(q0), generator=gen)
                wp = w * w[perm]
                if wp.sum() < 1:
                    wp = torch.ones_like(wp)
                dq_star = q_star - q_star[perm]
                dq_head = q0 - q0[perm]
                q_lin = model.lin_rel(zb).squeeze(-1)
                dq_lin = q_lin - q_lin[perm]
                l_rel_h = (wp * (dq_head - dq_star).square()).sum() / wp.sum()
                l_rel_z = (wp * (dq_lin - dq_star).square()).sum() / wp.sum()
                l_anchor = (w * (q0 - q_star).square()).sum() / w.sum()
                loss = 0.5 * l_anchor + 0.5 * l_rel_h + 0.5 * l_rel_z
            elif method == "RSL-Correction":
                # Curvature-weighted target + 3-point local math probing (q0 + delta) for GN step & energy shift
                with torch.no_grad():
                    res_m, gn_m, curv_m = probe_local_math(law, q0[:, None], yb, SC64, delta=0.15)
                cw = w * (curv / curv.mean().clamp(min=1e-6)).clamp(0.25, 4.0)
                l_curv = (cw * (q0 - q_star).square()).sum() / cw.sum().clamp(min=1e-6)
                l_loc = 0.0
                for tag, dval in [("neg", -0.15), ("zero", 0.0), ("pos", +0.15)]:
                    dcol = torch.full((len(zb), 1), dval)
                    pred_loc = model.corr_head(torch.cat([zb, dcol], dim=1))
                    tgt_step = gn_m[tag]
                    tgt_du = (res_m[tag] - res_m["zero"]) * 100.0  # scaled local energy difference
                    l_loc = l_loc + (w * ((pred_loc[:, 0] - tgt_step).square() + 0.25 * (pred_loc[:, 1] - tgt_du).square())).sum() / w.sum()
                loss = l_curv + 0.25 * (l_loc / 3.0)
            elif method == "RSL-Unified-v1":
                # Minimal fusion: pairwise relation + direct linear encoder relation + curvature-weighted local GN probing
                perm = torch.randperm(len(q0), generator=gen)
                wp = w * w[perm]
                if wp.sum() < 1:
                    wp = torch.ones_like(wp)
                dq_star = q_star - q_star[perm]
                q_lin = model.lin_rel(zb).squeeze(-1)
                cw = w * (curv / curv.mean().clamp(min=1e-6)).clamp(0.25, 4.0)
                l_curv = (cw * (q0 - q_star).square()).sum() / cw.sum().clamp(min=1e-6)
                l_rel_z = (wp * ((q_lin - q_lin[perm]) - dq_star).square()).sum() / wp.sum()
                with torch.no_grad():
                    res_m, gn_m, _ = probe_local_math(law, q0[:, None], yb, SC64, delta=0.15)
                l_loc = 0.0
                for tag, dval in [("neg", -0.15), ("pos", +0.15)]:
                    dcol = torch.full((len(zb), 1), dval)
                    pred_loc = model.corr_head(torch.cat([zb, dcol], dim=1))
                    l_loc = l_loc + (w * ((pred_loc[:, 0] - gn_m[tag]).square() + 0.25 * (pred_loc[:, 1] - (res_m[tag] - res_m["zero"]) * 100.0).square())).sum() / w.sum()
                loss = 0.5 * l_curv + 0.5 * l_rel_z + 0.2 * (l_loc / 2.0)
            elif method == "RSL-Unified-v2":
                # Ultra-minimal: curvature-weighted answer + direct linear encoder relation (zero extra MLP corr_head!)
                perm = torch.randperm(len(q0), generator=gen)
                wp = w * w[perm]
                if wp.sum() < 1:
                    wp = torch.ones_like(wp)
                dq_star = q_star - q_star[perm]
                q_lin = model.lin_rel(zb).squeeze(-1)
                cw = w * (curv / curv.mean().clamp(min=1e-6)).clamp(0.25, 4.0)
                l_curv = (cw * (q0 - q_star).square()).sum() / cw.sum().clamp(min=1e-6)
                l_rel_z = (wp * ((q_lin - q_lin[perm]) - dq_star).square()).sum() / wp.sum()
                l_rel_h = (wp * ((q0 - q0[perm]) - dq_star).square()).sum() / wp.sum()
                loss = 0.4 * l_curv + 0.3 * l_rel_h + 0.5 * l_rel_z
            else:
                raise ValueError(method)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    train_s = time.perf_counter() - t_train0

    # Score STRICTLY on isolated pilot_val_gap & B14/pilot_val (original head discarded for encoder probe!)
    z_tr, a_tr = forward_std(model, base_imgs[:2048])
    z_va, a_va = forward_std(model, val_imgs)
    z_pg, a_pg = forward_std(model, pvg_imgs)

    sc_pg = score_pilot_split(a_tr, base_r[:2048], a_pg, pvg_r, pvg_q, pvg_c)
    mu_e, sd_e, reg_e = fit_select_ridge(z_tr, base_r[:2048], z_va, val_r)
    enc_pg = rms(reg_e.predict((z_pg - mu_e) / sd_e) - pvg_r)
    enc_va = rms(reg_e.predict((z_va - mu_e) / sd_e) - val_r)

    return dict(
        suite="DirA_Pilot",
        arch=arch,
        seed=seed,
        method=method,
        steps=steps,
        train_s=round(train_s, 2),
        pilot_gap_rmse_nl=sc_pg["rmse_nl"],
        pilot_gap_rmse_lin=sc_pg["rmse_lin"],
        pilot_gap_mrr=sc_pg["mrr"],
        enc_ridge_pilot_gap=enc_pg,
        enc_ridge_val=enc_va,
        var_a=float(a_tr.var()),
    )


def pilot_dir_c_job(args: tuple[str, int, str, int, int]) -> dict:
    """Compare Standard vs Quotient-MeanStd vs Quotient-Detrend on isolated pilot_val_vis (trained ONLY on sc_vis_bp!)."""
    arch, seed, method, steps, threads = args
    torch.set_num_threads(threads)
    t0 = time.perf_counter()

    base_imgs = np.load(B14_DIR / "pilot_train.npy")
    base_curves = np.load(old.R / f"{OOD}_train.npz")["curve"].astype(np.float32)
    base_r = radii(OOD, "train")
    base_marg = marginals_batch(base_imgs)

    pool_imgs = np.load(B16_DATA / "sc_vis_bp.npy")
    pool_curves = np.load(B16_DATA / "sc_vis_bp_corr_curve.npy").astype(np.float32)
    pool_marg = np.load(B16_DATA / "sc_vis_bp_marg.npy").astype(np.float32)

    pvv_imgs = np.load(B17_DATA / "pilot_val_vis.npy")
    pvv_meta = np.load(B17_DATA / "pilot_val_vis_meta.npy")
    with np.load(B17_DATA / "pilot_val_vis_pairs.npz") as z:
        pvv_q, pvv_c = z["quad"], z["cand"]

    mu_c, sd_c = l.calibration(dict(corr=base_curves[:, SPARSE, None]), "corr")
    mv, sv = float(mu_c[0]), float(sd_c[0])

    # Normalize marginals strictly on train+pool
    all_m = np.concatenate([base_marg[:2048], pool_marg[:2048]], 0)
    m_mu = all_m.mean(0, keepdims=True)
    m_sd = np.clip(all_m.std(0, keepdims=True), 1e-6, None)
    base_m_t = torch.tensor((base_marg - m_mu) / m_sd, dtype=torch.float32)
    pool_m_t = torch.tensor((pool_marg - m_mu) / m_sd, dtype=torch.float32)

    is_quot = method.startswith("Quotient")
    if is_quot:
        detrend = method == "Quotient-Detrend"
        model = QuotientB17Model(arch, seed=seed, detrend_linear=detrend)
        # Copy learned F_phi from B1.5 P3 so all methods start with identical learned law F_phi!
        src_cp = load_cp(B15_W / f"{e2e_key('P3', arch, seed, 'Rand-Dense64')}.3000.pt")
        mv, sv = float(src_cp["mean"][0]), float(src_cp["sd"][0])
        model.F.load_state_dict({k.replace("head.F.", ""): v for k, v in src_cp["state"].items() if k.startswith("head.F.")})
        for p in model.F.parameters():
            p.requires_grad_(False)
        law = lambda a, sc: model.law_unstd(a, sc, mv, sv)
        opt = torch.optim.Adam([
            {"params": list(model.h.parameters()) + list(model.lin_rel.parameters()) + list(model.marg_app.parameters()), "lr": 3e-3},
            {"params": list(model.enc.parameters()), "lr": 4e-4},
        ])
    else:
        src_cp = load_cp(B15_W / f"{e2e_key('P3', arch, seed, 'Rand-Dense64')}.3000.pt")
        mv, sv = float(src_cp["mean"][0]), float(src_cp["sd"][0])
        model = build_standard_model(arch, seed, with_marg=True)
        model.load_state_dict(src_cp["state"], strict=False)
        for p in model.head.F.parameters():
            p.requires_grad_(False)
        law = make_unstd_law(model.head, mv, sv, kind="ratio")
        opt = torch.optim.Adam([
            {"params": list(model.head.h.parameters()) + list(model.marg.parameters()), "lr": 3e-3},
            {"params": list(model.enc.parameters()), "lr": 2e-4},
        ])

    n_params = count_params(model.enc)
    gen = torch.Generator().manual_seed(seed + 17200)
    n_b, n_p = len(base_imgs), len(pool_imgs)

    t_tr0 = time.perf_counter()
    for step in range(1, steps + 1):
        fac = lr_cos(step, steps, warmup=40)
        opt.param_groups[0]["lr"] = 3e-3 * fac
        opt.param_groups[1]["lr"] = (4e-4 if is_quot else 2e-4) * fac

        ib = torch.randint(n_b, (16,), generator=gen).numpy()
        ip = torch.randint(n_p, (16,), generator=gen).numpy()
        xb = torch.from_numpy(np.concatenate([base_imgs[ib], pool_imgs[ip]], 0)[:, None]).float() / 255.0
        yb = torch.from_numpy(np.concatenate([base_curves[ib], pool_curves[ip]], 0))
        mb = torch.cat([base_m_t[ib], pool_m_t[ip]], 0)

        model.train()
        if is_quot:
            _, zbs, zba, fiber = model.encode(xb)
            a0 = model.scale(model.h(zbs))
            q0 = a0.log().squeeze(-1)
            with torch.no_grad():
                a_star, res_s, _ = solve_gn_log(law, a0, yb, SC64, steps=5)
                q_star = a_star.log().squeeze(-1)
                w = (res_s < GATE_TAU).float()
                if w.sum() < 1:
                    w = torch.ones_like(w)
            perm = torch.randperm(len(q0), generator=gen)
            q_lin = model.lin_rel(zbs).squeeze(-1)
            l_sc = (w * (q0 - q_star).square()).sum() / w.sum()
            l_rel = (w * w[perm] * ((q_lin - q_lin[perm]) - (q_star - q_star[perm])).square()).sum() / (w * w[perm]).sum().clamp(min=1.0)
            # Appearance fiber retains full marginals + (mean, std, gx, gy)
            tgt_app = torch.cat([mb, fiber], dim=1)
            l_app = (model.marg_app(zba) - tgt_app).square().mean()
            loss = l_sc + 0.5 * l_rel + l_app
        else:
            _, zb = model.encode(xb)
            a0 = model.head.scale(model.head.h(zb))
            q0 = a0.log().squeeze(-1)
            with torch.no_grad():
                a_star, res_s, _ = solve_gn_log(law, a0, yb, SC64, steps=5)
                q_star = a_star.log().squeeze(-1)
                w = (res_s < GATE_TAU).float()
                if w.sum() < 1:
                    w = torch.ones_like(w)
            l_sc = (w * (q0 - q_star).square()).sum() / w.sum()
            l_m = (model.marg(zb) - mb).square().mean()
            loss = l_sc + l_m

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    train_s = time.perf_counter() - t_tr0

    # Evaluate STRICTLY on isolated pilot_val_vis (complex unseen fg+bg+grad+pos!)
    if is_quot:
        z_tr, _, a_tr = forward_quot(model, base_imgs[:2048])
        z_pv, _, a_pv = forward_quot(model, pvv_imgs)
    else:
        z_tr, a_tr = forward_std(model, base_imgs[:2048])
        z_pv, a_pv = forward_std(model, pvv_imgs)

    sc_pv = score_pilot_split(a_tr, base_r[:2048], a_pv, pvv_meta[:, 0], pvv_q, pvv_c)

    # Retention check on pilot_val_vis (split 160 train / 96 eval strictly inside pilot_val_vis)
    r2_map = {}
    for col_i, aname in [(0, "r"), (1, "x"), (2, "y"), (3, "fg"), (4, "bg"), (5, "ct")]:
        reg = Ridge(alpha=1.0).fit(z_pv[:160], pvv_meta[:160, col_i])
        pred = reg.predict(z_pv[160:])
        y_t = pvv_meta[160:, col_i]
        r2_map[aname] = float(1.0 - np.mean((pred - y_t) ** 2) / max(np.var(y_t), 1e-8))

    return dict(
        suite="DirC_Pilot",
        arch=arch,
        seed=seed,
        method=method,
        enc_params=n_params,
        steps=steps,
        train_s=round(train_s, 2),
        pilot_vis_rmse_nl=sc_pv["rmse_nl"],
        pilot_vis_rmse_lin=sc_pv["rmse_lin"],
        pilot_vis_mrr=sc_pv["mrr"],
        r2_r=r2_map["r"],
        r2_x=r2_map["x"],
        r2_y=r2_map["y"],
        r2_fg=r2_map["fg"],
        r2_bg=r2_map["bg"],
        r2_ct=r2_map["ct"],
    )


def pilot_gate_check() -> list[dict]:
    """Test adaptive_multi_signal_gate on B14/pilot_val against Learned F_phi, Random F, and low-resid Additive64."""
    val_imgs = np.load(B14_DIR / "pilot_val.npy")[:512]
    val_curves = torch.tensor(np.load(old.R / f"{OOD}_val.npz")["curve"][:512].astype(np.float32))
    rows = []
    for arch in ("cnn", "vit"):
        for seed in (42, 43):
            cp = load_cp(B15_W / f"{e2e_key('P3', arch, seed, 'Rand-Dense64')}.3000.pt")
            mv, sv = float(cp["mean"][0]), float(cp["sd"][0])
            mod = build_e2e(arch, seed, "Rand-Dense64")
            mod.load_state_dict(cp["state"]); mod.eval()
            _, a0_np = forward_e2e(mod, val_imgs)
            a0 = torch.tensor(a0_np, dtype=torch.float32)

            # 1. Learned F_phi
            law_ok = make_unstd_law(mod.head, mv, sv, kind="ratio")
            # 2. Corrupted random F
            h_bad = build_head("Dense64", seed + 999)
            law_rand = make_unstd_law(h_bad, mv, sv, kind="ratio")
            # 3. Low-residual wrong-group Additive64 (from B15/weights/head_... if present, else train quick additive on train)
            add_p = list(B15_W.glob(f"*_{arch}_{seed}_*Additive*.pt"))
            if add_p:
                acp = load_cp(add_p[0])
                ah = build_head("Additive64", seed)
                ah.load_state_dict(acp["state"])
                law_add = make_unstd_law(ah, float(acp["mean"][0]), float(acp["sd"][0]), kind="additive")
            else:
                # Use B14/weights additive head if available
                add_b14 = Path("B14/weights") / f"{OOD}_{arch}_{seed}_Additive64.pt"
                if add_b14.exists():
                    acp = load_cp(add_b14)
                    ah = build_head("Additive64", seed)
                    ah.load_state_dict(acp["state"])
                    law_add = make_unstd_law(ah, float(acp["mean"][0]), float(acp["sd"][0]), kind="additive")
                else:
                    law_add = make_unstd_law(mod.head, mv, sv, kind="additive")

            for lname, lfn in [("Learned_F_phi", law_ok), ("WrongGroup_Additive64", law_add), ("Corrupted_RandomF", law_rand)]:
                out = adaptive_multi_signal_gate(lfn, a0, val_curves, SC64)
                rows.append(dict(
                    arch=arch,
                    seed=seed,
                    law=lname,
                    res_val_mean=float(out["res_val"].mean()),
                    split_diff_mean=float(out["split_diff"].mean()),
                    curv_mean=float(out["curv"].mean()),
                    b16_fixed_accept=float((out["res_full"] < 0.005).float().mean()),
                    b17_adaptive_accept=float(out["accept"].mean()),
                ))
    return rows


def main() -> None:
    t0 = time.perf_counter()
    print("=== Phase 2.1: Direction D2 Multi-Signal Adaptive Gate Pilot (on B14/pilot_val) ===", flush=True)
    g_rows = pilot_gate_check()
    df_g = save_csv(B17_RES / "pilot_gate.csv", g_rows)
    print(df_g.groupby("law")[["res_val_mean", "split_diff_mean", "b16_fixed_accept", "b17_adaptive_accept"]].mean().round(5).to_string(), flush=True)

    print("\n=== Phase 2.2: Direction A Candidate Selection Pilot (400 steps, seeds 42/43, isolated pilot_val_gap) ===", flush=True)
    a_methods = ["ContStruct", "SC-Learned", "RSL-Relation", "RSL-Correction", "RSL-Unified-v1", "RSL-Unified-v2"]
    a_jobs = [(a, s, m, 400, 3) for a in ("cnn", "vit") for s in (42, 43) for m in a_methods]
    with ProcessPoolExecutor(max_workers=2) as pool:
        a_res = list(pool.map(pilot_dir_a_job, a_jobs))
    df_a = save_csv(B17_RES / "pilot_dir_a.csv", a_res)
    print(df_a.groupby(["arch", "method"])[["train_s", "pilot_gap_rmse_nl", "pilot_gap_rmse_lin", "enc_ridge_pilot_gap"]].mean().round(4).to_string(), flush=True)

    print("\n=== Phase 2.3: Direction C Unified Invariance Pilot (500 steps, seeds 42/43, isolated pilot_val_vis) ===", flush=True)
    c_methods = ["Standard-SC-Marg", "Quotient-MeanStd", "Quotient-Detrend"]
    c_jobs = [(a, s, m, 500, 3) for a in ("cnn", "vit") for s in (42, 43) for m in c_methods]
    with ProcessPoolExecutor(max_workers=2) as pool:
        c_res = list(pool.map(pilot_dir_c_job, c_jobs))
    df_c = save_csv(B17_RES / "pilot_dir_c.csv", c_res)
    print(df_c.groupby(["arch", "method"])[["enc_params", "train_s", "pilot_vis_rmse_nl", "pilot_vis_mrr", "r2_r", "r2_x", "r2_fg", "r2_bg"]].mean().round(4).to_string(), flush=True)

    save_json(B17_RES / "pilot_summary.json", dict(wall_s=round(time.perf_counter() - t0, 2), n_dir_a=len(a_res), n_dir_c=len(c_res)))
    print(f"\nPilot complete in {(time.perf_counter() - t0)/60:.2f} min.", flush=True)


if __name__ == "__main__":
    main()
