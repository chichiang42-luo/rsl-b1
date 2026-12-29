"""Phase 5: Direction A & B Core 5-Seed Confirmation, Mirror Gap, Ablation, and Independent Encoder Audit.

Produces:
  - B17/results/metrics.csv          (Primary 12 arms x 2 arch x 5 seeds + Mirror 5 arms x 2 arch x 5 seeds)
  - B17/results/ood_generalization.csv (All 8 generalization types + Internalization Gap + Composition L=1..16)
  - B17/results/encoder_probe.csv    (Frozen encoder independent Linear Ridge + Constrained Nonlinear MLP probes)
  - B17/results/ablation.csv         (Component ablations of RSL-Unified + FrozenBN)
  - B17/results/dir_ab_resources.json
"""
from __future__ import annotations

import argparse
import copy
import time
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import Ridge

from B16.common import (
    ARCH,
    B14_DIR,
    B16_DATA,
    OOD,
    analytical_disk_law,
    build_head,
    fit_scale_k,
    grade_any,
    load_any_test,
    load_cp,
    make_unstd_law,
    old,
    probe,
    radii,
    recall,
    retrieve,
    rms,
    save_csv,
    save_json,
    sha,
    solve_gn_log,
    stats,
)
from B17.base5 import base_ckpt_path
from B17.common import (
    B17_DATA,
    B17_DIR,
    B17_RES,
    B17_W,
    SC64,
    SEEDS3,
    SEEDS5,
    StandardB17Model,
    adaptive_multi_signal_gate,
    build_standard_model,
    count_params,
    fit_constrained_mlp_probe,
    fit_select_ridge,
    image_cluster_rmse_ci,
    lr_cos,
    probe_local_math,
)
from scripts.stage_b1.metrics import diff

MAIN_STEPS = 800
COMPUTE_MATCHED_STEPS = 920  # 1.15x matched to RSL-Unified wall/FLOP from Pilot (1.125x measured)

PRIMARY_METHODS = [
    "Base-Continued",
    "ContStruct",
    "Compute-Matched",
    "SelfDistill-EMA",
    "SC-HeadOnly",
    "SC-Learned",
    "SC-Analytic",
    "RSL-Relation",
    "RSL-Correction",
    "RSL-Unified",
    "SC-WrongLaw",
]
MIRROR_METHODS = ["ContStruct", "SC-HeadOnly", "SC-Learned", "RSL-Relation", "RSL-Unified"]
ABLATION_METHODS = ["Abl-NoLinRel", "Abl-NoLocProbe", "Abl-NoCurvWeight", "Abl-FrozenBN"]

OOD_TESTS = [
    "fresh",
    "gap_left",
    "gap_right",
    "gap",
    "gap_extrap_hi",
    "gap_extrap_lo",
    "indep_render_fresh",
    "vis_gap_combo",
]


def ab_ckpt(suite: str, arch: str, seed: int, method: str, steps: int):
    return B17_W / f"ab_{suite}_{arch}_{seed}_{method}.{steps}.pt"


def load_b17_or_old_test(name: str):
    """Unified loader for B14, B16, and B17 circle test sets -> (r, quad, cand, corr_curve, plane_curve, imgs)."""
    if (B17_DATA / f"{name}.npy").exists():
        imgs = np.load(B17_DATA / f"{name}.npy")
        r = np.load(B17_DATA / f"{name}_meta.npy")[:, 0]
        cc = np.load(B17_DATA / f"{name}_corr_curve.npy")
        pc = np.load(B17_DATA / f"{name}_plane_curve.npy")
        with np.load(B17_DATA / f"{name}_pairs.npz") as z:
            return r, z["quad"], z["cand"], cc, pc, imgs
    r, q, cand, _, cc, imgs = load_any_test(name)
    return r, q, cand, cc, cc, imgs


@torch.no_grad()
def forward_std(model: StandardB17Model, imgs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    zs, cs = [], []
    for i in range(0, len(imgs), 128):
        xb = torch.from_numpy(imgs[i : i + 128, None]).float() / 255.0
        z, a = model.pure_forward(xb)
        zs.append(z.numpy()); cs.append(a.numpy())
    return np.concatenate(zs, 0), np.concatenate(cs, 0)


def train_ab_job(args: tuple[str, str, int, str, int, int]) -> dict:
    suite, arch, seed, method, total_steps, threads = args
    torch.set_num_threads(threads)
    dest = ab_ckpt(suite, arch, seed, method, total_steps)
    if dest.exists():
        cp = load_cp(dest)
        return dict(job=dest.stem, suite=suite, arch=arch, seed=seed, method=method, steps=total_steps,
                    seconds=float(cp["seconds"]), skipped=True, val_var_a=float(cp["val_var_a"]))

    t0 = time.perf_counter()
    base_imgs = np.load(B14_DIR / "pilot_train.npy")
    base_curves = np.load(old.R / f"{OOD}_train.npz")["curve"].astype(np.float32)
    base_r = radii(OOD, "train")
    assert not ((base_r >= 12.0) & (base_r <= 18.0)).any()

    val_imgs = np.load(B14_DIR / "pilot_val.npy")[:256]
    val_curves = np.load(old.R / f"{OOD}_val.npz")["curve"][:256].astype(np.float32)

    if suite == "mirror":
        pool_imgs = np.load(B17_DATA / "sc_gap_right.npy")
        pool_curves = np.load(B17_DATA / "sc_gap_right_corr_curve.npy").astype(np.float32)
        pool_r = np.load(B17_DATA / "sc_gap_right_meta.npy")[:, 0]
        assert (pool_r >= 15.0).all() and (pool_r <= 18.0).all(), "Mirror pool leaked into gap_left!"
    else:
        pool_imgs = np.load(B16_DATA / "sc_gap_left.npy")
        pool_curves = np.load(B16_DATA / "sc_gap_left_corr_curve.npy").astype(np.float32)
        pool_r = np.load(B16_DATA / "sc_gap_left_meta.npy")[:, 0]
        assert (pool_r >= 12.0).all() and (pool_r < 15.0).all(), "Primary pool leaked into gap_right!"

    src_cp = load_cp(base_ckpt_path(arch, seed))
    mv, sv = float(src_cp["mean"][0]), float(src_cp["sd"][0])
    model = build_standard_model(arch, seed)
    model.load_state_dict(src_cp["state"], strict=False)
    for p in model.head.F.parameters():
        p.requires_grad_(False)
    law = make_unstd_law(model.head, mv, sv, kind="ratio")

    # Fit unlabeled k_base for SC-Analytic (only uses base_curves + analytic F0, zero labels!)
    k_base = 1.0
    if method == "SC-Analytic":
        model.eval()
        with torch.no_grad():
            xb0 = torch.from_numpy(base_imgs[:512, None]).float() / 255.0
            a_m0 = model.coord(xb0)
            a_an0, _, _ = solve_gn_log(analytical_disk_law, torch.full_like(a_m0, 12.0), torch.from_numpy(base_curves[:512]), SC64, steps=10)
            k_base = float((a_m0 / a_an0.clamp(min=1.0)).median())

    # Initialize lin_rel without labels (aligning with base model's own log(a0))
    model.eval()
    with torch.no_grad():
        zb_i, q_i = [], []
        for i in range(0, 1024, 128):
            xb = torch.from_numpy(base_imgs[i : i + 128, None]).float() / 255.0
            _, zb = model.encode(xb)
            zb_i.append(zb)
            q_i.append(model.head.scale(model.head.h(zb)).log())
        reg0 = Ridge(alpha=1.0).fit(torch.cat(zb_i, 0).numpy(), torch.cat(q_i, 0).numpy().ravel())
        model.lin_rel.weight.copy_(torch.tensor(reg0.coef_[None, :], dtype=torch.float32))
        model.lin_rel.bias.copy_(torch.tensor([reg0.intercept_], dtype=torch.float32))

    # Wrong law for SC-WrongLaw
    law_wrong = None
    if method == "SC-WrongLaw":
        h_bad = build_head("Dense64", seed + 999)
        law_wrong = make_unstd_law(h_bad, mv, sv, kind="ratio")

    # EMA teacher for SelfDistill-EMA
    teacher = None
    if method == "SelfDistill-EMA":
        teacher = copy.deepcopy(model)
        teacher.eval()
        for p in teacher.parameters():
            p.requires_grad_(False)

    head_only = method == "SC-HeadOnly"
    frozen_bn = method == "Abl-FrozenBN"
    if head_only:
        model.enc.eval(); model.bn.eval()
        for p in model.enc.parameters():
            p.requires_grad_(False)
        with torch.no_grad():
            def enc_zb(imgs):
                outs = []
                for i in range(0, len(imgs), 128):
                    _, zb = model.encode(torch.from_numpy(imgs[i : i + 128, None]).float() / 255.0)
                    outs.append(zb)
                return torch.cat(outs, 0)
            zb_base_all = enc_zb(base_imgs)
            zb_pool_all = enc_zb(pool_imgs)
            zb_val_all = enc_zb(val_imgs)
        opt = torch.optim.Adam([{"params": list(model.head.h.parameters()), "lr": 3e-3}])
    else:
        head_params = list(model.head.h.parameters()) + list(model.lin_rel.parameters()) + list(model.corr_head.parameters())
        opt = torch.optim.Adam([
            {"params": head_params, "lr": 3e-3},
            {"params": list(model.enc.parameters()), "lr": 2e-4},
        ])

    gen = torch.Generator().manual_seed(seed + (17800 if suite == "mirror" else 17400))
    n_b, n_p = len(base_imgs), len(pool_imgs)
    x_va_t = torch.from_numpy(val_imgs[:, None]).float() / 255.0
    y_va_t = torch.from_numpy(val_curves)

    gate_buf = []
    hist = []
    begin = time.perf_counter()

    for step in range(1, total_steps + 1):
        fac = lr_cos(step, total_steps, warmup=50)
        opt.param_groups[0]["lr"] = 3e-3 * fac
        if not head_only:
            opt.param_groups[1]["lr"] = 2e-4 * fac

        if method == "Base-Continued":
            ib = torch.randint(n_b, (32,), generator=gen).numpy()
            xb = torch.from_numpy(base_imgs[ib, None]).float() / 255.0
            yb = torch.from_numpy(base_curves[ib])
            model.train()
            _, zb = model.encode(xb)
            a0 = model.head.scale(model.head.h(zb))
            loss = ((law(a0, SC64) - yb) / sv).square().mean()
            gate_acc = 1.0
        else:
            ib = torch.randint(n_b, (16,), generator=gen).numpy()
            ip = torch.randint(n_p, (16,), generator=gen).numpy()
            yb = torch.from_numpy(np.concatenate([base_curves[ib], pool_curves[ip]], 0))

            if head_only:
                zb = torch.cat([zb_base_all[ib], zb_pool_all[ip]], 0)
                a0 = model.head.scale(model.head.h(zb))
            else:
                xb = torch.from_numpy(np.concatenate([base_imgs[ib], pool_imgs[ip]], 0)[:, None]).float() / 255.0
                model.train()
                if frozen_bn:
                    model.bn.eval()
                _, zb = model.encode(xb)
                a0 = model.head.scale(model.head.h(zb))
            q0 = a0.log().squeeze(-1)

            if method in ("ContStruct", "Compute-Matched"):
                loss = ((law(a0, SC64) - yb) / sv).square().mean()
                gate_acc = 1.0
            elif method == "SelfDistill-EMA":
                loss_b = ((law(a0[:16], SC64) - yb[:16]) / sv).square().mean()
                with torch.no_grad():
                    teacher.eval()
                    q_tea = teacher.coord(xb[16:]).log().squeeze(-1)
                loss_p = (q0[16:] - q_tea).square().mean()
                loss = 0.5 * loss_b + 0.5 * loss_p
                gate_acc = 1.0
            elif method == "SC-WrongLaw":
                loss_b = ((law(a0[:16], SC64) - yb[:16]) / sv).square().mean()
                with torch.no_grad():
                    g_bad = adaptive_multi_signal_gate(law_wrong, a0[16:], yb[16:], SC64, steps=5)
                    q_bad = g_bad["a_star"].log().squeeze(-1)
                    gate_acc = float(g_bad["accept"].mean())
                loss_p = (q0[16:] - q_bad).square().mean()
                loss = 0.5 * loss_b + 0.5 * loss_p
            elif method == "SC-Analytic":
                with torch.no_grad():
                    a0_ph = a0 / max(k_base, 0.1)
                    g_an = adaptive_multi_signal_gate(analytical_disk_law, a0_ph, yb, SC64, tau_val=0.002, max_split_diff=0.08, min_curv=1e-4, steps=5)
                    q_star = (g_an["a_star"] * k_base).log().squeeze(-1)
                    w = g_an["accept"]
                    gate_acc = float(w.mean())
                    if w.sum() < 1:
                        w = torch.ones_like(w)
                loss = (w * (q0 - q_star).square()).sum() / w.sum()
            else:
                # Self-corrective structural methods using learned F_phi + adaptive multi-signal gate
                with torch.no_grad():
                    g_out = adaptive_multi_signal_gate(law, a0, yb, SC64, tau_val=0.002, max_split_diff=0.08, min_curv=1e-4, steps=5)
                    q_star = g_out["a_star"].log().squeeze(-1)
                    w = g_out["accept"]
                    curv = g_out["curv"]
                    gate_acc = float(w.mean())
                    if w.sum() < 1:
                        w = torch.ones_like(w)

                if method in ("SC-Learned", "SC-HeadOnly"):
                    loss = (w * (q0 - q_star).square()).sum() / w.sum()
                elif method == "RSL-Relation":
                    perm = torch.randperm(len(q0), generator=gen)
                    wp = w * w[perm]
                    if wp.sum() < 1:
                        wp = torch.ones_like(wp)
                    dq_star = q_star - q_star[perm]
                    q_lin = model.lin_rel(zb).squeeze(-1)
                    l_anchor = (w * (q0 - q_star).square()).sum() / w.sum()
                    l_rel_h = (wp * ((q0 - q0[perm]) - dq_star).square()).sum() / wp.sum()
                    l_rel_z = (wp * ((q_lin - q_lin[perm]) - dq_star).square()).sum() / wp.sum()
                    loss = 0.5 * l_anchor + 0.5 * l_rel_h + 0.5 * l_rel_z
                elif method == "RSL-Correction":
                    with torch.no_grad():
                        res_m, gn_m, _ = probe_local_math(law, q0[:, None], yb, SC64, delta=0.15)
                    cw = w * (curv / curv.mean().clamp(min=1e-6)).clamp(0.25, 4.0)
                    l_curv = (cw * (q0 - q_star).square()).sum() / cw.sum().clamp(min=1e-6)
                    l_loc = 0.0
                    for tag, dval in [("neg", -0.15), ("zero", 0.0), ("pos", +0.15)]:
                        dcol = torch.full((len(zb), 1), dval)
                        pred_loc = model.corr_head(torch.cat([zb, dcol], dim=1))
                        l_loc = l_loc + (w * ((pred_loc[:, 0] - gn_m[tag]).square() + 0.25 * (pred_loc[:, 1] - (res_m[tag] - res_m["zero"]) * 100.0).square())).sum() / w.sum()
                    loss = l_curv + 0.25 * (l_loc / 3.0)
                elif method in ("RSL-Unified", "Abl-NoLinRel", "Abl-NoLocProbe", "Abl-NoCurvWeight", "Abl-FrozenBN"):
                    perm = torch.randperm(len(q0), generator=gen)
                    wp = w * w[perm]
                    if wp.sum() < 1:
                        wp = torch.ones_like(wp)
                    dq_star = q_star - q_star[perm]
                    if method == "Abl-NoCurvWeight":
                        cw = w
                    else:
                        cw = w * (curv / curv.mean().clamp(min=1e-6)).clamp(0.25, 4.0)
                    l_curv = (cw * (q0 - q_star).square()).sum() / cw.sum().clamp(min=1e-6)
                    loss = 0.5 * l_curv
                    if method != "Abl-NoLinRel":
                        q_lin = model.lin_rel(zb).squeeze(-1)
                        l_rel_z = (wp * ((q_lin - q_lin[perm]) - dq_star).square()).sum() / wp.sum()
                        loss = loss + 0.5 * l_rel_z
                    if method != "Abl-NoLocProbe":
                        with torch.no_grad():
                            res_m, gn_m, _ = probe_local_math(law, q0[:, None], yb, SC64, delta=0.15)
                        l_loc = 0.0
                        for tag, dval in [("neg", -0.15), ("pos", +0.15)]:
                            dcol = torch.full((len(zb), 1), dval)
                            pred_loc = model.corr_head(torch.cat([zb, dcol], dim=1))
                            l_loc = l_loc + (w * ((pred_loc[:, 0] - gn_m[tag]).square() + 0.25 * (pred_loc[:, 1] - (res_m[tag] - res_m["zero"]) * 100.0).square())).sum() / w.sum()
                        loss = loss + 0.2 * (l_loc / 2.0)
                else:
                    raise ValueError(method)

        gate_buf.append(gate_acc)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if teacher is not None:
            with torch.no_grad():
                for pt, ps in zip(teacher.parameters(), model.parameters()):
                    pt.mul_(0.995).add_(ps, alpha=0.005)
                for bt, bs in zip(teacher.buffers(), model.buffers()):
                    bt.copy_(bs)

        if step % 200 == 0 or step == total_steps:
            model.eval()
            with torch.no_grad():
                if head_only:
                    av = model.head.scale(model.head.h(zb_val_all))
                else:
                    av = torch.cat([model.coord(x_va_t[j : j + 64]) for j in range(0, len(x_va_t), 64)], 0)
                vres = float((law(av, SC64) - y_va_t).square().mean())
                vvar = float(av.var())
            hist.append(dict(step=step, loss=float(loss.detach()), val_resid=vres, val_var_a=vvar, gate_accept=float(np.mean(gate_buf[-200:]))))

    sec = time.perf_counter() - begin
    cp = dict(
        job=[suite, arch, seed, method],
        steps=total_steps,
        state=model.state_dict(),
        history=hist,
        seconds=sec,
        mean=[mv],
        sd=[sv],
        val_resid=hist[-1]["val_resid"],
        val_var_a=hist[-1]["val_var_a"],
        gate_accept_mean=float(np.mean(gate_buf)),
        n_params=count_params(model.enc) + count_params(model.head.h),
        protocol=sha(B17_DIR / "protocol.md"),
    )
    tmp = dest.with_suffix(".tmp")
    torch.save(cp, tmp)
    tmp.replace(dest)
    print(f"Done {suite}_{arch}_{seed}_{method:16s} ({total_steps}st): val_res={hist[-1]['val_resid']:.5f} var={hist[-1]['val_var_a']:.2f} t={sec:.1f}s", flush=True)
    return dict(job=dest.stem, suite=suite, arch=arch, seed=seed, method=method, steps=total_steps,
                seconds=sec, skipped=False, val_var_a=hist[-1]["val_var_a"])


def evaluate_all_ab() -> None:
    torch.set_num_threads(4)
    tr_imgs = np.load(B14_DIR / "pilot_train.npy")
    tr_r = radii(OOD, "train")
    va_imgs = np.load(B14_DIR / "pilot_val.npy")
    va_r = radii(OOD, "val")
    tr_curves = np.load(old.R / f"{OOD}_train.npz")["curve"].astype(np.float32)

    test_data = {t: load_b17_or_old_test(t) for t in OOD_TESTS}

    m_rows, ood_rows, enc_rows, abl_rows = [], [], [], []

    # Precompute hybrid GN-log-5 reference per (arch, seed) from Base model's learned law F_phi
    hybrid_ref = {}
    for arch, seed in product(ARCH, SEEDS5):
        cp_b = load_cp(base_ckpt_path(arch, seed))
        mv, sv = float(cp_b["mean"][0]), float(cp_b["sd"][0])
        mod_b = build_standard_model(arch, seed)
        mod_b.load_state_dict(cp_b["state"], strict=False); mod_b.eval()
        law_b = make_unstd_law(mod_b.head, mv, sv, kind="ratio")
        _, a_tr_b = forward_std(mod_b, tr_imgs)
        a_tr_hyb, _, _ = solve_gn_log(law_b, torch.tensor(a_tr_b, dtype=torch.float32), torch.tensor(tr_curves), SC64, steps=5)
        dec_hyb_lin = probe(a_tr_hyb.numpy(), tr_r, False)
        for tname in OOD_TESTS:
            r_te, q, cand, cc, pc, imgs_te = test_data[tname]
            _, a_te_b = forward_std(mod_b, imgs_te)
            c_use = pc if tname == "vis_gap_combo" else cc
            a_te_hyb, _, _ = solve_gn_log(law_b, torch.tensor(a_te_b, dtype=torch.float32), torch.tensor(c_use, dtype=torch.float32), SC64, steps=5)
            qa, qb, qc, qd = q.T
            out_h = a_te_hyb.numpy()[qc] + (a_te_hyb.numpy()[qb] - a_te_hyb.numpy()[qa])
            hybrid_ref[(arch, seed, tname)] = rms(dec_hyb_lin(out_h) - r_te[qd])

    def eval_one(suite: str, arch: str, seed: int, method: str, steps: int, run_tests: list[str], do_enc_probe: bool, is_ablation: bool = False):
        if method == "Base":
            cp = load_cp(base_ckpt_path(arch, seed))
            sec = 0.0
            gate_acc = 1.0
        else:
            cp = load_cp(ab_ckpt(suite, arch, seed, method, steps))
            sec = float(cp["seconds"])
            gate_acc = float(cp.get("gate_accept_mean", 1.0))

        mod = build_standard_model(arch, seed)
        mod.load_state_dict(cp["state"], strict=False)
        mod.eval()
        n_params = count_params(mod.enc) + count_params(mod.head.h)

        z_tr, a_tr = forward_std(mod, tr_imgs)
        z_va, _ = forward_std(mod, va_imgs)
        dec_nl = probe(a_tr, tr_r, True)
        dec_lin = probe(a_tr, tr_r, False)

        # Representation health on fresh
        z_fr, _ = forward_std(mod, test_data["fresh"][5])
        st_z = stats(z_fr)
        collapse = bool(st_z["trace"] <= 1e-6 or float(a_tr.var()) <= 1e-6)

        # Fit independent frozen-encoder probes (head H + lin_rel + corr_head completely discarded!)
        mu_r = sd_r = reg_r = mlp_pred = None
        if do_enc_probe:
            mu_r, sd_r, reg_r = fit_select_ridge(z_tr, tr_r, z_va, va_r)
            mlp_pred = fit_constrained_mlp_probe(z_tr, tr_r, z_va, va_r, seed=seed + 17700)
            enc_r_tr = reg_r.predict((z_tr - mu_r) / sd_r)[:, None]
            enc_m_tr = mlp_pred(z_tr)[:, None]

        for tname in run_tests:
            r_te, q, cand, _, _, imgs_te = test_data[tname]
            z_te, a_te = forward_std(mod, imgs_te)
            qa, qb, qc, qd = q.T
            out = a_te[qc] + (a_te[qb] - a_te[qa])
            e_nl = dec_nl(out) - r_te[qd]
            e_lin = dec_lin(out) - r_te[qd]
            ranks = retrieve(a_te, diff, q, cand)
            rec = recall(ranks)
            ci_lo, ci_hi = image_cluster_rmse_ci(e_lin, q, n_boot=150)

            hyb_err = hybrid_ref[(arch, seed, tname)]
            rmse_lin = rms(e_lin)
            rmse_nl = rms(e_nl)
            int_gap = rmse_lin - hyb_err
            rel_gap = int_gap / max(hyb_err, 1e-6)

            # Composition L=16 on fresh
            comp_l16 = np.nan
            if tname == "fresh":
                dr = r_te[qb] - r_te[qa]
                last = r_te[qc] + 16 * dr
                common = (last >= 5) & (last <= 24)
                h16 = a_te[qc] + 16 * (a_te[qb] - a_te[qa])
                comp_l16 = rms((dec_lin(h16) - last)[common])

            row = dict(
                suite=suite,
                arch=arch,
                seed=seed,
                method=method,
                mode="pure_forward",
                steps=steps,
                test=tname,
                rmse_lin=rmse_lin,
                rmse_nl=rmse_nl,
                single_lin=rms(dec_lin(a_te) - r_te),
                mae_lin=float(np.abs(e_lin).mean()),
                failure_rate=float((np.abs(e_lin) > 0.5).mean()),
                mrr=rec["mrr"],
                recall1=rec["recall1"],
                ci95_cluster_lo=ci_lo,
                ci95_cluster_hi=ci_hi,
                hybrid_gn5_rmse=hyb_err,
                internalization_gap=int_gap,
                rel_internalization_gap=rel_gap,
                comp_l16_lin=comp_l16,
                z_rank=st_z["rank"],
                var_a=float(a_tr.var()),
                collapse=collapse,
                gate_accept=gate_acc,
                train_s=sec,
                n_params=n_params,
            )
            if is_ablation:
                abl_rows.append(row)
            else:
                ood_rows.append(row)
                if tname in ("fresh", "gap_left", "gap_right", "gap"):
                    m_rows.append(row)

            if do_enc_probe:
                pr_r = reg_r.predict((z_te - mu_r) / sd_r)[:, None]
                pr_m = mlp_pred(z_te)[:, None]
                r_tr_dec = probe(enc_r_tr, tr_r, False)
                m_tr_dec = probe(enc_m_tr, tr_r, False)
                er_trans = rms(r_tr_dec(pr_r[qc] + pr_r[qb] - pr_r[qa]) - r_te[qd])
                em_trans = rms(m_tr_dec(pr_m[qc] + pr_m[qb] - pr_m[qa]) - r_te[qd])
                enc_rows.append(dict(
                    suite=suite,
                    arch=arch,
                    seed=seed,
                    method=method,
                    test=tname,
                    ridge_single_rmse=rms(pr_r.ravel() - r_te),
                    ridge_transfer_rmse=er_trans,
                    ridge_mrr=recall(retrieve(pr_r, diff, q, cand))["mrr"],
                    mlp_single_rmse=rms(pr_m.ravel() - r_te),
                    mlp_transfer_rmse=em_trans,
                    mlp_mrr=recall(retrieve(pr_m, diff, q, cand))["mrr"],
                    z_rank=st_z["rank"],
                ))

    # 1. Primary 12 arms x 5 seeds
    for arch, seed in product(ARCH, SEEDS5):
        eval_one("primary", arch, seed, "Base", 0, OOD_TESTS, do_enc_probe=True)
        for m in PRIMARY_METHODS:
            st = COMPUTE_MATCHED_STEPS if m == "Compute-Matched" else MAIN_STEPS
            tests_m = OOD_TESTS if m in ("ContStruct", "Compute-Matched", "SC-HeadOnly", "SC-Learned", "RSL-Relation", "RSL-Correction", "RSL-Unified", "SC-Analytic") else ["fresh", "gap_left", "gap_right", "gap"]
            eval_one("primary", arch, seed, m, st, tests_m, do_enc_probe=(m in ("ContStruct", "Compute-Matched", "SC-HeadOnly", "SC-Learned", "RSL-Relation", "RSL-Correction", "RSL-Unified", "SC-WrongLaw")))
        print(f"Evaluated Primary {arch} seed {seed}", flush=True)

    # 2. Mirror 5 arms x 5 seeds
    for arch, seed in product(ARCH, SEEDS5):
        for m in MIRROR_METHODS:
            eval_one("mirror", arch, seed, m, MAIN_STEPS, ["fresh", "gap_left", "gap_right", "gap"], do_enc_probe=True)
        print(f"Evaluated Mirror {arch} seed {seed}", flush=True)

    # 3. Ablation arms x 3 seeds (+ copy RSL-Unified 3 seeds into ablation table for direct comparison)
    for arch, seed in product(ARCH, SEEDS3):
        for m in ["RSL-Unified"] + ABLATION_METHODS:
            suite_src = "primary" if m == "RSL-Unified" else "ablation"
            eval_one(suite_src, arch, seed, m, MAIN_STEPS, ["fresh", "gap_left", "gap_right"], do_enc_probe=False, is_ablation=True)

    df_m = save_csv(B17_RES / "metrics.csv", m_rows)
    save_csv(B17_RES / "ood_generalization.csv", ood_rows)
    df_e = save_csv(B17_RES / "encoder_probe.csv", enc_rows)
    df_a = save_csv(B17_RES / "ablation.csv", abl_rows)

    print("\n=== PRIMARY GAP_RIGHT (STRICTLY UNSEEN [15,18]) 5-SEED MEAN rmse_lin ===")
    p_gr = df_m[(df_m["suite"] == "primary") & (df_m["test"] == "gap_right")]
    print(p_gr.groupby(["arch", "method"])[["rmse_lin", "rmse_nl", "mrr", "internalization_gap"]].mean().round(4).to_string())

    print("\n=== MIRROR GAP_LEFT (STRICTLY UNSEEN [12,15)) 5-SEED MEAN rmse_lin ===")
    m_gl = df_m[(df_m["suite"] == "mirror") & (df_m["test"] == "gap_left")]
    print(m_gl.groupby(["arch", "method"])[["rmse_lin", "rmse_nl", "mrr"]].mean().round(4).to_string())

    print("\n=== INDEPENDENT FROZEN ENCODER PROBES ON PRIMARY GAP_RIGHT (5-SEED MEAN) ===")
    e_gr = df_e[(df_e["suite"] == "primary") & (df_e["test"] == "gap_right")]
    print(e_gr.groupby(["arch", "method"])[["ridge_single_rmse", "mlp_single_rmse"]].mean().round(4).to_string())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["all", "train_primary", "train_mirror", "train_ablation", "eval"], default="all")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--threads", type=int, default=3)
    args = ap.parse_args()

    t0 = time.perf_counter()
    res_all = []

    if args.part in ("all", "train_primary"):
        jobs = [
            ("primary", a, s, m, COMPUTE_MATCHED_STEPS if m == "Compute-Matched" else MAIN_STEPS, args.threads)
            for m in PRIMARY_METHODS for a in ARCH for s in SEEDS5
        ]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            res_all.extend(list(pool.map(train_ab_job, jobs)))

    if args.part in ("all", "train_mirror"):
        jobs = [("mirror", a, s, m, MAIN_STEPS, args.threads) for m in MIRROR_METHODS for a in ARCH for s in SEEDS5]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            res_all.extend(list(pool.map(train_ab_job, jobs)))

    if args.part in ("all", "train_ablation"):
        jobs = [("ablation", a, s, m, MAIN_STEPS, args.threads) for m in ABLATION_METHODS for a in ARCH for s in SEEDS3]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            res_all.extend(list(pool.map(train_ab_job, jobs)))

    if res_all:
        save_json(B17_RES / f"dir_ab_{args.part}_resources.json", dict(wall_s=round(time.perf_counter() - t0, 2), n_runs=len(res_all), runs=res_all))

    if args.part in ("all", "eval"):
        evaluate_all_ab()

    print(f"Direction A/B ({args.part}) complete in {(time.perf_counter()-t0)/60:.2f} min.", flush=True)


if __name__ == "__main__":
    main()
