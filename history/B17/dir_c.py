"""Phase 6: Direction C — Unified Visual Invariance (Additive + Multiplicative + Complex) & Complete Information Retention.

Trained strictly on base [5,12) U (18,24] + B16/sc_vis_bp (bg in [0,0.35], pos in [26,38], fg=1.0, NO gap, NO gradient, NO dark fg).
Evaluates ALL 11 visual & combo conditions + complete information retention + subspace leakage + independent encoder probes.
"""
from __future__ import annotations

import argparse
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
    b14_arr,
    load_any_test,
    load_cp,
    make_unstd_law,
    marginals_batch,
    old,
    probe,
    probes_rows,
    radii,
    recall,
    retrieve,
    rms,
    save_csv,
    save_json,
    sha,
    solve_gn_log,
    stats,
    fit_scale_k,
)
from B17.base5 import base_ckpt_path
from B17.common import (
    B17_DATA,
    B17_DIR,
    B17_RES,
    B17_W,
    QuotientB17Model,
    SC64,
    SEEDS3,
    SEEDS5,
    StandardB17Model,
    adaptive_multi_signal_gate,
    build_standard_model,
    count_params,
    fit_select_ridge,
    lr_cos,
)
from B17.dir_ab import load_b17_or_old_test
from scripts.stage_b1.metrics import diff

VIS_STD_STEPS = 1000
VIS_QUOT_STEPS = 1200  # Trained from scratch (total 1,200 steps < 3,000 + 1,000 = 4,000 for standard arms!)
VIS_MAIN_METHODS = ["Vis-ContStruct", "Vis-SC-Learned", "Vis-SC-Marg", "RSL-Quotient"]
VIS_ABL_METHODS = ["RSL-Quotient-MeanStd"]
VIS_EVAL_TESTS = [
    "disk",
    "background",
    "position",
    "gradient",
    "foreground",
    "contrast",
    "mixed",
    "vis_nonlin_bg",
    "vis_local_illum",
    "gap",
    "vis_gap_combo",
]
DRIFT_CONDS = ["background", "position", "gradient", "foreground", "contrast"]


def vis_ckpt(arch: str, seed: int, method: str, steps: int):
    return B17_W / f"vis_{arch}_{seed}_{method}.{steps}.pt"


@torch.no_grad()
def forward_vis_model(model, imgs: np.ndarray, is_quot: bool):
    model.eval()
    zs, zss, cs = [], [], []
    for i in range(0, len(imgs), 128):
        xb = torch.from_numpy(imgs[i : i + 128, None]).float() / 255.0
        if is_quot:
            z_all, zbs, _, _ = model.encode(xb)
            a = model.scale(model.h(zbs))
            zs.append(z_all.numpy()); zss.append(zbs.numpy()); cs.append(a.numpy())
        else:
            z, a = model.pure_forward(xb)
            zs.append(z.numpy()); zss.append(z.numpy()); cs.append(a.numpy())
    return np.concatenate(zs, 0), np.concatenate(zss, 0), np.concatenate(cs, 0)


def train_vis_job(args: tuple[str, int, str, int, int]) -> dict:
    arch, seed, method, total_steps, threads = args
    torch.set_num_threads(threads)
    dest = vis_ckpt(arch, seed, method, total_steps)
    if dest.exists():
        cp = load_cp(dest)
        return dict(job=dest.stem, arch=arch, seed=seed, method=method, steps=total_steps, seconds=float(cp["seconds"]), skipped=True)

    base_imgs = np.load(B14_DIR / "pilot_train.npy")
    base_curves = np.load(old.R / f"{OOD}_train.npz")["curve"].astype(np.float32)
    base_r = radii(OOD, "train")
    assert not ((base_r >= 12.0) & (base_r <= 18.0)).any()
    base_marg = marginals_batch(base_imgs)

    pool_imgs = np.load(B16_DATA / "sc_vis_bp.npy")
    pool_curves = np.load(B16_DATA / "sc_vis_bp_corr_curve.npy").astype(np.float32)
    pool_marg = np.load(B16_DATA / "sc_vis_bp_marg.npy").astype(np.float32)
    pool_r = np.load(B16_DATA / "sc_vis_bp_meta.npy")[:, 0]
    assert not ((pool_r >= 12.0) & (pool_r <= 18.0)).any()

    val_imgs = np.load(B14_DIR / "pilot_val.npy")[:256]
    val_curves = np.load(old.R / f"{OOD}_val.npz")["curve"][:256].astype(np.float32)

    all_m = np.concatenate([base_marg[:2048], pool_marg[:2048]], 0)
    m_mu = all_m.mean(0, keepdims=True)
    m_sd = np.clip(all_m.std(0, keepdims=True), 1e-6, None)
    base_m_t = torch.tensor((base_marg - m_mu) / m_sd, dtype=torch.float32)
    pool_m_t = torch.tensor((pool_marg - m_mu) / m_sd, dtype=torch.float32)

    src_cp = load_cp(base_ckpt_path(arch, seed))
    mv, sv = float(src_cp["mean"][0]), float(src_cp["sd"][0])
    is_quot = method.startswith("RSL-Quotient")

    if is_quot:
        detrend = method == "RSL-Quotient"
        model = QuotientB17Model(arch, seed=seed, detrend_linear=detrend)
        # Share the exact same learned F_phi from Base model (zero analytical prior!)
        model.F.load_state_dict({k.replace("head.F.", ""): v for k, v in src_cp["state"].items() if k.startswith("head.F.")})
        for p in model.F.parameters():
            p.requires_grad_(False)
        law = lambda a, sc: model.law_unstd(a, sc, mv, sv)
        head_p = list(model.h.parameters()) + list(model.lin_rel.parameters()) + list(model.marg_app.parameters())
        enc_lr = 5e-4
        opt = torch.optim.Adam([{"params": head_p, "lr": 3e-3}, {"params": list(model.enc.parameters()), "lr": enc_lr}])
    else:
        with_marg = method == "Vis-SC-Marg"
        model = build_standard_model(arch, seed, with_marg=with_marg)
        model.load_state_dict(src_cp["state"], strict=False)
        for p in model.head.F.parameters():
            p.requires_grad_(False)
        law = make_unstd_law(model.head, mv, sv, kind="ratio")
        head_p = list(model.head.h.parameters()) + (list(model.marg.parameters()) if with_marg else [])
        enc_lr = 2e-4
        opt = torch.optim.Adam([{"params": head_p, "lr": 3e-3}, {"params": list(model.enc.parameters()), "lr": enc_lr}])

    gen = torch.Generator().manual_seed(seed + 17900)
    n_b, n_p = len(base_imgs), len(pool_imgs)
    x_va_t = torch.from_numpy(val_imgs[:, None]).float() / 255.0
    y_va_t = torch.from_numpy(val_curves)

    begin = time.perf_counter()
    hist = []
    gate_buf = []

    for step in range(1, total_steps + 1):
        fac = lr_cos(step, total_steps, warmup=50)
        opt.param_groups[0]["lr"] = 3e-3 * fac
        opt.param_groups[1]["lr"] = enc_lr * fac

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
                g_out = adaptive_multi_signal_gate(law, a0, yb, SC64, tau_val=0.002, max_split_diff=0.08, min_curv=1e-4, steps=5)
                q_star = g_out["a_star"].log().squeeze(-1)
                w = g_out["accept"]
                curv = g_out["curv"]
                gate_acc = float(w.mean())
                if w.sum() < 1:
                    w = torch.ones_like(w)
            perm = torch.randperm(len(q0), generator=gen)
            wp = w * w[perm]
            if wp.sum() < 1:
                wp = torch.ones_like(wp)
            cw = w * (curv / curv.mean().clamp(min=1e-6)).clamp(0.25, 4.0)
            l_sc = (cw * (q0 - q_star).square()).sum() / cw.sum().clamp(min=1e-6)
            q_lin = model.lin_rel(zbs).squeeze(-1)
            l_rel = (wp * ((q_lin - q_lin[perm]) - (q_star - q_star[perm])).square()).sum() / wp.sum()
            # Appearance fiber retains full marginals + (mean, std, gx, gy) with zero GT labels
            tgt_app = torch.cat([mb, fiber], dim=1)
            l_app = (model.marg_app(zba) - tgt_app).square().mean()
            loss = 0.6 * l_sc + 0.4 * l_rel + l_app
        else:
            _, zb = model.encode(xb)
            a0 = model.head.scale(model.head.h(zb))
            q0 = a0.log().squeeze(-1)
            if method == "Vis-ContStruct":
                loss = ((law(a0, SC64) - yb) / sv).square().mean()
                gate_acc = 1.0
            else:
                with torch.no_grad():
                    g_out = adaptive_multi_signal_gate(law, a0, yb, SC64, tau_val=0.002, max_split_diff=0.08, min_curv=1e-4, steps=5)
                    q_star = g_out["a_star"].log().squeeze(-1)
                    w = g_out["accept"]
                    gate_acc = float(w.mean())
                    if w.sum() < 1:
                        w = torch.ones_like(w)
                loss = (w * (q0 - q_star).square()).sum() / w.sum()
                if method == "Vis-SC-Marg":
                    loss = loss + (model.marg(zb) - mb).square().mean()

        gate_buf.append(gate_acc)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % 300 == 0 or step == total_steps:
            model.eval()
            with torch.no_grad():
                av = torch.cat([model.coord(x_va_t[j : j + 64]) for j in range(0, len(x_va_t), 64)], 0)
                vres = float((law(av, SC64) - y_va_t).square().mean())
                vvar = float(av.var())
            hist.append(dict(step=step, loss=float(loss.detach()), val_resid=vres, val_var_a=vvar, gate_accept=float(np.mean(gate_buf[-200:]))))

    sec = time.perf_counter() - begin
    cp = dict(
        job=["vis", arch, seed, method],
        steps=total_steps,
        is_quot=is_quot,
        state=model.state_dict(),
        history=hist,
        seconds=sec,
        mean=[mv],
        sd=[sv],
        val_resid=hist[-1]["val_resid"],
        val_var_a=hist[-1]["val_var_a"],
        n_params=count_params(model.enc),
        protocol=sha(B17_DIR / "protocol.md"),
    )
    tmp = dest.with_suffix(".tmp")
    torch.save(cp, tmp)
    tmp.replace(dest)
    print(f"Done vis_{arch}_{seed}_{method:20s}: val_res={hist[-1]['val_resid']:.5f} var={hist[-1]['val_var_a']:.2f} t={sec:.1f}s", flush=True)
    return dict(job=dest.stem, arch=arch, seed=seed, method=method, steps=total_steps, seconds=sec, skipped=False)


def evaluate_all_vis() -> None:
    torch.set_num_threads(4)
    tr_imgs = np.load(B14_DIR / "pilot_train.npy")
    tr_r = radii(OOD, "train")
    va_imgs = np.load(B14_DIR / "pilot_val.npy")
    va_r = radii(OOD, "val")
    b14_mtr = b14_arr("mixtrain")
    b14_mte = b14_arr("mixed")

    test_data = {t: load_b17_or_old_test(t) for t in VIS_EVAL_TESTS}
    m_rows, d_rows, p_rows, enc_rows = [], [], [], []

    def eval_vis_one(arch: str, seed: int, method: str, steps: int):
        is_quot = method.startswith("RSL-Quotient")
        if method == "Base":
            cp = load_cp(base_ckpt_path(arch, seed))
            sec = 0.0
            mod = build_standard_model(arch, seed)
            mod.load_state_dict(cp["state"], strict=False)
        else:
            cp = load_cp(vis_ckpt(arch, seed, method, steps))
            sec = float(cp["seconds"])
            if is_quot:
                mod = QuotientB17Model(arch, seed=seed, detrend_linear=(method == "RSL-Quotient"))
                mod.load_state_dict(cp["state"])
            else:
                mod = build_standard_model(arch, seed, with_marg=(method == "Vis-SC-Marg"))
                mod.load_state_dict(cp["state"], strict=False)
        mod.eval()
        n_enc_params = count_params(mod.enc)

        z_tr, zs_tr, a_tr = forward_vis_model(mod, tr_imgs, is_quot)
        z_va, zs_va, _ = forward_vis_model(mod, va_imgs, is_quot)
        k_am, _ = fit_scale_k(a_tr, tr_r)
        dec_nl = probe(a_tr, tr_r, True)
        dec_lin = probe(a_tr, tr_r, False)

        # Independent frozen encoder Ridge probe (on z_struct for Quotient AND full z for all!)
        mu_z, sd_z, reg_z = fit_select_ridge(z_tr, tr_r, z_va, va_r)
        mu_s, sd_s, reg_s = fit_select_ridge(zs_tr, tr_r, zs_va, va_r)

        # Complete information retention (H6): B14 mixtrain -> mixed
        z_mtr, zs_mtr, a_mtr = forward_vis_model(mod, b14_mtr, is_quot)
        z_mte, zs_mte, a_mte = forward_vis_model(mod, b14_mte, is_quot)
        st_z = stats(z_mte)
        collapse = bool(st_z["trace"] <= 1e-6 or float(a_tr.var()) <= 1e-6)
        spaces = [("z", z_mtr, z_mte), ("coordinate", a_mtr, a_mte)]
        if is_quot:
            spaces.append(("z_struct", zs_mtr, zs_mte))
        for sp_name, tr_arr, te_arr in spaces:
            for pr in probes_rows(dict(arch=arch, seed=seed, method=method, space=sp_name, z_rank=st_z["rank"]), tr_arr, te_arr):
                p_rows.append(pr)

        z_by, zs_by, a_by = {}, {}, {}
        for tname in VIS_EVAL_TESTS:
            r_te, q, cand, _, _, imgs_te = test_data[tname]
            z_te, zs_te, a_te = forward_vis_model(mod, imgs_te, is_quot)
            z_by[tname], zs_by[tname], a_by[tname] = z_te, zs_te, a_te

            qa, qb, qc, qd = q.T
            out = a_te[qc] + (a_te[qb] - a_te[qa])
            e_lin = dec_lin(out) - r_te[qd]
            e_nl = dec_nl(out) - r_te[qd]
            rec = recall(retrieve(a_te, diff, q, cand))
            m_rows.append(dict(
                arch=arch,
                seed=seed,
                method=method,
                steps=steps,
                test=tname,
                rmse_lin=rms(e_lin),
                rmse_nl=rms(e_nl),
                single_lin=rms(dec_lin(a_te) - r_te),
                mrr=rec["mrr"],
                recall1=rec["recall1"],
                z_rank=st_z["rank"],
                var_a=float(a_tr.var()),
                collapse=collapse,
                enc_params=n_enc_params,
                train_s=sec,
            ))

            if tname in ("disk", "background", "position", "gradient", "foreground", "contrast", "mixed", "vis_nonlin_bg", "vis_local_illum"):
                pr_z = reg_z.predict((z_te - mu_z) / sd_z)
                pr_s = reg_s.predict((zs_te - mu_s) / sd_s)
                enc_rows.append(dict(
                    arch=arch,
                    seed=seed,
                    method=method,
                    test=tname,
                    full_z_ridge_rmse=rms(pr_z - r_te),
                    struct_z_ridge_rmse=rms(pr_s - r_te),
                ))

        # Drift vs paired disk
        zd = z_by["disk"]
        zsd = zs_by["disk"]
        zd_sc = float(np.sqrt(np.mean((zd - zd.mean(0, keepdims=True)) ** 2)) + 1e-12)
        zsd_sc = float(np.sqrt(np.mean((zsd - zsd.mean(0, keepdims=True)) ** 2)) + 1e-12)
        for cond in DRIFT_CONDS:
            cd_px = rms((a_by[cond].ravel() - a_by["disk"].ravel()) / (k_am if abs(k_am) > 1e-8 else 1.0))
            zd_rel = float(np.sqrt(np.mean((z_by[cond] - zd) ** 2)) / zd_sc)
            zsd_rel = float(np.sqrt(np.mean((zs_by[cond] - zsd) ** 2)) / zsd_sc)
            d_rows.append(dict(arch=arch, seed=seed, method=method, condition=cond, coord_drift_px=cd_px, full_z_drift=zd_rel, struct_z_drift=zsd_rel))

    for arch, seed in product(ARCH, SEEDS5):
        eval_vis_one(arch, seed, "Base", 0)
        for m in VIS_MAIN_METHODS:
            st = VIS_QUOT_STEPS if m.startswith("RSL-Quotient") else VIS_STD_STEPS
            eval_vis_one(arch, seed, m, st)
        if seed in SEEDS3:
            for m in VIS_ABL_METHODS:
                eval_vis_one(arch, seed, m, VIS_QUOT_STEPS)
        print(f"Evaluated Dir C {arch} seed {seed}", flush=True)

    df_m = save_csv(B17_RES / "vis_metrics.csv", m_rows)
    df_d = save_csv(B17_RES / "vis_drift.csv", d_rows)
    df_p = save_csv(B17_RES / "vis_retention_probes.csv", p_rows)
    df_e = save_csv(B17_RES / "vis_encoder_probes.csv", enc_rows)

    print("\n=== DIR C VISUAL INVARIANCE (5-SEED MEAN rmse_lin) ===")
    print(df_m.pivot_table(index=["arch", "method"], columns="test", values="rmse_lin", aggfunc="mean").round(3).to_string())
    print("\n=== DIR C RETENTION PROBES (tanh32 R2 on z, coordinate, z_struct) ===")
    print(df_p[df_p["probe"] == "tanh32"].pivot_table(index=["arch", "method", "space"], columns="attribute", values="r2", aggfunc="mean").round(3).to_string())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["all", "train", "eval"], default="all")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--threads", type=int, default=3)
    args = ap.parse_args()

    t0 = time.perf_counter()
    if args.part in ("all", "train"):
        jobs = [
            (a, s, m, VIS_QUOT_STEPS if m.startswith("RSL-Quotient") else VIS_STD_STEPS, args.threads)
            for m in VIS_MAIN_METHODS for a in ARCH for s in SEEDS5
        ] + [
            (a, s, m, VIS_QUOT_STEPS, args.threads)
            for m in VIS_ABL_METHODS for a in ARCH for s in SEEDS3
        ]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            res = list(pool.map(train_vis_job, jobs))
        save_json(B17_RES / "dir_c_resources.json", dict(wall_s=round(time.perf_counter() - t0, 2), n_runs=len(res), runs=res))

    if args.part in ("all", "eval"):
        evaluate_all_vis()

    print(f"Direction C ({args.part}) complete in {(time.perf_counter()-t0)/60:.2f} min.", flush=True)


if __name__ == "__main__":
    main()
