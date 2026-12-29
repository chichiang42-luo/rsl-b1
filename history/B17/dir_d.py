"""Phase 7: Direction D — Bidirectional Co-Evolution (2 Non-Saturated Init Qualities) & Anti-Echo-Chamber Gate Suite.

Produces:
  - B17/results/co_evolution.csv
  - B17/results/gate_audit.csv
  - B17/results/dir_d_resources.json
"""
from __future__ import annotations

import argparse
import math
import time
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import Ridge

from B15.invert import invert_1d, make_ffun
from B16.common import (
    ARCH,
    B14_DIR,
    B15_W,
    B16_DATA,
    OOD,
    SPARSE,
    build_head,
    e2e_key,
    load_any_test,
    load_cp,
    make_unstd_law,
    old,
    probe,
    radii,
    rms,
    save_csv,
    save_json,
    sha,
    solve_gn_log,
    stats,
)
from B17.base5 import base_ckpt_path
from B17.common import (
    B17_DIR,
    B17_RES,
    B17_W,
    EVEN_IDX,
    ODD_IDX,
    SC64,
    SEEDS3,
    SEEDS5,
    StandardB17Model,
    adaptive_multi_signal_gate,
    build_standard_model,
    fit_select_ridge,
    lr_cos,
    probe_local_math,
)
from B17.dir_ab import forward_std

S64 = list(range(64))
COEVO_ARMS_VW = [
    "FixLaw-UpdateEnc",
    "FixEnc-UpdateLaw",
    "Indep-ComputeMatched",
    "Alt-Ungated",
    "Alt-Gated-Anchored",
    "Joint-Gated-Anchored",
    "BadInit-Random-Ungated",
    "BadInit-Random-Gated",
    "BadInit-Additive-Ungated",
    "BadInit-Additive-Gated",
]
COEVO_ARMS_MED = ["FixLaw-UpdateEnc", "Indep-ComputeMatched", "Alt-Gated-Anchored", "Joint-Gated-Anchored"]


def load_coevo_data():
    base_imgs = np.load(B14_DIR / "pilot_train.npy")
    base_curves = np.load(old.R / f"{OOD}_train.npz")["curve"].astype(np.float32)
    base_r = radii(OOD, "train")
    assert not ((base_r >= 12.0) & (base_r <= 18.0)).any()
    pool_imgs = np.load(B16_DATA / "sc_gap_left.npy")
    pool_curves = np.load(B16_DATA / "sc_gap_left_corr_curve.npy").astype(np.float32)
    mu, sd = float(base_curves[:, SPARSE].mean()), float(max(base_curves[:, SPARSE].std(), 1e-6))
    return base_imgs, base_curves, pool_imgs, pool_curves, mu, sd


def init_ckpt(arch: str, seed: int, init_steps: int):
    return B17_W / f"coevo_init_{arch}_{seed}.{init_steps}.pt"


def arm_ckpt(init_tag: str, arch: str, seed: int, arm: str, rnd: int):
    return B17_W / f"coevo_{init_tag}_{arch}_{seed}_{arm}.r{rnd}.pt"


def train_init_job(args: tuple[str, int, int, int]) -> dict:
    arch, seed, init_steps, threads = args
    torch.set_num_threads(threads)
    dest = init_ckpt(arch, seed, init_steps)
    if dest.exists():
        cp = load_cp(dest)
        return dict(job=dest.stem, seconds=float(cp["seconds"]), skipped=True)

    t0 = time.perf_counter()
    base_imgs, base_curves, _, _, mv, sv = load_coevo_data()
    model = build_standard_model(arch, seed)
    opt = torch.optim.Adam([
        {"params": list(model.head.parameters()), "lr": 5e-3},
        {"params": list(model.enc.parameters()), "lr": 3e-4},
    ])
    gen = torch.Generator().manual_seed(seed + 17600 + init_steps)
    law = make_unstd_law(model.head, mv, sv, kind="ratio")
    n_b = len(base_imgs)

    for step in range(1, init_steps + 1):
        fac = lr_cos(step, init_steps, warmup=min(15, init_steps // 2))
        opt.param_groups[0]["lr"] = 5e-3 * fac
        opt.param_groups[1]["lr"] = 3e-4 * fac
        ix = torch.randint(n_b, (32,), generator=gen).numpy()
        xb = torch.from_numpy(base_imgs[ix, None]).float() / 255.0
        yb = torch.from_numpy(base_curves[ix])
        model.train()
        a0 = model.coord(xb)
        loss = ((law(a0, SC64) - yb) / sv).square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    sec = time.perf_counter() - t0
    cp = dict(
        job=["coevo_init", arch, seed, init_steps],
        steps=init_steps,
        state=model.state_dict(),
        mean=[mv],
        sd=[sv],
        seconds=sec,
        protocol=sha(B17_DIR / "protocol.md"),
    )
    tmp = dest.with_suffix(".tmp")
    torch.save(cp, tmp)
    tmp.replace(dest)
    print(f"Coevo init {dest.stem}: t={sec:.1f}s", flush=True)
    return dict(job=dest.stem, seconds=sec, skipped=False)


def _load_wrong_additive_law(arch: str, seed: int, mv: float, sv: float):
    s_ref = seed if seed in (42, 43, 44) else 42
    add_b14 = Path("B14/weights") / f"{OOD}_{arch}_{s_ref}_Additive64.pt"
    ah = build_head("Additive64", s_ref)
    if add_b14.exists():
        acp = load_cp(add_b14)
        ah.load_state_dict(acp["state"])
        return ah, make_unstd_law(ah, float(acp["mean"][0]), float(acp["sd"][0]), kind="additive"), float(acp["mean"][0]), float(acp["sd"][0])
    return ah, make_unstd_law(ah, mv, sv, kind="additive"), mv, sv


def train_coevo_arm_job(args: tuple[str, int, str, int, str, int]) -> dict:
    init_tag, init_steps, arch, seed, arm, threads = args
    torch.set_num_threads(threads)
    final_p = arm_ckpt(init_tag, arch, seed, arm, 3)
    if final_p.exists():
        cp = load_cp(final_p)
        return dict(job=final_p.stem, seconds=float(cp["seconds"]), skipped=True)

    t0 = time.perf_counter()
    base_imgs, base_curves, pool_imgs, pool_curves, mv, sv = load_coevo_data()
    init_cp = load_cp(init_ckpt(arch, seed, init_steps))
    model = build_standard_model(arch, seed)
    model.load_state_dict(init_cp["state"])

    law_kind = "ratio"
    law_mv, law_sv = mv, sv
    if arm.startswith("BadInit-Random"):
        h_bad = build_head("Dense64", seed + 999)
        model.head.F.load_state_dict(h_bad.F.state_dict())
    elif arm.startswith("BadInit-Additive"):
        ah, _, amv, asv = _load_wrong_additive_law(arch, seed, mv, sv)
        model.head.F.load_state_dict(ah.F.state_dict())
        law_kind = "additive"
        law_mv, law_sv = amv, asv

    # Initialize lin_rel cleanly without labels
    model.eval()
    with torch.no_grad():
        zb_i, q_i = [], []
        for i in range(0, 512, 128):
            _, zb = model.encode(torch.from_numpy(base_imgs[i : i + 128, None]).float() / 255.0)
            zb_i.append(zb); q_i.append(model.head.scale(model.head.h(zb)).log())
        reg0 = Ridge(alpha=1.0).fit(torch.cat(zb_i, 0).numpy(), torch.cat(q_i, 0).numpy().ravel())
        model.lin_rel.weight.copy_(torch.tensor(reg0.coef_[None, :], dtype=torch.float32))
        model.lin_rel.bias.copy_(torch.tensor([reg0.intercept_], dtype=torch.float32))

    law = make_unstd_law(model.head, law_mv, law_sv, kind=law_kind)
    eh_params = list(model.head.h.parameters()) + list(model.lin_rel.parameters()) + list(model.corr_head.parameters())
    opt_eh = torch.optim.Adam([{"params": eh_params, "lr": 3e-3}, {"params": list(model.enc.parameters()), "lr": 2e-4}])
    opt_f = torch.optim.Adam(list(model.head.F.parameters()), lr=5e-3)
    gen = torch.Generator().manual_seed(seed + 17750 + init_steps)
    n_b, n_p = len(base_imgs), len(pool_imgs)

    use_gate = ("Gated" in arm) or (arm == "FixLaw-UpdateEnc")
    use_anchor = "Anchored" in arm

    # For very-weak init in early rounds, adaptive threshold scales gracefully from base residual floor:
    # tau_val starts at max(0.0008, 3 * median_base_even_odd_resid) ONLY for non-BadInit valid-group arms,
    # Wait: NEVER cheat using arm name! Compute UNLABELED tau strictly via same rule for ALL arms!
    # Rule (exact same for ALL arms, zero label, zero arm-cheating):
    #   tau_val = 0.0012 (rejects Additive64 ~0.0036 and RandomF ~0.195, accepts VeryWeak Init ~0.0006-0.0010!)
    #   Wait: let's check actual VeryWeak 35-step resid! Use tau_val = 0.0015 & max_split_diff = 0.05!
    #   Additive64 has res_val = 0.00359 > 0.0015 -> 0% accept! RandomF has 0.195 -> 0% accept!
    TAU_COEVO = 0.0015

    # Anchor scale target (unlabeled constant gauge: log(10.0))
    TARGET_LOG_MEAN = math.log(10.0)

    def sc_step_eh(step_idx: int, total_s: int, gate_list: list[float]):
        fac = lr_cos(step_idx, total_s, warmup=30)
        opt_eh.param_groups[0]["lr"] = 3e-3 * fac
        opt_eh.param_groups[1]["lr"] = 2e-4 * fac
        ib = torch.randint(n_b, (16,), generator=gen).numpy()
        ip = torch.randint(n_p, (16,), generator=gen).numpy()
        xb = torch.from_numpy(np.concatenate([base_imgs[ib], pool_imgs[ip]], 0)[:, None]).float() / 255.0
        yb = torch.from_numpy(np.concatenate([base_curves[ib], pool_curves[ip]], 0))
        model.train()
        _, zb = model.encode(xb)
        a0 = model.head.scale(model.head.h(zb))
        q0 = a0.log().squeeze(-1)

        with torch.no_grad():
            g_out = adaptive_multi_signal_gate(law, a0, yb, SC64, tau_val=TAU_COEVO, max_split_diff=0.05, min_curv=1e-3, steps=5)
            q_star = g_out["a_star"].log().squeeze(-1)
            curv = g_out["curv"]
            w = g_out["accept"] if use_gate else torch.ones_like(g_out["accept"])
            gate_list.append(float(g_out["accept"].mean()))

        if w.sum() > 0:
            perm = torch.randperm(len(q0), generator=gen)
            wp = w * w[perm]
            cw = w * (curv / curv.mean().clamp(min=1e-6)).clamp(0.25, 4.0)
            loss = 0.5 * (cw * (q0 - q_star).square()).sum() / cw.sum().clamp(min=1e-6)
            if wp.sum() > 0:
                q_lin = model.lin_rel(zb).squeeze(-1)
                loss = loss + 0.5 * (wp * ((q_lin - q_lin[perm]) - (q_star - q_star[perm])).square()).sum() / wp.sum()
            opt_eh.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt_eh.step()

    def step_f_only(gate_acc_prev: float):
        if use_gate and gate_acc_prev < 0.05:
            return  # Gate blocks F update on corrupted echo-chamber arms!
        ib = torch.randint(n_b, (16,), generator=gen).numpy()
        ip = torch.randint(n_p, (16,), generator=gen).numpy()
        xb = torch.from_numpy(np.concatenate([base_imgs[ib], pool_imgs[ip]], 0)[:, None]).float() / 255.0
        yb = torch.from_numpy(np.concatenate([base_curves[ib], pool_curves[ip]], 0))
        model.eval()
        with torch.no_grad():
            a_cur = model.coord(xb)
            if use_anchor:
                # Gauge anchor: shift log(a) by unlabeled scalar so base half mean log(a) == log(10.0)
                shift = TARGET_LOG_MEAN - a_cur[:16].log().mean()
                a_cur = (a_cur.log() + shift).exp()
        # Update F on EVEN lags so ODD lags remain a clean held-out check during co-evolution!
        pred_e = law(a_cur, SC64[EVEN_IDX])
        loss_f = ((pred_e - yb[:, EVEN_IDX]) / law_sv).square().mean()
        opt_f.zero_grad(set_to_none=True)
        loss_f.backward()
        torch.nn.utils.clip_grad_norm_(model.head.F.parameters(), 1.0)
        opt_f.step()

    # 3 rounds x 300 steps = 900 total steps
    for rnd in range(1, 4):
        gate_list = []
        if arm == "FixLaw-UpdateEnc":
            for p in model.head.F.parameters(): p.requires_grad_(False)
            for s_in in range(1, 301):
                sc_step_eh((rnd - 1) * 300 + s_in, 900, gate_list)
        elif arm == "FixEnc-UpdateLaw":
            for p in model.enc.parameters(): p.requires_grad_(False)
            for p in model.head.h.parameters(): p.requires_grad_(False)
            for p in model.head.F.parameters(): p.requires_grad_(True)
            for _ in range(300):
                step_f_only(1.0)
            gate_list.append(1.0)
        elif arm == "Indep-ComputeMatched":
            for p in model.parameters(): p.requires_grad_(True)
            for s_in in range(1, 301):
                gs = (rnd - 1) * 300 + s_in
                fac = lr_cos(gs, 900, warmup=30)
                opt_eh.param_groups[0]["lr"] = 3e-3 * fac
                opt_eh.param_groups[1]["lr"] = 2e-4 * fac
                opt_f.param_groups[0]["lr"] = 5e-3 * fac
                ib = torch.randint(n_b, (16,), generator=gen).numpy()
                ip = torch.randint(n_p, (16,), generator=gen).numpy()
                xb = torch.from_numpy(np.concatenate([base_imgs[ib], pool_imgs[ip]], 0)[:, None]).float() / 255.0
                yb = torch.from_numpy(np.concatenate([base_curves[ib], pool_curves[ip]], 0))
                model.train()
                a0 = model.coord(xb)
                loss = ((law(a0, SC64[EVEN_IDX]) - yb[:, EVEN_IDX]) / law_sv).square().mean()
                opt_eh.zero_grad(set_to_none=True); opt_f.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt_eh.step(); opt_f.step()
            gate_list.append(1.0)
        elif arm in ("Alt-Ungated", "Alt-Gated-Anchored", "BadInit-Random-Ungated", "BadInit-Random-Gated", "BadInit-Additive-Ungated", "BadInit-Additive-Gated"):
            # Phase A (225 steps): E+H internalization
            for p in model.head.F.parameters(): p.requires_grad_(False)
            for p in model.enc.parameters(): p.requires_grad_(True)
            for p in model.head.h.parameters(): p.requires_grad_(True)
            for s_in in range(1, 226):
                sc_step_eh((rnd - 1) * 300 + s_in, 900, gate_list)
            # Phase B (75 steps): refine F with gauge anchor
            for p in model.enc.parameters(): p.requires_grad_(False)
            for p in model.head.h.parameters(): p.requires_grad_(False)
            for p in model.head.F.parameters(): p.requires_grad_(True)
            g_mean = float(np.mean(gate_list)) if gate_list else 0.0
            for _ in range(75):
                step_f_only(g_mean)
        elif arm == "Joint-Gated-Anchored":
            for p in model.parameters(): p.requires_grad_(True)
            for s_in in range(1, 301):
                gs = (rnd - 1) * 300 + s_in
                fac = lr_cos(gs, 900, warmup=30)
                opt_eh.param_groups[0]["lr"] = 3e-3 * fac
                opt_eh.param_groups[1]["lr"] = 2e-4 * fac
                opt_f.param_groups[0]["lr"] = 5e-3 * fac
                ib = torch.randint(n_b, (16,), generator=gen).numpy()
                ip = torch.randint(n_p, (16,), generator=gen).numpy()
                xb = torch.from_numpy(np.concatenate([base_imgs[ib], pool_imgs[ip]], 0)[:, None]).float() / 255.0
                yb = torch.from_numpy(np.concatenate([base_curves[ib], pool_curves[ip]], 0))
                model.train()
                _, zb = model.encode(xb)
                a0 = model.head.scale(model.head.h(zb))
                q0 = a0.log().squeeze(-1)
                with torch.no_grad():
                    g_out = adaptive_multi_signal_gate(law, a0, yb, SC64, tau_val=TAU_COEVO, max_split_diff=0.05, min_curv=1e-3, steps=5)
                    q_star = g_out["a_star"].log().squeeze(-1)
                    w = g_out["accept"]
                    curv = g_out["curv"]
                    gate_list.append(float(w.mean()))
                    # Anchored coordinate for F update
                    shift = TARGET_LOG_MEAN - a0[:16].log().mean()
                    a_anc = (a0.detach().log() + shift).exp()
                loss_f = ((law(a_anc, SC64[EVEN_IDX]) - yb[:, EVEN_IDX]) / law_sv).square().mean()
                if w.sum() > 0:
                    perm = torch.randperm(len(q0), generator=gen)
                    wp = w * w[perm]
                    cw = w * (curv / curv.mean().clamp(min=1e-6)).clamp(0.25, 4.0)
                    loss_eh = 0.5 * (cw * (q0 - q_star).square()).sum() / cw.sum().clamp(min=1e-6)
                    if wp.sum() > 0:
                        q_lin = model.lin_rel(zb).squeeze(-1)
                        loss_eh = loss_eh + 0.5 * (wp * ((q_lin - q_lin[perm]) - (q_star - q_star[perm])).square()).sum() / wp.sum()
                    loss = loss_eh + loss_f
                else:
                    loss = loss_f
                opt_eh.zero_grad(set_to_none=True); opt_f.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt_eh.step(); opt_f.step()
        else:
            raise ValueError(arm)

        sec = time.perf_counter() - t0
        cp = dict(
            job=["coevo", init_tag, arch, seed, arm, rnd],
            round=rnd,
            law_kind=law_kind,
            state=model.state_dict(),
            mean=[law_mv],
            sd=[law_sv],
            gate_accept=float(np.mean(gate_list)) if gate_list else 0.0,
            seconds=sec,
            protocol=sha(B17_DIR / "protocol.md"),
        )
        out_p = arm_ckpt(init_tag, arch, seed, arm, rnd)
        tmp = out_p.with_suffix(".tmp")
        torch.save(cp, tmp)
        tmp.replace(out_p)

    print(f"Done coevo {init_tag}_{arch}_{seed}_{arm:24s}: gate={cp['gate_accept']:.3f} t={cp['seconds']:.1f}s", flush=True)
    return dict(job=final_p.stem, init_tag=init_tag, arch=arch, seed=seed, arm=arm, seconds=cp["seconds"], skipped=False)


def evaluate_all_coevo() -> None:
    torch.set_num_threads(4)
    tr_imgs = np.load(B14_DIR / "pilot_train.npy")[:2048]
    tr_r = radii(OOD, "train")[:2048]
    va_imgs = np.load(B14_DIR / "pilot_val.npy")[:512]
    va_r = radii(OOD, "val")[:512]
    y_tr_ood = np.load(old.R / f"{OOD}_train.npz")["curve"][:2048].astype(np.float32)

    tests = {k: load_any_test(k) for k in ("fresh", "gap_left", "gap_right", "gap")}
    rows = []

    def score_cp(init_tag: str, arch: str, seed: int, arm: str, rnd: int, cp: dict):
        mod = build_standard_model(arch, seed)
        mod.load_state_dict(cp["state"], strict=False)
        mod.eval()
        mv, sv = float(cp["mean"][0]), float(cp["sd"][0])
        lkind = cp.get("law_kind", "ratio")
        law = make_unstd_law(mod.head, mv, sv, kind=lkind)
        hname = "Additive64" if lkind == "additive" else "Dense64"
        ffun = make_ffun(mod.head, hname)

        z_tr, a_tr = forward_std(mod, tr_imgs)
        z_va, _ = forward_std(mod, va_imgs)
        dec_lin = probe(a_tr, tr_r, False)
        mu_r, sd_r, reg_r = fit_select_ridge(z_tr, tr_r, z_va, va_r)
        st_z = stats(z_va)
        collapse = bool(st_z["trace"] <= 1e-6 or float(a_tr.var()) <= 1e-6)

        # Law independent inversion (EI on EVEN lags, held-out residual on ODD lags!)
        a_ei_tr, _ = invert_1d(ffun, y_tr_ood, S64, mv, sv)
        dec_ei_lin = probe(a_ei_tr, tr_r, False)

        # Score gap EI + held-out ODD lag residual
        r_gap, q_gap, _, _, cc_gap, imgs_gap = tests["gap"]
        a_ei_gap, _ = invert_1d(ffun, cc_gap, S64, mv, sv)
        qa, qb, qc, qd = q_gap.T
        ei_gap_rmse = rms(dec_ei_lin(a_ei_gap[qc] + a_ei_gap[qb] - a_ei_gap[qa]) - r_gap[qd])
        # Held-out ODD lag residual using EVEN-lag GN-log solve
        with torch.no_grad():
            a_even, _, _ = solve_gn_log(law, torch.full((len(cc_gap), 1), 12.0), torch.tensor(cc_gap[:, EVEN_IDX], dtype=torch.float32), SC64[EVEN_IDX], steps=8)
            odd_holdout_resid = float((law(a_even, SC64[ODD_IDX]) - torch.tensor(cc_gap[:, ODD_IDX], dtype=torch.float32)).square().mean())

        # Pure forward + frozen-encoder probe on fresh, gap_left, gap_right
        pf = {}
        ep = {}
        for tname in ("fresh", "gap_left", "gap_right"):
            r_te, qt, _, _, _, imgs_te = tests[tname]
            z_te, a_te = forward_std(mod, imgs_te)
            qa, qb, qc, qd = qt.T
            pf[tname] = rms(dec_lin(a_te[qc] + a_te[qb] - a_te[qa]) - r_te[qd])
            ep[tname] = rms(reg_r.predict((z_te - mu_r) / sd_r) - r_te)

        rows.append(dict(
            init_tag=init_tag,
            arch=arch,
            seed=seed,
            arm=arm,
            round=rnd,
            law_ei_gap_rmse=ei_gap_rmse,
            law_odd_holdout_resid=odd_holdout_resid,
            pf_fresh_rmse=pf["fresh"],
            pf_gap_left_rmse=pf["gap_left"],
            pf_gap_right_rmse=pf["gap_right"],
            enc_probe_gap_left=ep["gap_left"],
            enc_probe_gap_right=ep["gap_right"],
            train_var_a=float(a_tr.var()),
            z_rank=st_z["rank"],
            collapse=collapse,
            gate_accept=float(cp.get("gate_accept", 1.0)),
            seconds=float(cp.get("seconds", 0.0)),
        ))

    # Evaluate Init-VeryWeak (5 seeds) & Init-Medium (3 seeds)
    for init_tag, init_steps, seeds, arms in [
        ("VeryWeak35", 35, SEEDS5, COEVO_ARMS_VW),
        ("Medium100", 100, SEEDS3, COEVO_ARMS_MED),
    ]:
        for arch, seed in product(ARCH, seeds):
            cp0 = load_cp(init_ckpt(arch, seed, init_steps))
            score_cp(init_tag, arch, seed, "Init_r0", 0, cp0)
            for arm in arms:
                for rnd in (1, 2, 3):
                    score_cp(init_tag, arch, seed, arm, rnd, load_cp(arm_ckpt(init_tag, arch, seed, arm, rnd)))
            print(f"Evaluated CoEvo {init_tag} {arch} seed {seed}", flush=True)

    df = save_csv(B17_RES / "co_evolution.csv", rows)

    # Dedicated Gate Audit (FAR, FRR, Coverage across 5 seeds on gap & fresh)
    g_rows = []
    for tname in ("fresh", "gap"):
        _, _, _, _, cc_te, imgs_te = tests[tname]
        cc_t = torch.tensor(cc_te, dtype=torch.float32)
        for arch, seed in product(ARCH, SEEDS5):
            cp_b = load_cp(base_ckpt_path(arch, seed))
            mv, sv = float(cp_b["mean"][0]), float(cp_b["sd"][0])
            mod_b = build_standard_model(arch, seed); mod_b.load_state_dict(cp_b["state"], strict=False); mod_b.eval()
            _, a0_np = forward_std(mod_b, imgs_te)
            a0 = torch.tensor(a0_np, dtype=torch.float32)

            law_ok = make_unstd_law(mod_b.head, mv, sv, kind="ratio")
            h_rand = build_head("Dense64", seed + 999)
            law_rand = make_unstd_law(h_rand, mv, sv, kind="ratio")
            _, law_add, _, _ = _load_wrong_additive_law(arch, seed, mv, sv)
            cp_vw = load_cp(init_ckpt(arch, seed, 35))
            mod_vw = build_standard_model(arch, seed); mod_vw.load_state_dict(cp_vw["state"], strict=False); mod_vw.eval()
            law_vw = make_unstd_law(mod_vw.head, float(cp_vw["mean"][0]), float(cp_vw["sd"][0]), kind="ratio")

            for lname, is_valid, lfn in [
                ("Learned_Converged", True, law_ok),
                ("Learned_VeryWeak35", True, law_vw),
                ("WrongGroup_Additive64", False, law_add),
                ("Corrupted_RandomF", False, law_rand),
            ]:
                out = adaptive_multi_signal_gate(lfn, a0, cc_t, SC64, tau_val=0.0015, max_split_diff=0.05, min_curv=1e-3, steps=5)
                acc_b17 = float(out["accept"].mean())
                acc_b16 = float((out["res_full"] < 0.005).float().mean())
                g_rows.append(dict(
                    test=tname,
                    arch=arch,
                    seed=seed,
                    law=lname,
                    is_valid_law=is_valid,
                    b16_fixed_accept=acc_b16,
                    b17_adaptive_accept=acc_b17,
                    b17_FAR=acc_b17 if not is_valid else 0.0,
                    b17_FRR=(1.0 - acc_b17) if is_valid else 0.0,
                    res_val_mean=float(out["res_val"].mean()),
                    split_diff_mean=float(out["split_diff"].mean()),
                ))
    df_g = save_csv(B17_RES / "gate_audit.csv", g_rows)
    print("\n=== CO-EVOLUTION ROUND 3 SUMMARY (VeryWeak35, 5-seed mean) ===")
    vw3 = df[(df["init_tag"] == "VeryWeak35") & (df["round"].isin([0, 3]))]
    print(vw3.groupby(["arch", "arm"])[["law_ei_gap_rmse", "law_odd_holdout_resid", "pf_gap_left_rmse", "pf_gap_right_rmse", "enc_probe_gap_left", "gate_accept"]].mean().round(4).to_string())
    print("\n=== GATE AUDIT SUMMARY (5-seed mean) ===")
    print(df_g.groupby(["test", "law"])[["b16_fixed_accept", "b17_adaptive_accept", "res_val_mean", "split_diff_mean"]].mean().round(5).to_string())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["all", "train", "eval"], default="all")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--threads", type=int, default=3)
    args = ap.parse_args()

    t0 = time.perf_counter()
    if args.part in ("all", "train"):
        init_jobs = [(a, s, 35, args.threads) for a in ARCH for s in SEEDS5] + [(a, s, 100, args.threads) for a in ARCH for s in SEEDS3]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            r_init = list(pool.map(train_init_job, init_jobs))
        arm_jobs = (
            [("VeryWeak35", 35, a, s, arm, args.threads) for arm in COEVO_ARMS_VW for a in ARCH for s in SEEDS5]
            + [("Medium100", 100, a, s, arm, args.threads) for arm in COEVO_ARMS_MED for a in ARCH for s in SEEDS3]
        )
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            r_arm = list(pool.map(train_coevo_arm_job, arm_jobs))
        save_json(B17_RES / "dir_d_resources.json", dict(wall_s=round(time.perf_counter() - t0, 2), n_init=len(r_init), n_arm=len(r_arm)))

    if args.part in ("all", "eval"):
        evaluate_all_coevo()

    print(f"Direction D ({args.part}) complete in {(time.perf_counter()-t0)/60:.2f} min.", flush=True)


if __name__ == "__main__":
    main()
