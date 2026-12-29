"""Formal Direction D: Progressive Bidirectional Co-Evolution & Strict 2x2 Causal Verification.

Single-process 6-thread execution with 100-step atomic .resume.pt checkpointing & cached evaluation!
Uses native H1_RawAffine readout (selected by Pilot B) so encoder predictions are NOT distorted by 2-layer tanh!

Evaluates 4 initial law qualities (Random, VeryWeak35, Medium100, HighQuality) x 9 strategies,
PLUS Non-Saturated Sparse-Support regime, PLUS D5 Strict 2x2 Causal Intervention Matrix!

Produces:
  - B18/results/co_evolution.csv
  - B18/results/coevo_causal.csv
  - B18/results/coevo_resources.json
  - B18/weights/coevo_*.pt
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import time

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
from B17.common import EVEN_IDX, ODD_IDX, SC64, adaptive_multi_signal_gate, fit_select_ridge, lr_cos
from B17.dir_d import _load_wrong_additive_law
from B18.common import (
    B18_DIR,
    B18_LOG,
    B18_RES,
    B18_W,
    SEEDS3_FRESH,
    SEEDS5_FRESH,
    NativeRSLModel,
    atomic_torch_save,
    evaluate_predictions_3tier,
    forward_native,
    load_circle_test,
)

S64 = list(range(64))

COEVO_ARMS_ALL = [
    "FixLaw-UpdateEnc",
    "FixEnc-UpdateLaw",
    "Indep-StepMatched",
    "Indep-ComputeMatched",
    "Joint-Ungated",
    "Alt-HardGated",
    "Progressive-SoftGated",
    "WrongLaw-Random-ProgGated",
    "WrongLaw-Additive64-ProgGated",
]
COEVO_ARMS_CORE = [
    "FixLaw-UpdateEnc",
    "FixEnc-UpdateLaw",
    "Indep-StepMatched",
    "Indep-ComputeMatched",
    "Joint-Ungated",
    "Alt-HardGated",
    "Progressive-SoftGated",
]


def _load_coevo_regime(regime: str):
    base_imgs = np.load(B14_DIR / "pilot_train.npy")
    base_curves = np.load(old.R / f"{OOD}_train.npz")["curve"].astype(np.float32)
    base_r = radii(OOD, "train")
    va_imgs = np.load(B14_DIR / "pilot_val.npy")[:256]
    va_curves = np.load(old.R / f"{OOD}_val.npz")["curve"][:256].astype(np.float32)

    if regime == "sparse_nonsat":
        mask = (base_r < 7.5) | (base_r > 21.5)
        base_imgs = base_imgs[mask]
        base_curves = base_curves[mask]
        base_r = base_r[mask]

    pool_imgs = np.load(B16_DATA / "sc_gap_left.npy")
    pool_curves = np.load(B16_DATA / "sc_gap_left_corr_curve.npy").astype(np.float32)
    mv = float(base_curves[:, SPARSE].mean())
    sv = float(max(base_curves[:, SPARSE].std(), 1e-6))
    return base_imgs, base_curves, base_r, pool_imgs, pool_curves, va_imgs, va_curves, mv, sv


def coevo_init_path(regime: str, arch: str, seed: int, init_tag: str):
    return B18_W / f"coevo_init_{regime}_{arch}_{seed}_{init_tag}.pt"


def coevo_arm_path(regime: str, init_tag: str, arch: str, seed: int, arm: str):
    return B18_W / f"coevo_{regime}_{init_tag}_{arch}_{seed}_{arm}.pt"


def train_init_one(rcache: dict, regime: str, arch: str, seed: int, init_tag: str, init_steps: int, head_kind: str, fresh: bool) -> dict:
    dest = coevo_init_path(regime, arch, seed, init_tag)
    if dest.exists() and not fresh:
        return dict(job=dest.stem, seconds=float(load_cp(dest)["seconds"]), skipped=True)

    base_imgs, base_curves, _, _, _, _, _, mv, sv = rcache[regime]
    mod = NativeRSLModel(arch, seed=seed, use_quotient=False, head_kind=head_kind, with_app_head=False, law_kind="ratio")
    law_fn = lambda a, sc: mod.law_unstd(a, sc, mv, sv)
    t0 = time.perf_counter()
    if init_steps > 0:
        opt = torch.optim.AdamW([
            {"params": list(mod.readout.parameters()) + list(mod.F.parameters()), "lr": 4e-3},
            {"params": list(mod.enc.parameters()), "lr": 4e-4},
        ], weight_decay=1e-4)
        gen = torch.Generator().manual_seed(seed + 18710 + init_steps)
        n_b = len(base_imgs)
        res_p = dest.with_suffix(".resume.pt")
        s0, prev_w = 0, 0.0
        if (not fresh) and res_p.exists():
            rcp = torch.load(res_p, map_location="cpu", weights_only=False)
            mod.load_state_dict(rcp["state"]); opt.load_state_dict(rcp["opt"]); gen.set_state(rcp["rng"])
            s0 = int(rcp["step"]); prev_w = float(rcp["wall_s"])
        for step in range(s0 + 1, init_steps + 1):
            fac = lr_cos(step, init_steps, warmup=min(20, max(5, init_steps // 3)))
            opt.param_groups[0]["lr"] = 4e-3 * fac
            opt.param_groups[1]["lr"] = 4e-4 * fac
            ix = torch.randint(n_b, (32,), generator=gen).numpy()
            xb = torch.from_numpy(base_imgs[ix, None]).float() / 255.0
            yb = torch.from_numpy(base_curves[ix])
            mod.train()
            _, _, a0 = mod.predict_raw(xb)
            a_safe = a0.clamp(min=0.5, max=120.0)
            loss = ((law_fn(a_safe, SC64[EVEN_IDX]) - yb[:, EVEN_IDX]) / sv).square().mean()
            loss = loss + 0.5 * torch.relu(0.5 - a0).square().mean() + 0.05 * (a_safe.log().mean() - math.log(12.0)).square()
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(mod.parameters(), 1.0); opt.step()
            if arch == "vit" and step % 100 == 0 and step < init_steps:
                atomic_torch_save(dict(state=mod.state_dict(), opt=opt.state_dict(), rng=gen.get_state(),
                                       step=step, wall_s=prev_w + (time.perf_counter() - t0)), res_p)
        sec = prev_w + (time.perf_counter() - t0)
        if res_p.exists(): res_p.unlink()
    else:
        sec = time.perf_counter() - t0
    proto = sha(B18_DIR / "protocol.md") if (B18_DIR / "protocol.md").exists() else "pre"
    atomic_torch_save(dict(state=mod.state_dict(), mean=[mv], sd=[sv], init_steps=init_steps, head_kind=head_kind, seconds=sec, protocol=proto), dest)
    del mod; gc.collect()
    return dict(job=dest.stem, seconds=sec, skipped=False)


def train_coevo_one(rcache: dict, regime: str, init_tag: str, arch: str, seed: int, arm: str, main_steps: int, cm_steps: int, head_kind: str, fresh: bool) -> dict:
    dest = coevo_arm_path(regime, init_tag, arch, seed, arm)
    if dest.exists() and not fresh:
        return dict(job=dest.stem, seconds=float(load_cp(dest)["seconds"]), skipped=True)

    base_imgs, base_curves, _, pool_imgs, pool_curves, va_imgs, va_curves, mv, sv = rcache[regime]
    icp = load_cp(coevo_init_path(regime, arch, seed, init_tag))

    law_kind = "additive" if "Additive64" in arm else "ratio"
    mod = NativeRSLModel(arch, seed=seed, use_quotient=False, head_kind=head_kind, with_app_head=False, law_kind=law_kind)
    mod.load_state_dict(icp["state"])
    law_mv, law_sv = float(icp["mean"][0]), float(icp["sd"][0])

    if "WrongLaw-Random" in arm:
        h_bad = build_head("Dense64", seed + 999)
        mod.F.load_state_dict(h_bad.F.state_dict())
    elif "WrongLaw-Additive64" in arm:
        ah, _, amv, asv = _load_wrong_additive_law(arch, seed if seed in (42, 43, 44) else 42, mv, sv)
        mod.F.load_state_dict(ah.F.state_dict())
        law_mv, law_sv = amv, asv

    law_fn = lambda a, sc: mod.law_unstd(a, sc, law_mv, law_sv)
    opt_eh = torch.optim.AdamW([{"params": list(mod.readout.parameters()), "lr": 3e-3},
                                {"params": list(mod.enc.parameters()), "lr": 4e-4}], weight_decay=1e-4)
    opt_f = torch.optim.AdamW(list(mod.F.parameters()), lr=4e-3, weight_decay=1e-4)
    gen = torch.Generator().manual_seed(seed + 18780)
    n_b, n_p = len(base_imgs), len(pool_imgs)

    total_steps = cm_steps if arm == "Indep-ComputeMatched" else main_steps
    x_va_t = torch.from_numpy(va_imgs[:, None]).float() / 255.0
    y_va_ev = torch.tensor(va_curves[:, EVEN_IDX])
    y_va_od = torch.tensor(va_curves[:, ODD_IDX])

    TAU_VAL = 0.0012
    TEMP = 0.0003
    MAX_SPLIT = 0.06
    MIN_CURV = 1e-3
    burn_in = total_steps // 4

    def eval_val_odd() -> float:
        mod.eval()
        with torch.no_grad():
            _, _, av = mod.predict_raw(x_va_t)
            a_ev, _, _ = solve_gn_log(law_fn, av.clamp(min=0.5, max=120.0), y_va_ev, SC64[EVEN_IDX], steps=6)
            return float((law_fn(a_ev, SC64[ODD_IDX]) - y_va_od).square().mean())

    res_p = dest.with_suffix(".resume.pt")
    start_step = 0
    prev_w = prev_c = 0.0
    gate_hist: list[float] = []
    rollbacks = 0
    best_f_state = copy.deepcopy(mod.F.state_dict())
    best_val_odd = eval_val_odd()

    if (not fresh) and res_p.exists():
        rcp = torch.load(res_p, map_location="cpu", weights_only=False)
        mod.load_state_dict(rcp["state"]); opt_eh.load_state_dict(rcp["opt_eh"]); opt_f.load_state_dict(rcp["opt_f"])
        gen.set_state(rcp["rng"]); start_step = int(rcp["step"])
        prev_w = float(rcp["wall_s"]); prev_c = float(rcp["cpu_s"])
        gate_hist = list(rcp["gate_hist"]); rollbacks = int(rcp["rollbacks"])
        best_f_state = rcp["best_f"]; best_val_odd = float(rcp["best_val"])

    ckpt_every = 40 if arch == "vit" else 160
    t0_w = time.perf_counter()
    t0_c = time.process_time()

    for step in range(start_step + 1, total_steps + 1):
        fac = lr_cos(step, total_steps, warmup=30)
        opt_eh.param_groups[0]["lr"] = 3e-3 * fac
        opt_eh.param_groups[1]["lr"] = 4e-4 * fac
        opt_f.param_groups[0]["lr"] = 4e-3 * fac

        ib = torch.randint(n_b, (16,), generator=gen).numpy()
        ip = torch.randint(n_p, (16,), generator=gen).numpy()
        xb = torch.from_numpy(np.concatenate([base_imgs[ib], pool_imgs[ip]], 0)[:, None]).float() / 255.0
        yb = torch.from_numpy(np.concatenate([base_curves[ib], pool_curves[ip]], 0))
        mod.train()
        _, _, a0 = mod.predict_raw(xb)
        a_safe = a0.clamp(min=0.5, max=120.0)
        pred_s = a0.squeeze(-1) if head_kind == "H1_RawAffine" else a_safe.log().squeeze(-1)

        if arm == "FixLaw-UpdateEnc":
            for p in mod.F.parameters(): p.requires_grad_(False)
            with torch.no_grad():
                g_out = adaptive_multi_signal_gate(law_fn, a_safe, yb, SC64, tau_val=TAU_VAL, max_split_diff=MAX_SPLIT, min_curv=MIN_CURV, steps=5)
                w = g_out["accept"]
                gate_hist.append(float(w.mean()))
            if w.sum() > 0:
                tgt_s = g_out["a_star"].squeeze(-1) if head_kind == "H1_RawAffine" else g_out["a_star"].log().squeeze(-1)
                loss = (w * (pred_s - tgt_s).square()).sum() / w.sum()
                opt_eh.zero_grad(set_to_none=True); loss.backward()
                torch.nn.utils.clip_grad_norm_(mod.parameters(), 1.0); opt_eh.step()

        elif arm == "FixEnc-UpdateLaw":
            for p in mod.enc.parameters(): p.requires_grad_(False)
            for p in mod.readout.parameters(): p.requires_grad_(False)
            with torch.no_grad():
                shift = math.log(12.0) - a_safe[:16].log().mean()
                a_anc = (a_safe.detach().log() + shift).exp()
            loss = ((law_fn(a_anc, SC64[EVEN_IDX]) - yb[:, EVEN_IDX]) / law_sv).square().mean()
            opt_f.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(mod.F.parameters(), 1.0); opt_f.step()
            gate_hist.append(1.0)

        elif arm in ("Indep-StepMatched", "Indep-ComputeMatched"):
            loss = ((law_fn(a_safe, SC64[EVEN_IDX]) - yb[:, EVEN_IDX]) / law_sv).square().mean()
            loss = loss + 0.5 * torch.relu(0.5 - a0).square().mean() + 0.05 * (a_safe[:16].log().mean() - math.log(12.0)).square()
            opt_eh.zero_grad(set_to_none=True); opt_f.zero_grad(set_to_none=True)
            loss.backward(); torch.nn.utils.clip_grad_norm_(mod.parameters(), 1.0)
            opt_eh.step(); opt_f.step()
            gate_hist.append(1.0)

        elif arm == "Joint-Ungated":
            with torch.no_grad():
                a_st, _, _ = solve_gn_log(law_fn, a_safe, yb, SC64, steps=5)
                shift = math.log(12.0) - a_st[:16].log().mean()
                a_anc = (a_st.log() + shift).exp()
            loss_f = ((law_fn(a_anc, SC64[EVEN_IDX]) - yb[:, EVEN_IDX]) / law_sv).square().mean()
            tgt_s = a_st.squeeze(-1) if head_kind == "H1_RawAffine" else a_st.log().squeeze(-1)
            loss = loss_f + (pred_s - tgt_s).square().mean()
            opt_eh.zero_grad(set_to_none=True); opt_f.zero_grad(set_to_none=True)
            loss.backward(); torch.nn.utils.clip_grad_norm_(mod.parameters(), 1.0)
            opt_eh.step(); opt_f.step()
            gate_hist.append(1.0)

        elif arm == "Alt-HardGated":
            in_phase_a = ((step - 1) % 150) < 110
            with torch.no_grad():
                g_out = adaptive_multi_signal_gate(law_fn, a_safe, yb, SC64, tau_val=TAU_VAL, max_split_diff=MAX_SPLIT, min_curv=MIN_CURV, steps=5)
                w = g_out["accept"]
                gate_hist.append(float(w.mean()))
            if in_phase_a:
                if w.sum() > 0:
                    tgt_s = g_out["a_star"].squeeze(-1) if head_kind == "H1_RawAffine" else g_out["a_star"].log().squeeze(-1)
                    loss = (w * (pred_s - tgt_s).square()).sum() / w.sum()
                    opt_eh.zero_grad(set_to_none=True); loss.backward()
                    torch.nn.utils.clip_grad_norm_(mod.parameters(), 1.0); opt_eh.step()
            else:
                if float(np.mean(gate_hist[-50:])) >= 0.05:
                    with torch.no_grad():
                        shift = math.log(12.0) - a_safe[:16].log().mean()
                        a_anc = (a_safe.detach().log() + shift).exp()
                    loss_f = ((law_fn(a_anc, SC64[EVEN_IDX]) - yb[:, EVEN_IDX]) / law_sv).square().mean()
                    opt_f.zero_grad(set_to_none=True); loss_f.backward()
                    torch.nn.utils.clip_grad_norm_(mod.F.parameters(), 1.0); opt_f.step()

        elif arm in ("Progressive-SoftGated", "WrongLaw-Random-ProgGated", "WrongLaw-Additive64-ProgGated"):
            loss_base_struct = (
                ((law_fn(a_safe[:16], SC64[EVEN_IDX]) - yb[:16, EVEN_IDX]) / law_sv).square().mean()
                + 0.5 * torch.relu(0.5 - a0[:16]).square().mean()
                + 0.05 * (a_safe[:16].log().mean() - math.log(12.0)).square()
            )
            if step <= burn_in:
                loss = loss_base_struct
                opt_eh.zero_grad(set_to_none=True); opt_f.zero_grad(set_to_none=True)
                loss.backward(); torch.nn.utils.clip_grad_norm_(mod.parameters(), 1.0)
                if "WrongLaw-Random" not in arm:
                    opt_f.step()
                opt_eh.step()
                gate_hist.append(0.0)
            else:
                with torch.no_grad():
                    g_out = adaptive_multi_signal_gate(law_fn, a_safe, yb, SC64, tau_val=TAU_VAL, max_split_diff=MAX_SPLIT, min_curv=MIN_CURV, steps=5)
                    gamma_global = torch.sigmoid((TAU_VAL - g_out["res_val"].mean()) / TEMP)
                    gamma_sample = torch.sigmoid((TAU_VAL - g_out["res_val"]) / TEMP) * ((g_out["split_diff"] < MAX_SPLIT) & (g_out["curv"] > MIN_CURV)).float()
                    gamma = gamma_global * gamma_sample
                    gm = float(gamma.mean())
                    gate_hist.append(gm)
                    a_st = g_out["a_star"]
                    shift = math.log(12.0) - a_st[:16].log().mean()
                    a_anc = (a_st.log() + shift).exp()

                loss = (1.0 - gm) * loss_base_struct
                if gamma.sum() > 0.1:
                    per_s_f = ((law_fn(a_anc, SC64[EVEN_IDX]) - yb[:, EVEN_IDX]) / law_sv).square().mean(dim=1)
                    loss_f_sc = (gamma * per_s_f).sum() / gamma.sum()
                    tgt_s = a_st.squeeze(-1) if head_kind == "H1_RawAffine" else a_st.log().squeeze(-1)
                    loss_eh_sc = (gamma * (pred_s - tgt_s).square()).sum() / gamma.sum()
                    loss = loss + gm * (loss_f_sc + loss_eh_sc)

                opt_eh.zero_grad(set_to_none=True); opt_f.zero_grad(set_to_none=True)
                loss.backward(); torch.nn.utils.clip_grad_norm_(mod.parameters(), 1.0)
                opt_eh.step()
                if "WrongLaw-Random" not in arm:
                    opt_f.step()

                if step % 100 == 0 and "WrongLaw-Random" not in arm:
                    cur_v = eval_val_odd()
                    if cur_v <= best_val_odd * 1.15 + 1e-5:
                        best_val_odd = min(best_val_odd, cur_v)
                        best_f_state = copy.deepcopy(mod.F.state_dict())
                    else:
                        mod.F.load_state_dict(best_f_state)
                        rollbacks += 1
        else:
            raise ValueError(arm)

        if step % ckpt_every == 0 and step < total_steps:
            atomic_torch_save(dict(
                state=mod.state_dict(), opt_eh=opt_eh.state_dict(), opt_f=opt_f.state_dict(), rng=gen.get_state(),
                step=step, wall_s=prev_w + (time.perf_counter() - t0_w), cpu_s=prev_c + (time.process_time() - t0_c),
                gate_hist=gate_hist, rollbacks=rollbacks, best_f=best_f_state, best_val=best_val_odd,
            ), res_p)

    wall_s = prev_w + (time.perf_counter() - t0_w)
    cpu_s = prev_c + (time.process_time() - t0_c)
    if res_p.exists(): res_p.unlink()
    proto = sha(B18_DIR / "protocol.md") if (B18_DIR / "protocol.md").exists() else "pre"
    atomic_torch_save(dict(
        state=mod.state_dict(), mean=[law_mv], sd=[law_sv], law_kind=law_kind, head_kind=head_kind,
        steps=total_steps, gate_late=float(np.mean(gate_hist[-100:])) if gate_hist else 0.0,
        gate_all=float(np.mean(gate_hist)) if gate_hist else 0.0,
        rollbacks=rollbacks, seconds=wall_s, cpu_s=cpu_s, protocol=proto,
    ), dest)
    print(f"  [CoEvo] {regime} {init_tag:11s} {arch} s{seed} {arm:28s}: gate_late={np.mean(gate_hist[-100:]) if gate_hist else 0:.3f} t={wall_s:.1f}s", flush=True)
    del mod, opt_eh, opt_f; gc.collect()
    return dict(job=dest.stem, regime=regime, init_tag=init_tag, arch=arch, seed=seed, arm=arm, steps=total_steps, seconds=wall_s, cpu_s=cpu_s, skipped=False)


def run_d5_causal_matrix(head_kind: str, fresh: bool = False) -> pd.DataFrame:
    torch.set_num_threads(6)
    base_imgs, base_curves, base_r, pool_imgs, pool_curves, va_imgs, va_curves, mv, sv = _load_coevo_regime("standard")
    gap_d = load_circle_test("gap")
    gr_d = load_circle_test("gap_right")
    y_tr_ood = base_curves[:2048]
    c_cache = B18_LOG / "coevo_causal_cache"
    c_cache.mkdir(parents=True, exist_ok=True)
    rows = []

    for arch in ARCH:
        for seed in SEEDS5_FRESH:
            cj = c_cache / f"causal_{arch}_{seed}.json"
            if (not fresh) and cj.exists():
                rows.extend(json.loads(cj.read_text(encoding="utf-8")))
                continue
            l_rows = []
            icp_vw = load_cp(coevo_init_path("standard", arch, seed, "VeryWeak35"))
            cp_imp = load_cp(coevo_arm_path("standard", "Medium100", arch, seed, "Progressive-SoftGated"))
            for enc_cond, enc_cp in [("Weak_Init_Enc", icp_vw), ("Improved_Enc", cp_imp)]:
                mod = NativeRSLModel(arch, seed=seed, use_quotient=False, head_kind=head_kind, with_app_head=False)
                mod.load_state_dict(enc_cp["state"])
                mod.F.load_state_dict({k.replace("F.", ""): v for k, v in icp_vw["state"].items() if k.startswith("F.")})
                for p in mod.enc.parameters(): p.requires_grad_(False)
                for p in mod.readout.parameters(): p.requires_grad_(False)
                mod.enc.eval(); mod.bn_s.eval()
                law_fn = lambda a, sc: mod.law_unstd(a, sc, mv, sv)
                opt_f = torch.optim.AdamW(list(mod.F.parameters()), lr=4e-3, weight_decay=1e-4)
                gen = torch.Generator().manual_seed(seed + 18950)
                for _ in range(250):
                    ib = torch.randint(len(base_imgs), (16,), generator=gen).numpy()
                    ip = torch.randint(len(pool_imgs), (16,), generator=gen).numpy()
                    xb = torch.from_numpy(np.concatenate([base_imgs[ib], pool_imgs[ip]], 0)[:, None]).float() / 255.0
                    yb = torch.from_numpy(np.concatenate([base_curves[ib], pool_curves[ip]], 0))
                    with torch.no_grad():
                        _, _, a0 = mod.predict_raw(xb)
                        a_s = a0.clamp(min=0.5, max=120.0)
                        shift = math.log(12.0) - a_s[:16].log().mean()
                        a_anc = (a_s.log() + shift).exp()
                    loss_f = ((law_fn(a_anc, SC64[EVEN_IDX]) - yb[:, EVEN_IDX]) / sv).square().mean()
                    opt_f.zero_grad(set_to_none=True); loss_f.backward(); opt_f.step()
                mod.eval()
                h_wrap = build_head("Dense64", seed)
                h_wrap.F.load_state_dict(mod.F.state_dict())
                ffun = make_ffun(h_wrap, "Dense64")
                a_ei_tr, _ = invert_1d(ffun, y_tr_ood, S64, mv, sv)
                dec_ei = probe(a_ei_tr, base_r[:2048], False)
                a_ei_gap, _ = invert_1d(ffun, gap_d["corr_curve"], S64, mv, sv)
                qa, qb, qc, qd = gap_d["quad_add"].T
                ei_rmse = rms(dec_ei(a_ei_gap[qc] + a_ei_gap[qb] - a_ei_gap[qa]) - gap_d["r"][qd])
                with torch.no_grad():
                    a_ev, _, _ = solve_gn_log(law_fn, torch.full((len(gap_d["r"]), 1), 12.0),
                                              torch.tensor(gap_d["corr_curve"][:, EVEN_IDX], dtype=torch.float32), SC64[EVEN_IDX], steps=8)
                    odd_res = float((law_fn(a_ev, SC64[ODD_IDX]) - torch.tensor(gap_d["corr_curve"][:, ODD_IDX], dtype=torch.float32)).square().mean())
                l_rows.append(dict(causal_test="Enc_to_Law", arch=arch, seed=seed, condition=enc_cond,
                                   law_ei_gap_rmse=round(ei_rmse, 5), law_odd_holdout_resid=round(odd_res, 6),
                                   pf_gap_right_rmse=float("nan"), enc_probe_gap_right=float("nan")))

            for law_cond in ("Random", "VeryWeak35", "Medium100", "HighQuality"):
                lp = coevo_init_path("standard", arch, seed, law_cond)
                if not lp.exists():
                    train_init_one({"standard": _load_coevo_regime("standard")}, "standard", arch, seed, law_cond, 320 if law_cond == "HighQuality" else 0, head_kind, False)
                lcp = load_cp(lp)
                mod = NativeRSLModel(arch, seed=seed, use_quotient=False, head_kind=head_kind, with_app_head=False)
                mod.load_state_dict(icp_vw["state"])
                mod.F.load_state_dict({k.replace("F.", ""): v for k, v in lcp["state"].items() if k.startswith("F.")})
                for p in mod.F.parameters(): p.requires_grad_(False)
                law_fn = lambda a, sc: mod.law_unstd(a, sc, mv, sv)
                opt_eh = torch.optim.AdamW([{"params": list(mod.readout.parameters()), "lr": 3e-3},
                                            {"params": list(mod.enc.parameters()), "lr": 4e-4}], weight_decay=1e-4)
                gen = torch.Generator().manual_seed(seed + 18960)
                for _ in range(250):
                    ib = torch.randint(len(base_imgs), (16,), generator=gen).numpy()
                    ip = torch.randint(len(pool_imgs), (16,), generator=gen).numpy()
                    xb = torch.from_numpy(np.concatenate([base_imgs[ib], pool_imgs[ip]], 0)[:, None]).float() / 255.0
                    yb = torch.from_numpy(np.concatenate([base_curves[ib], pool_curves[ip]], 0))
                    mod.train()
                    _, _, a0 = mod.predict_raw(xb)
                    loss = ((law_fn(a0.clamp(min=0.5, max=120.0), SC64) - yb) / sv).square().mean() + 0.5 * torch.relu(0.5 - a0).square().mean()
                    opt_eh.zero_grad(set_to_none=True); loss.backward()
                    torch.nn.utils.clip_grad_norm_(mod.parameters(), 1.0); opt_eh.step()
                z_tr, _, a_tr = forward_native(mod, base_imgs[:2048])
                z_va, _, _ = forward_native(mod, va_imgs)
                z_gr, _, a_gr = forward_native(mod, gr_d["imgs"])
                ev_gr = evaluate_predictions_3tier(a_tr, base_r[:2048], a_gr, gr_d)
                mu_r, sd_r, reg_r = fit_select_ridge(z_tr.astype(np.float64), base_r[:2048], z_va.astype(np.float64), radii(OOD, "val")[:256])
                ep_gr = rms(reg_r.predict((z_gr.astype(np.float64) - mu_r) / sd_r) - gr_d["r"])
                l_rows.append(dict(causal_test="Law_to_Enc", arch=arch, seed=seed, condition=law_cond,
                                   law_ei_gap_rmse=float("nan"), law_odd_holdout_resid=float("nan"),
                                   pf_gap_right_rmse=round(ev_gr["add_transfer_rmse"], 4), enc_probe_gap_right=round(ep_gr, 4)))

            tmp = cj.with_suffix(".tmp"); tmp.write_text(json.dumps(l_rows), encoding="utf-8"); tmp.replace(cj)
            rows.extend(l_rows)
            print(f"  [CoEvo D5 Causal] Cached {arch} s{seed}", flush=True)

    df_c = save_csv(B18_RES / "coevo_causal.csv", rows)
    print("\n=== D5 STRICT CAUSAL INTERVENTION SUMMARY ===")
    print(df_c.groupby(["causal_test", "arch", "condition"])[["law_ei_gap_rmse", "law_odd_holdout_resid", "pf_gap_right_rmse", "enc_probe_gap_right"]].mean().round(4).to_string())
    return df_c


def evaluate_all_coevo(specs: list[tuple], head_kind: str, fresh: bool = False) -> pd.DataFrame:
    torch.set_num_threads(6)
    tr_imgs = np.load(B14_DIR / "pilot_train.npy")[:2048]
    tr_r = radii(OOD, "train")[:2048]
    va_imgs = np.load(B14_DIR / "pilot_val.npy")[:512]
    va_r = radii(OOD, "val")[:512]
    y_tr_ood = np.load(old.R / f"{OOD}_train.npz")["curve"][:2048].astype(np.float32)
    tests = {k: load_circle_test(k) for k in ("fresh", "gap_left", "gap_right", "gap")}
    ev_dir = B18_LOG / "coevo_eval_cache"
    ev_dir.mkdir(parents=True, exist_ok=True)
    rows = []

    def score_one(regime: str, init_tag: str, arch: str, seed: int, arm: str, cp_path):
        ej = ev_dir / f"{regime}_{init_tag}_{arch}_{seed}_{arm}.json"
        if (not fresh) and ej.exists():
            rows.append(json.loads(ej.read_text(encoding="utf-8")))
            return
        cp = load_cp(cp_path)
        lkind = cp.get("law_kind", "ratio")
        mv, sv = float(cp["mean"][0]), float(cp["sd"][0])
        mod = NativeRSLModel(arch, seed=seed, use_quotient=False, head_kind=cp.get("head_kind", head_kind), with_app_head=False, law_kind=lkind)
        mod.load_state_dict(cp["state"]); mod.eval()
        law_fn = lambda a, sc: mod.law_unstd(a, sc, mv, sv)

        h_wrap = build_head("Additive64" if lkind == "additive" else "Dense64", seed)
        h_wrap.F.load_state_dict(mod.F.state_dict())
        ffun = make_ffun(h_wrap, "Additive64" if lkind == "additive" else "Dense64")
        a_ei_tr, _ = invert_1d(ffun, y_tr_ood, S64, mv, sv)
        dec_ei = probe(a_ei_tr, tr_r, False)
        gap_d = tests["gap"]
        a_ei_gap, _ = invert_1d(ffun, gap_d["corr_curve"], S64, mv, sv)
        qa, qb, qc, qd = gap_d["quad_add"].T
        ei_gap_rmse = rms(dec_ei(a_ei_gap[qc] + a_ei_gap[qb] - a_ei_gap[qa]) - gap_d["r"][qd])

        with torch.no_grad():
            a_ev, _, _ = solve_gn_log(law_fn, torch.full((len(gap_d["r"]), 1), 12.0),
                                      torch.tensor(gap_d["corr_curve"][:, EVEN_IDX], dtype=torch.float32), SC64[EVEN_IDX], steps=8)
            odd_res = float((law_fn(a_ev, SC64[ODD_IDX]) - torch.tensor(gap_d["corr_curve"][:, ODD_IDX], dtype=torch.float32)).square().mean())

        z_tr, _, a_tr = forward_native(mod, tr_imgs)
        z_va, _, _ = forward_native(mod, va_imgs)
        mu_r, sd_r, reg_r = fit_select_ridge(z_tr.astype(np.float64), tr_r, z_va.astype(np.float64), va_r)
        st_z = stats(z_va)
        collapse = bool(st_z["trace"] <= 1e-6 or float(a_tr.var()) <= 1e-6)

        pf, ep = {}, {}
        for tname in ("fresh", "gap_left", "gap_right"):
            z_te, _, a_te = forward_native(mod, tests[tname]["imgs"])
            ev = evaluate_predictions_3tier(a_tr, tr_r, a_te, tests[tname])
            pf[tname] = ev["add_transfer_rmse"]
            ep[tname] = rms(reg_r.predict((z_te.astype(np.float64) - mu_r) / sd_r) - tests[tname]["r"])

        row = dict(
            regime=regime, init_tag=init_tag, arch=arch, seed=seed, arm=arm,
            steps=int(cp.get("steps", cp.get("init_steps", 0))),
            law_ei_gap_rmse=round(ei_gap_rmse, 5), law_odd_holdout_resid=round(odd_res, 6),
            pf_fresh_rmse=round(pf["fresh"], 4), pf_gap_left_rmse=round(pf["gap_left"], 4),
            pf_gap_right_rmse=round(pf["gap_right"], 4), enc_probe_gap_left=round(ep["gap_left"], 4),
            enc_probe_gap_right=round(ep["gap_right"], 4), gate_late=round(float(cp.get("gate_late", 1.0)), 4),
            rollbacks=int(cp.get("rollbacks", 0)), z_rank=round(float(st_z["rank"]), 2),
            collapse=collapse, train_s=round(float(cp.get("seconds", 0.0)), 2),
        )
        tmp = ej.with_suffix(".tmp"); tmp.write_text(json.dumps(row), encoding="utf-8"); tmp.replace(ej)
        rows.append(row)
        del mod; gc.collect()

    seen_eval = set()
    for regime, init_tag, seeds, arms in specs:
        for arch in ARCH:
            for seed in seeds:
                ik = (regime, init_tag, arch, seed, "Init_r0")
                if ik not in seen_eval:
                    seen_eval.add(ik)
                    score_one(regime, init_tag, arch, seed, "Init_r0", coevo_init_path(regime, arch, seed, init_tag))
                for arm in arms:
                    ak = (regime, init_tag, arch, seed, arm)
                    if ak not in seen_eval:
                        seen_eval.add(ak)
                        score_one(regime, init_tag, arch, seed, arm, coevo_arm_path(regime, init_tag, arch, seed, arm))
        print(f"  [CoEvo Eval] Finished {regime} {init_tag}", flush=True)

    df = save_csv(B18_RES / "co_evolution.csv", rows)
    print("\n=== DIRECTION D: CO-EVOLUTION SUMMARY ===")
    print(df.groupby(["regime", "init_tag", "arch", "arm"])[["law_ei_gap_rmse", "law_odd_holdout_resid", "pf_gap_right_rmse", "enc_probe_gap_right", "gate_late"]].mean().round(4).to_string())
    return df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--head", type=str, default="H1_RawAffine")
    ap.add_argument("--main-steps", type=int, default=320)
    ap.add_argument("--cnn-cm-steps", type=int, default=495)
    ap.add_argument("--vit-cm-steps", type=int, default=370)
    ap.add_argument("--arch", choices=["all", "cnn", "vit"], default="all")
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--fresh", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    t0 = time.perf_counter()

    # Pre-registered schedule: 5 fresh seeds on ALL core confirmatory comparisons; 3 fresh seeds on diagnostic/secondary arms
    specs = [
        ("standard", "Random", SEEDS5_FRESH, ["Indep-ComputeMatched", "Alt-HardGated", "Progressive-SoftGated"]),
        ("standard", "VeryWeak35", SEEDS5_FRESH, ["Indep-StepMatched", "Indep-ComputeMatched", "Joint-Ungated", "Alt-HardGated", "Progressive-SoftGated"]),
        ("standard", "VeryWeak35", SEEDS3_FRESH, ["FixLaw-UpdateEnc", "FixEnc-UpdateLaw", "WrongLaw-Random-ProgGated", "WrongLaw-Additive64-ProgGated"]),
        ("standard", "Medium100", SEEDS5_FRESH, ["Indep-StepMatched", "Indep-ComputeMatched", "Alt-HardGated", "Progressive-SoftGated"]),
        ("standard", "Medium100", SEEDS3_FRESH, ["FixLaw-UpdateEnc", "FixEnc-UpdateLaw", "Joint-Ungated"]),
        ("standard", "HighQuality", SEEDS3_FRESH, ["FixLaw-UpdateEnc", "Indep-ComputeMatched", "Progressive-SoftGated"]),
        ("sparse_nonsat", "VeryWeak35", SEEDS3_FRESH, ["FixEnc-UpdateLaw", "Indep-StepMatched", "Indep-ComputeMatched", "Progressive-SoftGated"]),
    ]
    init_step_map = {"Random": 0, "VeryWeak35": 35, "Medium100": 100, "HighQuality": args.main_steps}

    if not args.eval_only:
        rcache = {reg: _load_coevo_regime(reg) for reg in ("standard", "sparse_nonsat")}
        res_all = []
        seen_init = set()
        for regime, init_tag, seeds, arms in specs:
            for arch in ARCH:
                if args.arch != "all" and arch != args.arch:
                    continue
                cm_s = args.cnn_cm_steps if arch == "cnn" else args.vit_cm_steps
                for s in seeds:
                    if (regime, arch, s, init_tag) not in seen_init:
                        seen_init.add((regime, arch, s, init_tag))
                        res_all.append(train_init_one(rcache, regime, arch, s, init_tag, init_step_map[init_tag], args.head, args.fresh))
                    for arm in arms:
                        res_all.append(train_coevo_one(rcache, regime, init_tag, arch, s, arm, args.main_steps, cm_s, args.head, args.fresh))
        save_json(B18_RES / f"coevo_train_{args.arch}_resources.json", dict(total_wall_s=round(time.perf_counter() - t0, 2), n_runs=len(res_all), runs=res_all))

    if args.arch == "all" or args.eval_only:
        evaluate_all_coevo(specs, args.head, fresh=args.fresh)
        run_d5_causal_matrix(args.head, fresh=args.fresh)
    print(f"[CoEvo Complete] Total wall time: {(time.perf_counter()-t0)/60:.2f} min.", flush=True)


if __name__ == "__main__":
    main()
