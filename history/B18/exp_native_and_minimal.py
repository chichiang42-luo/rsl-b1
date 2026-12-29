"""Formal Directions A3-A4, C, and F1-F2: From-Scratch Native Mathematical Structure Learning,
Quotient Architecture-Matched Controls, Minimal Mechanisms (L1-L6 vs B1.7 RSL-Unified),
Path-Unconstrained Equivalent Coordinates (C1), Full Visual Information Retention (C3),
and All 6 Radius Regimes + 10 Visual Conditions (F1-F2).

Single-process 6-thread execution with cached marginals, canonical checkpoint deduplication,
and atomic 100-step .resume.pt checkpointing for 100% crash-proof resumability!
Uses 5 COMPLETELY FRESH UNSEEN SEEDS (101, 102, 103, 104, 105) for CNN & ViT!

Produces:
  - B18/results/native_structure.csv
  - B18/results/minimal_mechanism.csv
  - B18/results/encoder_probe.csv
  - B18/results/ood_generalization.csv
  - B18/results/native_hier_ci.json
  - B18/results/native_resources.json
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from B16.common import (
    ARCH,
    B14_DIR,
    B16_DATA,
    OOD,
    SPARSE,
    b14_arr,
    b14_attr,
    load_cp,
    old,
    probe,
    probes_rows,
    radii,
    rms,
    save_csv,
    save_json,
    sha,
    stats,
)
from B17.common import (
    B17_DATA,
    SC64,
    adaptive_multi_signal_gate,
    fit_constrained_mlp_probe,
    fit_select_ridge,
    lr_cos,
    probe_local_math,
)
from B18.common import (
    B18_DIR,
    B18_LOG,
    B18_RES,
    B18_W,
    SEEDS3_FRESH,
    SEEDS5_FRESH,
    NativeRSLModel,
    atomic_torch_save,
    cached_marginals,
    evaluate_predictions_3tier,
    forward_native,
    gflops_proxy,
    hierarchical_bootstrap_ci,
    load_circle_test,
    nested_label_indices,
)

ALL_RADIUS_TESTS = ["fresh", "indep_render_fresh", "gap_left", "gap_right", "gap", "gap_extrap_lo", "gap_extrap_hi"]
ALL_VIS_TESTS = ["disk", "background", "position", "gradient", "foreground", "contrast", "mixed", "vis_nonlin_bg", "vis_local_illum", "vis_gap_combo", "gap_right", "gap"]


def canonical_ckpt(pool_mode: str, arch: str, seed: int, use_q: bool, head_kind: str, mech: str, law_kind: str, steps: int) -> Path:
    """Canonical deduplicated checkpoint path so identical models shared across A3/A4/C train ONCE."""
    qtag = "Q" if use_q else "S"
    return B18_W / f"nat_{pool_mode}_{arch}_{seed}_{qtag}_{head_kind}_{mech}_{law_kind}.{steps}.pt"


class PoolCache:
    def __init__(self):
        self._cache = {}
        self.base_imgs = np.load(B14_DIR / "pilot_train.npy")
        self.base_curves = np.load(old.R / f"{OOD}_train.npz")["curve"].astype(np.float32)
        self.base_r = radii(OOD, "train")
        self.base_m = cached_marginals("base_train", self.base_imgs)

    def get(self, pool_mode: str):
        if pool_mode in self._cache:
            return self._cache[pool_mode]
        b_im, b_c, b_r, b_m = self.base_imgs, self.base_curves, self.base_r, self.base_m
        p_im = p_c = p_m = None
        if pool_mode == "base_only":
            pass
        elif pool_mode == "primary_left":
            p_im = np.load(B16_DATA / "sc_gap_left.npy")
            p_c = np.load(B16_DATA / "sc_gap_left_corr_curve.npy").astype(np.float32)
            p_m = cached_marginals("sc_gap_left", p_im)
        elif pool_mode == "mirror_right":
            p_im = np.load(B17_DATA / "sc_gap_right.npy")
            p_c = np.load(B17_DATA / "sc_gap_right_corr_curve.npy").astype(np.float32)
            p_m = cached_marginals("sc_gap_right", p_im)
        elif pool_mode == "newgap_8_12":
            keep = (b_r < 8.0) | (b_r > 18.0)
            gl_im = np.load(B16_DATA / "sc_gap_left.npy"); gl_c = np.load(B16_DATA / "sc_gap_left_corr_curve.npy").astype(np.float32)
            gr_im = np.load(B17_DATA / "sc_gap_right.npy"); gr_c = np.load(B17_DATA / "sc_gap_right_corr_curve.npy").astype(np.float32)
            gl_r = np.load(B16_DATA / "sc_gap_left_meta.npy")[:, 0]
            gr_r = np.load(B17_DATA / "sc_gap_right_meta.npy")[:, 0]
            b_im = np.concatenate([b_im[keep], gl_im, gr_im], 0)
            b_c = np.concatenate([b_c[keep], gl_c, gr_c], 0)
            b_r = np.concatenate([b_r[keep], gl_r, gr_r], 0)
            assert not ((b_r >= 8.0) & (b_r < 12.0)).any(), "New gap [8, 12) leaked!"
            b_m = np.concatenate([self.base_m[keep], cached_marginals("sc_gap_left", gl_im), cached_marginals("sc_gap_right", gr_im)], 0)
        elif pool_mode == "vis_bp":
            p_im = np.load(B16_DATA / "sc_vis_bp.npy")
            p_c = np.load(B16_DATA / "sc_vis_bp_corr_curve.npy").astype(np.float32)
            p_m = np.load(B16_DATA / "sc_vis_bp_marg.npy").astype(np.float32)
        else:
            raise ValueError(pool_mode)

        all_m = np.concatenate([b_m[:2048], p_m[:2048]], 0) if p_m is not None else b_m[:2048]
        m_mu = all_m.mean(0, keepdims=True)
        m_sd = np.clip(all_m.std(0, keepdims=True), 1e-6, None)
        b_mt = torch.tensor((b_m - m_mu) / m_sd, dtype=torch.float32)
        p_mt = torch.tensor((p_m - m_mu) / m_sd, dtype=torch.float32) if p_m is not None else None
        mv = float(b_c[:, SPARSE].mean())
        sv = float(max(b_c[:, SPARSE].std(), 1e-6))
        out = (b_im, b_c, b_r, b_mt, p_im, p_c, p_mt, mv, sv)
        self._cache[pool_mode] = out
        return out


def train_one_canonical(
    pcache: PoolCache,
    pool_mode: str,
    arch: str,
    seed: int,
    use_q: bool,
    head_kind: str,
    mech: str,
    law_kind: str,
    steps: int,
    fresh: bool = False,
) -> dict:
    dest = canonical_ckpt(pool_mode, arch, seed, use_q, head_kind, mech, law_kind, steps)
    if dest.exists() and not fresh:
        cp = load_cp(dest)
        return dict(job=dest.stem, arch=arch, seed=seed, steps=steps,
                    seconds=float(cp["seconds"]), cpu_s=float(cp.get("cpu_s", 0.0)), skipped=True)

    b_im, b_c, b_r, b_mt, p_im, p_c, p_mt, mv, sv = pcache.get(pool_mode)
    mod = NativeRSLModel(arch, seed=seed, use_quotient=use_q, detrend_linear=True, head_kind=head_kind,
                         with_app_head=use_q, law_kind=law_kind)

    aux_lin_rel = aux_corr = aux_marg_std = None
    if mech == "B17_RSL_Unified_3Loss":
        torch.manual_seed(seed + 18310)
        aux_lin_rel = nn.Linear(mod.readout_in_dim, 1)
        aux_corr = nn.Sequential(nn.Linear(mod.readout_in_dim + 1, 32), nn.Tanh(), nn.Linear(32, 2))
    if mech == "AutoEnc_InfoOnly":
        torch.manual_seed(seed + 18320)
        aux_marg_std = nn.Sequential(nn.Linear(mod.readout_in_dim, 64), nn.Tanh(), nn.Linear(64, 128))

    law_fn = lambda a, sc: mod.law_unstd(a, sc, mv, sv)
    head_p = list(mod.readout.parameters()) + list(mod.F.parameters())
    if mod.marg_app is not None:
        head_p += list(mod.marg_app.parameters())
    if aux_lin_rel is not None:
        head_p += list(aux_lin_rel.parameters()) + list(aux_corr.parameters())
    if aux_marg_std is not None:
        head_p += list(aux_marg_std.parameters())

    opt = torch.optim.AdamW([
        {"params": list(mod.enc.parameters()), "lr": 5e-4},
        {"params": head_p, "lr": 3e-3},
    ], weight_decay=1e-4)

    gen = torch.Generator().manual_seed(seed + 18350)
    n_b = len(b_im)
    n_p = len(p_im) if p_im is not None else 0
    sup_idx = nested_label_indices(n_b, seed)[5] if mech == "L6_MinimalHybrid_5pct" else None
    n_gt_used = int(len(sup_idx)) if sup_idx is not None else (n_b if mech == "Supervised_100pct" else 0)

    res_p = dest.with_suffix(".resume.pt")
    start_step = 0
    prev_w = prev_c = 0.0
    enc_fwds = enc_bwds = law_lag_evals = 0
    if (not fresh) and res_p.exists():
        rcp = torch.load(res_p, map_location="cpu", weights_only=False)
        mod.load_state_dict(rcp["state"])
        if aux_lin_rel is not None and "aux_lr" in rcp:
            aux_lin_rel.load_state_dict(rcp["aux_lr"])
            aux_corr.load_state_dict(rcp["aux_corr"])
        if aux_marg_std is not None and "aux_m" in rcp:
            aux_marg_std.load_state_dict(rcp["aux_m"])
        opt.load_state_dict(rcp["opt"])
        gen.set_state(rcp["rng"])
        start_step = int(rcp["step"])
        prev_w = float(rcp["wall_s"]); prev_c = float(rcp["cpu_s"])
        enc_fwds = int(rcp["enc_fwds"]); enc_bwds = int(rcp["enc_bwds"]); law_lag_evals = int(rcp["law_lag_evals"])

    warm_steps = steps // 3
    uses_gn = mech in ("L2_SC_Answer", "L3_SC_CurvWeight", "L4_RelCompat", "B17_RSL_Unified_3Loss")
    anchor_target = math.log(144.0) if law_kind == "area" else (math.log(1.0 / 12.0) if law_kind == "inverse" else math.log(12.0))
    ckpt_every = 40 if arch == "vit" else 160

    t0_w = time.perf_counter()
    t0_c = time.process_time()

    for step in range(start_step + 1, steps + 1):
        fac = lr_cos(step, steps, warmup=30)
        opt.param_groups[0]["lr"] = 5e-4 * fac
        opt.param_groups[1]["lr"] = 3e-3 * fac
        mod.train()

        if p_im is not None and mech != "Supervised_100pct":
            ib = torch.randint(n_b, (16,), generator=gen).numpy()
            ip = torch.randint(n_p, (16,), generator=gen).numpy()
            xb = torch.from_numpy(np.concatenate([b_im[ib], p_im[ip]], 0)[:, None]).float() / 255.0
            yb = torch.from_numpy(np.concatenate([b_c[ib], p_c[ip]], 0))
            mb = torch.cat([b_mt[ib], p_mt[ip]], 0)
            rb = None
        else:
            ib = torch.randint(n_b, (32,), generator=gen).numpy()
            xb = torch.from_numpy(b_im[ib, None]).float() / 255.0
            yb = torch.from_numpy(b_c[ib])
            mb = b_mt[ib]
            rb = torch.tensor(b_r[ib], dtype=torch.float32)

        z, zbs, zba, fiber = mod.encode(xb)
        a_raw = mod.readout.forward_raw(z[:, : mod.readout_in_dim] if head_kind.startswith("H5") else zbs)
        a_safe = a_raw.clamp(min=0.02 if law_kind == "inverse" else 0.5, max=900.0 if law_kind == "area" else 120.0)
        enc_fwds += 32; enc_bwds += 32

        if mech == "Supervised_100pct":
            loss = (a_raw.squeeze(-1) - rb).square().mean()
        elif mech == "AutoEnc_InfoOnly":
            loss = (aux_marg_std(zbs) - mb).square().mean()
        elif mech in ("L1_DirectStruct", "L5_NativeCoord_SharedLaw", "L6_MinimalHybrid_5pct") or (uses_gn and step <= warm_steps):
            loss = ((law_fn(a_safe, SC64) - yb) / sv).square().mean()
            min_b = 0.02 if law_kind == "inverse" else 0.5
            loss = loss + 0.5 * torch.relu(min_b - a_raw).square().mean()
            loss = loss + 0.05 * (a_safe[:16].log().mean() - anchor_target).square()
            law_lag_evals += 32 * 192
        else:
            with torch.no_grad():
                g_out = adaptive_multi_signal_gate(law_fn, a_safe, yb, SC64, tau_val=0.002, max_split_diff=0.08, min_curv=1e-4, steps=5)
                a_st = g_out["a_star"]
                w = g_out["accept"]
                curv = g_out["curv"]
                if w.sum() < 1:
                    w = torch.ones_like(w)
                shift = anchor_target - a_st[:16].log().mean()
                a_anc = (a_st.log() + shift).exp()
            law_lag_evals += 32 * 2240
            loss_f = ((law_fn(a_anc, SC64) - yb) / sv).square().mean()
            is_log_h = head_kind in ("H2_LogAffine", "H5_NativeLogCoord", "H0_HistTanh")
            pred_s = a_safe.log().squeeze(-1) if is_log_h else a_raw.squeeze(-1)
            tgt_s = a_st.log().squeeze(-1) if is_log_h else a_st.squeeze(-1)

            if mech == "L2_SC_Answer":
                loss = (w * (pred_s - tgt_s).square()).sum() / w.sum() + 0.5 * loss_f
            elif mech == "L3_SC_CurvWeight":
                cw = w * (curv / curv.mean().clamp(min=1e-6)).clamp(0.25, 4.0)
                loss = (cw * (pred_s - tgt_s).square()).sum() / cw.sum().clamp(min=1e-6) + 0.5 * loss_f
            elif mech == "L4_RelCompat":
                perm = torch.randperm(len(pred_s), generator=gen)
                wp = w * w[perm]
                if wp.sum() < 1:
                    wp = torch.ones_like(wp)
                l_rel = (wp * ((pred_s - pred_s[perm]) - (tgt_s - tgt_s[perm])).square()).sum() / wp.sum()
                loss = l_rel + 0.2 * (pred_s[:16].mean() - tgt_s[:16].mean()).square() + 0.5 * loss_f
            elif mech == "B17_RSL_Unified_3Loss":
                perm = torch.randperm(len(pred_s), generator=gen)
                wp = w * w[perm]
                if wp.sum() < 1:
                    wp = torch.ones_like(wp)
                cw = w * (curv / curv.mean().clamp(min=1e-6)).clamp(0.25, 4.0)
                q0 = a_safe.log().squeeze(-1); qs = a_st.log().squeeze(-1)
                l_curv = (cw * (q0 - qs).square()).sum() / cw.sum().clamp(min=1e-6)
                q_lin = aux_lin_rel(zbs).squeeze(-1)
                l_rel = (wp * ((q_lin - q_lin[perm]) - (qs - qs[perm])).square()).sum() / wp.sum()
                with torch.no_grad():
                    res_m, gn_m, _ = probe_local_math(law_fn, q0[:, None], yb, SC64, delta=0.15)
                law_lag_evals += 32 * 576
                l_loc = 0.0
                for t_tag, dval in [("neg", -0.15), ("pos", +0.15)]:
                    dcol = torch.full((len(zbs), 1), dval)
                    pl = aux_corr(torch.cat([zbs, dcol], dim=1))
                    l_loc = l_loc + (w * ((pl[:, 0] - gn_m[t_tag]).square() + 0.25 * (pl[:, 1] - (res_m[t_tag] - res_m["zero"]) * 100.0).square())).sum() / w.sum()
                loss = 0.5 * l_curv + 0.5 * l_rel + 0.2 * (l_loc / 2.0) + 0.5 * loss_f
            else:
                raise ValueError(mech)

        if use_q and mod.marg_app is not None:
            loss = loss + 0.5 * (mod.marg_app(zba) - torch.cat([mb, fiber], dim=1)).square().mean()

        if mech == "L6_MinimalHybrid_5pct" and sup_idx is not None:
            pick = sup_idx[torch.randint(len(sup_idx), (16,), generator=gen).numpy()]
            xs = torch.from_numpy(b_im[pick, None]).float() / 255.0
            rs = torch.tensor(b_r[pick], dtype=torch.float32)
            zs, zbss, _, _ = mod.encode(xs)
            a_sr = mod.readout.forward_raw(zs[:, : mod.readout_in_dim] if head_kind.startswith("H5") else zbss)
            loss = loss + 1.0 * (a_sr.squeeze(-1) - rs).square().mean()
            enc_fwds += 16; enc_bwds += 16

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(mod.parameters(), 1.0)
        opt.step()

        if step % ckpt_every == 0 and step < steps:
            rc = dict(
                state=mod.state_dict(), opt=opt.state_dict(), rng=gen.get_state(), step=step,
                wall_s=prev_w + (time.perf_counter() - t0_w), cpu_s=prev_c + (time.process_time() - t0_c),
                enc_fwds=enc_fwds, enc_bwds=enc_bwds, law_lag_evals=law_lag_evals,
            )
            if aux_lin_rel is not None:
                rc["aux_lr"] = aux_lin_rel.state_dict(); rc["aux_corr"] = aux_corr.state_dict()
            if aux_marg_std is not None:
                rc["aux_m"] = aux_marg_std.state_dict()
            atomic_torch_save(rc, res_p)

    wall_s = prev_w + (time.perf_counter() - t0_w)
    cpu_s = prev_c + (time.process_time() - t0_c)
    if res_p.exists():
        res_p.unlink()

    proto = sha(B18_DIR / "protocol.md") if (B18_DIR / "protocol.md").exists() else "pre"
    aux_p = (sum(p.numel() for p in aux_lin_rel.parameters()) + sum(p.numel() for p in aux_corr.parameters())) if aux_lin_rel is not None else 0
    atomic_torch_save(dict(
        state=mod.state_dict(), mean=[mv], sd=[sv], pool_mode=pool_mode, arch=arch, seed=seed,
        use_q=use_q, head_kind=head_kind, mech=mech, law_kind=law_kind, steps=steps,
        n_gt_used=n_gt_used, aux_loss_params=aux_p,
        enc_fwds=enc_fwds, enc_bwds=enc_bwds, law_lag_evals=law_lag_evals,
        gflops=gflops_proxy(arch, use_q, enc_fwds, enc_bwds, law_lag_evals),
        seconds=wall_s, cpu_s=cpu_s, protocol=proto,
    ), dest)
    print(f"  [Native] {dest.stem:58s} t={wall_s:.1f}s", flush=True)
    del mod, opt; gc.collect()
    return dict(job=dest.stem, arch=arch, seed=seed, steps=steps, seconds=wall_s, cpu_s=cpu_s, skipped=False)


def evaluate_all_native(job_specs: list[tuple], fresh: bool = False) -> None:
    torch.set_num_threads(6)
    tr_imgs = np.load(B14_DIR / "pilot_train.npy")
    tr_r = radii(OOD, "train")
    va_imgs = np.load(B14_DIR / "pilot_val.npy")
    va_r = radii(OOD, "val")

    keep_ng = (tr_r < 8.0) | (tr_r > 18.0)
    ng_cal_imgs = np.concatenate([tr_imgs[keep_ng][:1536], np.load(B16_DATA / "sc_gap_left.npy")[:512]], 0)
    ng_cal_r = np.concatenate([tr_r[keep_ng][:1536], np.load(B16_DATA / "sc_gap_left_meta.npy")[:512, 0]], 0)

    b14_mtr = b14_arr("mixtrain")
    b14_mte = b14_arr("mixed")
    b14_atr = b14_attr("mixtrain")
    b14_ate = b14_attr("mixed")

    all_t = sorted(set(ALL_RADIUS_TESTS + ALL_VIS_TESTS + ["b18_newgap_test"]))
    test_cache = {t: load_circle_test(t) for t in all_t}

    ev_cache_dir = B18_LOG / "native_eval_cache"
    ev_cache_dir.mkdir(parents=True, exist_ok=True)

    nat_rows, mech_rows, ood_rows, probe_rows = [], [], [], []
    hier_store: dict[tuple, list[np.ndarray]] = {}

    for suite, pool_mode, arch, seed, tag, use_q, head_kind, mech, law_kind, steps in job_specs:
        cpath = canonical_ckpt(pool_mode, arch, seed, use_q, head_kind, mech, law_kind, steps)
        ev_key = f"{suite}_{arch}_{seed}_{tag}_{steps}"
        ev_j = ev_cache_dir / f"{ev_key}.json"
        ev_z = ev_cache_dir / f"{ev_key}.npz"
        if (not fresh) and ev_j.exists() and ev_z.exists():
            cd = json.loads(ev_j.read_text(encoding="utf-8"))
            if suite in ("a3_heads", "a4_controls"): nat_rows.extend(cd["rows"])
            if suite in ("c_minimal", "c1_equiv"): mech_rows.extend(cd["rows"])
            ood_rows.extend(cd["rows"])
            probe_rows.extend(cd["probes"])
            with np.load(ev_z) as zz:
                for tn in zz.files:
                    hier_store.setdefault((suite, arch, tag, tn), []).append(zz[tn])
            continue

        cp = load_cp(cpath)
        mod = NativeRSLModel(arch, seed=seed, use_quotient=use_q, detrend_linear=True, head_kind=head_kind,
                             with_app_head=use_q, law_kind=law_kind)
        mod.load_state_dict(cp["state"]); mod.eval()
        pb = mod.transparent_param_breakdown()

        cal_im = ng_cal_imgs if pool_mode == "newgap_8_12" else tr_imgs[:2048]
        cal_r = ng_cal_r if pool_mode == "newgap_8_12" else tr_r[:2048]
        z_tr, zs_tr, a_tr_raw = forward_native(mod, cal_im)
        z_va, zs_va, _ = forward_native(mod, va_imgs[:512])

        def to_phys(a_arr: np.ndarray) -> np.ndarray:
            if law_kind == "area": return np.sqrt(np.clip(a_arr, 1e-4, None))
            if law_kind == "inverse": return 1.0 / np.clip(a_arr, 1e-4, None)
            return a_arr

        a_tr = to_phys(a_tr_raw)
        st_z = stats(z_va)

        if suite == "vis_unified": run_tests = ALL_VIS_TESTS
        elif pool_mode == "newgap_8_12": run_tests = ["b18_newgap_test", "fresh", "gap_extrap_lo", "gap_extrap_hi"]
        elif suite in ("a3_heads", "a4_controls", "c_minimal"): run_tests = ALL_RADIUS_TESTS
        elif suite in ("f1_wholegap", "f1_mirror"): run_tests = ["fresh", "gap_left", "gap_right", "gap", "gap_extrap_lo", "gap_extrap_hi"]
        else: run_tests = ["fresh", "gap_left", "gap_right", "gap"]

        do_probe = suite in ("a3_heads", "a4_controls", "c_minimal", "vis_unified")
        mu_z = sd_z = reg_z = mu_s = sd_s = reg_s = mlp_s = None
        if do_probe:
            mu_z, sd_z, reg_z = fit_select_ridge(z_tr.astype(np.float64), cal_r, z_va.astype(np.float64), va_r[:512])
            mu_s, sd_s, reg_s = fit_select_ridge(zs_tr.astype(np.float64), cal_r, zs_va.astype(np.float64), va_r[:512])
            if suite in ("a3_heads", "a4_controls", "c_minimal"):
                mlp_s = fit_constrained_mlp_probe(zs_tr, cal_r, zs_va, va_r[:512], seed=seed + 18850)

        p_disk = None
        if suite == "vis_unified":
            _, _, a_d_raw = forward_native(mod, test_cache["disk"]["imgs"])
            p_disk = probe(a_tr, cal_r, False)(to_phys(a_d_raw))

        loc_rows, loc_probes, loc_errs = [], [], {}
        for tname in run_tests:
            z_te, zs_te, a_te_raw = forward_native(mod, test_cache[tname]["imgs"])
            a_te = to_phys(a_te_raw)
            ev = evaluate_predictions_3tier(a_tr, cal_r, a_te, test_cache[tname])
            e_vec = ev.pop("e_add_vec")
            if tname in ("gap_right", "gap_left", "gap", "b18_newgap_test", "foreground", "gradient", "mixed"):
                loc_errs[tname] = e_vec.astype(np.float32)
                hier_store.setdefault((suite, arch, tag, tname), []).append(e_vec)

            drift_px = float("nan")
            if p_disk is not None and tname in ("background", "foreground", "contrast", "gradient", "position"):
                p_cur = probe(a_tr, cal_r, False)(a_te)
                if len(p_cur) == len(p_disk):
                    drift_px = float(np.sqrt(np.mean((p_cur - p_disk) ** 2)))

            row = dict(
                suite=suite, pool_mode=pool_mode, arch=arch, seed=seed, tag=tag,
                use_quotient=use_q, head=head_kind, mech=mech, law_kind=law_kind,
                steps=steps, gt_labels_used=int(cp["n_gt_used"]), test=tname,
                drift_vs_disk_px=drift_px, z_rank=round(float(st_z["rank"]), 2),
                gflops_proxy=float(cp["gflops"]), aux_loss_params=int(cp["aux_loss_params"]),
                train_wall_s=round(float(cp["seconds"]), 2), train_cpu_s=round(float(cp["cpu_s"]), 2),
                **pb, **ev,
            )
            loc_rows.append(row)

            if do_probe and tname in ("fresh", "gap_left", "gap_right", "gap", "disk", "foreground", "contrast", "gradient", "position", "mixed"):
                r_te = test_cache[tname]["r"]
                pr_z = rms(reg_z.predict((z_te.astype(np.float64) - mu_z) / sd_z) - r_te)
                pr_s = rms(reg_s.predict((zs_te.astype(np.float64) - mu_s) / sd_s) - r_te)
                pr_m = rms(mlp_s(zs_te) - r_te) if mlp_s is not None else float("nan")
                loc_probes.append(dict(
                    suite=suite, arch=arch, seed=seed, tag=tag, test=tname, probe_kind="radius_extrap",
                    full_z_ridge_rmse=round(pr_z, 4), struct_z_ridge_rmse=round(pr_s, 4),
                    struct_z_mlp_rmse=round(pr_m, 4) if not math.isnan(pr_m) else float("nan"),
                    z_rank=round(float(st_z["rank"]), 2), attribute="radius", space="z_struct", r2=float("nan"),
                ))

        if suite in ("vis_unified", "a4_controls") and seed in SEEDS3_FRESH:
            zm_tr, zsm_tr, am_tr = forward_native(mod, b14_mtr)
            zm_te, zsm_te, am_te = forward_native(mod, b14_mte)
            spaces = [("z", zm_tr, zm_te), ("coordinate", am_tr, am_te)]
            if use_q:
                spaces.append(("z_struct", zsm_tr, zsm_te))
            for sp_name, Xtr, Xte in spaces:
                prows = probes_rows(dict(suite=suite, arch=arch, seed=seed, tag=tag, space=sp_name), Xtr, Xte)
                for pr in prows:
                    loc_probes.append(dict(
                        suite=suite, arch=arch, seed=seed, tag=tag, test="mixed_retention",
                        probe_kind=f"retention_{pr['probe']}", full_z_ridge_rmse=float("nan"),
                        struct_z_ridge_rmse=float("nan"), struct_z_mlp_rmse=float("nan"),
                        z_rank=round(float(st_z["rank"]), 2), attribute=pr["attribute"],
                        space=sp_name, r2=round(float(pr["r2"]), 4),
                    ))

        np.savez_compressed(ev_z, **loc_errs)
        tmp_j = ev_j.with_suffix(".tmp")
        tmp_j.write_text(json.dumps(dict(rows=loc_rows, probes=loc_probes)), encoding="utf-8")
        tmp_j.replace(ev_j)

        if suite in ("a3_heads", "a4_controls"): nat_rows.extend(loc_rows)
        if suite in ("c_minimal", "c1_equiv"): mech_rows.extend(loc_rows)
        ood_rows.extend(loc_rows)
        probe_rows.extend(loc_probes)
        del mod; gc.collect()

    df_nat = save_csv(B18_RES / "native_structure.csv", nat_rows)
    df_mech = save_csv(B18_RES / "minimal_mechanism.csv", mech_rows)
    save_csv(B18_RES / "ood_generalization.csv", ood_rows)
    save_csv(B18_RES / "encoder_probe.csv", probe_rows)

    hier_out = {}
    for (suite, arch, tag, tname), errs in hier_store.items():
        if len(errs) >= 3:
            lo, hi = hierarchical_bootstrap_ci(errs, test_cache[tname]["quad_add"], n_boot=500, seed=18911)
            hier_out[f"{suite}|{arch}|{tag}|{tname}"] = [round(lo, 4), round(hi, 4)]
    save_json(B18_RES / "native_hier_ci.json", hier_out)

    print("\n=== DIRECTION A3/A4: NATIVE STRUCTURE ON STRICTLY UNSEEN gap_right (5 FRESH SEEDS) ===")
    sn = df_nat[df_nat.test == "gap_right"]
    print(sn.groupby(["suite", "arch", "tag"])[["single_rmse", "add_transfer_rmse", "mul_transfer_rmse", "mrr_add", "illegal_single_rate", "train_wall_s"]].mean().round(4).to_string())
    print("\n=== DIRECTION C: MINIMAL MECHANISMS ON gap_right (5 FRESH SEEDS) ===")
    sm = df_mech[df_mech.test == "gap_right"]
    print(sm.groupby(["suite", "arch", "tag"])[["single_rmse", "add_transfer_rmse", "mrr_add", "train_wall_s"]].mean().round(4).to_string())


def build_job_specs(best_head: str, main_steps: int, cnn_cm_steps: int, vit_cm_steps: int) -> list[tuple]:
    specs = []
    vis_steps = main_steps + 100
    for arch in ARCH:
        cm_s = cnn_cm_steps if arch == "cnn" else vit_cm_steps
        for seed in SEEDS5_FRESH:
            # --- A3: From-Scratch Head Comparison (5 fresh seeds on core H0/H1/H5; 3 fresh seeds on H2 sensitivity) ---
            a3_list = [
                ("Std_H0_HistTanh", False, "H0_HistTanh"),
                ("Std_H1_RawAffine", False, "H1_RawAffine"),
                ("Std_H5_NativeLogCoord", False, "H5_NativeLogCoord"),
                ("Quot_H0_HistTanh", True, "H0_HistTanh"),
                ("Quot_H1_RawAffine", True, "H1_RawAffine"),
                ("Quot_H5_NativeLogCoord", True, "H5_NativeLogCoord"),
            ]
            if seed in SEEDS3_FRESH:
                a3_list += [("Std_H2_LogAffine", False, "H2_LogAffine"), ("Quot_H2_LogAffine", True, "H2_LogAffine")]
            for tag, uq, hk in a3_list:
                specs.append(("a3_heads", "primary_left", arch, seed, tag, uq, hk, "L1_DirectStruct", "ratio", main_steps))

            # --- A4: Quotient Architecture-Matched Causal Attribution Controls (ALL 5 fresh seeds!) ---
            for tag, pmode, mech, st in [
                ("Quot_Supervised_100pct", "base_only", "Supervised_100pct", main_steps),
                ("Quot_AutoEnc_InfoOnly", "primary_left", "AutoEnc_InfoOnly", main_steps),
                ("Quot_DirectStruct_L1", "primary_left", "L1_DirectStruct", main_steps),  # shares ckpt with A3!
                ("Quot_SC_Answer_L2", "primary_left", "L2_SC_Answer", main_steps),
                ("Quot_DirectStruct_CM", "primary_left", "L1_DirectStruct", cm_s),
            ]:
                specs.append(("a4_controls", pmode, arch, seed, tag, True, best_head, mech, "ratio", st))

            # --- C: Minimal Unified Mechanisms L1-L6 vs B1.7 3-Loss RSL-Unified (ALL 5 fresh seeds!) ---
            for tag, uq, hk, mech, st in [
                ("L1_DirectStruct_Native", True, best_head, "L1_DirectStruct", main_steps),
                ("L2_SC_Answer_Native", True, best_head, "L2_SC_Answer", main_steps),
                ("L3_SC_CurvWeight_Native", True, best_head, "L3_SC_CurvWeight", main_steps),
                ("L4_RelCompat_Native", True, best_head, "L4_RelCompat", main_steps),
                ("L5_NativeCoord_SharedLaw", True, "H5_NativeLogCoord", "L1_DirectStruct", main_steps),
                ("L6_MinimalHybrid_5pct", True, best_head, "L6_MinimalHybrid_5pct", main_steps),
                ("B17_RSL_Unified_3Loss_H0", True, "H0_HistTanh", "B17_RSL_Unified_3Loss", main_steps),
                ("L1_DirectStruct_Std_CM", False, best_head, "L1_DirectStruct", cm_s),
            ]:
                specs.append(("c_minimal", "primary_left", arch, seed, tag, uq, hk, mech, "ratio", st))

            # --- F1: Whole-Gap Excluded, Mirror Gap, and Brand-New Shifted Gap [8, 12) ---
            specs.append(("f1_wholegap", "base_only", arch, seed, "Quot_Native_WholeGap", True, best_head, "L1_DirectStruct", "ratio", main_steps))
            specs.append(("f1_wholegap", "base_only", arch, seed, "Std_Native_WholeGap", False, best_head, "L1_DirectStruct", "ratio", main_steps))
            if seed in SEEDS3_FRESH:
                specs.append(("f1_wholegap", "base_only", arch, seed, "Std_H0_WholeGap", False, "H0_HistTanh", "L1_DirectStruct", "ratio", main_steps))
            specs.append(("f1_mirror", "mirror_right", arch, seed, "Quot_Native_Mirror", True, best_head, "L1_DirectStruct", "ratio", main_steps))
            if seed in SEEDS3_FRESH:
                specs.append(("f1_mirror", "mirror_right", arch, seed, "Std_Native_Mirror", False, best_head, "L1_DirectStruct", "ratio", main_steps))
            for tag, uq, hk, mech in [
                ("Quot_Native_NewGap8_12", True, best_head, "L1_DirectStruct"),
                ("Quot_Sup100_NewGap8_12", True, best_head, "Supervised_100pct"),
            ]:
                specs.append(("f1_newgap", "newgap_8_12", arch, seed, tag, uq, hk, mech, "ratio", main_steps))
            if seed in SEEDS3_FRESH:
                specs.append(("f1_newgap", "newgap_8_12", arch, seed, "Std_H0_NewGap8_12", False, "H0_HistTanh", "L1_DirectStruct", "ratio", main_steps))
                specs.append(("f1_newgap", "newgap_8_12", arch, seed, "Std_Native_NewGap8_12", False, best_head, "L1_DirectStruct", "ratio", main_steps))

            # --- F2 + C3: Visual Generalization (base + sc_vis_bp -> all 10 visual conditions + full retention!) ---
            vis_list = [
                ("Vis_Std_Native", False, best_head, "L1_DirectStruct"),
                ("Vis_Quot_H0", True, "H0_HistTanh", "L1_DirectStruct"),
                ("Vis_Quot_Native_L1", True, best_head, "L1_DirectStruct"),
                ("Vis_Quot_Native_H5", True, "H5_NativeLogCoord", "L1_DirectStruct"),
            ]
            if seed in SEEDS3_FRESH:
                vis_list.append(("Vis_Quot_Native_L2", True, best_head, "L2_SC_Answer"))
            for tag, uq, hk, mech in vis_list:
                specs.append(("vis_unified", "vis_bp", arch, seed, tag, uq, hk, mech, "ratio", vis_steps))

        # --- C1: Path-Unconstrained Equivalent Coordinates (3 fresh seeds 101..103) ---
        for seed in SEEDS3_FRESH:
            for tag, lkind in [("C1_Param_Area_r2", "area"), ("C1_Param_Inv_1overr", "inverse"), ("C1_Param_Log_q", "log")]:
                specs.append(("c1_equiv", "primary_left", arch, seed, tag, True, "H1_RawAffine" if lkind != "log" else "H2_LogAffine", "L1_DirectStruct", lkind, main_steps))
    return specs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--best-head", type=str, default="H1_RawAffine")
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
    specs = build_job_specs(args.best_head, args.main_steps, args.cnn_cm_steps, args.vit_cm_steps)

    if not args.eval_only:
        pcache = PoolCache()
        # Deduplicate strictly by canonical model key!
        unique_jobs = []
        seen = set()
        for sp in specs:
            _, pmode, arch, seed, _, uq, hk, mech, lkind, st = sp
            if args.arch != "all" and arch != args.arch:
                continue
            key = (pmode, arch, seed, uq, hk, mech, lkind, st)
            if key not in seen:
                seen.add(key)
                unique_jobs.append(key)

        print(f"=== [Native & Minimal] {len(unique_jobs)} unique canonical models (arch={args.arch}, single-proc 6 threads, 100-step resume) ===", flush=True)
        res = []
        for (pmode, arch, seed, uq, hk, mech, lkind, st) in unique_jobs:
            res.append(train_one_canonical(pcache, pmode, arch, seed, uq, hk, mech, lkind, st, fresh=args.fresh))
        save_json(B18_RES / f"native_train_{args.arch}_resources.json", dict(total_wall_s=round(time.perf_counter() - t0, 2), n_unique_runs=len(res), runs=res))

    if args.arch == "all" or args.eval_only:
        evaluate_all_native(specs, fresh=args.fresh)
    print(f"[Native & Minimal Complete] Total wall time: {(time.perf_counter()-t0)/60:.2f} min.", flush=True)


if __name__ == "__main__":
    main()
