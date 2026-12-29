"""Formal Direction C (P0/P1): Native Mathematical Structure Stability, Coordinate Optimization Equivalence,
Head-Matched Minimal Mechanisms (L1-L6 vs B17-3Loss), Full Visual Information Retention, and Strict B1.9 OOD Distributions.

Directly addresses Section 4 (C1-C4) & Section 10:
  - C1: Equivalent coordinate initialization & gradient-scale matching (naive vs matched_phys vs grad_matched vs data_driven_unlab)
        across {identity, affine_shift, log, area, inverse, piecewise} on CNN & ViT (fresh seeds 201..205 / 201..203).
  - C2: Native zero-head (H0_NativeLog) collapse elimination across ALL 5 fresh seeds 201..205 (plus B1.8 s102!).
  - C3: Strictly head-matched & budget-matched comparison of L1..L6 vs B17_3Loss_MatchedH1 & B17_3Loss_H5Tanh
        (cleanly decoupling head simplification vs loss objective!).
  - C4: Complete visual information retention on multi-attribute images (r, x, y, fg, bg, contrast + joint recovery + multi-attr rank)
        & strict B1.9 new confirmation OOD distributions (multigap [8,11)U[16,19), extrap_lo/hi, indep_render, res96_down64).

Produces:
  - B19/results/native_stability.csv
  - B19/results/minimal_mechanism.csv
  - B19/results/ood_generalization.csv
  - B19/results/encoder_probe.csv
  - B19/results/native_hier_ci.json
  - B19/results/native_resources.json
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
from B17.common import B17_DATA, SC64, adaptive_multi_signal_gate, fit_select_ridge, lr_cos, probe_local_math
from B18.common import cached_marginals, gflops_proxy, hierarchical_bootstrap_ci
from B19.common import (
    B19_DIR,
    B19_LOG,
    B19_RES,
    B19_W,
    CoordSpec,
    NativeRSLModelB19,
    SEEDS3_B19,
    SEEDS5_B19,
    atomic_torch_save,
    evaluate_b19_3tier,
    forward_b19,
    load_b19_circle_test,
)

CORE_OOD_TESTS = [
    "fresh",
    "gap_right",
    "b19_multigap_test",
    "b19_extrap_lo",
    "b19_extrap_hi",
    "b19_indep_render_gap",
    "b19_res96_down64_gap",
]


def estimate_unlabeled_r0_from_curves(curves: np.ndarray) -> float:
    """Data-driven unlabeled initial physical scale: median half-height lag s_0.5 where C(s)=0.5 -> for disk, s_0.5 ≈ 0.808 * r!
    Uses ZERO ground-truth labels and ZERO test data!"""
    mean_c = curves[:, :40].mean(axis=0)
    idx = np.where(mean_c <= 0.5)[0]
    if len(idx) == 0:
        return 12.0
    s_half = float(idx[0])
    # Smooth linear interpolation for half-height crossing
    if idx[0] > 0:
        c0, c1 = float(mean_c[idx[0] - 1]), float(mean_c[idx[0]])
        s_half = (idx[0] - 1) + (c0 - 0.5) / max(c0 - c1, 1e-6)
    return float(np.clip(s_half / 0.808, 4.0, 24.0))


def b19_native_ckpt(pool_mode: str, arch: str, seed: int, head_kind: str, coord: str, init_mode: str, mech: str, stab: bool, steps: int) -> Path:
    stag = "S1" if stab else "S0"
    return B19_W / f"b19_nat_{pool_mode}_{arch}_{seed}_{head_kind}_{coord}_{init_mode}_{mech}_{stag}.{steps}.pt"


class B19PoolCache:
    def __init__(self):
        self._c = {}
        self.base_imgs = np.load(B14_DIR / "pilot_train.npy")
        self.base_curves = np.load(old.R / f"{OOD}_train.npz")["curve"].astype(np.float32)
        self.base_r = radii(OOD, "train")
        self.base_m = cached_marginals("base_train", self.base_imgs)

    def get(self, pool_mode: str):
        if pool_mode in self._c:
            return self._c[pool_mode]
        b_im, b_c, b_r, b_m = self.base_imgs, self.base_curves, self.base_r, self.base_m
        p_im = p_c = p_m = None
        if pool_mode == "primary_left":
            p_im = np.load(B16_DATA / "sc_gap_left.npy")
            p_c = np.load(B16_DATA / "sc_gap_left_corr_curve.npy").astype(np.float32)
            p_m = cached_marginals("sc_gap_left", p_im)
        elif pool_mode == "multigap_train":
            # Strictly exclude BOTH [8, 11) AND [16, 19)!
            # Combine base_train (minus [8,11) & [16,19)) + sc_gap_left ([12,15), outside both gaps!)
            gl_im = np.load(B16_DATA / "sc_gap_left.npy")
            gl_c = np.load(B16_DATA / "sc_gap_left_corr_curve.npy").astype(np.float32)
            gl_r = np.load(B16_DATA / "sc_gap_left_meta.npy")[:, 0]
            gl_m = cached_marginals("sc_gap_left", gl_im)
            all_im = np.concatenate([b_im, gl_im], 0)
            all_c = np.concatenate([b_c, gl_c], 0)
            all_r = np.concatenate([b_r, gl_r], 0)
            all_m = np.concatenate([b_m, gl_m], 0)
            keep = ~(((all_r >= 8.0) & (all_r < 11.0)) | ((all_r >= 16.0) & (all_r < 19.0)))
            b_im, b_c, b_r, b_m = all_im[keep], all_c[keep], all_r[keep], all_m[keep]
            assert not (((b_r >= 8.0) & (b_r < 11.0)) | ((b_r >= 16.0) & (b_r < 19.0))).any(), "Multigap leaked!"
        elif pool_mode == "base_only":
            pass
        else:
            raise ValueError(pool_mode)

        ref_m = np.concatenate([b_m[:2048], p_m[:2048]], 0) if p_m is not None else b_m[:2048]
        m_mu = ref_m.mean(0, keepdims=True)
        m_sd = np.clip(ref_m.std(0, keepdims=True), 1e-6, None)
        b_mt = torch.tensor((b_m - m_mu) / m_sd, dtype=torch.float32)
        p_mt = torch.tensor((p_m - m_mu) / m_sd, dtype=torch.float32) if p_m is not None else None
        mv = float(b_c[:, SPARSE].mean())
        sv = float(max(b_c[:, SPARSE].std(), 1e-6))
        r0_data = estimate_unlabeled_r0_from_curves(b_c[:2048])
        out = (b_im, b_c, b_r, b_mt, p_im, p_c, p_mt, mv, sv, r0_data)
        self._c[pool_mode] = out
        return out


def train_one_b19(
    pcache: B19PoolCache,
    pool_mode: str,
    arch: str,
    seed: int,
    head_kind: str,
    coord: str,
    init_mode: str,
    mech: str,
    stab: bool,
    steps: int,
    fresh: bool = False,
) -> dict:
    dest = b19_native_ckpt(pool_mode, arch, seed, head_kind, coord, init_mode, mech, stab, steps)
    if dest.exists() and not fresh:
        cp = load_cp(dest)
        return dict(job=dest.stem, arch=arch, seed=seed, steps=steps, seconds=float(cp["seconds"]), skipped=True)

    b_im, b_c, b_r, b_mt, p_im, p_c, p_mt, mv, sv, r0_data = pcache.get(pool_mode)
    r0_use = r0_data if init_mode == "data_driven_unlab" else 12.0
    eff_init = "grad_matched" if init_mode == "data_driven_unlab" else init_mode

    mod = NativeRSLModelB19(
        arch, seed=seed, use_quotient=True, detrend_linear=True,
        head_kind=head_kind, coord_name=coord, init_mode=eff_init,
        with_app_head=True, stabilize_native=False, r0=r0_use,
    )
    # When stab=True, perform 40-step unlabeled F_phi curve half-width warmup (0.05s, 0 GT labels!)
    # so F_phi starts monotone-decreasing BEFORE joint training (eliminates early upward runaway on seeds like s102!).
    if stab:
        s_hw = np.clip((b_c[:512, :40] > 0.5).sum(axis=1) / 0.808, 3.0, 28.0).astype(np.float32)
        r_hw_t = torch.tensor(s_hw[:, None], dtype=torch.float32)
        y_hw_t = torch.tensor(b_c[:512], dtype=torch.float32)
        opt_fw = torch.optim.Adam(mod.F.parameters(), lr=2e-2)
        for _ in range(40):
            loss_fw = ((mod.law_unstd(r_hw_t, SC64, mv, sv) - y_hw_t) / sv).square().mean()
            opt_fw.zero_grad(set_to_none=True); loss_fw.backward(); opt_fw.step()

    aux_lin_rel = aux_corr = None
    if mech == "B17_3Loss":
        torch.manual_seed(seed + 19510)
        aux_lin_rel = nn.Linear(mod.readout_in_dim, 1)
        aux_corr = nn.Sequential(nn.Linear(mod.readout_in_dim + 1, 32), nn.Tanh(), nn.Linear(32, 2))

    law_fn = lambda a, sc: mod.law_unstd(a, sc, mv, sv)
    head_p = list(mod.readout.parameters()) + list(mod.F.parameters()) + list(mod.marg_app.parameters())
    if aux_lin_rel is not None:
        head_p += list(aux_lin_rel.parameters()) + list(aux_corr.parameters())

    opt = torch.optim.AdamW([
        {"params": list(mod.enc.parameters()), "lr": 5e-4},
        {"params": head_p, "lr": 3e-3},
    ], weight_decay=1e-4)

    gen = torch.Generator().manual_seed(seed + 19550)
    n_b = len(b_im)
    n_p = len(p_im) if p_im is not None else 0
    uses_gn = mech in ("L2_SC_Answer", "L3_SC_CurvWeight", "L4_RelCompat", "L6_LogNative_HybridSC", "B17_3Loss")
    warm_steps = steps // 3
    anchor_log = math.log(r0_use)

    enc_fwds = enc_bwds = law_lag_evals = 0
    t0_w = time.perf_counter()
    t0_c = time.process_time()

    for step in range(1, steps + 1):
        fac = lr_cos(step, steps, warmup=30)
        opt.param_groups[0]["lr"] = 5e-4 * fac
        opt.param_groups[1]["lr"] = 3e-3 * fac
        mod.train()

        if p_im is not None:
            ib = torch.randint(n_b, (16,), generator=gen).numpy()
            ip = torch.randint(n_p, (16,), generator=gen).numpy()
            xb = torch.from_numpy(np.concatenate([b_im[ib], p_im[ip]], 0)[:, None]).float() / 255.0
            yb = torch.from_numpy(np.concatenate([b_c[ib], p_c[ip]], 0))
            mb = torch.cat([b_mt[ib], p_mt[ip]], 0)
        else:
            ib = torch.randint(n_b, (32,), generator=gen).numpy()
            xb = torch.from_numpy(b_im[ib, None]).float() / 255.0
            yb = torch.from_numpy(b_c[ib])
            mb = b_mt[ib]

        z, zbs, zba, fiber = mod.encode(xb)
        z_in = z[:, : mod.readout_in_dim] if head_kind.startswith("H0_Native") else zbs
        c_raw = mod.readout.forward_coord(z_in)
        a_raw = mod.readout.forward_phys_scale(z_in)
        a_safe = a_raw.clamp(min=0.5, max=120.0)
        enc_fwds += 32; enc_bwds += 32

        if (not uses_gn) or step <= warm_steps:
            loss = ((law_fn(a_safe, SC64) - yb) / sv).square().mean()
            loss = loss + 0.5 * torch.relu(0.5 - a_raw).square().mean()
            loss = loss + 0.05 * (a_safe[:16].log().mean() - anchor_log).square()
            law_lag_evals += 32 * 192
        else:
            with torch.no_grad():
                g_out = adaptive_multi_signal_gate(law_fn, a_safe, yb, SC64, tau_val=0.002, max_split_diff=0.08, min_curv=1e-4, steps=5)
                a_st = g_out["a_star"]
                w = g_out["accept"]
                curv = g_out["curv"]
                if w.sum() < 1:
                    w = torch.ones_like(w)
                shift = anchor_log - a_st[:16].log().mean()
                a_anc = (a_st.log() + shift).exp()
            law_lag_evals += 32 * 2240
            loss_f = ((law_fn(a_anc, SC64) - yb) / sv).square().mean()
            is_log_h = head_kind in ("H0_NativeLog", "H2_LogAffine", "H5_RetrainedTanh")
            pred_s = a_safe.log().squeeze(-1) if is_log_h else a_raw.squeeze(-1)
            tgt_s = a_st.log().squeeze(-1) if is_log_h else a_st.squeeze(-1)

            if mech in ("L2_SC_Answer", "L6_LogNative_HybridSC"):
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
            elif mech == "B17_3Loss":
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

        # Appearance retention branch
        loss = loss + 0.5 * (mod.marg_app(zba) - torch.cat([mb, fiber], dim=1)).square().mean()

        # Minimal Theorem 3 anti-collapse stabilizer (discovered by reproducing B1.8 CNN s102!):
        # Prevents runaway drift behind the dead clamp(-4.0, 5.5) cliff by anchoring UNCLAMPED q_raw
        # + soft barrier outside [2.0, 72.6] px (ZERO interior bias!) + mild variance floor!
        if stab:
            if head_kind.startswith("H0_Native"):
                q_raw = 0.5 * z[:, 0:1]
                z0_sd = torch.sqrt(z[:, 0].var(unbiased=False) + 1e-6)
                loss = loss + 0.5 * q_raw[:16].mean().square() + 2.0 * torch.relu(q_raw.abs() - 1.8).square().mean() + 0.25 * torch.relu(0.25 - z0_sd).square()
            else:
                # For general coordinates, anchor unclamped physical log-scale + mild barrier + variance floor
                q_err = a_safe.log() - anchor_log
                la_sd = torch.sqrt(a_safe.log().var(unbiased=False) + 1e-6)
                loss = loss + 0.25 * q_err[:16].mean().square() + 0.25 * torch.relu(0.15 - la_sd).square()

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(mod.parameters(), 1.0)
        opt.step()

    wall_s = time.perf_counter() - t0_w
    cpu_s = time.process_time() - t0_c
    proto = sha(B19_DIR / "protocol.md") if (B19_DIR / "protocol.md").exists() else "pre"
    aux_p = (sum(p.numel() for p in aux_lin_rel.parameters()) + sum(p.numel() for p in aux_corr.parameters())) if aux_lin_rel is not None else 0
    atomic_torch_save(dict(
        state=mod.state_dict(), mean=[mv], sd=[sv], r0_use=r0_use,
        pool_mode=pool_mode, arch=arch, seed=seed, head_kind=head_kind, coord=coord,
        init_mode=init_mode, mech=mech, stab=stab, steps=steps, aux_loss_params=aux_p,
        enc_fwds=enc_fwds, enc_bwds=enc_bwds, law_lag_evals=law_lag_evals,
        gflops=gflops_proxy(arch, True, enc_fwds, enc_bwds, law_lag_evals),
        seconds=wall_s, cpu_s=cpu_s, protocol=proto,
    ), dest)
    print(f"  [DirC] {dest.stem:66s} t={wall_s:.1f}s", flush=True)
    del mod, opt; gc.collect()
    return dict(job=dest.stem, arch=arch, seed=seed, steps=steps, seconds=wall_s, cpu_s=cpu_s, skipped=False)


def build_c_specs(main_steps: int = 280, cnn_cm: int = 400, vit_cm: int = 320) -> list[tuple]:
    """Build cleanly deduplicated job specs covering C1, C2, C3, C4 and strict B1.9 OOD distributions.
    ALL core confirmatory comparisons use 5 completely fresh seeds (201..205) on BOTH CNN & ViT;
    secondary ablations (C1 init sweep & L3/L4/CM sensitivity) are pre-registered at 3 fresh seeds (201..203).
    """
    specs = []
    # tuple: (suite, tag, pool_mode, arch, seed, head_kind, coord, init_mode, mech, stab, steps)
    for arch in ARCH:
        cm_s = cnn_cm if arch == "cnn" else vit_cm
        for seed in SEEDS5_B19:
            # --- C2: Native Zero-Head Stability across ALL 5 fresh seeds 201..205 ---
            specs.append(("c2_native_stab", "H0_NativeLog_Unstab", "primary_left", arch, seed, "H0_NativeLog", "identity", "matched_phys", "L1_DirectStruct", False, main_steps))
            specs.append(("c2_native_stab", "H0_NativeLog_Stabilized", "primary_left", arch, seed, "H0_NativeLog", "identity", "matched_phys", "L1_DirectStruct", True, main_steps))
            specs.append(("c2_native_stab", "H1_RawAffine_L1", "primary_left", arch, seed, "H1_RawAffine", "identity", "matched_phys", "L1_DirectStruct", False, main_steps))

            # --- C3: Strictly Head-Matched & Budget-Matched Minimal Mechanisms (ALL 5 fresh seeds on core!) ---
            specs.append(("c3_minimal", "L1_DirectStruct_H1", "primary_left", arch, seed, "H1_RawAffine", "identity", "matched_phys", "L1_DirectStruct", False, main_steps))
            specs.append(("c3_minimal", "L2_SC_Answer_H1", "primary_left", arch, seed, "H1_RawAffine", "identity", "matched_phys", "L2_SC_Answer", False, main_steps))
            specs.append(("c3_minimal", "L5_NativeLog_Stab_L1", "primary_left", arch, seed, "H0_NativeLog", "identity", "matched_phys", "L1_DirectStruct", True, main_steps))
            specs.append(("c3_minimal", "L6_LogNative_HybridSC", "primary_left", arch, seed, "H0_NativeLog", "identity", "matched_phys", "L6_LogNative_HybridSC", True, main_steps))
            specs.append(("c3_minimal", "B17_3Loss_MatchedH1", "primary_left", arch, seed, "H1_RawAffine", "identity", "matched_phys", "B17_3Loss", False, main_steps))
            specs.append(("c3_minimal", "B17_3Loss_H5Tanh", "primary_left", arch, seed, "H5_RetrainedTanh", "identity", "matched_phys", "B17_3Loss", False, main_steps))
            specs.append(("c3_minimal", "L1_DirectStruct_H5Tanh", "primary_left", arch, seed, "H5_RetrainedTanh", "identity", "matched_phys", "L1_DirectStruct", False, main_steps))
            if seed in SEEDS3_B19 or arch == "cnn":
                specs.append(("c3_minimal", "L3_SC_CurvWeight_H1", "primary_left", arch, seed, "H1_RawAffine", "identity", "matched_phys", "L3_SC_CurvWeight", False, main_steps))
                specs.append(("c3_minimal", "L4_RelCompat_H1", "primary_left", arch, seed, "H1_RawAffine", "identity", "matched_phys", "L4_RelCompat", False, main_steps))
                specs.append(("c3_minimal", "L1_DirectStruct_H1_CM", "primary_left", arch, seed, "H1_RawAffine", "identity", "matched_phys", "L1_DirectStruct", False, cm_s))

            # --- Strict Brand-New Disjoint Multi-Gap [8,11) U [16,19) Training (ALL 5 fresh seeds!) ---
            specs.append(("ood_multigap", "MultiGap_L1_H1", "multigap_train", arch, seed, "H1_RawAffine", "identity", "matched_phys", "L1_DirectStruct", False, main_steps))
            specs.append(("ood_multigap", "MultiGap_L6_LogNative_SC", "multigap_train", arch, seed, "H0_NativeLog", "identity", "matched_phys", "L6_LogNative_HybridSC", True, main_steps))

        # --- C1: Equivalent Coordinate Conditioning & Gradient-Matched Reparameterization (3 fresh seeds 201..203) ---
        coord_list = ("area", "inverse", "affine_shift", "piecewise") if arch == "cnn" else ("area", "inverse")
        for seed in SEEDS3_B19:
            for cname in coord_list:
                specs.append(("c1_coord_cond", f"Coord_{cname}_NaiveInit", "primary_left", arch, seed, "H1_RawAffine", cname, "naive", "L1_DirectStruct", False, main_steps))
                specs.append(("c1_coord_cond", f"Coord_{cname}_MatchedPhys", "primary_left", arch, seed, "H1_RawAffine", cname, "matched_phys", "L1_DirectStruct", True, main_steps))
                specs.append(("c1_coord_cond", f"Coord_{cname}_GradMatched", "primary_left", arch, seed, "H1_RawAffine", cname, "grad_matched", "L1_DirectStruct", True, main_steps))
                if cname in ("area", "inverse"):
                    specs.append(("c1_coord_cond", f"Coord_{cname}_DataDrivenUnlab", "primary_left", arch, seed, "H1_RawAffine", cname, "data_driven_unlab", "L1_DirectStruct", True, main_steps))
            specs.append(("c1_coord_cond", "Coord_log_GradMatched", "primary_left", arch, seed, "H2_LogAffine", "identity", "matched_phys", "L1_DirectStruct", True, main_steps))
    return specs


def evaluate_all_c(specs: list[tuple], fresh: bool = False) -> None:
    torch.set_num_threads(6)
    tr_imgs = np.load(B14_DIR / "pilot_train.npy")[:2048]
    tr_r = radii(OOD, "train")[:2048]
    va_imgs = np.load(B14_DIR / "pilot_val.npy")[:512]
    va_r = radii(OOD, "val")[:512]

    # Multigap calibration support strictly excludes [8,11) U [16,19)!
    keep_mg = ~(((tr_r >= 8.0) & (tr_r < 11.0)) | ((tr_r >= 16.0) & (tr_r < 19.0)))
    mg_cal_im = tr_imgs[keep_mg]
    mg_cal_r = tr_r[keep_mg]

    b14_mtr = b14_arr("mixtrain")
    b14_mte = b14_arr("mixed")
    b14_atr = b14_attr("mixtrain")
    b14_ate = b14_attr("mixed")

    tests = {t: load_b19_circle_test(t) for t in CORE_OOD_TESTS}
    ev_dir = B19_LOG / "c_eval_cache"
    ev_dir.mkdir(parents=True, exist_ok=True)

    stab_rows, mech_rows, ood_rows, probe_rows = [], [], [], []
    hier_store: dict[tuple, list[np.ndarray]] = {}

    for suite, tag, pmode, arch, seed, hkind, coord, imode, mech, stab, steps in specs:
        cpath = b19_native_ckpt(pmode, arch, seed, hkind, coord, imode, mech, stab, steps)
        ekey = f"{suite}_{arch}_{seed}_{tag}_{steps}"
        ej = ev_dir / f"{ekey}.json"
        ez = ev_dir / f"{ekey}.npz"
        if (not fresh) and ej.exists() and ez.exists():
            cd = json.loads(ej.read_text(encoding="utf-8"))
            if suite in ("c1_coord_cond", "c2_native_stab"): stab_rows.extend(cd["rows"])
            if suite == "c3_minimal": mech_rows.extend(cd["rows"])
            ood_rows.extend(cd["rows"])
            probe_rows.extend(cd["probes"])
            with np.load(ez) as zz:
                for tn in zz.files:
                    hier_store.setdefault((suite, arch, tag, tn), []).append(zz[tn])
            continue

        cp = load_cp(cpath)
        r0_use = float(cp.get("r0_use", 12.0))
        eff_init = "grad_matched" if imode == "data_driven_unlab" else imode
        mod = NativeRSLModelB19(
            arch, seed=seed, use_quotient=True, detrend_linear=True,
            head_kind=hkind, coord_name=coord, init_mode=eff_init,
            with_app_head=True, stabilize_native=stab, r0=r0_use,
        )
        mod.load_state_dict(cp["state"]); mod.eval()
        pb = mod.param_breakdown()

        cal_im = mg_cal_im if pmode == "multigap_train" else tr_imgs
        cal_r = mg_cal_r if pmode == "multigap_train" else tr_r
        z_tr, zs_tr, _, a_tr = forward_b19(mod, cal_im)
        z_va, zs_va, _, _ = forward_b19(mod, va_imgs)

        if suite == "ood_multigap":
            run_tests = ["b19_multigap_test", "b19_extrap_lo", "b19_extrap_hi", "fresh"]
        elif suite == "c3_minimal":
            run_tests = ["fresh", "gap_right", "b19_indep_render_gap", "b19_res96_down64_gap", "b19_extrap_lo", "b19_extrap_hi"]
        elif suite == "c2_native_stab":
            run_tests = ["fresh", "gap_right", "b19_indep_render_gap", "b19_res96_down64_gap"]
        else:
            run_tests = ["fresh", "gap_right"]

        loc_rows, loc_probes, loc_errs = [], [], {}
        # Multi-attribute effective rank & complete visual retention (C4 — fixes B1.8 single-attribute rank flaw!)
        do_ret = (suite == "c3_minimal" and tag in ("L1_DirectStruct_H1", "L5_NativeLog_Stab_L1", "L6_LogNative_HybridSC", "B17_3Loss_MatchedH1") and seed in SEEDS3_B19)
        multi_rank = float("nan")
        if do_ret:
            zm_tr, zsm_tr, _, am_tr = forward_b19(mod, b14_mtr)
            zm_te, zsm_te, _, am_te = forward_b19(mod, b14_mte)
            multi_rank = round(float(stats(zm_te)["rank"]), 2)
            struct_rank = round(float(stats(zsm_te)["rank"]), 2)
            app_rank = round(float(stats(zm_te[:, 64:])["rank"]), 2)
            # Multi-attribute joint recovery R^2 across ALL 5 attributes [r, x, y, fg, bg] simultaneously
            # Strictly standardize features & targets on mixtrain (fixes 65x z_struct vs z_app scale mismatch!)
            from sklearn.linear_model import Ridge as _Ridge
            from sklearn.preprocessing import StandardScaler as _StandardScaler
            sc_z = _StandardScaler().fit(zm_tr.astype(np.float64))
            zm_tr_s = sc_z.transform(zm_tr.astype(np.float64))
            zm_te_s = sc_z.transform(zm_te.astype(np.float64))
            std_rank = round(float(stats(zm_te_s)["rank"]), 2)
            Ytr_all = b14_atr[:, :5].astype(np.float64)
            Yte_all = b14_ate[:, :5].astype(np.float64)
            y_mu = Ytr_all.mean(axis=0, keepdims=True)
            y_sd = np.clip(Ytr_all.std(axis=0, keepdims=True), 1e-8, None)
            Ytr_s = (Ytr_all - y_mu) / y_sd
            Yte_s = (Yte_all - y_mu) / y_sd
            reg_j = _Ridge(alpha=1.0).fit(zm_tr_s, Ytr_s)
            pred_j = reg_j.predict(zm_te_s)
            joint_r2 = float(1.0 - np.sum((pred_j - Yte_s) ** 2) / max(np.sum((Yte_s - Yte_s.mean(0)) ** 2), 1e-8))
            loc_probes.append(dict(
                suite=suite, arch=arch, seed=seed, tag=tag, test="b14_mixed", probe_kind="joint_5attr_Ridge",
                space="full_z", attribute="joint_r_x_y_fg_bg", r2=round(joint_r2, 4),
                full_z_multi_rank=multi_rank, full_z_std_rank=std_rank, z_struct_rank=struct_rank, z_app_rank=app_rank,
            ))
            for sp_name, Xtr, Xte in [("full_z", zm_tr, zm_te), ("z_struct", zsm_tr, zsm_te), ("z_app", zm_tr[:, 64:], zm_te[:, 64:]), ("coordinate", am_tr, am_te)]:
                for pr in probes_rows(dict(suite=suite, arch=arch, seed=seed, tag=tag, space=sp_name), Xtr, Xte):
                    loc_probes.append(dict(
                        suite=suite, arch=arch, seed=seed, tag=tag, test="b14_mixed",
                        probe_kind=f"retention_{pr['probe']}", space=sp_name, attribute=pr["attribute"],
                        r2=round(float(pr["r2"]), 4), full_z_multi_rank=multi_rank, full_z_std_rank=std_rank,
                        z_struct_rank=struct_rank, z_app_rank=app_rank,
                    ))

        for tname in run_tests:
            z_te, zs_te, _, a_te = forward_b19(mod, tests[tname]["imgs"])
            ev = evaluate_b19_3tier(a_tr, cal_r, a_te, tests[tname], n_calib_gt_labels=len(cal_r))
            e_add = ev.pop("e_add_vec"); ev.pop("e_mul_vec", None)
            if tname in ("gap_right", "b19_multigap_test", "b19_indep_render_gap", "b19_res96_down64_gap"):
                loc_errs[tname] = e_add.astype(np.float32)
                hier_store.setdefault((suite, arch, tag, tname), []).append(e_add)
            loc_rows.append(dict(
                suite=suite, tag=tag, pool_mode=pmode, arch=arch, seed=seed,
                head=hkind, coord=coord, init_mode=imode, mech=mech, stabilized=stab,
                steps=steps, gt_train_labels=0, test=tname,
                gflops_proxy=float(cp["gflops"]), aux_loss_params=int(cp["aux_loss_params"]),
                train_wall_s=round(float(cp["seconds"]), 2), train_cpu_s=round(float(cp["cpu_s"]), 2),
                full_z_multi_rank=multi_rank, **pb, **ev,
            ))

        np.savez_compressed(ez, **loc_errs)
        tmp_j = ej.with_suffix(".tmp")
        tmp_j.write_text(json.dumps(dict(rows=loc_rows, probes=loc_probes)), encoding="utf-8")
        tmp_j.replace(ej)

        if suite in ("c1_coord_cond", "c2_native_stab"): stab_rows.extend(loc_rows)
        if suite == "c3_minimal": mech_rows.extend(loc_rows)
        ood_rows.extend(loc_rows)
        probe_rows.extend(loc_probes)
        del mod; gc.collect()

    df_st = save_csv(B19_RES / "native_stability.csv", stab_rows)
    df_mc = save_csv(B19_RES / "minimal_mechanism.csv", mech_rows)
    save_csv(B19_RES / "ood_generalization.csv", ood_rows)
    save_csv(B19_RES / "encoder_probe.csv", probe_rows)

    hier_out = {}
    for (suite, arch, tag, tname), errs in hier_store.items():
        if len(errs) >= 3:
            lo, hi = hierarchical_bootstrap_ci(errs, tests[tname]["quad_add"], n_boot=500, seed=19911)
            hier_out[f"{suite}|{arch}|{tag}|{tname}"] = [round(lo, 4), round(hi, 4)]
    save_json(B19_RES / "native_hier_ci.json", hier_out)

    print("\n=== DIRECTION C1/C2: NATIVE STABILITY & EQUIVALENT COORD INIT (gap_right) ===")
    s_gr = df_st[df_st.test == "gap_right"]
    print(s_gr.groupby(["suite", "arch", "tag"])[["add_transfer_rmse", "mul_transfer_rmse", "spearman", "collapse"]].mean().round(4).to_string())
    print("\n=== DIRECTION C3: HEAD-MATCHED MINIMAL MECHANISMS (gap_right, 5 fresh seeds) ===")
    m_gr = df_mc[df_mc.test == "gap_right"]
    print(m_gr.groupby(["arch", "tag"])[["add_transfer_rmse", "mul_transfer_rmse", "mrr_add", "mrr_mul", "extra_head_params", "train_wall_s"]].mean().round(4).to_string())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--main-steps", type=int, default=280)
    ap.add_argument("--cnn-cm", type=int, default=400)
    ap.add_argument("--vit-cm", type=int, default=320)
    ap.add_argument("--arch", choices=["all", "cnn", "vit"], default="all")
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--fresh", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    t0 = time.perf_counter()

    specs = build_c_specs(args.main_steps, args.cnn_cm, args.vit_cm)
    if not args.eval_only:
        pcache = B19PoolCache()
        uniq = []
        seen = set()
        for sp in specs:
            _, _, pmode, arch, seed, hkind, coord, imode, mech, stab, st = sp
            if args.arch != "all" and arch != args.arch:
                continue
            key = (pmode, arch, seed, hkind, coord, imode, mech, stab, st)
            if key not in seen:
                seen.add(key)
                uniq.append(key)
        print(f"=== [Dir C] Training {len(uniq)} unique B1.9 models (arch={args.arch}, 6 threads) ===", flush=True)
        res = [train_one_b19(pcache, *u, fresh=args.fresh) for u in uniq]
        save_json(B19_RES / f"native_train_{args.arch}_resources.json", dict(total_wall_s=round(time.perf_counter() - t0, 2), n_unique=len(res), runs=res))

    if args.arch == "all" or args.eval_only:
        evaluate_all_c(specs, fresh=args.fresh)
    print(f"[Dir C Complete] Total wall time: {(time.perf_counter()-t0)/60:.2f} min.", flush=True)


if __name__ == "__main__":
    main()
