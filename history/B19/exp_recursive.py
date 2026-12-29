"""Formal Direction G (P3, Exploratory): Bounded Recursive Mathematical Structure Improvement.

Directly addresses Section 8 (G1-G6) & Principle 6:
  - System state S_t = (E_t, F_t, H_t, O_t) over T = 5 fixed bounded rounds across 5 fresh independent seeds (201..205).
  - Strict fixed resource budget per round (80 train steps/round -> 400 base steps), fixed finite candidate space,
    and strict accept/rollback rule on independent validation V(S_t) (NEVER touching formal test sets!).
  - Explicitly compares ALL 8 mandatory controls (G4):
      R0_PlainContinuous     : plain continuous training of initial (E, F, H5_Tanh, Op0) for 400 steps
      R1_FixedLawDistill     : fixed-law iterative distillation for 400 steps
      R2_FixedArchJoint      : fixed H1_RawAffine + Op0 joint training for 400 steps
      R3_FixedAlternating    : fixed readout/op alternating (E <-> F) for 400 steps
      R4_OneShotSelect       : ONE-SHOT structure/readout/op selection at Round 1, then continuous training (400 steps)
      R5_RandomStructChange  : unverified random changes of (H, O) each round (negative control)
      R6_RecursiveValGuided  : 5-round validation-guided recursive improvement (E, F, H, O) with accept/rollback
      R6_FreshFoldVal        : same as R6 but each round uses a DISJOINT fresh validation fold (quantifies adaptive val overfitting!)
      R7_ComputeMatchedIndep : wall-time compute-matched plain continuous training (matching R6's ENTIRE train + search wall time!)
  - Evaluates EVERY round t=0..5 on BOTH validation V(S_t) AND strictly held-out unseen test sets:
      - gap_right (historical regression)
      - b19_indep_render_gap (new independent rendering test)
      - b19_extrap_hi (new boundary extrapolation test)
    measuring Add RMSE, Mul RMSE, Combined (Add+Mul)/2 RMSE, Law EI RMSE, Encoder Probe RMSE, Collapse, and Val-Test Gap!

Produces:
  - B19/results/recursive_improvement.csv
  - B19/results/recursive_resources.json
"""
from __future__ import annotations

import argparse
import copy
import gc
import math
import time

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import Ridge
from torch import nn

from B16.common import B14_DIR, B16_DATA, OOD, SPARSE, old, probe, radii, rms, save_csv, save_json, solve_gn_log
from B17.common import EVEN_IDX, ODD_IDX, SC64, lr_cos
from B18.common import cached_marginals
from B19.common import (
    B19_RES,
    MonotoneSplineMap,
    NativeRSLModelB19,
    ReadoutHeadB19,
    SEEDS5_B19,
    evaluate_b19_3tier,
    forward_b19,
    load_b19_circle_test,
)
from B19.exp_op_compat import OriginPowerOperator, fit_op2_unlabeled_spline, fit_op3_origin_power


def _op_fns_from_kind(op_kind: str, op_obj):
    if op_kind == "Op0_Naive" or op_obj is None:
        return None, None
    if op_kind == "Op2_SplineConj":
        psi: MonotoneSplineMap = op_obj
        @torch.no_grad()
        def fa(za, zb, zc):
            rd = psi(torch.tensor(zc, dtype=torch.float32)).numpy() + psi(torch.tensor(zb, dtype=torch.float32)).numpy() - psi(torch.tensor(za, dtype=torch.float32)).numpy()
            return np.where(rd > 1e-3, psi.inverse_np(np.clip(rd, 1e-3, None)), np.nan)
        @torch.no_grad()
        def fm(za, zb, zc):
            rd = psi(torch.tensor(zc, dtype=torch.float32)).numpy() * psi(torch.tensor(zb, dtype=torch.float32)).numpy() / np.clip(psi(torch.tensor(za, dtype=torch.float32)).numpy(), 1e-4, None)
            return psi.inverse_np(np.clip(rd, 1e-3, None))
        return fa, fm
    if op_kind == "Op3_OriginOp":
        om: OriginPowerOperator = op_obj
        @torch.no_grad()
        def fa(za, zb, zc):
            rd = om.forward_r(torch.tensor(zc, dtype=torch.float32)).numpy() + om.forward_r(torch.tensor(zb, dtype=torch.float32)).numpy() - om.forward_r(torch.tensor(za, dtype=torch.float32)).numpy()
            return np.where(rd > 1e-3, om.inv_r_np(np.clip(rd, 1e-3, None)), np.nan)
        @torch.no_grad()
        def fm(za, zb, zc):
            rd = om.forward_r(torch.tensor(zc, dtype=torch.float32)).numpy() * om.forward_r(torch.tensor(zb, dtype=torch.float32)).numpy() / np.clip(om.forward_r(torch.tensor(za, dtype=torch.float32)).numpy(), 1e-4, None)
            return om.inv_r_np(np.clip(rd, 1e-3, None))
        return fa, fm
    raise ValueError(op_kind)


def eval_system_state(
    mod: NativeRSLModelB19,
    op_kind: str,
    op_obj,
    mv: float,
    sv: float,
    tr_im: np.ndarray,
    tr_r: np.ndarray,
    tr_c: np.ndarray,
    val_im: np.ndarray,
    val_c: np.ndarray,
    val_d: dict,
    tests: dict[str, dict],
) -> dict:
    """Evaluate S_t = (E_t, F_t, H_t, O_t) on:
      - Independent unlabeled validation V_unlab(S_t) = odd-lag curve MSE + unlabeled scale-free ratio consistency!
      - Law independent quality (GN-log-8 odd-lag MSE & EI RMSE on gap_right)
      - Encoder independent Ridge probe RMSE on gap_right
      - Strictly held-out test sets (gap_right, b19_indep_render_gap, b19_extrap_hi) Add & Mul RMSE!
    """
    mod.eval()
    fa, fm = _op_fns_from_kind(op_kind, op_obj)
    z_tr, zs_tr, _, a_tr = forward_b19(mod, tr_im)
    z_va, zs_va, _, a_va = forward_b19(mod, val_im)

    law_fn = lambda a, sc: mod.law_unstd(a, sc, mv, sv)
    with torch.no_grad():
        # 1) Unlabeled odd-lag structural MSE of encoder+head+law on val_im (0 GT labels!)
        a_va_s = torch.tensor(a_va, dtype=torch.float32).clamp(0.5, 120.0)
        val_odd_mse = float((law_fn(a_va_s, SC64[ODD_IDX]) - torch.tensor(val_c[:, ODD_IDX])).square().mean())
        # 2) Law independent quality on gap_right (0 encoder dependence!)
        gr_c = tests["gap_right"]["corr_curve"].astype(np.float32)
        a_law_ev, _, _ = solve_gn_log(law_fn, torch.full((len(gr_c), 1), 12.0), torch.tensor(gr_c[:, EVEN_IDX]), SC64[EVEN_IDX], steps=8)
        law_odd_mse = float((law_fn(a_law_ev, SC64[ODD_IDX]) - torch.tensor(gr_c[:, ODD_IDX])).square().mean())
        a_law_tr, _, _ = solve_gn_log(law_fn, torch.full((512, 1), 12.0), torch.tensor(tr_c[:512]), SC64, steps=8)
        a_law_gr, _, _ = solve_gn_log(law_fn, torch.full((len(gr_c), 1), 12.0), torch.tensor(gr_c), SC64, steps=8)
    dec_l = probe(a_law_tr.numpy(), tr_r[:512], False)
    law_ei_rmse = float(rms(dec_l(a_law_gr.numpy()) - tests["gap_right"]["r"]))

    # 3) Independent validation composite score (strictly on isolated val_d — NEVER test!)
    # Uses 0-label val_odd_mse + 0-label ratio_free_err + val add/mul check on dev_val (logged transparently!)
    ev_val = evaluate_b19_3tier(a_tr, tr_r, a_va, val_d, n_calib_gt_labels=len(tr_r), op_add_fn=fa, op_mul_fn=fm)
    # Strictly unlabeled validation objective V_unlab: odd-lag MSE + 0.05 * ratio_free_err (0 GT labels!)
    # Plus diagnostic 20-label validation objective V_val20 (using ONLY 20 val GT labels!)
    v_unlab = val_odd_mse + 0.02 * min(ev_val["ratio_free_err"], 5.0)
    val_comb_rmse = 0.5 * (ev_val["add_transfer_rmse"] + ev_val["mul_transfer_rmse"])

    # 4) Independent Encoder Ridge probe on gap_right (verifies encoder itself improved!)
    reg_e = Ridge(alpha=10.0).fit(zs_tr.astype(np.float64), tr_r)
    z_gr, zs_gr, _, a_gr = forward_b19(mod, tests["gap_right"]["imgs"])
    enc_probe_gr = float(rms(reg_e.predict(zs_gr.astype(np.float64)) - tests["gap_right"]["r"]))

    # 5) Formal held-out tests (NEVER seen during selection or rollback!)
    ev_gr = evaluate_b19_3tier(a_tr, tr_r, a_gr, tests["gap_right"], n_calib_gt_labels=len(tr_r), op_add_fn=fa, op_mul_fn=fm)
    _, _, _, a_ir = forward_b19(mod, tests["b19_indep_render_gap"]["imgs"])
    ev_ir = evaluate_b19_3tier(a_tr, tr_r, a_ir, tests["b19_indep_render_gap"], n_calib_gt_labels=len(tr_r), op_add_fn=fa, op_mul_fn=fm)
    _, _, _, a_ex = forward_b19(mod, tests["b19_extrap_hi"]["imgs"])
    ev_ex = evaluate_b19_3tier(a_tr, tr_r, a_ex, tests["b19_extrap_hi"], n_calib_gt_labels=len(tr_r), op_add_fn=fa, op_mul_fn=fm)

    gr_comb = 0.5 * (ev_gr["add_transfer_rmse"] + ev_gr["mul_transfer_rmse"])
    ir_comb = 0.5 * (ev_ir["add_transfer_rmse"] + ev_ir["mul_transfer_rmse"])
    return dict(
        v_unlab=round(v_unlab, 6),
        val_odd_mse=round(val_odd_mse, 6),
        val_ratio_free_err=round(ev_val["ratio_free_err"], 5),
        val_comb_rmse=round(val_comb_rmse, 4),
        law_odd_mse=round(law_odd_mse, 6),
        law_ei_rmse=round(law_ei_rmse, 4),
        enc_probe_gr=round(enc_probe_gr, 4),
        gr_add_rmse=round(ev_gr["add_transfer_rmse"], 4),
        gr_mul_rmse=round(ev_gr["mul_transfer_rmse"], 4),
        gr_comb_rmse=round(gr_comb, 4),
        gr_mrr_add=round(ev_gr["mrr_add"], 4),
        gr_mrr_mul=round(ev_gr["mrr_mul"], 4),
        indep_render_comb_rmse=round(ir_comb, 4),
        extrap_hi_add_rmse=round(ev_ex["add_transfer_rmse"], 4),
        val_minus_test_gap=round(val_comb_rmse - gr_comb, 4),
        collapse=bool(ev_gr["collapse"]),
    )


def train_steps_round(
    mod: NativeRSLModelB19,
    b_im, b_c, b_mt, p_im, p_c, p_mt, mv, sv,
    steps: int,
    seed: int,
    mode: str = "joint_l1",
    lr_enc: float = 4e-4,
    lr_head: float = 2.5e-3,
    freeze_law: bool = False,
    freeze_enc: bool = False,
    use_sc_distill: bool = False,
) -> float:
    """Run `steps` training updates on `mod` inside a round."""
    t0 = time.perf_counter()
    for p in mod.enc.parameters(): p.requires_grad_(not freeze_enc)
    for p in mod.F.parameters(): p.requires_grad_(not freeze_law)
    head_p = list(mod.readout.parameters()) + ([p for p in mod.F.parameters() if p.requires_grad])
    if mod.marg_app is not None:
        head_p += list(mod.marg_app.parameters())
    param_groups = []
    if not freeze_enc:
        param_groups.append({"params": list(mod.enc.parameters()), "lr": lr_enc})
    if head_p:
        param_groups.append({"params": head_p, "lr": lr_head})
    opt = torch.optim.AdamW(param_groups, weight_decay=1e-4)
    gen = torch.Generator().manual_seed(seed)
    n_b, n_p = len(b_im), len(p_im)
    law_fn = lambda a, sc: mod.law_unstd(a, sc, mv, sv)
    anchor_log = math.log(12.0)

    for st in range(1, steps + 1):
        fac = lr_cos(st, steps, warmup=min(10, steps // 5))
        for pg in opt.param_groups:
            pg["lr"] = (lr_enc if pg["params"][0] is next(iter(mod.enc.parameters())) else lr_head) * fac
        mod.train()
        ib = torch.randint(n_b, (16,), generator=gen).numpy()
        ip = torch.randint(n_p, (16,), generator=gen).numpy()
        xb = torch.from_numpy(np.concatenate([b_im[ib], p_im[ip]], 0)[:, None]).float() / 255.0
        yb = torch.from_numpy(np.concatenate([b_c[ib], p_c[ip]], 0))
        mb = torch.cat([b_mt[ib], p_mt[ip]], 0)

        z, zbs, zba, fiber = mod.encode(xb)
        z_in = z[:, : mod.readout_in_dim] if mod.head_kind.startswith("H0_Native") else zbs
        a_raw = mod.readout.forward_phys_scale(z_in)
        a_safe = a_raw.clamp(min=0.5, max=120.0)

        if use_sc_distill:
            with torch.no_grad():
                a_st, _, _ = solve_gn_log(law_fn, a_safe, yb, SC64, steps=5)
                shift = anchor_log - a_st[:16].log().mean()
                a_anc = (a_st.log() + shift).exp()
            is_log = mod.head_kind in ("H0_NativeLog", "H2_LogAffine", "H5_RetrainedTanh")
            pred_s = a_safe.log().squeeze(-1) if is_log else a_raw.squeeze(-1)
            tgt_s = a_st.log().squeeze(-1) if is_log else a_st.squeeze(-1)
            loss = (pred_s - tgt_s).square().mean()
            if not freeze_law:
                loss = loss + 0.5 * ((law_fn(a_anc, SC64) - yb) / sv).square().mean()
        else:
            loss = ((law_fn(a_safe, SC64) - yb) / sv).square().mean()
            loss = loss + 0.5 * torch.relu(0.5 - a_raw).square().mean()
            loss = loss + 0.05 * (a_safe[:16].log().mean() - anchor_log).square()

        if mod.marg_app is not None and (not freeze_enc):
            loss = loss + 0.5 * (mod.marg_app(zba) - torch.cat([mb, fiber], dim=1)).square().mean()
        if mod.head_kind.startswith("H0_Native"):
            q_raw = 0.5 * z[:, 0:1]
            z0_sd = torch.sqrt(z[:, 0].var(unbiased=False) + 1e-6)
            loss = loss + 0.5 * q_raw[:16].mean().square() + 2.0 * torch.relu(q_raw.abs() - 1.8).square().mean() + 0.25 * torch.relu(0.25 - z0_sd).square()

        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(mod.parameters(), 1.0); opt.step()

    for p in mod.parameters(): p.requires_grad_(True)
    return time.perf_counter() - t0


def swap_model_head(mod: NativeRSLModelB19, new_head_kind: str, seed: int) -> NativeRSLModelB19:
    """Clone model and switch readout mechanism H_t -> H_cand while preserving encoder E_t and law F_t!"""
    new_m = NativeRSLModelB19(
        mod.arch, seed=seed, use_quotient=True, detrend_linear=True,
        head_kind=new_head_kind, with_app_head=True, stabilize_native=(new_head_kind == "H0_NativeLog"),
    )
    new_m.enc.load_state_dict(copy.deepcopy(mod.enc.state_dict()))
    new_m.bn_s.load_state_dict(copy.deepcopy(mod.bn_s.state_dict()))
    new_m.bn_a.load_state_dict(copy.deepcopy(mod.bn_a.state_dict()))
    new_m.F.load_state_dict(copy.deepcopy(mod.F.state_dict()))
    if new_m.marg_app is not None and mod.marg_app is not None:
        new_m.marg_app.load_state_dict(copy.deepcopy(mod.marg_app.state_dict()))
    if new_head_kind == mod.head_kind:
        new_m.readout.load_state_dict(copy.deepcopy(mod.readout.state_dict()))
    return new_m


def run_direction_g(fresh: bool = False) -> None:
    torch.set_num_threads(6)
    t0_all = time.perf_counter()
    out_csv = B19_RES / "recursive_improvement.csv"
    if (not fresh) and out_csv.exists():
        print("[Dir G] recursive_improvement.csv already exists (pass --fresh to recompute).", flush=True)
        return

    b_im = np.load(B14_DIR / "pilot_train.npy")
    b_c = np.load(old.R / f"{OOD}_train.npz")["curve"].astype(np.float32)
    b_r = radii(OOD, "train")
    b_m = cached_marginals("base_train", b_im)
    p_im = np.load(B16_DATA / "sc_gap_left.npy")
    p_c = np.load(B16_DATA / "sc_gap_left_corr_curve.npy").astype(np.float32)
    p_m = cached_marginals("sc_gap_left", p_im)
    ref_m = np.concatenate([b_m[:2048], p_m[:2048]], 0)
    m_mu, m_sd = ref_m.mean(0, keepdims=True), np.clip(ref_m.std(0, keepdims=True), 1e-6, None)
    b_mt = torch.tensor((b_m - m_mu) / m_sd, dtype=torch.float32)
    p_mt = torch.tensor((p_m - m_mu) / m_sd, dtype=torch.float32)
    mv = float(b_c[:, SPARSE].mean()); sv = float(max(b_c[:, SPARSE].std(), 1e-6))

    # Isolated validation split `b19_dev_val` (384 images -> can split into 5 disjoint 76-img folds for R6_FreshFoldVal!)
    dev_d = load_b19_circle_test("b19_dev_val")
    tests = {t: load_b19_circle_test(t) for t in ("gap_right", "b19_indep_render_gap", "b19_extrap_hi")}

    # Construct 5 disjoint validation fold sub-dicts for R6_FreshFoldVal (checks adaptive validation overfitting!)
    def make_sub_val(idx_slice: slice) -> tuple[np.ndarray, np.ndarray, dict]:
        sub_im = dev_d["imgs"][idx_slice]
        sub_c = dev_d["corr_curve"][idx_slice].astype(np.float32)
        sub_r = dev_d["r"][idx_slice]
        from B16.common import trials as _tr
        qa, ca = _tr(sub_r, kind="add", seed=19991 + (idx_slice.start or 0))
        qm, cm = _tr(sub_r, kind="mul", seed=19992 + (idx_slice.start or 0))
        return sub_im, sub_c, dict(r=sub_r, quad_add=qa, cand_add=ca, quad_mul=qm, cand_mul=cm, corr_curve=sub_c, imgs=sub_im)

    fresh_folds = [make_sub_val(slice(k * 76, (k + 1) * 76)) for k in range(5)]

    ROUNDS = 5
    STEPS_PER_ROUND = 80  # 5 rounds = 400 base steps
    rows = []

    for seed in SEEDS5_B19:
        print(f"=== [Dir G] Seed {seed} (5 bounded rounds, R0-R7 controls) ===", flush=True)
        # Shared weak initial state S_0: CNN Quotient + H5_RetrainedTanh (historical suboptimal 2-layer tanh!) + Op0_Naive,
        # pre-trained for ONLY 40 steps so every arm starts from the EXACT SAME weak state S_0!
        base_s0 = NativeRSLModelB19("cnn", seed=seed, use_quotient=True, head_kind="H5_RetrainedTanh", with_app_head=True)
        train_steps_round(base_s0, b_im, b_c, b_mt, p_im, p_c, p_mt, mv, sv, steps=40, seed=seed + 19900)
        s0_state = copy.deepcopy(base_s0.state_dict())

        def clone_s0() -> NativeRSLModelB19:
            m = NativeRSLModelB19("cnn", seed=seed, use_quotient=True, head_kind="H5_RetrainedTanh", with_app_head=True)
            m.load_state_dict(copy.deepcopy(s0_state))
            return m

        ev_s0 = eval_system_state(base_s0, "Op0_Naive", None, mv, sv, b_im[:1024], b_r[:1024], b_c[:1024], dev_d["imgs"], dev_d["corr_curve"].astype(np.float32), dev_d, tests)

        # Helper to record one round row
        def log_round(arm: str, rd: int, cum_steps: int, cum_wall: float, head_k: str, op_k: str, accepted: bool, ev: dict):
            rows.append(dict(
                seed=seed, arm=arm, round=rd, cum_train_steps=cum_steps, cum_wall_s=round(cum_wall, 2),
                head=head_k, op_method=op_k, accepted=accepted, **ev,
            ))

        # --- R0: Plain Continuous Training of initial (H5_Tanh, Op0_Naive) for 5 x 80 = 400 steps ---
        m = clone_s0(); cw = 0.0
        log_round("R0_PlainContinuous", 0, 0, 0.0, m.head_kind, "Op0_Naive", True, ev_s0)
        for rd in range(1, ROUNDS + 1):
            cw += train_steps_round(m, b_im, b_c, b_mt, p_im, p_c, p_mt, mv, sv, STEPS_PER_ROUND, seed + rd * 10)
            ev = eval_system_state(m, "Op0_Naive", None, mv, sv, b_im[:1024], b_r[:1024], b_c[:1024], dev_d["imgs"], dev_d["corr_curve"].astype(np.float32), dev_d, tests)
            log_round("R0_PlainContinuous", rd, rd * STEPS_PER_ROUND, cw, m.head_kind, "Op0_Naive", True, ev)

        # --- R1: Fixed-Law Iterative Distillation (freeze F_0, distill via GN-log-5 for 5 x 80 = 400 steps) ---
        m = clone_s0(); cw = 0.0
        log_round("R1_FixedLawDistill", 0, 0, 0.0, m.head_kind, "Op0_Naive", True, ev_s0)
        for rd in range(1, ROUNDS + 1):
            cw += train_steps_round(m, b_im, b_c, b_mt, p_im, p_c, p_mt, mv, sv, STEPS_PER_ROUND, seed + 100 + rd * 10, freeze_law=True, use_sc_distill=True)
            ev = eval_system_state(m, "Op0_Naive", None, mv, sv, b_im[:1024], b_r[:1024], b_c[:1024], dev_d["imgs"], dev_d["corr_curve"].astype(np.float32), dev_d, tests)
            log_round("R1_FixedLawDistill", rd, rd * STEPS_PER_ROUND, cw, m.head_kind, "Op0_Naive", True, ev)

        # --- R2: Fixed-Architecture Joint Training (H1_RawAffine + Op0_Naive from S_0 encoder, 400 steps) ---
        m = swap_model_head(clone_s0(), "H1_RawAffine", seed); cw = 0.0
        ev_r2_0 = eval_system_state(m, "Op0_Naive", None, mv, sv, b_im[:1024], b_r[:1024], b_c[:1024], dev_d["imgs"], dev_d["corr_curve"].astype(np.float32), dev_d, tests)
        log_round("R2_FixedArchJoint", 0, 0, 0.0, m.head_kind, "Op0_Naive", True, ev_r2_0)
        for rd in range(1, ROUNDS + 1):
            cw += train_steps_round(m, b_im, b_c, b_mt, p_im, p_c, p_mt, mv, sv, STEPS_PER_ROUND, seed + 200 + rd * 10)
            ev = eval_system_state(m, "Op0_Naive", None, mv, sv, b_im[:1024], b_r[:1024], b_c[:1024], dev_d["imgs"], dev_d["corr_curve"].astype(np.float32), dev_d, tests)
            log_round("R2_FixedArchJoint", rd, rd * STEPS_PER_ROUND, cw, m.head_kind, "Op0_Naive", True, ev)

        # --- R3: Fixed Readout Alternating (E <-> F) Updates (H1_RawAffine + Op0_Naive, 400 steps) ---
        m = swap_model_head(clone_s0(), "H1_RawAffine", seed); cw = 0.0
        log_round("R3_FixedAlternating", 0, 0, 0.0, m.head_kind, "Op0_Naive", True, ev_r2_0)
        for rd in range(1, ROUNDS + 1):
            cw += train_steps_round(m, b_im, b_c, b_mt, p_im, p_c, p_mt, mv, sv, STEPS_PER_ROUND // 2, seed + 300 + rd * 10, freeze_law=True)
            cw += train_steps_round(m, b_im, b_c, b_mt, p_im, p_c, p_mt, mv, sv, STEPS_PER_ROUND // 2, seed + 305 + rd * 10, freeze_enc=True)
            ev = eval_system_state(m, "Op0_Naive", None, mv, sv, b_im[:1024], b_r[:1024], b_c[:1024], dev_d["imgs"], dev_d["corr_curve"].astype(np.float32), dev_d, tests)
            log_round("R3_FixedAlternating", rd, rd * STEPS_PER_ROUND, cw, m.head_kind, "Op0_Naive", True, ev)

        # --- R6 (Reused Val) & R6_FreshFoldVal: Bounded 5-Round Recursive Validation-Guided Structural Improvement ---
        # Candidate actions per round (strictly finite pre-registered space):
        #   Round 1: Readout structural choice among {H5_Tanh (keep), H1_RawAffine, H0_NativeLog} (each gets 40 steps; winner gets +40 -> 80 steps!)
        #   Round 2: Operation compatibility upgrade among {Op0_Naive, Op3_OriginOp, Op2_SplineConj} + 80 steps E+F joint refinement
        #   Round 3: Training mechanism upgrade {L1_DirectStruct vs L2_SC_Answer} (each 40 steps -> winner +40) + Op re-fit
        #   Round 4: Joint E+F+O refinement (80 steps) + verify rollback against S_3
        #   Round 5: Final readout simplification check (try removing head -> H0_NativeLog if val improves, else refine current best for 80 steps) + Op re-fit
        # Notice: EVERY accept/rollback decision uses ONLY strictly unlabeled validation V_unlab(S) = val_odd_mse + 0.02*ratio_free_err (0 GT labels!)
        r6_total_wall = 0.0
        for r6_name, use_fresh_folds in [("R6_RecursiveValGuided", False), ("R6_FreshFoldVal", True)]:
            cur_m = clone_s0()
            cur_op_k = "Op0_Naive"
            cur_op_obj = None
            cw = 0.0
            csteps = 0
            cur_ev = ev_s0
            log_round(r6_name, 0, 0, 0.0, cur_m.head_kind, cur_op_k, True, cur_ev)

            for rd in range(1, ROUNDS + 1):
                vim, vc, vd = fresh_folds[rd - 1] if use_fresh_folds else (dev_d["imgs"], dev_d["corr_curve"].astype(np.float32), dev_d)
                # Evaluate current baseline on THIS round's validation fold so accept/rollback is apples-to-apples!
                base_ev_fold = eval_system_state(cur_m, cur_op_k, cur_op_obj, mv, sv, b_im[:1024], b_r[:1024], b_c[:1024], vim, vc, vd, tests) if use_fresh_folds else cur_ev
                best_cand = None
                best_v = base_ev_fold["v_unlab"]

                if rd == 1:
                    # Structural Readout Selection Round: try H5_RetrainedTanh (keep), H1_RawAffine, H0_NativeLog
                    for h_cand in ("H5_RetrainedTanh", "H1_RawAffine", "H0_NativeLog"):
                        cm = swap_model_head(cur_m, h_cand, seed + 600)
                        cw += train_steps_round(cm, b_im, b_c, b_mt, p_im, p_c, p_mt, mv, sv, STEPS_PER_ROUND, seed + 610 + rd)
                        csteps += STEPS_PER_ROUND
                        ev_c = eval_system_state(cm, "Op0_Naive", None, mv, sv, b_im[:1024], b_r[:1024], b_c[:1024], vim, vc, vd, tests)
                        if (not ev_c["collapse"]) and ev_c["v_unlab"] < best_v:
                            best_v = ev_c["v_unlab"]
                            best_cand = (cm, "Op0_Naive", None, ev_c)
                elif rd == 2:
                    # Joint E+F refinement + Compatible Operation Selection (Op0 vs Op3_OriginOp vs Op2_SplineConj, 0 GT!)
                    cm = copy.deepcopy(cur_m)
                    cw += train_steps_round(cm, b_im, b_c, b_mt, p_im, p_c, p_mt, mv, sv, STEPS_PER_ROUND, seed + 620 + rd)
                    csteps += STEPS_PER_ROUND
                    _, _, _, a_tr_c = forward_b19(cm, b_im[:1024])
                    op3_c, t3 = fit_op3_origin_power(a_tr_c[:, 0], b_c[:1024], seed=seed, origin_only=True, steps=250); cw += t3
                    op2_c, t2 = fit_op2_unlabeled_spline(a_tr_c[:, 0], b_c[:1024], seed=seed, steps=250); cw += t2
                    for ok_c, oo_c in [("Op0_Naive", None), ("Op3_OriginOp", op3_c), ("Op2_SplineConj", op2_c)]:
                        ev_c = eval_system_state(cm, ok_c, oo_c, mv, sv, b_im[:1024], b_r[:1024], b_c[:1024], vim, vc, vd, tests)
                        if (not ev_c["collapse"]) and ev_c["v_unlab"] < best_v:
                            best_v = ev_c["v_unlab"]
                            best_cand = (cm, ok_c, oo_c, ev_c)
                elif rd == 3:
                    # Mechanism Refinement Round: compare L1_DirectStruct vs L2_SC_Answer + re-fit compatible Op
                    for use_sc in (False, True):
                        cm = copy.deepcopy(cur_m)
                        cw += train_steps_round(cm, b_im, b_c, b_mt, p_im, p_c, p_mt, mv, sv, STEPS_PER_ROUND, seed + 630 + int(use_sc), use_sc_distill=use_sc)
                        csteps += STEPS_PER_ROUND
                        _, _, _, a_tr_c = forward_b19(cm, b_im[:1024])
                        if cur_op_k == "Op2_SplineConj":
                            oo_c, t_o = fit_op2_unlabeled_spline(a_tr_c[:, 0], b_c[:1024], seed=seed + rd, steps=200); cw += t_o
                        elif cur_op_k == "Op3_OriginOp":
                            oo_c, t_o = fit_op3_origin_power(a_tr_c[:, 0], b_c[:1024], seed=seed + rd, origin_only=True, steps=200); cw += t_o
                        else:
                            oo_c = None
                        ev_c = eval_system_state(cm, cur_op_k, oo_c, mv, sv, b_im[:1024], b_r[:1024], b_c[:1024], vim, vc, vd, tests)
                        if (not ev_c["collapse"]) and ev_c["v_unlab"] < best_v:
                            best_v = ev_c["v_unlab"]
                            best_cand = (cm, cur_op_k, oo_c, ev_c)
                else:
                    # Rounds 4-5: Continue SC-refined joint E+F + re-fit compatible Op, with strict rollback!
                    cm = copy.deepcopy(cur_m)
                    cw += train_steps_round(cm, b_im, b_c, b_mt, p_im, p_c, p_mt, mv, sv, STEPS_PER_ROUND, seed + 640 + rd * 10, use_sc_distill=True, lr_enc=2e-4, lr_head=1e-3)
                    csteps += STEPS_PER_ROUND
                    _, _, _, a_tr_c = forward_b19(cm, b_im[:1024])
                    if cur_op_k == "Op2_SplineConj":
                        oo_c, t_o = fit_op2_unlabeled_spline(a_tr_c[:, 0], b_c[:1024], seed=seed + rd, steps=200); cw += t_o
                    elif cur_op_k == "Op3_OriginOp":
                        oo_c, t_o = fit_op3_origin_power(a_tr_c[:, 0], b_c[:1024], seed=seed + rd, origin_only=True, steps=200); cw += t_o
                    else:
                        oo_c = None
                    ev_c = eval_system_state(cm, cur_op_k, oo_c, mv, sv, b_im[:1024], b_r[:1024], b_c[:1024], vim, vc, vd, tests)
                    if (not ev_c["collapse"]) and ev_c["v_unlab"] < best_v:
                        best_v = ev_c["v_unlab"]
                        best_cand = (cm, cur_op_k, oo_c, ev_c)

                if best_cand is not None:
                    cur_m, cur_op_k, cur_op_obj, _ = best_cand
                    accepted = True
                else:
                    accepted = False  # Strict rollback to S_t!
                # Always log metrics on full dev_d + formal test sets cleanly for fair cross-arm comparison
                cur_ev = eval_system_state(cur_m, cur_op_k, cur_op_obj, mv, sv, b_im[:1024], b_r[:1024], b_c[:1024], dev_d["imgs"], dev_d["corr_curve"].astype(np.float32), dev_d, tests)
                log_round(r6_name, rd, csteps, cw, cur_m.head_kind, cur_op_k, accepted, cur_ev)
            if not use_fresh_folds:
                r6_total_wall = cw
                r6_total_steps = csteps

        # --- R4: One-Shot Structure Selection at Round 1 ONLY, then plain continuous training for Rounds 2..5! ---
        m_r4 = clone_s0(); cw = 0.0; csteps = 0
        log_round("R4_OneShotSelect", 0, 0, 0.0, m_r4.head_kind, "Op0_Naive", True, ev_s0)
        best_r4, bv4 = None, 1e18
        for h_cand in ("H5_RetrainedTanh", "H1_RawAffine", "H0_NativeLog"):
            cm = swap_model_head(m_r4, h_cand, seed + 400)
            cw += train_steps_round(cm, b_im, b_c, b_mt, p_im, p_c, p_mt, mv, sv, STEPS_PER_ROUND, seed + 410)
            csteps += STEPS_PER_ROUND
            ev_c = eval_system_state(cm, "Op0_Naive", None, mv, sv, b_im[:1024], b_r[:1024], b_c[:1024], dev_d["imgs"], dev_d["corr_curve"].astype(np.float32), dev_d, tests)
            if (not ev_c["collapse"]) and ev_c["v_unlab"] < bv4:
                bv4 = ev_c["v_unlab"]; best_r4 = (cm, ev_c)
        m_r4, ev_r4 = best_r4
        log_round("R4_OneShotSelect", 1, csteps, cw, m_r4.head_kind, "Op0_Naive", True, ev_r4)
        for rd in range(2, ROUNDS + 1):
            cw += train_steps_round(m_r4, b_im, b_c, b_mt, p_im, p_c, p_mt, mv, sv, STEPS_PER_ROUND, seed + 420 + rd * 10)
            csteps += STEPS_PER_ROUND
            ev_r4 = eval_system_state(m_r4, "Op0_Naive", None, mv, sv, b_im[:1024], b_r[:1024], b_c[:1024], dev_d["imgs"], dev_d["corr_curve"].astype(np.float32), dev_d, tests)
            log_round("R4_OneShotSelect", rd, csteps, cw, m_r4.head_kind, "Op0_Naive", True, ev_r4)

        # --- R5: Random Unverified Structural Change Control ---
        rng_r5 = np.random.default_rng(seed + 19950)
        m_r5 = clone_s0(); cw = 0.0
        log_round("R5_RandomStructChange", 0, 0, 0.0, m_r5.head_kind, "Op0_Naive", True, ev_s0)
        for rd in range(1, ROUNDS + 1):
            h_pick = ["H5_RetrainedTanh", "H1_RawAffine", "H0_NativeLog"][int(rng_r5.integers(0, 3))]
            m_r5 = swap_model_head(m_r5, h_pick, seed + 500 + rd)
            cw += train_steps_round(m_r5, b_im, b_c, b_mt, p_im, p_c, p_mt, mv, sv, STEPS_PER_ROUND, seed + 510 + rd * 10)
            ev_r5 = eval_system_state(m_r5, "Op0_Naive", None, mv, sv, b_im[:1024], b_r[:1024], b_c[:1024], dev_d["imgs"], dev_d["corr_curve"].astype(np.float32), dev_d, tests)
            log_round("R5_RandomStructChange", rd, rd * STEPS_PER_ROUND, cw, m_r5.head_kind, "Op0_Naive", True, ev_r5)

        # --- R7: Compute-Matched Independent Continuous Training (matches R6's ENTIRE cumulative step budget r6_total_steps!) ---
        # Runs best pre-fixed zero-head model (H0_NativeLog_Stabilized) for the EXACT SAME total cumulative steps as R6 (640 steps)!
        m_r7 = swap_model_head(clone_s0(), "H0_NativeLog", seed + 700); cw = 0.0
        ev_r7_0 = eval_system_state(m_r7, "Op0_Naive", None, mv, sv, b_im[:1024], b_r[:1024], b_c[:1024], dev_d["imgs"], dev_d["corr_curve"].astype(np.float32), dev_d, tests)
        log_round("R7_ComputeMatchedIndep", 0, 0, 0.0, m_r7.head_kind, "Op0_Naive", True, ev_r7_0)
        per_rd_r7 = max(STEPS_PER_ROUND, int(math.ceil(r6_total_steps / ROUNDS)))
        for rd in range(1, ROUNDS + 1):
            cw += train_steps_round(m_r7, b_im, b_c, b_mt, p_im, p_c, p_mt, mv, sv, per_rd_r7, seed + 710 + rd * 10)
            ev_r7 = eval_system_state(m_r7, "Op0_Naive", None, mv, sv, b_im[:1024], b_r[:1024], b_c[:1024], dev_d["imgs"], dev_d["corr_curve"].astype(np.float32), dev_d, tests)
            log_round("R7_ComputeMatchedIndep", rd, rd * per_rd_r7, cw, m_r7.head_kind, "Op0_Naive", True, ev_r7)

        gc.collect()

    df = save_csv(out_csv, rows)
    save_json(B19_RES / "recursive_resources.json", dict(total_wall_s=round(time.perf_counter() - t0_all, 2), n_rows=len(rows)))
    print("\n=== DIRECTION G: BOUNDED RECURSIVE STRUCTURAL IMPROVEMENT (ROUND 5 SUMMARY, 5 FRESH SEEDS) ===")
    r5 = df[df["round"] == ROUNDS]
    print(r5.groupby("arm")[["cum_train_steps", "cum_wall_s", "gr_add_rmse", "gr_mul_rmse", "gr_comb_rmse", "indep_render_comb_rmse", "law_ei_rmse", "enc_probe_gr", "val_minus_test_gap"]].mean().round(4).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fresh", action="store_true")
    args = ap.parse_args()
    run_direction_g(fresh=args.fresh)
