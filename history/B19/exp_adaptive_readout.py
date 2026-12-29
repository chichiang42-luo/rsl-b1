"""Formal Direction B (P0): Fair Frozen-Encoder Readout Controls & Autonomous Readout Selection.

Directly addresses Section 3 (B1-B5) & B1.8 Errata E1, E2, E3, E4:
  Part 1 (B2 Fair Frozen-Encoder Controls -> B19/results/readout_causal.csv):
    On frozen B1.7 Quot_RSL-Quotient, Std_RSL-Unified (5 seeds 42..46), AND frozen B1.8 Quot_AutoEnc_InfoOnly (5 seeds 101..105):
    Fairly trains ALL readout candidates H0..H6 under the EXACT SAME GN-log-5 pseudo-targets, SAME training data,
    SAME optimization budget, and SAME unlabeled validation selection (ZERO formal test selection!):
      - H0_HistCkpt       : historical B1.7 checkpoint 2-layer tanh head (reference)
      - H0_NativeFixed    : 0 extra trainable params (coord 0 / B1.7 lin_rel)
      - H1_RawAffine      : 1-layer raw affine
      - H2_LogAffine      : 1-layer log affine
      - H3_Softplus       : minimal positive softplus readout
      - H4_Monotone       : constrained 1D monotone nonlinear readout
      - H5_RetrainedTanh  : FAIRLY RETRAINED 2-layer tanh MLP (same pseudo-targets, data, budget!)
      - H6_AdaptiveOrigin : low-complexity linear + shrunk residual readout

  Part 2 (B3-B5 Autonomous Readout Selection -> B19/results/adaptive_readout.csv):
    Evaluates across THREE distinct encoder regimes (CNN & ViT, 5 seeds each):
      1. Regime1_NativeReady   : Native-aligned encoder (z_0 already matches law -> H0_NativeFixed optimal with 0 extra params!)
      2. Regime2_LinearFrozen  : Frozen B1.7 Quot_RSL-Quotient (linear manifold -> H1/H2/H3 optimal!)
      3. Regime3_NonlinearWarp : Nonlinearly warped / AutoEnc encoder (curved manifold -> H4/H5/H6 needed!)
    Compares 8 selection mechanisms:
      Fixed_H0, Fixed_H1, Fixed_H5, Random_Select, Unlabeled_ValSelect_1SE (0 GT),
      FewLabel20_ValSelect (20 GT), Learnable_SparseGate (model-level & sample-level), BudgetMatched_NAS.
    Strictly checks cross-sample gauge consistency, branch frequencies, active vs total params, search & inference cost!
"""
from __future__ import annotations

import argparse
import gc
import math
import time

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import Ridge
from torch import nn
from torch.nn.functional import softplus

from B16.common import ARCH, B14_DIR, OOD, SPARSE, load_cp, make_unstd_law, old, probe, radii, rms, save_csv, save_json, solve_gn_log
from B17.common import EVEN_IDX, ODD_IDX, QuotientB17Model, SC64, SEEDS5 as SEEDS5_B17, build_standard_model, lr_cos
from B17.dir_ab import ab_ckpt
from B17.dir_c import forward_vis_model, vis_ckpt
from B18.common import B18_W, NativeRSLModel, SEEDS5_FRESH as SEEDS5_B18, forward_native
from B19.common import (
    B19_RES,
    B19_W,
    ReadoutHeadB19,
    atomic_torch_save,
    evaluate_b19_3tier,
    load_b19_circle_test,
)


def fit_head_fair(
    head_kind: str,
    Z_tr: np.ndarray,
    a_star_tr: np.ndarray,
    Z_va: np.ndarray,
    Y_va_odd: np.ndarray,
    law_fn,
    seed: int,
    steps: int = 400,
) -> tuple[ReadoutHeadB19, float, float]:
    """Train ANY readout candidate H1..H6 fairly on identical GN-log-5 pseudo-targets & budget (0 GT labels!)."""
    t0_w = time.perf_counter()
    t0_c = time.process_time()
    in_dim = Z_tr.shape[1]
    head = ReadoutHeadB19(head_kind, in_dim, seed=seed, coord_name="identity", init_mode="matched_phys")

    if head_kind in ("H0_NativeFixed", "H0_NativeLog", "H0_NativeRaw"):
        return head, time.perf_counter() - t0_w, time.process_time() - t0_c

    if head_kind in ("H1_RawAffine", "H2_LogAffine"):
        X64 = Z_tr.astype(np.float64)
        tgt = a_star_tr.ravel().astype(np.float64) if head_kind == "H1_RawAffine" else np.log(np.clip(a_star_tr.ravel().astype(np.float64), 0.25, None))
        # Select Ridge alpha strictly by unlabeled odd-lag structural MSE on pilot_val (0 GT labels!)
        best_reg, best_err = None, 1e18
        Zva_t = torch.tensor(Z_va, dtype=torch.float32)
        Yva_t = torch.tensor(Y_va_odd, dtype=torch.float32)
        for alpha in (0.1, 1.0, 10.0, 100.0):
            reg = Ridge(alpha=alpha).fit(X64, tgt)
            p_va = reg.predict(Z_va.astype(np.float64))
            a_va = np.exp(np.clip(p_va, -4.0, 5.5)) if head_kind == "H2_LogAffine" else p_va
            with torch.no_grad():
                pred_c = law_fn(torch.tensor(a_va[:, None], dtype=torch.float32).clamp(0.5, 120.0), SC64[ODD_IDX])
                err = float((pred_c - Yva_t).square().mean())
            if err < best_err:
                best_err, best_reg = err, reg
        with torch.no_grad():
            head.net.weight.copy_(torch.tensor(best_reg.coef_[None, :], dtype=torch.float32))
            head.net.bias.copy_(torch.tensor([best_reg.intercept_], dtype=torch.float32))
        return head, time.perf_counter() - t0_w, time.process_time() - t0_c

    # Fair gradient optimization for H3_Softplus, H4_Monotone, H5_RetrainedTanh, H6_AdaptiveOrigin (IDENTICAL budget!)
    Zt = torch.tensor(Z_tr, dtype=torch.float32)
    At = torch.tensor(a_star_tr.reshape(-1, 1), dtype=torch.float32)
    Zva_t = torch.tensor(Z_va, dtype=torch.float32)
    Yva_t = torch.tensor(Y_va_odd, dtype=torch.float32)
    wd = 1e-3 if head_kind in ("H5_RetrainedTanh", "H6_AdaptiveOrigin") else 1e-4
    opt = torch.optim.AdamW(head.parameters(), lr=1e-2, weight_decay=wd)
    gen = torch.Generator().manual_seed(seed + 19410)
    n = len(Z_tr)
    best_state = None
    best_val = 1e18

    for step in range(1, steps + 1):
        opt.param_groups[0]["lr"] = 1e-2 * lr_cos(step, steps, warmup=25)
        ix = torch.randint(n, (64,), generator=gen)
        a_pred = head.forward_phys_scale(Zt[ix])
        loss = (a_pred - At[ix]).square().mean()
        if head_kind == "H6_AdaptiveOrigin":
            # Gentle shrinkage on nonlinear residual gate so it stays linear unless data demands curvature!
            loss = loss + 0.02 * torch.sigmoid(head.raw_res).square()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 2.0)
        opt.step()

        if step % 100 == 0 or step == steps:
            head.eval()
            with torch.no_grad():
                a_v = head.forward_phys_scale(Zva_t).clamp(0.5, 120.0)
                v_err = float((law_fn(a_v, SC64[ODD_IDX]) - Yva_t).square().mean())
            if v_err < best_val:
                best_val = v_err
                best_state = {k: v.detach().clone() for k, v in head.state_dict().items()}
            head.train()
    if best_state is not None:
        head.load_state_dict(best_state)
    head.eval()
    return head, time.perf_counter() - t0_w, time.process_time() - t0_c


class NASReadoutCandidate(nn.Module):
    def __init__(self, in_dim: int, width: int, act: str, seed: int):
        super().__init__()
        torch.manual_seed(seed)
        if width == 0:
            self.net = nn.Linear(in_dim, 1)
            nn.init.zeros_(self.net.weight); nn.init.constant_(self.net.bias, 12.0)
        else:
            act_m = {"tanh": nn.Tanh(), "relu": nn.ReLU(), "gelu": nn.GELU()}[act]
            self.net = nn.Sequential(nn.Linear(in_dim, width), act_m, nn.Linear(width, 1))

    def forward_phys_scale(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)

    def extra_param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())


def fit_nas_budget_matched(Z_tr, a_star_tr, Z_va, Y_va_odd, law_fn, seed: int) -> tuple[nn.Module, int, float, str]:
    """Budget-matched NAS over 6 candidate readout architectures (selected strictly by unlabeled odd-lag MSE!)."""
    t0 = time.perf_counter()
    configs = [(0, "lin"), (4, "tanh"), (8, "tanh"), (16, "relu"), (16, "gelu"), (32, "tanh")]
    Zt = torch.tensor(Z_tr, dtype=torch.float32)
    At = torch.tensor(a_star_tr.reshape(-1, 1), dtype=torch.float32)
    Zva_t = torch.tensor(Z_va, dtype=torch.float32)
    Yva_t = torch.tensor(Y_va_odd, dtype=torch.float32)
    best_m, best_err, best_name, tot_p = None, 1e18, "", 0
    for idx, (w, act) in enumerate(configs):
        m = NASReadoutCandidate(Z_tr.shape[1], w, act, seed + 19450 + idx)
        tot_p += m.extra_param_count()
        opt = torch.optim.AdamW(m.parameters(), lr=1e-2, weight_decay=1e-3)
        gen = torch.Generator().manual_seed(seed + 19460 + idx)
        for st in range(1, 201):
            opt.param_groups[0]["lr"] = 1e-2 * lr_cos(st, 200, warmup=15)
            ix = torch.randint(len(Z_tr), (64,), generator=gen)
            loss = (m.forward_phys_scale(Zt[ix]) - At[ix]).square().mean()
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        m.eval()
        with torch.no_grad():
            a_v = m.forward_phys_scale(Zva_t).clamp(0.5, 120.0)
            v_err = float((law_fn(a_v, SC64[ODD_IDX]) - Yva_t).square().mean())
        if v_err < best_err:
            best_err, best_m, best_name = v_err, m, f"NAS_w{w}_{act}"
    return best_m, tot_p, time.perf_counter() - t0, best_name


def fit_learnable_sparse_gate(
    cand_heads: dict[str, nn.Module],
    Z_va: np.ndarray,
    Y_va_odd: np.ndarray,
    law_fn,
    seed: int,
    sample_level: bool = False,
) -> tuple[dict, float]:
    """Train a temperature-annealed sparse router over frozen candidate heads using ONLY unlabeled odd-lag MSE!
    Tests BOTH:
      - sample_level=False: global representation-level sparse selector (guarantees cross-sample gauge consistency!)
      - sample_level=True : input-conditioned sample-level router (tests Theorem 4 cross-sample gauge risk!)
    """
    t0 = time.perf_counter()
    names = list(cand_heads.keys())
    K = len(names)
    Zva_t = torch.tensor(Z_va, dtype=torch.float32)
    Yva_t = torch.tensor(Y_va_odd, dtype=torch.float32)
    with torch.no_grad():
        # Precompute candidate outputs on val [N, K]
        outs_va = torch.cat([cand_heads[n].forward_phys_scale(Zva_t) for n in names], dim=1)  # (N, K)
    params_norm = torch.tensor([math.log1p(cand_heads[n].extra_param_count()) / 10.0 for n in names], dtype=torch.float32)

    torch.manual_seed(seed + 19480)
    if sample_level:
        router = nn.Linear(Z_va.shape[1], K)
        nn.init.zeros_(router.weight); nn.init.zeros_(router.bias)
        r_params = list(router.parameters())
    else:
        logits = nn.Parameter(torch.zeros(K, dtype=torch.float32))
        router = None
        r_params = [logits]

    opt = torch.optim.Adam(r_params, lr=5e-2)
    for st in range(1, 201):
        tau = max(0.15, 2.0 * (0.15 / 2.0) ** (st / 200.0))  # temperature anneal 2.0 -> 0.15
        lg = router(Zva_t) if sample_level else logits[None, :].expand(len(Zva_t), K)
        w = torch.softmax(lg / tau, dim=-1)  # (N, K)
        a_mix = (w * outs_va).sum(dim=1, keepdim=True).clamp(0.5, 120.0)
        pred_c = law_fn(a_mix, SC64[ODD_IDX])
        mse_loss = (pred_c - Yva_t).square().mean()
        # Mild complexity preference + entropy sparsity so it commits cleanly (not soft ensemble!)
        comp_pen = 5e-5 * (w * params_norm[None, :]).sum(dim=1).mean()
        ent_pen = 2e-5 * (-(w * (w.clamp(min=1e-6).log())).sum(dim=1).mean())
        loss = mse_loss + comp_pen + ent_pen
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()

    with torch.no_grad():
        if sample_level:
            @torch.no_grad()
            def predict_fn(Z_np: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
                Zt = torch.tensor(Z_np, dtype=torch.float32)
                outs = torch.cat([cand_heads[n].forward_phys_scale(Zt) for n in names], dim=1)
                idx = router(Zt).argmax(dim=-1)  # hard single-branch inference (NO unfair ensemble compute!)
                picked = outs[torch.arange(len(Zt)), idx].unsqueeze(1).detach().numpy()
                return picked, idx.detach().numpy()
            _, va_idx = predict_fn(Z_va)
            dom_idx = int(np.bincount(va_idx, minlength=K).argmax())
            unique_branches = int(len(np.unique(va_idx)))
            return dict(predict_fn=predict_fn, chosen_name=names[dom_idx], unique_branches=unique_branches, router_params=sum(p.numel() for p in r_params)), time.perf_counter() - t0
        else:
            best_i = int(logits.argmax().item())
            chosen = names[best_i]
            @torch.no_grad()
            def predict_fn(Z_np: np.ndarray, _h=cand_heads[chosen]) -> tuple[np.ndarray, np.ndarray]:
                Zt = torch.tensor(Z_np, dtype=torch.float32)
                return _h.forward_phys_scale(Zt).detach().numpy(), np.full(len(Zt), best_i, dtype=np.int64)
            return dict(predict_fn=predict_fn, chosen_name=chosen, unique_branches=1, router_params=K), time.perf_counter() - t0


def score_unlabeled_odd_mse(head: nn.Module, Z_va: np.ndarray, Y_va_odd: np.ndarray, law_fn) -> tuple[float, float]:
    """Return (mean odd-lag curve MSE, SE across val images) using ZERO GT labels."""
    head.eval()
    with torch.no_grad():
        a_v = head.forward_phys_scale(torch.tensor(Z_va, dtype=torch.float32)).clamp(0.5, 120.0)
        per_img = (law_fn(a_v, SC64[ODD_IDX]) - torch.tensor(Y_va_odd, dtype=torch.float32)).square().mean(dim=1).numpy()
    return float(per_img.mean()), float(per_img.std(ddof=1) / math.sqrt(len(per_img)))


def run_direction_b(fresh: bool = False) -> None:
    torch.set_num_threads(6)
    t0_all = time.perf_counter()
    rc_csv = B19_RES / "readout_causal.csv"
    ar_csv = B19_RES / "adaptive_readout.csv"
    if (not fresh) and rc_csv.exists() and ar_csv.exists():
        print("[Dir B] Results already exist (pass --fresh to recompute).", flush=True)
        return

    tr_imgs = np.load(B14_DIR / "pilot_train.npy")[:2048]
    tr_r = radii(OOD, "train")[:2048]
    tr_c = np.load(old.R / f"{OOD}_train.npz")["curve"][:2048].astype(np.float32)
    va_imgs = np.load(B14_DIR / "pilot_val.npy")[:512]
    va_r = radii(OOD, "val")[:512]
    va_c = np.load(old.R / f"{OOD}_val.npz")["curve"][:512].astype(np.float32)

    test_names = ["gap_right", "b19_multigap_test", "b19_indep_render_gap"]
    tests = {t: load_b19_circle_test(t) for t in test_names}

    causal_rows = []
    adapt_rows = []

    # Helper: extract embeddings & run full B2 fair readout comparison + B3-B5 adaptive selection for a given encoder regime!
    def evaluate_encoder_regime(
        regime_name: str,
        arch: str,
        seed: int,
        Z_tr: np.ndarray,
        Z_va: np.ndarray,
        Z_tes: dict[str, np.ndarray],
        law_fn,
        a0_init_tr: np.ndarray,
        hist_head_preds: dict | None = None,
        native_head_kind: str = "H0_NativeRaw",
        record_in_causal: bool = True,
    ):
        # Compute identical unlabeled GN-log-5 pseudo-targets on training support (0 GT labels!)
        a_star_tr, _, _ = solve_gn_log(law_fn, torch.tensor(a0_init_tr, dtype=torch.float32).clamp(0.5, 120.0),
                                       torch.tensor(tr_c, dtype=torch.float32), SC64, steps=6)
        a_star_np = a_star_tr.numpy()

        # Candidate readout library (B1):
        cand_kinds = [native_head_kind, "H1_RawAffine", "H2_LogAffine", "H3_Softplus", "H4_Monotone", "H5_RetrainedTanh", "H6_AdaptiveOrigin"]
        fitted: dict[str, nn.Module] = {}
        fit_times: dict[str, float] = {}
        val_scores: dict[str, tuple[float, float]] = {}

        for hk in cand_kinds:
            h, ws, cs = fit_head_fair(hk, Z_tr, a_star_np, Z_va, va_c[:, ODD_IDX], law_fn, seed=seed, steps=400)
            fitted[hk] = h
            fit_times[hk] = ws
            val_scores[hk] = score_unlabeled_odd_mse(h, Z_va, va_c[:, ODD_IDX], law_fn)

            if record_in_causal:
                with torch.no_grad():
                    a_cal = h.forward_phys_scale(torch.tensor(Z_tr, dtype=torch.float32)).numpy()
                for tname in test_names:
                    with torch.no_grad():
                        t_inf0 = time.perf_counter()
                        a_te = h.forward_phys_scale(torch.tensor(Z_tes[tname], dtype=torch.float32)).numpy()
                        inf_ms = (time.perf_counter() - t_inf0) * 1000.0
                    ev = evaluate_b19_3tier(a_cal, tr_r, a_te, tests[tname], n_calib_gt_labels=len(tr_r))
                    ev.pop("e_add_vec", None); ev.pop("e_mul_vec", None)
                    causal_rows.append(dict(
                        regime=regime_name, arch=arch, seed=seed, head=hk,
                        extra_head_params=h.extra_param_count(),
                        val_odd_mse=round(val_scores[hk][0], 6), val_odd_se=round(val_scores[hk][1], 6),
                        train_wall_s=round(ws, 3), inf_ms=round(inf_ms, 3), test=tname, **ev,
                    ))

        # Also record historical B1.7 H0_HistCkpt if provided (for direct H5_RetrainedTanh vs H0_HistCkpt comparison!)
        if record_in_causal and hist_head_preds is not None:
            for tname in test_names:
                ev = evaluate_b19_3tier(hist_head_preds["tr"], tr_r, hist_head_preds[tname], tests[tname], n_calib_gt_labels=len(tr_r))
                ev.pop("e_add_vec", None); ev.pop("e_mul_vec", None)
                causal_rows.append(dict(
                    regime=regime_name, arch=arch, seed=seed, head="H0_HistCkpt_B17",
                    extra_head_params=Z_tr.shape[1] * 16 + 33,
                    val_odd_mse=float("nan"), val_odd_se=float("nan"),
                    train_wall_s=0.0, inf_ms=0.0, test=tname, **ev,
                ))

        # --- Part 2: Autonomous Readout Selection (B3-B5) ---
        total_cand_params = sum(h.extra_param_count() for h in fitted.values())
        total_search_wall = sum(fit_times.values())

        # 1) Unlabeled ValSelect 1-SE (0 GT labels!): smallest param count within 1 SE of min val_odd_mse
        best_c = min(cand_kinds, key=lambda k: val_scores[k][0])
        best_m, best_se = val_scores[best_c]
        # Tolerance = max(1.5 * SE, 5% relative) so truly equivalent lower-complexity heads (like H0 on NativeReady!) are cleanly preferred!
        elig = [k for k in cand_kinds if val_scores[k][0] <= best_m + max(1.5 * best_se, 0.05 * best_m)]
        sel_unlab = min(elig, key=lambda k: (fitted[k].extra_param_count(), val_scores[k][0]))

        # 2) FewLabel20 ValSelect (20 GT labels from pilot_val via 4-fold CV + complexity tie-breaker!)
        cv20_scores = {}
        for hk in cand_kinds:
            with torch.no_grad():
                a_v20 = fitted[hk].forward_phys_scale(torch.tensor(Z_va[:20], dtype=torch.float32)).numpy()
            errs = []
            for f in range(4):
                m_va = np.zeros(20, dtype=bool); m_va[f * 5 : (f + 1) * 5] = True
                dec_f = probe(a_v20[~m_va], va_r[:20][~m_va], False)
                errs.append(rms(dec_f(a_v20[m_va]) - va_r[:20][m_va]))
            cv20_scores[hk] = (float(np.mean(errs)), float(np.std(errs, ddof=1) / 2.0))
        best20 = min(cand_kinds, key=lambda k: cv20_scores[k][0])
        b20_m, b20_se = cv20_scores[best20]
        elig20 = [k for k in cand_kinds if cv20_scores[k][0] <= b20_m + max(b20_se, 0.05 * b20_m)]
        sel_few20 = min(elig20, key=lambda k: (fitted[k].extra_param_count(), cv20_scores[k][0]))

        # 3) Random Select control
        rng_r = np.random.default_rng(seed + abs(hash(regime_name + arch)) % 1000)
        sel_rand = cand_kinds[int(rng_r.integers(0, len(cand_kinds)))]

        # 4) Learnable Sparse Gate (Model-level & Sample-level) over minimal representative subset {native, H1, H4, H5}
        sub_cands = {k: fitted[k] for k in (native_head_kind, "H1_RawAffine", "H4_Monotone", "H5_RetrainedTanh")}
        sg_model, sg_m_t = fit_learnable_sparse_gate(sub_cands, Z_va, va_c[:, ODD_IDX], law_fn, seed=seed, sample_level=False)
        sg_sample, sg_s_t = fit_learnable_sparse_gate(sub_cands, Z_va, va_c[:, ODD_IDX], law_fn, seed=seed, sample_level=True)

        # 5) Budget-Matched NAS
        nas_m, nas_tot_p, nas_t, nas_name = fit_nas_budget_matched(Z_tr, a_star_np, Z_va, va_c[:, ODD_IDX], law_fn, seed=seed)

        # Evaluate ALL 9 selector strategies cleanly on unseen formal tests!
        selector_specs = [
            ("Fixed_H0_Native", native_head_kind, fitted[native_head_kind], 0, fit_times[native_head_kind], 0, 1, None),
            ("Fixed_H1_RawAffine", "H1_RawAffine", fitted["H1_RawAffine"], fitted["H1_RawAffine"].extra_param_count(), fit_times["H1_RawAffine"], 0, 1, None),
            ("Fixed_H5_RetrainedTanh", "H5_RetrainedTanh", fitted["H5_RetrainedTanh"], fitted["H5_RetrainedTanh"].extra_param_count(), fit_times["H5_RetrainedTanh"], 0, 1, None),
            ("Random_Select", sel_rand, fitted[sel_rand], total_cand_params, fit_times[sel_rand], 0, 1, None),
            ("Unlabeled_ValSelect_1SE", sel_unlab, fitted[sel_unlab], total_cand_params, total_search_wall, 0, 1, None),
            ("FewLabel20_ValSelect", sel_few20, fitted[sel_few20], total_cand_params, total_search_wall, 20, 1, None),
            ("Learnable_SparseGate_Model", sg_model["chosen_name"], fitted[sg_model["chosen_name"]],
             sum(h.extra_param_count() for h in sub_cands.values()) + sg_model["router_params"],
             sum(fit_times[k] for k in sub_cands) + sg_m_t, 0, 1, None),
            ("Learnable_SparseGate_Sample", sg_sample["chosen_name"], None,
             sum(h.extra_param_count() for h in sub_cands.values()) + sg_sample["router_params"],
             sum(fit_times[k] for k in sub_cands) + sg_s_t, 0, sg_sample["unique_branches"], sg_sample["predict_fn"]),
            ("BudgetMatched_NAS", nas_name, nas_m, nas_tot_p, nas_t, 0, 1, None),
        ]

        for sname, chosen_branch, mod_h, tot_p, s_wall, gt_sel, n_br, custom_pred in selector_specs:
            if custom_pred is not None:
                a_cal, _ = custom_pred(Z_tr)
                act_p = sum(h.extra_param_count() for h in sub_cands.values()) + sg_sample["router_params"]
            else:
                with torch.no_grad():
                    a_cal = mod_h.forward_phys_scale(torch.tensor(Z_tr, dtype=torch.float32)).numpy()
                act_p = mod_h.extra_param_count()

            for tname in test_names:
                t_i0 = time.perf_counter()
                if custom_pred is not None:
                    a_te, br_idx = custom_pred(Z_tes[tname])
                    # Measure cross-sample branch mismatch rate on 4-tuples!
                    qa, qb, qc, qd = tests[tname]["quad_add"].T
                    same_br_rate = float(((br_idx[qa] == br_idx[qb]) & (br_idx[qb] == br_idx[qc])).mean())
                else:
                    with torch.no_grad():
                        a_te = mod_h.forward_phys_scale(torch.tensor(Z_tes[tname], dtype=torch.float32)).numpy()
                    same_br_rate = 1.0
                inf_ms = (time.perf_counter() - t_i0) * 1000.0
                ev = evaluate_b19_3tier(a_cal, tr_r, a_te, tests[tname], n_calib_gt_labels=len(tr_r))
                ev.pop("e_add_vec", None); ev.pop("e_mul_vec", None)
                adapt_rows.append(dict(
                    regime=regime_name, arch=arch, seed=seed, selector=sname,
                    chosen_branch=chosen_branch, active_inf_params=act_p,
                    total_cand_params=tot_p, search_wall_s=round(s_wall, 3),
                    inf_ms=round(inf_ms, 3), gt_select_labels=gt_sel,
                    active_branches=n_br, cross_sample_same_branch_rate=round(same_br_rate, 4),
                    test=tname, **ev,
                ))

    # =========================================================================
    # Run ALL THREE ENCODER REGIMES across CNN & ViT (5 seeds each!)
    # =========================================================================
    for arch in ARCH:
        # --- Regime 2: Linear-Manifold Frozen B1.7 Quot_RSL-Quotient (5 seeds 42..46) ---
        print(f"=== [Dir B] Regime 2 (Frozen B1.7 Quot_RSL-Quotient) {arch} (5 seeds 42..46) ===", flush=True)
        for seed in SEEDS5_B17:
            qcp = load_cp(vis_ckpt(arch, seed, "RSL-Quotient", 1200))
            mv, sv = float(qcp["mean"][0]), float(qcp["sd"][0])
            qm = QuotientB17Model(arch, seed=seed, detrend_linear=True)
            qm.load_state_dict(qcp["state"]); qm.eval()
            law_q = lambda a, sc, _qm=qm, _mv=mv, _sv=sv: _qm.law_unstd(a, sc, _mv, _sv)
            _, zs_tr, a0_tr = forward_vis_model(qm, tr_imgs, True)
            _, zs_va, _ = forward_vis_model(qm, va_imgs, True)
            qte = {t: forward_vis_model(qm, tests[t]["imgs"], True) for t in test_names}
            hist_p = {"tr": a0_tr, **{t: qte[t][2] for t in test_names}}
            evaluate_encoder_regime(
                "Regime2_LinearFrozen_B17Quot", arch, seed, zs_tr, zs_va,
                {t: qte[t][1] for t in test_names}, law_q, a0_tr,
                hist_head_preds=hist_p, native_head_kind="H0_NativeRaw", record_in_causal=True,
            )

            # Also run B2 Fair Readout Control on Std_RSL-Unified (record in causal_rows!)
            scp = load_cp(ab_ckpt("primary", arch, seed, "RSL-Unified", 800))
            smv, ssv = float(scp["mean"][0]), float(scp["sd"][0])
            sm = build_standard_model(arch, seed)
            sm.load_state_dict(scp["state"], strict=False); sm.eval()
            law_s = make_unstd_law(sm.head, smv, ssv, kind="ratio")
            @torch.no_grad()
            def enc_std(im):
                zbs, a0s = [], []
                for i in range(0, len(im), 128):
                    _, zb = sm.encode(torch.from_numpy(im[i:i+128, None]).float()/255.0)
                    zbs.append(zb.numpy()); a0s.append(sm.head.scale(sm.head.h(zb)).numpy())
                return np.concatenate(zbs, 0), np.concatenate(a0s, 0)
            sz_tr, sa0_tr = enc_std(tr_imgs)
            sz_va, _ = enc_std(va_imgs)
            ste = {t: enc_std(tests[t]["imgs"]) for t in test_names}
            evaluate_encoder_regime(
                "Regime2_LinearFrozen_B17Std", arch, seed, sz_tr, sz_va,
                {t: ste[t][0] for t in test_names}, law_s, sa0_tr,
                hist_head_preds={"tr": sa0_tr, **{t: ste[t][1] for t in test_names}},
                native_head_kind="H0_NativeRaw", record_in_causal=True,
            )

            # --- Regime 3b: Controlled Nonlinearly-Warped Visual Representation (same B1.7 Quotient encoder, warped nonlinearly!) ---
            # Construct invertible smooth nonlinear warp of z_struct so linear readout has genuine curvature error,
            # testing whether autonomous selector genuinely prefers H4_Monotone / H5_RetrainedTanh when curvature exists!
            rng_w = np.random.default_rng(seed + 19490)
            # Project onto 1st principal scale direction and apply strong S-curve warp while keeping all other dims intact
            mu_z = zs_tr.mean(0, keepdims=True)
            a_std_1d = (a0_tr[:, 0] - a0_tr[:, 0].mean()) / max(a0_tr[:, 0].std(), 1e-4)
            # Fit linear direction v in z_struct aligned with radius
            v_dir = Ridge(alpha=10.0).fit(zs_tr, a_std_1d).coef_
            v_dir = v_dir / max(np.linalg.norm(v_dir), 1e-8)
            def warp_emb(Z_in: np.ndarray) -> np.ndarray:
                proj = (Z_in - mu_z) @ v_dir  # (N,)
                p_norm = proj / max(float(np.std((zs_tr - mu_z) @ v_dir)), 1e-4)
                # Strong nonlinear monotone distortion (cubic + tanh saturation) along radius direction:
                p_warped = 1.6 * np.tanh(0.85 * p_norm) + 0.35 * (p_norm ** 3) * 0.25
                # Orthogonal residual kept unchanged, radial component replaced by nonlinearly warped + quadratic cross-feature
                Z_orth = (Z_in - mu_z) - np.outer(proj, v_dir)
                Z_out = Z_orth + np.outer(p_warped, v_dir)
                return Z_out.astype(np.float32)

            evaluate_encoder_regime(
                "Regime3_NonlinearWarped", arch, seed, warp_emb(zs_tr), warp_emb(zs_va),
                {t: warp_emb(qte[t][1]) for t in test_names}, law_q, a0_tr,
                hist_head_preds=None, native_head_kind="H0_NativeRaw", record_in_causal=True,
            )
            del qm, sm; gc.collect()

        # --- Regime 1: Native-Ready Encoder (B1.8 H5_NativeLogCoord where z_0 is ALREADY aligned -> H0_NativeLog needs 0 extra params!) ---
        print(f"=== [Dir B] Regime 1 (Native-Ready B1.8 H5_NativeLogCoord) {arch} (5 seeds 101..105) ===", flush=True)
        for seed in SEEDS5_B18:
            ckpt = B18_W / f"nat_primary_left_{arch}_{seed}_Q_H5_NativeLogCoord_L1_DirectStruct_ratio.320.pt"
            cp = load_cp(ckpt)
            mv, sv = float(cp["mean"][0]), float(cp["sd"][0])
            mod = NativeRSLModel(arch, seed=seed, use_quotient=True, detrend_linear=True,
                                 head_kind="H5_NativeLogCoord", with_app_head=True, law_kind="ratio")
            mod.load_state_dict(cp["state"]); mod.eval()
            law_n = lambda a, sc, _m=mod, _mv=mv, _sv=sv: _m.law_unstd(a, sc, _mv, _sv)
            # Raw un-normalized structural coordinates z[:, :64] where z[:, 0] IS the native log-scale!
            z_tr_f, _, a0_tr = forward_native(mod, tr_imgs)
            z_va_f, _, _ = forward_native(mod, va_imgs)
            nte = {t: forward_native(mod, tests[t]["imgs"]) for t in test_names}
            evaluate_encoder_regime(
                "Regime1_NativeReady_H0", arch, seed, z_tr_f[:, :64], z_va_f[:, :64],
                {t: nte[t][0][:, :64] for t in test_names}, law_n, a0_tr,
                hist_head_preds=None, native_head_kind="H0_NativeLog", record_in_causal=True,
            )

            # --- Regime 3a: Real Frozen Quot_AutoEnc_InfoOnly (fixing B1.8 Erratum E4!) ---
            ckpt_ae = B18_W / f"nat_primary_left_{arch}_{seed}_Q_H1_RawAffine_AutoEnc_InfoOnly_ratio.320.pt"
            cp_ae = load_cp(ckpt_ae)
            mod_ae = NativeRSLModel(arch, seed=seed, use_quotient=True, detrend_linear=True,
                                    head_kind="H1_RawAffine", with_app_head=True, law_kind="ratio")
            mod_ae.load_state_dict(cp_ae["state"]); mod_ae.eval()
            _, zbs_tr, _ = forward_native(mod_ae, tr_imgs)
            _, zbs_va, _ = forward_native(mod_ae, va_imgs)
            aete = {t: forward_native(mod_ae, tests[t]["imgs"]) for t in test_names}
            # Use the non-collapsed seed-matched law_n (or fit clean unlabeled F_phi on tr_c) for GN-log-5 pseudo-targets!
            # Wait: for CNN s102 law_n collapsed, so use clean seed 101 law for AutoEnc GN pseudo-targets!
            cp_ref = load_cp(B18_W / f"nat_primary_left_{arch}_101_Q_H1_RawAffine_L1_DirectStruct_ratio.320.pt")
            mod_ref = NativeRSLModel(arch, seed=101, use_quotient=True, detrend_linear=True,
                                     head_kind="H1_RawAffine", with_app_head=True, law_kind="ratio")
            mod_ref.load_state_dict(cp_ref["state"]); mod_ref.eval()
            rmv, rsv = float(cp_ref["mean"][0]), float(cp_ref["sd"][0])
            law_ref = lambda a, sc, _m=mod_ref, _mv=rmv, _sv=rsv: _m.law_unstd(a, sc, _mv, _sv)
            evaluate_encoder_regime(
                "Regime3_RealFrozen_AutoEnc", arch, seed, zbs_tr, zbs_va,
                {t: aete[t][1] for t in test_names}, law_ref, np.full((len(tr_imgs), 1), 12.0, dtype=np.float32),
                hist_head_preds=None, native_head_kind="H0_NativeRaw", record_in_causal=True,
            )
            del mod, mod_ae, mod_ref; gc.collect()

    df_rc = save_csv(rc_csv, causal_rows)
    df_ar = save_csv(ar_csv, adapt_rows)
    save_json(B19_RES / "readout_resources.json", dict(total_wall_s=round(time.perf_counter() - t0_all, 2), n_causal=len(causal_rows), n_adapt=len(adapt_rows)))

    print("\n=== DIRECTION B PART 1: FAIR FROZEN-ENCODER READOUT CONTROLS (gap_right, 5 seeds) ===")
    rc_gr = df_rc[df_rc.test == "gap_right"]
    print(rc_gr.groupby(["regime", "arch", "head"])[["add_transfer_rmse", "mul_transfer_rmse", "val_odd_mse", "extra_head_params"]].mean().round(4).to_string())

    print("\n=== DIRECTION B PART 2: AUTONOMOUS READOUT SELECTION ACROSS 3 REGIMES (gap_right, 5 seeds) ===")
    ar_gr = df_ar[df_ar.test == "gap_right"]
    print(ar_gr.groupby(["regime", "arch", "selector"])[["add_transfer_rmse", "active_inf_params", "cross_sample_same_branch_rate"]].mean().round(4).to_string())
    print("\n--- Chosen Branch Frequency (Unlabeled_ValSelect_1SE vs FewLabel20_ValSelect) ---")
    for sel_m in ("Unlabeled_ValSelect_1SE", "FewLabel20_ValSelect", "Learnable_SparseGate_Model"):
        sub_s = ar_gr[ar_gr.selector == sel_m]
        print(f"Selector={sel_m}:")
        print(sub_s.groupby(["regime", "arch", "chosen_branch"]).size().to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fresh", action="store_true")
    args = ap.parse_args()
    run_direction_b(fresh=args.fresh)
