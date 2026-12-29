"""Step 3: Self-correction dynamics, stability, convergence, and negative controls (H1 & H2)."""
from __future__ import annotations

import time
from itertools import product

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from B16.common import (
    ARCH,
    B14_DIR,
    B15_W,
    B16_RES,
    OOD,
    SEEDS,
    analytical_disk_law,
    b14_arr,
    b14_dataset,
    build_e2e,
    build_head,
    e2e_key,
    fit_scale_k,
    grade_any,
    load_any_test,
    load_cp,
    make_unstd_law,
    old,
    plane_curve_batch,
    probe,
    radii,
    rms,
    save_csv,
    solve_gd_log,
    solve_gd_raw,
    solve_gn_log,
)
from B15.evaluate import forward_e2e
from B15.invert import invert_1d, make_ffun

S64 = list(range(64))
SC_T = torch.arange(64, dtype=torch.float32)


def main() -> None:
    torch.set_num_threads(4)
    y_tr_ood = np.load(old.R / f"{OOD}_train.npz")["curve"]
    r_tr_ood = radii(OOD, "train")
    tr_imgs = np.load(B14_DIR / "pilot_train.npy")
    assert not ((r_tr_ood >= 12.0) & (r_tr_ood <= 18.0)).any()

    solver_rows = []
    traj_rows = []
    law_ctrl_rows = []
    gate_auc_rows = []

    # Pre-cache analytical F0 EI training coordinates once
    a_ei_tr_f0, _ = invert_1d(analytical_disk_law, y_tr_ood, S64, 0.0, 1.0)

    for arch, seed in product(ARCH, SEEDS):
        cp = load_cp(B15_W / f"{e2e_key('P3', arch, seed, 'Rand-Dense64')}.3000.pt")
        mod = build_e2e(arch, seed, "Rand-Dense64")
        mod.load_state_dict(cp["state"])
        mod.eval()
        mv, sv = float(cp["mean"][0]), float(cp["sd"][0])
        law_learned = make_unstd_law(mod.head, mv, sv, kind="ratio")
        ffun_learned = make_ffun(mod.head, "Dense64")

        # Forward train coordinates & EI train coordinates for fair probe fitting
        _, a_tr_am = forward_e2e(mod, tr_imgs)
        a_tr_ei, _ = invert_1d(ffun_learned, y_tr_ood, S64, mv, sv)
        dec_am = probe(a_tr_am, r_tr_ood, True)
        dec_ei = probe(a_tr_ei, r_tr_ood, True)

        # 1. Compare solvers (Amortized a0, GD-raw-20, GD-log-20, GN-log-5, GN-log-10, EI-global) on gap + visual tests
        for test_name in ("fresh", "gap", "background", "foreground", "contrast", "position", "gradient", "mixed"):
            r_te, _, _, raw_c, corr_c, imgs_te = load_any_test(test_name)
            _, a0_np = forward_e2e(mod, imgs_te)
            a0_t = torch.tensor(a0_np, dtype=torch.float32)
            Y_t = torch.tensor(corr_c, dtype=torch.float32)
            with torch.no_grad():
                res0 = (law_learned(a0_t, SC_T) - Y_t).square().mean(dim=1).numpy()

            # Initial amortized metrics
            base0 = dict(arch=arch, seed=seed, test=test_name, solver="Amortized_a0", steps=0, curve="BorderMedian")
            m0, _, _ = grade_any(base0, a_tr_am, a0_np, r_tr_ood, True)
            m0["resid"] = float(res0.mean())
            m0["us_per_img"] = 0.0
            m0["wrong_dir_rate"] = 0.0
            m0["spearman_dE_dErr"] = np.nan
            m0["osc_rate"] = 0.0
            solver_rows.append(m0)

            err0 = np.abs(dec_am(a0_np) - r_te)

            # Run iterative solvers
            solvers = [
                ("GD_raw", 20, lambda: solve_gd_raw(law_learned, a0_t, Y_t, SC_T, steps=20, lr=5.0, record_traj=(test_name == "gap"))),
                ("GD_log", 20, lambda: solve_gd_log(law_learned, a0_t, Y_t, SC_T, steps=20, lr=1.5, record_traj=(test_name == "gap"))),
                ("GN_log", 5, lambda: solve_gn_log(law_learned, a0_t, Y_t, SC_T, steps=5, record_traj=(test_name == "gap"))),
                ("GN_log", 10, lambda: solve_gn_log(law_learned, a0_t, Y_t, SC_T, steps=10, record_traj=False)),
            ]
            for sname, nsteps, fn in solvers:
                t0 = time.perf_counter()
                a_star, res_star, traj = fn()
                dt_us = (time.perf_counter() - t0) * 1e6 / len(imgs_te)
                a_np = a_star.numpy()
                r_np = res_star.numpy()

                # Evaluate using training EI probe (aligned with corrected coordinate space)
                # Also check with amortized probe to confirm consistency!
                base_s = dict(arch=arch, seed=seed, test=test_name, solver=f"{sname}_{nsteps}", steps=nsteps, curve="BorderMedian")
                ms, _, _ = grade_any(base_s, a_tr_ei, a_np, r_tr_ood, True)
                err_s = np.abs(dec_ei(a_np) - r_te)
                # Wrong-direction rate: fraction where physical single-image error increased by > 0.05 px
                wrong_dir = float((err_s > err0 + 0.05).mean())
                dE = res0 - r_np
                dErr = err0 - err_s
                sp = float(spearmanr(dE, dErr).statistic) if np.std(dE) > 1e-12 else np.nan
                osc = 0.0
                if traj is not None:
                    # Measure step-by-step trajectory on gap (for Figure 2!)
                    for k_step, ak in enumerate(traj):
                        if k_step in (0, 1, 2, 3, 5, 10, 15, 20):
                            ak_np = ak.numpy()
                            with torch.no_grad():
                                rk = float((law_learned(ak, SC_T) - Y_t).square().mean())
                            mk, _, _ = grade_any(dict(test="gap"), a_tr_ei if k_step > 0 else a_tr_am, ak_np, r_tr_ood, True)
                            traj_rows.append(
                                dict(
                                    arch=arch,
                                    seed=seed,
                                    solver=sname,
                                    step=k_step,
                                    rmse=mk["rmse"],
                                    mrr=mk["mrr"],
                                    single=mk["single"],
                                    resid=rk,
                                )
                            )
                    # Oscillation check: sign flip in successive deltas of a
                    arr_t = np.stack([t.numpy().ravel() for t in traj], axis=0)  # (K+1, N)
                    da = np.diff(arr_t, axis=0)
                    if len(da) >= 2:
                        osc = float(((da[1:] * da[:-1]) < -1e-4).any(axis=0).mean())

                ms["resid"] = float(r_np.mean())
                ms["us_per_img"] = dt_us
                ms["wrong_dir_rate"] = wrong_dir
                ms["spearman_dE_dErr"] = sp
                ms["osc_rate"] = osc
                solver_rows.append(ms)

            # Global EI reference
            t0 = time.perf_counter()
            a_ei, res_ei = invert_1d(ffun_learned, corr_c, S64, mv, sv)
            dt_ei = (time.perf_counter() - t0) * 1e6 / len(imgs_te)
            base_e = dict(arch=arch, seed=seed, test=test_name, solver="EI_global", steps=40, curve="BorderMedian")
            me, _, _ = grade_any(base_e, a_tr_ei, a_ei, r_tr_ood, True)
            me["resid"] = float(res_ei.mean())
            me["us_per_img"] = dt_ei
            me["wrong_dir_rate"] = float((np.abs(dec_ei(a_ei) - r_te) > err0 + 0.05).mean())
            me["spearman_dE_dErr"] = float(spearmanr(res0 - res_ei, err0 - np.abs(dec_ei(a_ei) - r_te)).statistic)
            me["osc_rate"] = 0.0
            solver_rows.append(me)

            # Bonus: BorderPlane curve on gradient background!
            if test_name == "gradient":
                pl_c = plane_curve_batch(imgs_te)
                Y_pl = torch.tensor(pl_c, dtype=torch.float32)
                a_pl, res_pl, _ = solve_gn_log(law_learned, a0_t, Y_pl, SC_T, steps=5)
                mpl, _, _ = grade_any(
                    dict(arch=arch, seed=seed, test="gradient", solver="GN_log_5", steps=5, curve="BorderPlane"),
                    a_tr_ei, a_pl.numpy(), r_tr_ood, True,
                )
                mpl["resid"] = float(res_pl.mean())
                mpl["us_per_img"] = dt_us
                mpl["wrong_dir_rate"] = float((np.abs(dec_ei(a_pl.numpy()) - r_te) > err0 + 0.05).mean())
                mpl["spearman_dE_dErr"] = np.nan
                mpl["osc_rate"] = 0.0
                solver_rows.append(mpl)

        # 2. Law-Quality Controls on gap (Learned F_phi vs Analytic F0 vs Additive64 vs Random/Corrupted F_rand)
        r_g, _, _, _, corr_g, imgs_g = load_any_test("gap")
        _, a0_g = forward_e2e(mod, imgs_g)
        a0_gt = torch.tensor(a0_g, dtype=torch.float32)
        Y_gt = torch.tensor(corr_g, dtype=torch.float32)

        # Correct learned law
        a_ok, res_ok, _ = solve_gn_log(law_learned, a0_gt, Y_gt, SC_T, steps=5)
        m_ok, _, _ = grade_any(dict(arch=arch, seed=seed, law="Learned_F_phi", test="gap"), a_tr_ei, a_ok.numpy(), r_tr_ood, True)
        m_ok["resid_mean"] = float(res_ok.mean())
        m_ok["gate_accept_rate"] = float((res_ok < 0.005).float().mean())
        law_ctrl_rows.append(m_ok)

        # Analytical disk law F0 (exact same GN-log-5 solver!)
        # Note: scale of a0 is ~0.53*r, whereas F0 expects a ≈ r, so test both raw a0 and k-calibrated a0
        k_est, _ = fit_scale_k(a_tr_am, r_tr_ood)
        a_f0, res_f0, _ = solve_gn_log(analytical_disk_law, a0_gt / max(abs(k_est), 0.1), Y_gt, SC_T, steps=5)
        m_f0, _, _ = grade_any(dict(arch=arch, seed=seed, law="Analytic_F0", test="gap"), a_ei_tr_f0, a_f0.numpy(), r_tr_ood, True)
        m_f0["resid_mean"] = float(res_f0.mean())
        m_f0["gate_accept_rate"] = float((res_f0 < 0.005).float().mean())
        law_ctrl_rows.append(m_f0)

        # Wrong-group law: Additive64 from B1.5
        cp_add = load_cp(B15_W / f"head_FullGap_{arch}_{seed}_Additive64.6400.pt")
        h_add = build_head("Additive64", seed)
        h_add.load_state_dict(cp_add["state"])
        h_add.eval()
        law_add = make_unstd_law(h_add, cp_add["mean"][0], cp_add["sd"][0], kind="additive")
        a_tr_add, _ = invert_1d(make_ffun(h_add, "Additive64"), y_tr_ood, S64, cp_add["mean"][0], cp_add["sd"][0])
        a_add, res_add, _ = solve_gn_log(law_add, a0_gt, Y_gt, SC_T, steps=5)
        m_add, _, _ = grade_any(dict(arch=arch, seed=seed, law="WrongGroup_Additive64", test="gap"), a_tr_add, a_add.numpy(), r_tr_ood, True)
        m_add["resid_mean"] = float(res_add.mean())
        m_add["gate_accept_rate"] = float((res_add < 0.005).float().mean())
        law_ctrl_rows.append(m_add)

        # Random / Corrupted law F_rand (untrained random F with same scale)
        h_rand = build_head("Dense64", seed + 999)
        h_rand.eval()
        law_rand = make_unstd_law(h_rand, mv, sv, kind="ratio")
        a_rnd, res_rnd, _ = solve_gn_log(law_rand, a0_gt, Y_gt, SC_T, steps=5)
        m_rnd, _, _ = grade_any(dict(arch=arch, seed=seed, law="Corrupted_RandomF", test="gap"), a_tr_am, a_rnd.numpy(), r_tr_ood, True)
        m_rnd["resid_mean"] = float(res_rnd.mean())
        m_rnd["gate_accept_rate"] = float((res_rnd < 0.005).float().mean())
        law_ctrl_rows.append(m_rnd)

        # ROC-AUC of residual detecting Corrupted_RandomF vs Learned_F_phi
        y_bin = np.concatenate([np.zeros(len(res_ok)), np.ones(len(res_rnd))])
        scores = np.concatenate([res_ok.numpy(), res_rnd.numpy()])
        auc_rnd = float(roc_auc_score(y_bin, scores))
        y_bin_a = np.concatenate([np.zeros(len(res_ok)), np.ones(len(res_add))])
        scores_a = np.concatenate([res_ok.numpy(), res_add.numpy()])
        auc_add = float(roc_auc_score(y_bin_a, scores_a))
        gate_auc_rows.append(
            dict(
                arch=arch,
                seed=seed,
                auc_learned_vs_random=auc_rnd,
                auc_learned_vs_additive=auc_add,
                accept_learned=float((res_ok < 0.005).float().mean()),
                reject_random=float((res_rnd >= 0.005).float().mean()),
                reject_additive=float((res_add >= 0.005).float().mean()),
            )
        )
        print(f"Correction H1/H2 done: {arch}_{seed} | GN5 gap={m_ok['rmse']:.4f} F0={m_f0['rmse']:.4f} AUC_rand={auc_rnd:.4f}", flush=True)

    df_s = save_csv(B16_RES / "correction_solvers.csv", solver_rows)
    save_csv(B16_RES / "correction_trajectories.csv", traj_rows)
    df_l = save_csv(B16_RES / "correction_law_controls.csv", law_ctrl_rows)
    df_a = save_csv(B16_RES / "correction_detection_auc.csv", gate_auc_rows)

    print("\n=== H1/H2 Summary on gap (6-model mean) ===")
    print(df_s.query("test=='gap'").groupby(["solver"])[["rmse", "mrr", "resid", "wrong_dir_rate", "osc_rate", "us_per_img"]].mean().round(4).to_string())
    print("\n=== Visual Stress Summary: GN_log_5 vs Amortized_a0 ===")
    print(df_s.query("solver in ['Amortized_a0','GN_log_5','EI_global'] and test in ['background','foreground','contrast','position','gradient']").groupby(["test", "curve", "solver"])["rmse"].mean().round(4).to_string())
    print("\n=== Law Detection AUC & Gate Rates ===")
    print(df_a.to_string(index=False))


if __name__ == "__main__":
    main()
