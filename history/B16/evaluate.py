"""Step 9: Unified pure-forward evaluation, independent frozen-encoder re-init probes, and co-evolution scoring."""
from __future__ import annotations

import argparse
from itertools import product

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import Ridge

from B16.coevolution import ARMS as COEVO_ARMS, arm_key, init_key
from B16.common import (
    ARCH,
    B14_DIR,
    B15_W,
    B16_RES,
    B16_W,
    OOD,
    SEEDS,
    TESTS,
    b14_arr,
    build_e2e,
    e2e_key,
    fit_scale_k,
    grade_any,
    load_any_test,
    load_cp,
    make_unstd_law,
    old,
    probes_rows,
    radii,
    rms,
    save_csv,
    stats,
)
from B16.internalize import GAP_METHODS, VIS_METHODS, int_key
from B15.evaluate import forward_e2e
from B15.invert import invert_1d, make_ffun

S64 = list(range(64))
SC64 = torch.arange(64, dtype=torch.float32)
DRIFT_CONDS = ["background", "foreground", "contrast", "position", "aa", "gradient"]


def fit_encoder_ridge(z_tr: np.ndarray, r_tr: np.ndarray):
    mu = z_tr.mean(axis=0, keepdims=True)
    sd = np.clip(z_tr.std(axis=0, keepdims=True), 1e-6, None)
    reg = Ridge(alpha=1.0).fit((z_tr - mu) / sd, r_tr)
    return mu, sd, reg


def apply_encoder_ridge(z: np.ndarray, mu, sd, reg) -> np.ndarray:
    return reg.predict((z - mu) / sd)[:, None]


def eval_gap_benchmark(steps: int) -> None:
    tr_imgs = np.load(B14_DIR / "pilot_train.npy")
    tr_r = radii(OOD, "train")
    assert not ((tr_r >= 12.0) & (tr_r <= 18.0)).any()
    gap_tests = ["fresh", "gap_left", "gap_right", "gap", "shift"]
    test_imgs = {k: load_any_test(k)[5] for k in gap_tests}

    m_rows, s_rows, c_rows, enc_rows, rep_rows = [], [], [], [], []
    all_methods = ["Base"] + GAP_METHODS

    for arch, seed in product(ARCH, SEEDS):
        for method in all_methods:
            if method == "Base":
                cp = load_cp(B15_W / f"{e2e_key('P3', arch, seed, 'Rand-Dense64')}.3000.pt")
                step_num = 0
            else:
                cp = load_cp(B16_W / f"{int_key('gap', arch, seed, method)}.{steps}.pt")
                step_num = steps
            mv, sv = float(cp["mean"][0]), float(cp["sd"][0])
            mod = build_e2e(arch, seed, "Rand-Dense64")
            mod.load_state_dict(cp["state"])
            mod.eval()
            law = make_unstd_law(mod.head, mv, sv, kind="ratio")

            z_tr, a_tr = forward_e2e(mod, tr_imgs)
            mu_e, sd_e, reg_e = fit_encoder_ridge(z_tr, tr_r)
            enc_lin_tr = apply_encoder_ridge(z_tr, mu_e, sd_e, reg_e)

            # Representation health on fresh
            z_fr, _ = forward_e2e(mod, test_imgs["fresh"])
            st_z = stats(z_fr)
            rep_rows.append(
                dict(
                    bench="gap",
                    arch=arch,
                    seed=seed,
                    method=method,
                    step=step_num,
                    z_var=st_z["trace"],
                    z_rank=st_z["rank"],
                    train_var_a=float(a_tr.var()),
                    collapse=bool(st_z["trace"] <= 1e-6 or a_tr.var() <= 1e-6),
                )
            )

            for tname in gap_tests:
                r_te, _, _, _, corr_c, imgs_te = load_any_test(tname)
                z_te, a_te = forward_e2e(mod, imgs_te)
                with torch.no_grad():
                    res_am = float((law(torch.tensor(a_te, dtype=torch.float32), SC64) - torch.tensor(corr_c)).square().mean())
                base = dict(bench="gap", arch=arch, seed=seed, method=method, mode="pure_forward", step=step_num, test=tname)
                mr, sr, cr = grade_any(base, a_tr, a_te, tr_r, True)
                mr["resid"] = res_am
                m_rows.append(mr)
                s_rows.extend(sr)
                c_rows.extend(cr)

                # Independent frozen-encoder re-initialized linear head test (original H discarded!)
                enc_lin_te = apply_encoder_ridge(z_te, mu_e, sd_e, reg_e)
                emr, _, _ = grade_any(
                    dict(bench="gap", arch=arch, seed=seed, method=method, test=tname),
                    enc_lin_tr,
                    enc_lin_te,
                    tr_r,
                    False,
                )
                enc_rows.append(
                    dict(
                        bench="gap",
                        arch=arch,
                        seed=seed,
                        method=method,
                        test=tname,
                        enc_ridge_single_rmse=rms(enc_lin_te.ravel() - r_te),
                        enc_ridge_transfer_rmse=emr["rmse"],
                        enc_ridge_mrr=emr["mrr"],
                        enc_ridge_r1=emr["recall1"],
                    )
                )

            gl = [r["rmse"] for r in m_rows if r["arch"] == arch and r["seed"] == seed and r["method"] == method and r["test"] == "gap_left"][-1]
            gr = [r["rmse"] for r in m_rows if r["arch"] == arch and r["seed"] == seed and r["method"] == method and r["test"] == "gap_right"][-1]
            el = [r["enc_ridge_single_rmse"] for r in enc_rows if r["arch"] == arch and r["seed"] == seed and r["method"] == method and r["test"] == "gap_left"][-1]
            print(f"Gap Eval {arch}_{seed}_{method:16s}: gap_left={gl:.3f} gap_right={gr:.3f} enc_ridge_gl={el:.3f}", flush=True)

    save_csv(B16_RES / "gap_metrics.csv", m_rows)
    save_csv(B16_RES / "gap_strata.csv", s_rows)
    save_csv(B16_RES / "gap_composition.csv", c_rows)
    save_csv(B16_RES / "gap_encoder_probes.csv", enc_rows)
    save_csv(B16_RES / "gap_representations.csv", rep_rows)


def eval_vis_benchmark(steps: int) -> None:
    tr_imgs = np.load(B14_DIR / "pilot_train.npy")
    tr_r = radii(OOD, "train")
    b14_mtr = b14_arr("mixtrain")
    b14_mte = b14_arr("mixed")
    vis_tests = TESTS + ["gap_left", "gap_right"]
    test_imgs = {k: load_any_test(k)[5] for k in vis_tests}

    m_rows, d_rows, p_rows, enc_rows, rep_rows = [], [], [], [], []
    all_methods = ["Base"] + VIS_METHODS

    for arch, seed in product(ARCH, SEEDS):
        for method in all_methods:
            with_marg = method == "Vis-SC-Marg"
            if method == "Base":
                cp = load_cp(B15_W / f"{e2e_key('P3', arch, seed, 'Rand-Dense64')}.3000.pt")
                step_num = 0
            else:
                cp = load_cp(B16_W / f"{int_key('vis', arch, seed, method)}.{steps}.pt")
                step_num = steps
            mv, sv = float(cp["mean"][0]), float(cp["sd"][0])
            mod = build_e2e(arch, seed, "CorrMarg" if with_marg else "Rand-Dense64")
            mod.load_state_dict(cp["state"])
            mod.eval()
            law = make_unstd_law(mod.head, mv, sv, kind="ratio")

            z_tr, a_tr = forward_e2e(mod, tr_imgs)
            k_am, _ = fit_scale_k(a_tr, tr_r)
            mu_e, sd_e, reg_e = fit_encoder_ridge(z_tr, tr_r)
            enc_lin_tr = apply_encoder_ridge(z_tr, mu_e, sd_e, reg_e)

            # Multi-attribute retention probes (H5): B14 mixtrain (2048) -> mixed (512)
            z_mtr, a_mtr = forward_e2e(mod, b14_mtr)
            z_mte, a_mte = forward_e2e(mod, b14_mte)
            for sp_name, tr_arr, te_arr in [("z", z_mtr, z_mte), ("coordinate", a_mtr, a_mte)]:
                p_rows.extend(probes_rows(dict(bench="vis", arch=arch, seed=seed, method=method, space=sp_name), tr_arr, te_arr))
            st_z = stats(z_mte)
            rep_rows.append(
                dict(
                    bench="vis",
                    arch=arch,
                    seed=seed,
                    method=method,
                    step=step_num,
                    z_var=st_z["trace"],
                    z_rank=st_z["rank"],
                    train_var_a=float(a_tr.var()),
                    collapse=bool(st_z["trace"] <= 1e-6 or a_tr.var() <= 1e-6),
                )
            )

            z_by_test, a_by_test = {}, {}
            for tname in vis_tests:
                r_te, _, _, _, corr_c, imgs_te = load_any_test(tname)
                z_te, a_te = forward_e2e(mod, imgs_te)
                z_by_test[tname] = z_te
                a_by_test[tname] = a_te
                with torch.no_grad():
                    res_am = float((law(torch.tensor(a_te, dtype=torch.float32), SC64) - torch.tensor(corr_c)).square().mean())
                base = dict(bench="vis", arch=arch, seed=seed, method=method, mode="pure_forward", step=step_num, test=tname)
                mr, _, _ = grade_any(base, a_tr, a_te, tr_r, True)
                mr["resid"] = res_am
                m_rows.append(mr)

                if tname in ("disk", "background", "foreground", "contrast", "position", "gradient", "mixed"):
                    enc_lin_te = apply_encoder_ridge(z_te, mu_e, sd_e, reg_e)
                    emr, _, _ = grade_any(
                        dict(bench="vis", arch=arch, seed=seed, method=method, test=tname),
                        enc_lin_tr,
                        enc_lin_te,
                        tr_r,
                        False,
                    )
                    enc_rows.append(
                        dict(
                            bench="vis",
                            arch=arch,
                            seed=seed,
                            method=method,
                            test=tname,
                            enc_ridge_single_rmse=rms(enc_lin_te.ravel() - r_te),
                            enc_ridge_transfer_rmse=emr["rmse"],
                            enc_ridge_mrr=emr["mrr"],
                        )
                    )

            # Coordinate & Feature-space visual drift vs disk
            z_disk = z_by_test["disk"]
            z_disk_scale = float(np.sqrt(np.mean((z_disk - z_disk.mean(axis=0, keepdims=True)) ** 2)) + 1e-12)
            for cond in DRIFT_CONDS:
                cd_px = rms((a_by_test[cond].ravel() - a_by_test["disk"].ravel()) / (k_am if abs(k_am) > 1e-8 else 1.0))
                zd_rel = float(np.sqrt(np.mean((z_by_test[cond] - z_disk) ** 2)) / z_disk_scale)
                d_rows.append(
                    dict(
                        bench="vis",
                        arch=arch,
                        seed=seed,
                        method=method,
                        condition=cond,
                        coord_drift_px=cd_px,
                        feat_rel_drift=zd_rel,
                    )
                )

            bg_r = [r["rmse"] for r in m_rows if r["arch"] == arch and r["seed"] == seed and r["method"] == method and r["test"] == "background"][-1]
            fg_r = [r["rmse"] for r in m_rows if r["arch"] == arch and r["seed"] == seed and r["method"] == method and r["test"] == "foreground"][-1]
            ct_r = [r["rmse"] for r in m_rows if r["arch"] == arch and r["seed"] == seed and r["method"] == method and r["test"] == "contrast"][-1]
            print(f"Vis Eval {arch}_{seed}_{method:16s}: bg={bg_r:.3f} fg(unseen)={fg_r:.3f} ct(unseen)={ct_r:.3f}", flush=True)

    save_csv(B16_RES / "vis_metrics.csv", m_rows)
    save_csv(B16_RES / "vis_drift.csv", d_rows)
    save_csv(B16_RES / "vis_probes.csv", p_rows)
    save_csv(B16_RES / "vis_encoder_probes.csv", enc_rows)
    save_csv(B16_RES / "vis_representations.csv", rep_rows)


def eval_coevolution() -> None:
    tr_imgs = np.load(B14_DIR / "pilot_train.npy")
    tr_r = radii(OOD, "train")
    y_tr_ood = np.load(old.R / f"{OOD}_train.npz")["curve"]
    tests_co = ["fresh", "gap_left", "gap_right", "gap"]
    test_bundles = {k: load_any_test(k) for k in tests_co}

    rows = []
    for arch, seed in product(ARCH, SEEDS):
        # Round 0 weak init
        cp0 = load_cp(B16_W / f"{init_key(arch, seed)}.200.pt")
        mv, sv = float(cp0["mean"][0]), float(cp0["sd"][0])

        def score_ckpt(arm: str, rnd: int, cp: dict):
            mod = build_e2e(arch, seed, "Rand-Dense64")
            mod.load_state_dict(cp["state"])
            mod.eval()
            ffun = make_ffun(mod.head, "Dense64")
            law = make_unstd_law(mod.head, mv, sv, kind="ratio")
            _, a_tr = forward_e2e(mod, tr_imgs)
            a_ei_tr, _ = invert_1d(ffun, y_tr_ood, S64, mv, sv)
            gate_acc = cp["history"][-1]["gate_accept"] if "history" in cp and len(cp["history"]) else 1.0

            for tname in tests_co:
                r_te, _, _, _, corr_c, imgs_te = test_bundles[tname]
                _, a_te = forward_e2e(mod, imgs_te)
                with torch.no_grad():
                    res_am = float((law(torch.tensor(a_te, dtype=torch.float32), SC64) - torch.tensor(corr_c)).square().mean())
                ma, _, _ = grade_any(dict(arch=arch, seed=seed, arm=arm, round=rnd, mode="pure_forward", test=tname), a_tr, a_te, tr_r, True)
                ma["resid"] = res_am
                ma["gate_accept"] = gate_acc
                rows.append(ma)

                if tname in ("fresh", "gap"):
                    a_ei_te, res_ei = invert_1d(ffun, corr_c, S64, mv, sv)
                    me, _, _ = grade_any(dict(arch=arch, seed=seed, arm=arm, round=rnd, mode="law_EI", test=tname), a_ei_tr, a_ei_te, tr_r, True)
                    me["resid"] = float(res_ei.mean())
                    me["gate_accept"] = gate_acc
                    rows.append(me)

        score_ckpt("Init_r0", 0, cp0)
        for arm in COEVO_ARMS:
            for rnd in (1, 2, 3):
                p = B16_W / f"{arm_key(arch, seed, arm)}.r{rnd}.pt"
                if p.exists():
                    score_ckpt(arm, rnd, load_cp(p))
        print(f"CoEvo Eval done: {arch}_{seed}", flush=True)

    df = save_csv(B16_RES / "coevo_metrics.csv", rows)
    print("\n=== CO-EVOLUTION LAW EI (gap) & FORWARD (gap_left) BY ROUND ===")
    print(df.query("mode=='law_EI' and test=='gap'").groupby(["arch", "arm", "round"])[["rmse", "resid", "gate_accept"]].mean().round(4).to_string())
    print(df.query("mode=='pure_forward' and test=='gap_left'").groupby(["arch", "arm", "round"])[["rmse", "mrr", "resid"]].mean().round(4).to_string())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, required=True)
    ap.add_argument("--part", choices=["all", "gap", "vis", "coevo"], default="all")
    args = ap.parse_args()
    torch.set_num_threads(4)
    if args.part in ("all", "gap"):
        eval_gap_benchmark(args.steps)
    if args.part in ("all", "vis"):
        eval_vis_benchmark(args.steps)
    if args.part in ("all", "coevo"):
        eval_coevolution()


if __name__ == "__main__":
    main()
