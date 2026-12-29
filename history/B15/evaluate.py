"""Step 7: Unified evaluation for P3 and P4 end-to-end models, plus B1.4 reference aggregation."""
from __future__ import annotations

import argparse
from itertools import product

import numpy as np
import pandas as pd
import torch

from B15.common import (
    ARCH,
    B14_DIR,
    B15_DATA,
    B15_RES,
    B15_W,
    OOD,
    SEEDS,
    TESTS,
    b14_arr,
    b14_attr,
    b14_dataset,
    fit_scale_k,
    grade_rows,
    load_cp,
    probes_rows,
    radii,
    rms,
    save_csv,
    save_json,
    stats,
)
from B15.e2e import build_e2e, e2e_key
from B15.invert import amortized_residual, invert_1d, make_ffun

DRIFT_CONDS = ["background", "foreground", "contrast", "position", "aa", "gradient"]


@torch.no_grad()
def forward_e2e(model: torch.nn.Module, imgs_u8: np.ndarray, batch: int = 128) -> tuple[np.ndarray, np.ndarray]:
    """Run E2EModel in eval mode, returning (z [N,128], a [N,1])."""
    model.eval()
    zs, cs = [], []
    for i in range(0, len(imgs_u8), batch):
        xb = torch.from_numpy(imgs_u8[i : i + batch, None]).float() / 255.0
        z, zb = model.encode(xb)
        u = model.head.h(zb)
        a = model.head.scale(u)
        zs.append(z.cpu().numpy())
        cs.append(a.cpu().numpy())
    return np.concatenate(zs, axis=0), np.concatenate(cs, axis=0)


def save_trajectory_csv(steps: int) -> None:
    rows = []
    for tag, methods in [
        ("P3", ["Rand-Dense64", "Rand-Scale5", "D01ft-Dense64"]),
        ("P4", ["Raw", "Corr", "CorrMarg"]),
    ]:
        for arch, method, seed in product(ARCH, methods, SEEDS):
            p = B15_W / f"{e2e_key(tag, arch, seed, method)}.{steps}.pt"
            if not p.exists():
                continue
            cp = load_cp(p)
            for h in cp["history"]:
                rows.append(dict(tag=tag, arch=arch, seed=seed, method=method, **h))
    save_csv(B15_RES / "e2e_trajectory.csv", rows)


def evaluate_all(steps: int) -> None:
    torch.set_num_threads(4)
    save_trajectory_csv(steps)

    # Preload training sets & B14 probe sets
    p3_train_imgs = np.load(B14_DIR / "pilot_train.npy")
    p3_train_r = radii(OOD, "train")
    assert not ((p3_train_r >= 12.0) & (p3_train_r <= 18.0)).any(), "Gap leakage in P3 eval!"
    p3_train_curve = np.load(B14_DIR.parent / "outputs/rsl_v02/stage_b1_2/intrinsic_statistics" / f"{OOD}_train.npz")["curve"]

    p4_train_imgs = np.load(B15_DATA / "mixtrain10k.npy")
    p4_train_r = np.load(B15_DATA / "mixtrain10k_meta.npy")[:, 0]
    p4_train_raw_curve = np.load(B15_DATA / "mixtrain10k_raw_curve.npy")
    p4_train_corr_curve = np.load(B15_DATA / "mixtrain10k_corr_curve.npy")

    sel_gap_imgs = np.load(B15_DATA / "sel_gap.npy")
    sel_gap_curve = np.load(B15_DATA / "sel_gap_corr_curve.npy")
    sel_full_imgs = np.load(B15_DATA / "sel_full.npy")
    sel_full_curve = np.load(B15_DATA / "sel_full_corr_curve.npy")

    b14_mixtrain_imgs = b14_arr("mixtrain")
    b14_mixed_imgs = b14_arr("mixed")
    test_imgs = {k: b14_arr(k) for k in TESTS}

    metric_rows = []
    strata_rows = []
    comp_rows = []
    drift_rows = []
    probe_rows = []
    rep_rows = []
    e2e_resid_rows = []
    worst_examples = {}

    # Evaluate P3 & P4
    matrix = [
        ("P3", ["Rand-Dense64", "Rand-Scale5", "D01ft-Dense64"]),
        ("P4", ["Raw", "Corr", "CorrMarg"]),
    ]

    for tag, methods in matrix:
        for arch, method, seed in product(ARCH, methods, SEEDS):
            kname = e2e_key(tag, arch, seed, method)
            cp_path = B15_W / f"{kname}.{steps}.pt"
            assert cp_path.exists(), f"Missing checkpoint: {cp_path}"
            cp = load_cp(cp_path)
            model = build_e2e(arch, seed, method)
            model.load_state_dict(cp["state"])
            model.eval()

            S = list(cp["shifts"])
            mean_val = float(cp["mean"][0])
            sd_val = float(cp["sd"][0])
            ffun = make_ffun(model.head, "Dense64")

            if tag == "P3":
                tr_imgs, tr_r, tr_curve = p3_train_imgs, p3_train_r, p3_train_curve
            else:
                tr_imgs, tr_r = p4_train_imgs, p4_train_r
                tr_curve = p4_train_raw_curve if method == "Raw" else p4_train_corr_curve

            # Forward on full 10,000 training images for probe fitting
            _, a_tr = forward_e2e(model, tr_imgs)
            a_ei_tr, _ = invert_1d(ffun, tr_curve, S, mean_val, sd_val)
            k_am, b_am = fit_scale_k(a_tr, tr_r)
            k_ei, b_ei = fit_scale_k(a_ei_tr, tr_r)
            k0_am = float((a_tr.ravel() * tr_r).sum() / (tr_r ** 2).sum())
            k0_ei = float((a_ei_tr.ravel() * tr_r).sum() / (tr_r ** 2).sum())

            # Forward on B14 mixtrain / mixed for probes & representations
            z_mtr, a_mtr = forward_e2e(model, b14_mixtrain_imgs)
            z_mte, a_mte = forward_e2e(model, b14_mixed_imgs)
            for sp_name, tr_arr, te_arr in [("z", z_mtr, z_mte), ("coordinate", a_mtr, a_mte)]:
                probe_rows.extend(probes_rows(dict(tag=tag, arch=arch, seed=seed, method=method, space=sp_name), tr_arr, te_arr))
                st = stats(te_arr)
                rep_rows.append(
                    dict(
                        tag=tag,
                        arch=arch,
                        seed=seed,
                        method=method,
                        space=sp_name,
                        split="mixed",
                        variance=st["trace"],
                        rank=st["rank"],
                        train_var_a=float(a_tr.var()),
                        collapse=bool(st["trace"] <= 1e-6 or a_tr.var() <= 1e-6),
                    )
                )

            # Evaluate on all 11 B14 tests
            coords_am = {}
            coords_ei_corr = {}
            coords_ei_raw = {}
            for test_name in TESTS:
                r_te, q_te, _, obs_te, curve_corr_te = b14_dataset(test_name)
                z_te, a_te = forward_e2e(model, test_imgs[test_name])
                coords_am[test_name] = a_te

                if test_name == "fresh":
                    st_f = stats(z_te)
                    rep_rows.append(
                        dict(
                            tag=tag,
                            arch=arch,
                            seed=seed,
                            method=method,
                            space="z",
                            split="fresh",
                            variance=st_f["trace"],
                            rank=st_f["rank"],
                            train_var_a=float(a_tr.var()),
                            collapse=bool(st_f["trace"] <= 1e-6 or a_tr.var() <= 1e-6),
                        )
                    )

                use_curve_am = obs_te[:, :64] if (tag == "P4" and method == "Raw") else curve_corr_te
                res_am = amortized_residual(ffun, a_te, use_curve_am, S, mean_val, sd_val)

                # Amortized score
                base_am = dict(source="B15_e2e", tag=tag, arch=arch, seed=seed, method=method, coord="amortized", step=steps, test=test_name)
                m_am, s_am, c_am = grade_rows(base_am, a_tr, a_te, tr_r, True)
                m_am["r1"] = m_am["recall1"]
                m_am["r5"] = m_am["recall5"]
                m_am["resid"] = float(res_am.mean())
                metric_rows.append(m_am)
                strata_rows.extend(s_am)
                comp_rows.extend(c_am)

                # EI_corr using learned F
                a_ec, res_ec = invert_1d(ffun, curve_corr_te, S, mean_val, sd_val)
                coords_ei_corr[test_name] = a_ec
                base_ec = dict(source="B15_e2e", tag=tag, arch=arch, seed=seed, method=method, coord="EI_corr", step=steps, test=test_name)
                m_ec, s_ec, c_ec = grade_rows(base_ec, a_ei_tr, a_ec, tr_r, True)
                m_ec["r1"] = m_ec["recall1"]
                m_ec["r5"] = m_ec["recall5"]
                m_ec["resid"] = float(res_ec.mean())
                metric_rows.append(m_ec)
                strata_rows.extend(s_ec)
                comp_rows.extend(c_ec)

                # EI_raw for P4 Raw models on visual tests where raw != corr
                if tag == "P4" and method == "Raw":
                    if np.allclose(obs_te[:, :64], curve_corr_te, atol=1e-7):
                        a_er = a_ec
                        m_er = dict(m_ec, coord="EI_raw")
                        s_er = [dict(r0, coord="EI_raw") for r0 in s_ec]
                    else:
                        a_er, res_er = invert_1d(ffun, obs_te[:, :64], S, mean_val, sd_val)
                        base_er = dict(source="B15_e2e", tag=tag, arch=arch, seed=seed, method=method, coord="EI_raw", step=steps, test=test_name)
                        m_er, s_er, _ = grade_rows(base_er, a_ei_tr, a_er, tr_r, True)
                        m_er["r1"] = m_er["recall1"]
                        m_er["r5"] = m_er["recall5"]
                        m_er["resid"] = float(res_er.mean())
                    coords_ei_raw[test_name] = a_er
                    metric_rows.append(m_er)
                    strata_rows.extend(s_er)

                # Save worst trial info for representative seed 42 runs
                if seed == 42 and (
                    (tag == "P3" and method == "Rand-Dense64" and test_name == "gap")
                    or (tag == "P4" and method in ("Raw", "Corr") and test_name == "background")
                ):
                    from B15.common import probe as fit_probe
                    dec = fit_probe(a_tr, tr_r, True)
                    a0, b0, c0, d0 = q_te.T
                    pred_d = dec(a_te[c0] + a_te[b0] - a_te[a0])
                    err_d = pred_d - r_te[d0]
                    wi = int(np.argmax(np.abs(err_d)))
                    worst_examples[f"{tag}_{arch}_{method}_{test_name}"] = dict(
                        trial=wi,
                        quad=[int(v) for v in q_te[wi]],
                        radii=[float(r_te[v]) for v in q_te[wi]],
                        pred_d=float(pred_d[wi]),
                        signed_err=float(err_d[wi]),
                        rmse=float(m_am["rmse"]),
                    )

            # Visual drift vs disk (same 256 radii!)
            for cond in DRIFT_CONDS:
                d_am = rms((coords_am[cond].ravel() - coords_am["disk"].ravel()) / (k_am if abs(k_am) > 1e-8 else 1.0))
                d_ec = rms((coords_ei_corr[cond].ravel() - coords_ei_corr["disk"].ravel()) / (k_ei if abs(k_ei) > 1e-8 else 1.0))
                drift_rows.append(dict(tag=tag, arch=arch, seed=seed, method=method, coord="amortized", condition=cond, drift_px=d_am))
                drift_rows.append(dict(tag=tag, arch=arch, seed=seed, method=method, coord="EI_corr", condition=cond, drift_px=d_ec))

            # Unlabeled sel_gap / sel_full residuals for P3 models
            if tag == "P3":
                _, a_sg = forward_e2e(model, sel_gap_imgs)
                _, a_sf = forward_e2e(model, sel_full_imgs)
                r_am_sg = amortized_residual(ffun, a_sg, sel_gap_curve, S, mean_val, sd_val)
                r_am_sf = amortized_residual(ffun, a_sf, sel_full_curve, S, mean_val, sd_val)
                _, r_ei_sg = invert_1d(ffun, sel_gap_curve, S, mean_val, sd_val)
                _, r_ei_sf = invert_1d(ffun, sel_full_curve, S, mean_val, sd_val)
                gap_am_row = [r0 for r0 in metric_rows if r0["tag"] == tag and r0["arch"] == arch and r0["seed"] == seed and r0["method"] == method and r0["coord"] == "amortized" and r0["test"] == "gap"][-1]
                e2e_resid_rows.append(
                    dict(
                        tag=tag,
                        arch=arch,
                        seed=seed,
                        method=method,
                        source="B15_e2e",
                        final_train_loss=float(cp["history"][-1]["train_struct"]),
                        final_val_loss=float(cp["history"][-1]["val_struct"]),
                        train_resid_unstd=float(amortized_residual(ffun, a_tr, tr_curve, S, mean_val, sd_val).mean()),
                        sel_gap_amort_resid=float(r_am_sg.mean()),
                        sel_gap_ei_resid=float(r_ei_sg.mean()),
                        sel_full_amort_resid=float(r_am_sf.mean()),
                        sel_full_ei_resid=float(r_ei_sf.mean()),
                        gap_amort_rmse=float(gap_am_row["rmse"]),
                        gap_amort_mrr=float(gap_am_row["mrr"]),
                    )
                )

            gap_r = [r0["rmse"] for r0 in metric_rows if r0["tag"] == tag and r0["arch"] == arch and r0["seed"] == seed and r0["method"] == method and r0["coord"] == "amortized" and r0["test"] == "gap"][-1]
            fr_r = [r0["rmse"] for r0 in metric_rows if r0["tag"] == tag and r0["arch"] == arch and r0["seed"] == seed and r0["method"] == method and r0["coord"] == "amortized" and r0["test"] == "fresh"][-1]
            bg_r = [r0["rmse"] for r0 in metric_rows if r0["tag"] == tag and r0["arch"] == arch and r0["seed"] == seed and r0["method"] == method and r0["coord"] == "amortized" and r0["test"] == "background"][-1]
            print(f"Evaluated {kname}: fresh={fr_r:.3f} gap={gap_r:.3f} bg={bg_r:.3f}", flush=True)

    # Also compute visual drift for B1.4 frozen reference models (id Dense64 E0 & E2 Dense64)
    from B15.common import B14_W, ID, build_head, normalize_features
    from B15.invert import get_d01_test_features, load_train_bundle
    for ref_tag in ("id", "E2"):
        for arch, seed in product(ARCH, SEEDS):
            cp = load_cp(B14_W / f"{ref_tag}_{arch}_{seed}_Dense64.6400.pt")
            m = build_head("Dense64", seed)
            m.load_state_dict(cp["state"])
            m.eval()
            tx, ty, tr, src = load_train_bundle(ref_tag, arch, seed)
            with torch.no_grad():
                a_tr_ref = m.scale(m.h(normalize_features(tx, cp["norm"]))).numpy()
            k_ref, _ = fit_scale_k(a_tr_ref, tr)
            with torch.no_grad():
                a_disk = m.scale(m.h(normalize_features(get_d01_test_features(arch, seed, src, "disk"), cp["norm"]))).numpy()
            for cond in DRIFT_CONDS:
                with torch.no_grad():
                    a_c = m.scale(m.h(normalize_features(get_d01_test_features(arch, seed, src, cond), cp["norm"]))).numpy()
                drift_rows.append(
                    dict(
                        tag=f"B14_{ref_tag}",
                        arch=arch,
                        seed=seed,
                        method="Dense64",
                        coord="amortized",
                        condition=cond,
                        drift_px=rms((a_c.ravel() - a_disk.ravel()) / (k_ref if abs(k_ref) > 1e-8 else 1.0)),
                    )
                )

    # Append B1.4 reference rows from B14/metrics.csv and B1.5 heads_metrics.csv into unified metrics.csv
    b14_m = pd.read_csv(B14_DIR / "metrics.csv")
    ref_keep = b14_m.query(
        "(tag=='FullGap' and method=='Dense64' and step==6400) or "
        "(tag=='id' and method=='Dense64' and step==6400) or "
        "(tag=='E2' and method=='Dense64' and step==6400) or "
        "(tag=='fixed')"
    ).copy()
    ref_keep["source"] = np.where(ref_keep["tag"] == "fixed", "B14_fixed_ref", "B14_ref")
    ref_keep["coord"] = np.where(ref_keep["tag"] == "fixed", "fixed_rule", "amortized")
    ref_keep["r1"] = ref_keep["recall1"]
    ref_keep["r5"] = ref_keep["recall5"]
    ref_keep["resid"] = np.nan

    heads_m = pd.read_csv(B15_RES / "heads_metrics.csv")
    heads_m["source"] = "B15_head"
    heads_s = pd.read_csv(B15_RES / "heads_strata.csv")
    heads_s["source"] = "B15_head"
    heads_c = pd.read_csv(B15_RES / "heads_composition.csv")
    heads_c["source"] = "B15_head"

    df_e2e_m = pd.DataFrame(metric_rows)
    df_all_m = pd.concat([df_e2e_m, heads_m, ref_keep], ignore_index=True)
    save_csv(B15_RES / "metrics.csv", df_all_m)

    df_all_s = pd.concat([pd.DataFrame(strata_rows), heads_s], ignore_index=True)
    save_csv(B15_RES / "strata.csv", df_all_s)

    df_all_c = pd.concat([pd.DataFrame(comp_rows), heads_c], ignore_index=True)
    save_csv(B15_RES / "composition.csv", df_all_c)

    save_csv(B15_RES / "drift.csv", drift_rows)

    # Also copy B1.4 probe reference rows alongside B1.5 probes
    b14_p = pd.read_csv(B14_DIR / "probe.csv")
    b14_p_keep = b14_p.query("method in ['id', 'E2']").copy()
    b14_p_keep["tag"] = "B14_" + b14_p_keep["method"]
    df_probes = pd.concat([pd.DataFrame(probe_rows), b14_p_keep], ignore_index=True)
    save_csv(B15_RES / "probes.csv", df_probes)

    save_csv(B15_RES / "representations.csv", rep_rows)

    # Append e2e residuals separately without overwriting frozen residuals.csv (keep frozen in residuals.csv, e2e in e2e_residuals.csv)
    save_csv(B15_RES / "e2e_residuals.csv", e2e_resid_rows)
    save_json(B15_RES / "worst_trials.json", worst_examples)

    # Sanity check: no unexpected NaNs in e2e metrics
    key_cols = ["rmse", "mae", "mrr", "single", "train_var"]
    assert not df_e2e_m[key_cols].isna().any().any(), "NaN found in e2e metrics!"
    print(f"Unified evaluation complete: metrics={len(df_all_m)}, strata={len(df_all_s)}, comp={len(df_all_c)}, probes={len(df_probes)}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, required=True)
    args = ap.parse_args()
    evaluate_all(args.steps)


if __name__ == "__main__":
    main()
