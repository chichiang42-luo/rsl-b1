"""Step 5: Frozen-feature head-family controls (P5) on FullGap + unlabeled sel_gap/sel_full residuals (H4)."""
from __future__ import annotations

import time
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np
import pandas as pd
import torch

from B15.common import (
    ARCH,
    B14_W,
    B15_DATA,
    B15_DIR,
    B15_RES,
    B15_W,
    BUDGET,
    OOD,
    SEEDS,
    SPARSE,
    b14_dataset,
    build_head,
    grade_rows,
    l,
    load_cp,
    load_d01_encoder,
    model_coord,
    normalize_features,
    old,
    radii,
    save_csv,
    sha,
    shifts_for,
)
from B15.invert import amortized_residual, get_d01_test_features, invert_1d, make_ffun
from scripts.stage_b1_3.validation import model as load_b13_model

FAMILIES = ["RatioLinear", "Log64", "Additive64", "Free64"]
CACHE_DIR = B15_RES / "cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)


def head_key(arch: str, seed: int, family: str) -> str:
    return f"head_FullGap_{arch}_{seed}_{family}"


def train_one(job: tuple[str, int, str]) -> dict:
    arch, seed, family = job
    torch.set_num_threads(1)
    final_path = B15_W / f"{head_key(arch, seed, family)}.6400.pt"
    if final_path.exists():
        cp = load_cp(final_path)
        assert cp["job"] == ["FullGap", arch, seed, family]
        return dict(job=head_key(arch, seed, family), seconds=cp["seconds"], skipped=True)

    t0 = time.perf_counter()
    p = old.sources(OOD, arch, seed)[0]
    x_raw, v_raw = [np.load(p / f"{k}.npy") for k in ("train", "val")]
    y_raw, w_raw = [np.load(old.R / f"{OOD}_{k}.npz")["curve"] for k in ("train", "val")]
    tr = radii(OOD, "train")
    assert not ((tr >= 12.0) & (tr <= 18.0)).any(), "Gap leakage in FullGap train!"

    norm = l.Normalizer.fit(x_raw)
    x = torch.from_numpy(norm.apply(x_raw))
    v = torch.from_numpy(norm.apply(v_raw))

    sh = shifts_for(family)
    sc = torch.tensor(sh, dtype=torch.float32)
    mu, sd = l.calibration(dict(corr=y_raw[:, SPARSE, None]), "corr")
    y = torch.tensor((y_raw[:, sh, None] - mu) / sd, dtype=torch.float32)
    w = torch.tensor((w_raw[:, sh, None] - mu) / sd, dtype=torch.float32)

    m = build_head(family, seed)
    opt = torch.optim.Adam(m.parameters(), lr=0.005)
    gen = torch.Generator().manual_seed(seed)
    g_shift = torch.Generator().manual_seed(seed + 7700)

    hist = []
    start_step = 0
    elapsed_prev = 0.0
    resume_path = B15_W / f"{head_key(arch, seed, family)}.resume.pt"
    if resume_path.exists():
        rcp = load_cp(resume_path)
        m.load_state_dict(rcp["state"])
        opt.load_state_dict(rcp["opt"])
        gen.set_state(rcp["rng"])
        g_shift.set_state(rcp["shift"])
        start_step = int(rcp["step"])
        elapsed_prev = float(rcp["seconds"])
        hist = list(rcp["history"])

    prep = time.perf_counter() - t0
    begin = time.perf_counter()
    for step in range(start_step + 1, 6401):
        ix = torch.randint(len(x), (256, 4), generator=gen)[:, 0]
        loss = m.loss(x[ix], y[ix], sc)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % 400 != 0:
            continue
        with torch.no_grad():
            val_loss = float(m.loss(v, w, sc))
            assert np.isfinite(val_loss), (job, step, val_loss)
            tr_coord = m.scale(m.h(x)) if m.ratio else m.h(x)
            hist.append(
                dict(
                    step=step,
                    train=float(loss.detach()),
                    val=val_loss,
                    var=float(tr_coord.var()),
                )
            )
            elapsed = elapsed_prev + (time.perf_counter() - begin)
            cp = dict(
                job=["FullGap", arch, seed, family],
                step=step,
                history=hist,
                state=m.state_dict(),
                opt=opt.state_dict(),
                rng=gen.get_state(),
                shift=g_shift.get_state(),
                seconds=elapsed,
                prep=prep,
                mean=mu.tolist(),
                sd=sd.tolist(),
                norm=norm.as_dict(),
                F=l.count(m.F),
                h=l.count(m.h),
                queries=step * 256 * len(sh),
                protocol=sha(B15_DIR / "protocol.md"),
            )
            tmp = resume_path.with_suffix(".tmp")
            torch.save(cp, tmp)
            tmp.replace(resume_path)
            if step in BUDGET:
                out_f = B15_W / f"{head_key(arch, seed, family)}.{step}.pt"
                tmp2 = out_f.with_suffix(".tmp")
                torch.save(cp, tmp2)
                tmp2.replace(out_f)

    if resume_path.exists():
        resume_path.unlink()
    print(f"Trained {head_key(arch, seed, family)} val={hist[-1]['val']:.6f} s={cp['seconds']:.1f}", flush=True)
    return dict(job=head_key(arch, seed, family), seconds=cp["seconds"], skipped=False)


def get_sel_features(arch: str, seed: int, split_name: str) -> np.ndarray:
    cpath = CACHE_DIR / f"d01_gap_{arch}_{seed}_{split_name}.npy"
    if not cpath.exists():
        enc = load_d01_encoder(OOD, arch, seed)
        imgs = np.load(B15_DATA / f"{split_name}.npy")
        feat = old.forward(enc, imgs)[0]
        np.save(cpath, feat)
    return np.load(cpath)


def evaluate_heads_and_residuals() -> None:
    torch.set_num_threads(4)
    sel_gap_curve = np.load(B15_DATA / "sel_gap_corr_curve.npy")
    sel_full_curve = np.load(B15_DATA / "sel_full_corr_curve.npy")
    y_train_all = np.load(old.R / f"{OOD}_train.npz")["curve"]
    tr = radii(OOD, "train")
    assert not ((tr >= 12.0) & (tr <= 18.0)).any()

    metric_rows = []
    strata_rows = []
    comp_rows = []
    resid_rows = []

    # 1. Evaluate all 24 new B1.5 head families on fresh, gap, shift + sel_gap/sel_full residuals
    for arch, seed, family in product(ARCH, SEEDS, FAMILIES):
        cp = load_cp(B15_W / f"{head_key(arch, seed, family)}.6400.pt")
        m = build_head(family, seed)
        m.load_state_dict(cp["state"])
        m.eval()
        norm_dict = cp["norm"]
        mean_val = float(cp["mean"][0])
        sd_val = float(cp["sd"][0])
        S = shifts_for(family)
        ffun = make_ffun(m, family)
        is_free = family == "Free64"

        tx = np.load(old.sources(OOD, arch, seed)[0] / "train.npy")
        a_am_tr = model_coord(m, normalize_features(tx, norm_dict))

        # Search bounds for EI
        if is_free:
            lo_ei = float(a_am_tr.min()) - 1.0
            hi_ei = float(a_am_tr.max()) + 1.0
            a_ei_tr, _ = invert_1d(ffun, y_train_all, S, mean_val, sd_val, lo=lo_ei, hi=hi_ei, log_space=False)
        else:
            lo_ei, hi_ei = 0.3, 600.0
            a_ei_tr, _ = invert_1d(ffun, y_train_all, S, mean_val, sd_val, lo=lo_ei, hi=hi_ei, log_space=True)

        # Unlabeled residuals on sel_gap & sel_full
        sg_z = normalize_features(get_sel_features(arch, seed, "sel_gap"), norm_dict)
        sf_z = normalize_features(get_sel_features(arch, seed, "sel_full"), norm_dict)
        a_sg = model_coord(m, sg_z)
        a_sf = model_coord(m, sf_z)
        r_am_sg = amortized_residual(ffun, a_sg, sel_gap_curve, S, mean_val, sd_val)
        r_am_sf = amortized_residual(ffun, a_sf, sel_full_curve, S, mean_val, sd_val)
        _, r_ei_sg = invert_1d(ffun, sel_gap_curve, S, mean_val, sd_val, lo=lo_ei, hi=hi_ei, log_space=not is_free)
        _, r_ei_sf = invert_1d(ffun, sel_full_curve, S, mean_val, sd_val, lo=lo_ei, hi=hi_ei, log_space=not is_free)
        r_am_tr = amortized_residual(ffun, a_am_tr, y_train_all, S, mean_val, sd_val)

        gap_rmse_am = np.nan
        gap_mrr_am = np.nan
        for test_name in ("fresh", "gap", "shift"):
            _, _, _, _, curve_corr = b14_dataset(test_name)
            vz = get_d01_test_features(arch, seed, "gap", test_name)
            a_am_te = model_coord(m, normalize_features(vz, norm_dict))
            a_ei_te, r_ei_te = invert_1d(ffun, curve_corr, S, mean_val, sd_val, lo=lo_ei, hi=hi_ei, log_space=not is_free)
            r_am_te = amortized_residual(ffun, a_am_te, curve_corr, S, mean_val, sd_val)

            for coord_kind, x_tr, u_te, res_te in [
                ("amortized", a_am_tr, a_am_te, r_am_te),
                ("EI_corr", a_ei_tr, a_ei_te, r_ei_te),
            ]:
                base = dict(tag="FullGap", arch=arch, seed=seed, method=family, coord=coord_kind, step=6400, test=test_name)
                mrow, srows, crows = grade_rows(base, x_tr, u_te, tr, not is_free)
                mrow["r1"] = mrow["recall1"]
                mrow["r5"] = mrow["recall5"]
                mrow["resid"] = float(res_te.mean())
                metric_rows.append(mrow)
                strata_rows.extend(srows)
                comp_rows.extend(crows)
                if test_name == "gap" and coord_kind == "amortized":
                    gap_rmse_am = float(mrow["rmse"])
                    gap_mrr_am = float(mrow["mrr"])

        resid_rows.append(
            dict(
                tag="FullGap",
                arch=arch,
                seed=seed,
                method=family,
                source="B15_head",
                final_train_loss=float(cp["history"][-1]["train"]),
                final_val_loss=float(cp["history"][-1]["val"]),
                train_resid_unstd=float(r_am_tr.mean()),
                sel_gap_amort_resid=float(r_am_sg.mean()),
                sel_gap_ei_resid=float(r_ei_sg.mean()),
                sel_full_amort_resid=float(r_am_sf.mean()),
                sel_full_ei_resid=float(r_ei_sf.mean()),
                gap_amort_rmse=gap_rmse_am,
                gap_amort_mrr=gap_mrr_am,
            )
        )
        print(f"Eval head {arch}_{seed}_{family}: gap_am={gap_rmse_am:.3f} sel_gap_resid={r_am_sg.mean():.5f}", flush=True)

    # 2. Also add the 12 historical FullGap reference models (B1.4 RatioTanh64 + B1.3 RatioTanh5) into residuals.csv
    inv_df = pd.read_csv(B15_RES / "inversion_metrics.csv")
    for src_label, is_b13 in [("RatioTanh64", False), ("RatioTanh5", True)]:
        for arch, seed in product(ARCH, SEEDS):
            if is_b13:
                m, cp = load_b13_model(("FullGap", arch, seed, "Scale"), 6400)
                _, _, norm_obj = l.getz("gap", arch, seed)
                norm_dict = norm_obj.as_dict()
                S = list(SPARSE)
                inv_method = "Scale13"
            else:
                cp = load_cp(B14_W / f"FullGap_{arch}_{seed}_Dense64.6400.pt")
                m = build_head("Dense64", seed)
                m.load_state_dict(cp["state"])
                norm_dict = cp["norm"]
                S = list(range(64))
                inv_method = "Dense64"
            m.eval()
            mean_val = float(cp["mean"][0])
            sd_val = float(cp["sd"][0])
            ffun = make_ffun(m, "Dense64")
            tx = np.load(old.sources(OOD, arch, seed)[0] / "train.npy")
            a_am_tr = model_coord(m, normalize_features(tx, norm_dict))
            r_am_tr = amortized_residual(ffun, a_am_tr, y_train_all, S, mean_val, sd_val)

            sg_z = normalize_features(get_sel_features(arch, seed, "sel_gap"), norm_dict)
            sf_z = normalize_features(get_sel_features(arch, seed, "sel_full"), norm_dict)
            r_am_sg = amortized_residual(ffun, model_coord(m, sg_z), sel_gap_curve, S, mean_val, sd_val)
            r_am_sf = amortized_residual(ffun, model_coord(m, sf_z), sel_full_curve, S, mean_val, sd_val)
            _, r_ei_sg = invert_1d(ffun, sel_gap_curve, S, mean_val, sd_val)
            _, r_ei_sf = invert_1d(ffun, sel_full_curve, S, mean_val, sd_val)

            ref_row = inv_df.query(
                "tag=='FullGap' and arch==@arch and seed==@seed and method==@inv_method and coord=='amortized' and test=='gap'"
            ).iloc[0]
            resid_rows.append(
                dict(
                    tag="FullGap",
                    arch=arch,
                    seed=seed,
                    method=src_label,
                    source="B13_ref" if is_b13 else "B14_ref",
                    final_train_loss=float(cp["history"][-1]["train"]),
                    final_val_loss=float(cp["history"][-1]["val"]),
                    train_resid_unstd=float(r_am_tr.mean()),
                    sel_gap_amort_resid=float(r_am_sg.mean()),
                    sel_gap_ei_resid=float(r_ei_sg.mean()),
                    sel_full_amort_resid=float(r_am_sf.mean()),
                    sel_full_ei_resid=float(r_ei_sf.mean()),
                    gap_amort_rmse=float(ref_row["rmse"]),
                    gap_amort_mrr=float(ref_row["mrr"]),
                )
            )

    df_hm = save_csv(B15_RES / "heads_metrics.csv", metric_rows)
    save_csv(B15_RES / "heads_strata.csv", strata_rows)
    save_csv(B15_RES / "heads_composition.csv", comp_rows)
    df_res = save_csv(B15_RES / "residuals.csv", resid_rows)

    print("\n=== P5 Heads on gap (amortized vs EI_corr) ===")
    print(df_hm.query("test=='gap'").groupby(["arch", "method", "coord"])[["rmse", "mrr"]].mean().to_string())
    from scipy.stats import spearmanr
    rho_sel, p_sel = spearmanr(df_res["sel_gap_amort_resid"], df_res["gap_amort_rmse"])
    rho_tr, p_tr = spearmanr(df_res["final_train_loss"], df_res["gap_amort_rmse"])
    print(f"\n=== H4 Preview (N={len(df_res)}): Spearman(sel_gap_resid, gap_rmse)={rho_sel:.4f} (p={p_sel:.2e}), Spearman(train_loss, gap_rmse)={rho_tr:.4f} (p={p_tr:.2e}) ===")


def main() -> None:
    jobs = list(product(ARCH, SEEDS, FAMILIES))
    with ProcessPoolExecutor(4) as pool:
        timings = list(pool.map(train_one, jobs))
    save_csv(B15_RES / "heads_timings.csv", timings)
    evaluate_heads_and_residuals()


if __name__ == "__main__":
    main()
