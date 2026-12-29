"""Step 3: Explicit Inversion (EI), Error Budget Decomposition, t-Coverage, and Head Nonlinearity.

Reads historical B1.3 / B1.4 checkpoints and B14 test sets read-only. Writes only to B15/results/.
"""
from __future__ import annotations

import math
from itertools import product

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import Ridge

from B15.common import (
    ARCH,
    B14_DIR,
    B14_EVAL,
    B14_W,
    B15_RES,
    ID,
    OOD,
    SEEDS,
    SPARSE,
    TESTS,
    b14_arr,
    b14_attr,
    b14_dataset,
    build_head,
    d01_train_ids,
    ds_for_tag,
    fit_scale_k,
    grade_rows,
    l,
    load_cp,
    load_d01_encoder,
    model_coord,
    normalize_features,
    old,
    probe,
    radii,
    rms,
    save_csv,
    shifts_for,
)
from scripts.stage_b1_3.validation import model as load_b13_model

CACHE_DIR = B15_RES / "cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)


def make_ffun(m: torch.nn.Module, method: str):
    """Build batched predictor Ffun(coord_col, sc_1d) -> (N, |S|) in standardized target space."""
    if method in ("Free49", "Free64"):
        def ffun(u: torch.Tensor, sc: torch.Tensor) -> torch.Tensor:
            sc_safe = sc.clamp(min=0.25)
            inp = torch.stack(
                [u.expand(-1, len(sc)), (torch.log2(sc_safe) / 2.0 - 1.0).expand(len(u), -1)],
                dim=-1,
            )
            return m.F(inp).squeeze(-1)
        return ffun
    if method in ("Log", "Log64"):
        def ffun(a: torch.Tensor, sc: torch.Tensor) -> torch.Tensor:
            return m.F((torch.log(sc[None, :]) - torch.log(a)).unsqueeze(-1)).squeeze(-1)
        return ffun
    if method == "Additive64":
        def ffun(a: torch.Tensor, sc: torch.Tensor) -> torch.Tensor:
            return m.F(((sc[None, :] - a) / 8.0).unsqueeze(-1)).squeeze(-1)
        return ffun
    # Ratio family (Dense64, Scale, RatioLinear, etc.)
    def ffun(a: torch.Tensor, sc: torch.Tensor) -> torch.Tensor:
        return m.F((sc[None, :] / a).unsqueeze(-1)).squeeze(-1)
    return ffun


@torch.no_grad()
def invert_1d(
    Ffun,
    Y_full: np.ndarray,
    S: list[int],
    mean: float,
    sd: float,
    lo: float = 0.3,
    hi: float = 600.0,
    n: int = 6000,
    iters: int = 40,
    log_space: bool = True,
    chunk: int = 1024,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized 1D Explicit Inversion with log-grid search + golden-section refinement.

    Returns:
        coord_star: (N, 1) float64 array of optimal coordinate a* (or u* for Free).
        resid_mse:  (N,) float64 array of mean squared unstandardized curve residual per image.
    """
    sc = torch.tensor(S, dtype=torch.float32)
    if log_space:
        grid = torch.logspace(math.log10(lo), math.log10(hi), n, dtype=torch.float32)
    else:
        grid = torch.linspace(lo, hi, n, dtype=torch.float32)

    P = Ffun(grid[:, None], sc) * float(sd) + float(mean)  # (n, |S|)
    P_norm2 = (P * P).sum(dim=1)  # (n,)
    Y_all = torch.as_tensor(np.asarray(Y_full[:, S], dtype=np.float32), dtype=torch.float32)
    gr = (math.sqrt(5.0) - 1.0) / 2.0

    coords_out = []
    resids_out = []
    for start in range(0, len(Y_all), chunk):
        Y = Y_all[start : start + chunk]
        y_norm2 = (Y * Y).sum(dim=1, keepdim=True)
        sse = P_norm2[None, :] - 2.0 * (Y @ P.T) + y_norm2
        j = sse.argmin(dim=1).clamp(1, n - 2)
        if log_space:
            lo_ = grid[j - 1].log()
            hi_ = grid[j + 1].log()
        else:
            lo_ = grid[j - 1].clone()
            hi_ = grid[j + 1].clone()

        def eval_sse(v: torch.Tensor) -> torch.Tensor:
            arg = v.exp()[:, None] if log_space else v[:, None]
            pred = Ffun(arg, sc) * float(sd) + float(mean)
            return (pred - Y).square().sum(dim=1)

        c = hi_ - gr * (hi_ - lo_)
        d = lo_ + gr * (hi_ - lo_)
        fc = eval_sse(c)
        fd = eval_sse(d)
        for _ in range(iters):
            left = fc < fd
            hi_ = torch.where(left, d, hi_)
            lo_ = torch.where(left, lo_, c)
            c_old, fc_old = c, fc
            d_old, fd_old = d, fd
            c_new = hi_ - gr * (hi_ - lo_)
            d_new = lo_ + gr * (hi_ - lo_)
            eval_pt = torch.where(left, c_new, d_new)
            f_new = eval_sse(eval_pt)
            c = torch.where(left, c_new, d_old)
            fc = torch.where(left, f_new, fd_old)
            d = torch.where(left, c_old, d_new)
            fd = torch.where(left, fc_old, f_new)

        mid = 0.5 * (lo_ + hi_)
        best_coord = mid.exp() if log_space else mid
        best_resid = eval_sse(mid) / float(len(S))
        coords_out.append(best_coord.cpu().numpy())
        resids_out.append(best_resid.cpu().numpy())

    return np.concatenate(coords_out, axis=0).astype(np.float64)[:, None], np.concatenate(resids_out, axis=0).astype(np.float64)


@torch.no_grad()
def amortized_residual(Ffun, coord: np.ndarray, Y_full: np.ndarray, S: list[int], mean: float, sd: float) -> np.ndarray:
    """Compute unstandardized per-image structure MSE at given coordinate."""
    sc = torch.tensor(S, dtype=torch.float32)
    c_t = torch.as_tensor(np.asarray(coord, dtype=np.float32).reshape(-1, 1), dtype=torch.float32)
    Y = torch.as_tensor(np.asarray(Y_full[:, S], dtype=np.float32), dtype=torch.float32)
    pred = Ffun(c_t, sc) * float(sd) + float(mean)
    return (pred - Y).square().mean(dim=1).cpu().numpy().astype(np.float64)


def get_d01_test_features(arch: str, seed: int, src: str, test_name: str) -> np.ndarray:
    b14_path = B14_EVAL / f"{arch}_{seed}_{src}_{test_name}.npy"
    if b14_path.exists():
        return np.load(b14_path)
    cache_path = CACHE_DIR / f"{arch}_{seed}_{src}_{test_name}.npy"
    if not cache_path.exists():
        enc = load_d01_encoder(OOD if src == "gap" else ID, arch, seed)
        feat = old.forward(enc, b14_arr(test_name))[0]
        np.save(cache_path, feat)
    return np.load(cache_path)


def merge_intervals(intervals: list[tuple[float, float]]) -> list[tuple[float, float]]:
    if not intervals:
        return []
    ivs = sorted(intervals)
    merged = [ivs[0]]
    for lo, hi in ivs[1:]:
        if lo <= merged[-1][1] + 1e-12:
            merged[-1] = (merged[-1][0], max(merged[-1][1], hi))
        else:
            merged.append((lo, hi))
    return merged


def compute_t_coverage(
    a_train: np.ndarray,
    r_train: np.ndarray,
    a_gap: np.ndarray,
    Y_gap: np.ndarray,
    S: list[int],
) -> dict:
    """Numerically verify t = s/a coverage of the radius gap [12, 18] by training support [5,12) U (18,24]."""
    s_pos = np.array([s for s in S if s > 0], dtype=np.float64)
    a_tr = a_train.ravel()
    low_mask = r_train < 12.0
    high_mask = r_train > 18.0
    intervals = []
    for mask in (low_mask, high_mask):
        if mask.any():
            alo, ahi = float(a_tr[mask].min()), float(a_tr[mask].max())
            for s in s_pos:
                intervals.append((s / ahi, s / alo))
    union = merge_intervals(intervals)

    a_g = a_gap.ravel()
    t_gap = s_pos[None, :] / a_g[:, None]  # (N_gap, |S_pos|)
    covered = np.zeros_like(t_gap, dtype=bool)
    for lo, hi in union:
        covered |= (t_gap >= lo) & (t_gap <= hi)

    y_g = Y_gap[:, s_pos.astype(int)]
    eff = (y_g > 0.01) & (y_g < 0.99)
    # Find uncovered holes inside [t_gap.min(), t_gap.max()]
    tmin_g, tmax_g = float(t_gap.min()), float(t_gap.max())
    holes = []
    for i in range(len(union) - 1):
        h_lo, h_hi = union[i][1], union[i + 1][0]
        if h_hi > tmin_g and h_lo < tmax_g:
            holes.append((max(h_lo, tmin_g), min(h_hi, tmax_g)))
    s1_t_lo = float(1.0 / a_g.max())
    s1_t_hi = float(1.0 / a_g.min())
    return dict(
        n_pos_shifts=int(len(s_pos)),
        train_t_min=float(union[0][0]),
        train_t_max=float(union[-1][1]),
        gap_t_min=tmin_g,
        gap_t_max=tmax_g,
        frac_gap_t_covered=float(covered.mean()),
        frac_gap_eff_covered=float(covered[eff].mean()) if eff.any() else np.nan,
        n_holes_in_gap_range=len(holes),
        largest_hole_lo=holes[0][0] if holes else np.nan,
        largest_hole_hi=holes[0][1] if holes else np.nan,
        s1_gap_t_lo=s1_t_lo,
        s1_gap_t_hi=s1_t_hi,
    )


def second_diff_energy(r: np.ndarray, a: np.ndarray, is_gap: bool) -> float:
    """Compute normalized 2nd-difference roughness of a(r) on uniform radius bins (avoiding gap jump)."""
    a = a.ravel()
    var_a = float(np.var(a))
    if var_a <= 1e-12:
        return 0.0
    segs = [(5.0, 12.0, 35), (18.0, 24.0, 30)] if is_gap else [(5.0, 24.0, 95)]
    d2_vals = []
    for lo, hi, nb in segs:
        edges = np.linspace(lo, hi, nb + 1)
        means = []
        for i in range(nb):
            m = (r >= edges[i]) & (r < edges[i + 1])
            if m.sum() >= 3:
                means.append(float(a[m].mean()))
        if len(means) >= 3:
            d2 = np.diff(np.asarray(means), n=2)
            d2_vals.extend((d2 ** 2).tolist())
    return float(np.mean(d2_vals) / var_a) if d2_vals else 0.0


def load_train_bundle(tag: str, arch: str, seed: int, is_b13: bool = False):
    if tag == "E2":
        tx = np.load(B14_DIR / f"{arch}_{seed}_mixed_train.npy")
        ty = np.load(B14_DIR / "data" / "mixtrain_curve.npy")
        tr = b14_attr("mixtrain")[:, 0]
        return tx, ty, tr, "id"
    ds = ds_for_tag(tag)
    ix = d01_train_ids(tag)
    tx = np.load(old.sources(ds, arch, seed)[0] / "train.npy")[ix]
    ty = np.load(old.R / f"{ds}_train.npz")["curve"][ix]
    tr = radii(ds, "train")[ix]
    if tag in ("FullGap", "DownstreamGap"):
        assert not ((tr >= 12.0) & (tr <= 18.0)).any(), f"Gap leakage in {tag}"
    src = "gap" if tag == "FullGap" else "id"
    return tx, ty, tr, src


def main() -> None:
    torch.set_num_threads(4)

    # Sanity check 1: on fresh, raw obs[:, :64] == border-corrected curve
    _, _, _, obs_fresh, curve_fresh = b14_dataset("fresh")
    max_diff_fresh = float(np.abs(obs_fresh[:, :64] - curve_fresh).max())
    print(f"Sanity check 1: max |raw_obs - corr_curve| on fresh = {max_diff_fresh:.3e}", flush=True)
    assert max_diff_fresh < 1e-6, f"Unexpected fresh curve diff: {max_diff_fresh}"

    # Build evaluation job list
    jobs = []
    for tag, method, is_b13, test_list in [
        ("FullGap", "Dense64", False, ["fresh", "gap", "shift"]),
        ("DownstreamGap", "Dense64", False, ["fresh", "gap", "shift"]),
        ("FullGap", "Scale", True, ["fresh", "gap", "shift"]),
        ("DownstreamGap", "Scale", True, ["fresh", "gap", "shift"]),
        ("id", "Dense64", False, TESTS),
        ("id", "Scale", False, TESTS),
        ("E2", "Dense64", False, TESTS),
    ]:
        for arch, seed in product(ARCH, SEEDS):
            jobs.append((tag, arch, seed, method, is_b13, test_list))

    metric_rows = []
    strata_rows = []
    budget_rows = []
    coverage_rows = []
    nonlin_rows = []
    saved_coords = {}

    # Cache D01 ridge readout per (tag, arch, seed) so we don't refit needlessly
    ridge_cache = {}

    for tag, arch, seed, method, is_b13, test_list in jobs:
        if is_b13:
            m, cp = load_b13_model((tag, arch, seed, "Scale"), 6400)
            b13_tag = {"DownstreamGap": "Gap", "FullGap": "gap"}.get(tag, tag)
            _, _, norm_obj = l.getz(b13_tag, arch, seed)
            norm_dict = norm_obj.as_dict()
            method_label = "Scale13"
        else:
            cp = load_cp(B14_W / f"{tag}_{arch}_{seed}_{method}.6400.pt")
            m = build_head(method, seed)
            m.load_state_dict(cp["state"])
            norm_dict = cp["norm"]
            method_label = method
        m.eval()
        mean_val = float(cp["mean"][0])
        sd_val = float(cp["sd"][0])
        S = shifts_for(method)
        ffun = make_ffun(m, method)

        tx, ty, tr, src = load_train_bundle(tag, arch, seed, is_b13=is_b13)
        tx_norm = normalize_features(tx, norm_dict)
        a_amort_tr = model_coord(m, tx_norm)
        a_ei_tr, resid_ei_tr = invert_1d(ffun, ty, S, mean_val, sd_val)

        # Sanity check 2: id Dense64 EI on fresh <= 0.30
        k_am, b_am = fit_scale_k(a_amort_tr, tr)
        k_ei, b_ei = fit_scale_k(a_ei_tr, tr)
        k0_am = float((a_amort_tr.ravel() * tr).sum() / (tr ** 2).sum())
        k0_ei = float((a_ei_tr.ravel() * tr).sum() / (tr ** 2).sum())
        decode_am = probe(a_amort_tr, tr, True)
        decode_ei = probe(a_ei_tr, tr, True)

        # Head nonlinearity & D01 linear readout diagnostics (for FullGap and id)
        if tag in ("FullGap", "id"):
            X_tr_np = tx_norm.numpy().astype(np.float64)
            # OLS X -> a_amort
            X_aug = np.c_[X_tr_np, np.ones(len(X_tr_np))]
            coef, *_ = np.linalg.lstsq(X_aug, a_amort_tr.ravel(), rcond=1e-8)
            pred_ols = X_aug @ coef
            ols_r2 = float(1.0 - np.mean((pred_ols - a_amort_tr.ravel()) ** 2) / max(np.var(a_amort_tr), 1e-12))
            rough = second_diff_energy(tr, a_amort_tr, is_gap=(tag == "FullGap"))
            rough_ei = second_diff_energy(tr, a_ei_tr, is_gap=(tag == "FullGap"))

            rk = (tag, arch, seed)
            if rk not in ridge_cache:
                ridge = Ridge(alpha=1.0)
                ridge.fit(X_tr_np, tr)
                z_fresh = normalize_features(get_d01_test_features(arch, seed, src, "fresh"), norm_dict).numpy()
                z_gap = normalize_features(get_d01_test_features(arch, seed, src, "gap"), norm_dict).numpy()
                r_fresh = b14_attr("fresh")[:, 0]
                r_gap = b14_attr("gap")[:, 0]
                ridge_cache[rk] = (
                    rms(ridge.predict(z_fresh) - r_fresh),
                    rms(ridge.predict(z_gap) - r_gap),
                )
            d01_fresh_rmse, d01_gap_rmse = ridge_cache[rk]
            nonlin_rows.append(
                dict(
                    tag=tag,
                    arch=arch,
                    seed=seed,
                    method=method_label,
                    ols_x_to_a_r2=ols_r2,
                    second_diff_energy_amort=rough,
                    second_diff_energy_ei=rough_ei,
                    d01_ridge_fresh_rmse=d01_fresh_rmse,
                    d01_ridge_gap_rmse=d01_gap_rmse,
                    k_amort=k_am,
                    b_amort=b_am,
                    k_ei=k_ei,
                    b_ei=b_ei,
                )
            )

        for test_name in test_list:
            r_test, q_test, _, obs_test, curve_corr_test = b14_dataset(test_name)
            vz = get_d01_test_features(arch, seed, src, test_name)
            vz_norm = normalize_features(vz, norm_dict)
            a_amort_te = model_coord(m, vz_norm)

            # Determine curve types to evaluate
            use_corr_for_amort_resid = curve_corr_test if tag == "E2" else obs_test[:, :64]
            resid_am = amortized_residual(ffun, a_amort_te, use_corr_for_amort_resid, S, mean_val, sd_val)

            # 1) Amortized
            base_am = dict(tag=tag, arch=arch, seed=seed, method=method_label, coord="amortized", test=test_name)
            m_am, s_am, _ = grade_rows(base_am, a_amort_tr, a_amort_te, tr, True)
            m_am["r1"] = m_am["recall1"]
            m_am["r5"] = m_am["recall5"]
            m_am["resid"] = float(resid_am.mean())
            metric_rows.append(m_am)
            strata_rows.extend(s_am)

            # 2) EI on border-corrected curve (EI_corr)
            a_ei_corr, resid_ei_corr = invert_1d(ffun, curve_corr_test, S, mean_val, sd_val)
            base_ec = dict(tag=tag, arch=arch, seed=seed, method=method_label, coord="EI_corr", test=test_name)
            m_ec, s_ec, _ = grade_rows(base_ec, a_ei_tr, a_ei_corr, tr, True)
            m_ec["r1"] = m_ec["recall1"]
            m_ec["r5"] = m_ec["recall5"]
            m_ec["resid"] = float(resid_ei_corr.mean())
            metric_rows.append(m_ec)
            strata_rows.extend(s_ec)

            if tag == "id" and method_label == "Dense64" and test_name == "fresh":
                assert m_ec["rmse"] <= 0.30, f"Sanity check 2 FAILED: {arch} {seed} EI fresh RMSE={m_ec['rmse']}"

            # 3) EI on raw curve (EI_raw) for id and E2 (where visual shifts differ from corr)
            if tag in ("id", "E2"):
                if test_name in ("fresh", "shift", "gap", "disk", "foreground", "position", "aa") and np.allclose(
                    obs_test[:, :64], curve_corr_test, atol=1e-7
                ):
                    a_ei_raw, resid_ei_raw = a_ei_corr, resid_ei_corr
                    m_er = dict(m_ec)
                    m_er["coord"] = "EI_raw"
                    s_er = [dict(row, coord="EI_raw") for row in s_ec]
                else:
                    a_ei_raw, resid_ei_raw = invert_1d(ffun, obs_test[:, :64], S, mean_val, sd_val)
                    base_er = dict(tag=tag, arch=arch, seed=seed, method=method_label, coord="EI_raw", test=test_name)
                    m_er, s_er, _ = grade_rows(base_er, a_ei_tr, a_ei_raw, tr, True)
                    m_er["r1"] = m_er["recall1"]
                    m_er["r5"] = m_er["recall5"]
                    m_er["resid"] = float(resid_ei_raw.mean())
                metric_rows.append(m_er)
                strata_rows.extend(s_er)

            # Error budget decomposition (using EI_corr)
            ext_rms = rms((a_amort_te.ravel() - a_ei_corr.ravel()) / k_am)
            law_rms_k = rms(a_ei_corr.ravel() / k0_ei - r_test)
            law_rms_aff = rms((a_ei_corr.ravel() - b_ei) / k_ei - r_test)
            read_rms = rms(decode_ei(a_ei_corr) - r_test)
            read_delta_rms = rms(decode_ei(a_ei_corr) - (a_ei_corr.ravel() - b_ei) / k_ei)
            mse_am = m_am["rmse"] ** 2
            mse_ec = m_ec["rmse"] ** 2
            budget_rows.append(
                dict(
                    tag=tag,
                    arch=arch,
                    seed=seed,
                    method=method_label,
                    test=test_name,
                    k_amort=k_am,
                    b_amort=b_am,
                    k_ei=k_ei,
                    b_ei=b_ei,
                    extractor_rms=ext_rms,
                    law_rms=law_rms_k,
                    law_rms_affine=law_rms_aff,
                    readout_rms=read_rms,
                    readout_delta_rms=read_delta_rms,
                    amort_single_rms=rms(decode_am(a_amort_te) - r_test),
                    transfer_rmse_amort=m_am["rmse"],
                    transfer_rmse_ei=m_ec["rmse"],
                    mse_amort=mse_am,
                    mse_ei=mse_ec,
                    mse_ratio=mse_ec / max(mse_am, 1e-12),
                )
            )

            # t-coverage for gap tests on FullGap / DownstreamGap
            if test_name == "gap" and tag in ("FullGap", "DownstreamGap"):
                cov = compute_t_coverage(a_ei_tr, tr, a_ei_corr, curve_corr_test, S)
                coverage_rows.append(dict(tag=tag, arch=arch, seed=seed, method=method_label, **cov))

            # Save coords for plotting (FullGap Dense64 & Scale13 on fresh and gap)
            if tag == "FullGap" and test_name in ("fresh", "gap"):
                prefix = f"{method_label}_{arch}_{seed}_{test_name}"
                saved_coords[f"{prefix}_r"] = r_test
                saved_coords[f"{prefix}_amort"] = a_amort_te.ravel() / k0_am
                saved_coords[f"{prefix}_ei"] = a_ei_corr.ravel() / k0_ei
                saved_coords[f"{prefix}_k_am"] = np.array([k_am, b_am, k0_am])
                saved_coords[f"{prefix}_k_ei"] = np.array([k_ei, b_ei, k0_ei])

        print(f"Done EI: {tag}_{arch}_{seed}_{method_label}", flush=True)

    df_m = save_csv(B15_RES / "inversion_metrics.csv", metric_rows)
    save_csv(B15_RES / "inversion_strata.csv", strata_rows)
    df_b = save_csv(B15_RES / "budget.csv", budget_rows)
    df_c = save_csv(B15_RES / "coverage.csv", coverage_rows)
    df_n = save_csv(B15_RES / "head_nonlinearity.csv", nonlin_rows)
    np.savez_compressed(B15_RES / "ei_coords.npz", **saved_coords)

    print("\n=== H1 Preview: FullGap Dense64 on gap (amortized vs EI_corr) ===")
    fg = df_m.query("tag=='FullGap' and method=='Dense64' and test=='gap'")
    print(fg[["arch", "seed", "coord", "rmse", "mrr", "single", "resid"]].to_string(index=False))
    print("\n=== H3(a) Preview: FullGap Scale13 (5pt) on gap (amortized vs EI_corr) ===")
    fg5 = df_m.query("tag=='FullGap' and method=='Scale13' and test=='gap'")
    print(fg5[["arch", "seed", "coord", "rmse", "mrr", "single", "resid"]].to_string(index=False))
    print("\n=== H5 Preview: id Dense64 EI_corr vs EI_raw on visual stress ===")
    vis = df_m.query("tag=='id' and method=='Dense64' and test in ['disk','background','foreground','contrast','position','gradient']")
    print(vis.groupby(["test", "coord"])["rmse"].agg(["mean", "max"]).to_string())
    print("\n=== t-Coverage Preview (FullGap Dense64) ===")
    print(df_c.query("tag=='FullGap'")[["arch", "seed", "method", "frac_gap_t_covered", "frac_gap_eff_covered", "n_holes_in_gap_range"]].to_string(index=False))
    print("\n=== Head Nonlinearity & D01 Ridge Preview ===")
    print(df_n.query("tag=='FullGap'")[["arch", "seed", "method", "ols_x_to_a_r2", "second_diff_energy_amort", "d01_ridge_gap_rmse"]].to_string(index=False))


if __name__ == "__main__":
    main()
