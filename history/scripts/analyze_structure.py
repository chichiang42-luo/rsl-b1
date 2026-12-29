"""Independent analysis of fixed embeddings. All fits use training rows only."""
import argparse
from pathlib import Path

from scripts.eval_runtime import configure
if __name__ == "__main__":
    configure()

import numpy as np
from scipy.spatial.distance import pdist, squareform
from scipy.stats import rankdata

from scripts.eval_io import ColumnSpace, SPLITS, indices, load_embeddings, read_json, spectrum, write_json


def correlation(a, b):
    a = np.asarray(a, dtype=np.float64) - np.mean(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64) - np.mean(b, dtype=np.float64)
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.clip(a @ b / denom, -1, 1)) if denom > 0 else None


def ratio(a, b):
    return float(a / b) if b > 0 else None


def distances(x, p):
    """Direct differences avoid cancellation for adjacent, almost identical inputs."""
    return pdist(x, "cityblock" if p == 1 else "euclidean")


def ranked_neighbors(d):
    n = len(d)
    d = d.copy()
    np.fill_diagonal(d, np.inf)
    order = np.argsort(d, axis=1, kind="stable")
    ranks = np.empty_like(order)
    np.put_along_axis(ranks, order, np.broadcast_to(np.arange(1, n + 1), order.shape), axis=1)
    return order, ranks


def relation_metrics(dx, dz):
    dx_norm = dx / max(dx.mean(), 1e-8)
    dz_norm = dz / max(dz.mean(), 1e-8)
    err = np.square(dx_norm - dz_norm).mean()
    _, ranks = ranked_neighbors(squareform(dx))
    zz, _ = ranked_neighbors(squareform(dz))
    n = len(zz)
    knn, trust = {}, {}
    for k in (5, 10, 20, 50):
        if 2 * k >= n:
            knn[str(k)] = trust[str(k)] = None
            continue
        neighbor_ranks = np.take_along_axis(ranks, zz[:, :k], axis=1)
        knn[str(k)] = float(np.mean(neighbor_ranks <= k))
        penalty = np.maximum(neighbor_ranks - k, 0).sum()
        trust[str(k)] = float(1 - 2 * penalty / (n * k * (2 * n - 3 * k - 1)))
    return dict(pearson=correlation(dx, dz), spearman=correlation(rankdata(dx), rankdata(dz)),
                normalized_mse=float(err), stress=ratio(np.sqrt(err), np.sqrt(np.mean(dx_norm**2))),
                knn_retention=knn, trustworthiness=trust, n_samples=n, n_pairs=len(dx),
                normalization="each distance vector divided by its own mean, floor 1e-8",
                neighbor_tie_break="stable file order")


def collapse_metrics(x, pair_dist, initial=None):
    std = np.std(x, axis=0, dtype=np.float64, ddof=1)
    mean_dist = float(pair_dist.mean())
    full_matrix = squareform(pair_dist)
    np.fill_diagonal(full_matrix, np.inf)
    nearest = full_matrix.min(axis=1)
    distinct = len(np.unique(x, axis=0))
    # One fixed initial scale also makes a globally shrinking representation visible.
    scale = mean_dist if initial is None else initial["mean_pairwise_distance"]
    tolerance = max(1e-8, 1e-5 * scale)
    close = float(np.mean(nearest <= tolerance))
    stats = dict(mean_pairwise_distance=mean_dist, covariance_trace=float(std @ std),
                 mean_norm=float(np.linalg.norm(x.astype(np.float64), axis=1).mean()))
    relative = {k: ratio(v, initial[k]) for k, v in stats.items()} if initial else {}
    if distinct == 1:
        category = "complete_collapse"
    elif close >= 0.1:
        category = "partial_information_loss"
    else:
        category = "distinct_at_threshold"
    return dict(**stats, classification=category, relative_to_initial=relative,
                all_identical=distinct == 1, n_unique=distinct, n_samples=len(x),
                per_dim_std=std.tolist(), exact_duplicate_fraction=1 - distinct / len(x),
                fraction_with_near_neighbor=close, near_duplicate_tolerance=tolerance,
                near_duplicate_pairs_fraction=float(np.mean(pair_dist <= tolerance)),
                zero_distance_fraction=float(np.mean(pair_dist == 0)),
                nonfinite_count=int(np.size(x) - np.isfinite(x).sum()),
                scale_rule="near pair <= max(1e-8, 1e-5 * initial or baseline own mean distance); partial flag at >=10% rows with near neighbor")


def structure_metrics(x, width, pair_dist):
    eig, _ = spectrum(x)
    eig = np.pad(eig, (0, width - len(eig)))
    p = eig / max(eig.sum(), 1e-8)
    # Match the training objective, report variance fractions separately.
    entropy = float(-np.sum(p * np.log(p + 1e-8)))
    cumulative = np.cumsum(eig) / eig.sum() if eig.sum() else np.zeros_like(eig)
    dims = {f"dims_{percent}": (int(np.searchsorted(cumulative, percent / 100) + 1)
                                if eig.sum() else None) for percent in (90, 95, 99)}
    matrix = squareform(pair_dist)
    order, _ = ranked_neighbors(matrix)
    first_two = np.take_along_axis(matrix, order[:, :2], axis=1)
    usable = (first_two[:, 0] > 0) & (first_two[:, 1] > first_two[:, 0])
    # TwoNN Pareto MLE with a finite-sample bias correction. Duplicate/tied radii omitted.
    logsum = np.log(first_two[usable, 1] / first_two[usable, 0]).sum()
    twonn = ratio(usable.sum() - 1, logsum) if usable.sum() >= 3 else None
    local = []
    k = min(20, len(x) - 1)
    for j in indices(len(x), 192):
        neighbors = x[np.r_[j, order[j, :k]]]
        centered = neighbors - neighbors.mean(axis=0)
        vals = np.maximum(np.linalg.eigvalsh(centered @ centered.T)[::-1], 0)
        if vals.sum() > 0:
            local.append(int(np.searchsorted(np.cumsum(vals), 0.95 * vals.sum()) + 1))
    return dict(eigenvalues=eig.tolist(), cumulative_variance=cumulative.tolist(),
                spectral_entropy=entropy, effective_rank=float(np.exp(entropy)), pc1_ratio=float(cumulative[0]),
                **dims, local_pca_dim=float(np.mean(local)) if local else None,
                local_pca_k=k, local_pca_variance=0.95, local_pca_valid_anchors=len(local),
                twonn=twonn, twonn_valid=int(usable.sum()), twonn_omitted=int((~usable).sum()))


def radii_for_files(data_root, files):
    from datasets.evaluation import CircleEvaluationDataset

    result = {}
    for s in SPLITS:
        ds = CircleEvaluationDataset(data_root, s)
        by_name = dict(zip((p.name for p in ds.images.files), ds.radii))
        result[s] = np.array([by_name[name] for name in files[s]])
    return result


def pc3(values):
    return np.pad(values[:, :3], ((0, 0), (0, max(0, 3 - values.shape[1]))))


def relative_residual(x, projected):
    # Orthogonal complement for data outside the training column subspace.
    result = np.empty(len(x))
    for lo in range(0, len(x), 128):
        block = x[lo:lo + 128].astype(np.float64)
        other = projected[lo:lo + 128]
        result[lo:lo + len(block)] = np.maximum(
            np.einsum("ij,ij->i", block, block) - np.einsum("ij,ij->i", other, other), 0)
    return result


def curve_diagnostics(z, projected, coord, mean, axes):
    width = z["train"].shape[1]
    scale = np.std(coord["train"][:, 0]) or 1.
    u = {s: coord[s][:, 0] / scale for s in SPLITS}
    residual_sq = {}
    variances = {}
    for s in SPLITS:
        residual_sq[s] = (relative_residual(z[s], projected[s]) if projected[s].shape[1] < width and s != "train"
                          else np.zeros(len(z[s])))
        variances[s] = np.var(z[s], dtype=np.float64, axis=0).mean()
    curves, plots = {}, {}
    for degree in (1, 2, 3, 5):
        design = {s: np.polynomial.polynomial.polyvander(u[s], degree) for s in SPLITS}
        weights = np.linalg.lstsq(design["train"], projected["train"] - mean, rcond=1e-12)[0]
        item = {"parameter_count": (degree + 1) * width}
        for s in SPLITS:
            pred = design[s] @ weights + mean
            error = np.square(pred - projected[s]).sum(axis=1) + residual_sq[s]
            mse = float(error.mean() / width)
            item[s] = dict(mse=mse, normalized_error=ratio(mse, variances[s]))
            if s == "test":
                plots[f"test_curve_pc_{degree}"] = pc3((pred - mean) @ axes[:, :3])
                plots[f"test_curve_residual_{degree}"] = np.sqrt(error / width)
        curves[str(degree)] = item
    return curves, plots


def radius_diagnostics(z, projected, coord, radii, mean):
    # Truncated least squares for a fixed, train-only linear probe with intercept.
    target = radii["train"]
    probe_weights = np.linalg.lstsq(projected["train"] - mean, target - target.mean(), rcond=1e-8)[0]
    probe = {}
    for s in SPLITS:
        truth = radii[s]
        pred = (projected[s] - mean) @ probe_weights + target.mean()
        diff = pred - truth
        mse = float(np.mean(diff**2))
        probe[s] = dict(mae=float(np.abs(diff).mean()), rmse=float(np.sqrt(mse)),
                        r2=1 - mse / np.var(truth) if np.var(truth) else None)
    truth, pc = radii["test"], coord["test"][:, 0]
    ranks = rankdata(truth)
    test = z["test"]
    per_pearson, per_spearman = [], []
    for col in test.T:
        per_pearson.append(correlation(col, truth))
        per_spearman.append(correlation(rankdata(col), ranks))
    orientation = correlation(rankdata(coord["train"][:, 0]), rankdata(target))
    orient = -1 if orientation is not None and orientation < 0 else 1
    i, j = np.triu_indices(len(truth), 1)
    order = orient * np.sign(pc[i] - pc[j]) * np.sign(truth[i] - truth[j])
    valid = truth[i] != truth[j]
    concordance = np.mean(np.where(order[valid] == 0, 0.5, order[valid] > 0)) if valid.any() else None
    return dict(pc1_pearson=correlation(pc, truth), pc1_spearman=correlation(rankdata(pc), ranks),
                per_dim_pearson=per_pearson, per_dim_spearman=per_spearman,
                order_concordance=concordance, pc1_order_sign_from_train=orient,
                probe=probe, probe_method="OLS with intercept; fixed SVD threshold 1e-8")


def analyze(directory, data_root, pixel_test, metadata, initial=None):
    z, files = load_embeddings(directory / "embeddings")
    nonfinite = {s: int(np.size(z[s]) - np.isfinite(z[s]).sum()) for s in SPLITS}
    result = dict(**metadata, split_counts={s: len(z[s]) for s in SPLITS})
    if any(nonfinite.values()):
        result.update(status="nonfinite_embeddings", nonfinite_by_split=nonfinite)
        write_json(directory / "metrics.json", result)
        return result
    space = ColumnSpace(z["train"])
    projected = {s: space.project(z[s], fit=s == "train") for s in SPLITS}
    _, axes = spectrum(projected["train"])
    mean = projected["train"].mean(axis=0)
    coord = {s: (projected[s] - mean) @ axes[:, :3] for s in SPLITS}
    test_space = ColumnSpace(z["test"])
    test_exact = test_space.project(z["test"], fit=True)
    dz_all = distances(test_exact, 2)
    subset = indices(len(test_exact), 384)
    dz = squareform(dz_all)[np.ix_(subset, subset)][np.triu_indices(len(subset), 1)]
    dx = distances(pixel_test[subset], metadata["p"])
    rel = relation_metrics(dx, dz)
    struct = structure_metrics(test_exact, z["test"].shape[1], dz_all)
    collapse = collapse_metrics(z["test"], dz_all, initial)
    curves, plots = curve_diagnostics(z, projected, coord, mean, axes)
    # Only after all unsupervised fits may this module load the independent metadata.
    radii = radii_for_files(data_root, files)
    radius = radius_diagnostics(z, projected, coord, radii, mean)
    result.update(status="ok", relation=rel, structure=struct, collapse=collapse, radius=radius, curves=curves,
                  metric_split="test", relation_index_seed=20261124,
                  curve_metric="squared residual per coordinate; normalized by split total variance per coordinate",
                  curve_coordinate="training PC1 centered and scaled by its training standard deviation",
                  limitations="Linear covariance complexity differs from manifold dimension. Finite sampling, quantization and near duplicates affect local PCA/TwoNN. PC1 may fold.")
    np.savez_compressed(directory / "plot_data.npz", test_pc=pc3(coord["test"]), test_radius=radii["test"],
                        dx=dx, dz=dz, relation_test_indices=subset, **plots)
    write_json(directory / "metrics.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-dir", type=Path, required=True)
    args = parser.parse_args()
    spec = read_json(args.eval_dir / "analysis_input.json")
    from scripts.eval_io import images
    _, maps = load_embeddings(args.eval_dir / "embeddings")
    x, names = images(spec["data_root"], "test", len(maps["test"]))
    if names != maps["test"]:
        raise ValueError("Test sample map differs from the selected pixel rows")
    analyze(args.eval_dir, spec["data_root"], x, spec["metadata"], spec.get("initial"))


if __name__ == "__main__":
    main()
