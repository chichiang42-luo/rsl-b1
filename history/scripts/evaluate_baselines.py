"""Fit image-only baselines on training rows, then analyze frozen maps in a separate stage."""
import argparse
from pathlib import Path
import time
import warnings

from scripts.eval_runtime import configure
if __name__ == "__main__":
    configure()

import joblib
import numpy as np
from sklearn.manifold import Isomap

from scripts.eval_io import ColumnSpace, SPLITS, images, read_json, spectrum, store_embeddings, write_json

PCA_DIMS = (1, 2, 4, 8, 16, 32, 64, 128)
ISOMAP_K = (10, 20)
ISOMAP_DIMS = (1, 2, 4)


def isomap_input(space, x, fit=False):
    """Preserve every query-to-fit L2 distance after pooling equal fit columns."""
    projected = space.project(x, fit=fit)
    residual = np.zeros(len(x))
    if not fit and space.map is not None:
        restored = (space.map.T @ projected.T).T
        residual = np.linalg.norm(x - restored, axis=1)
    return np.column_stack((projected, residual))


def fit_models(directory, root, smoke):
    models = directory / "models"
    models.mkdir(parents=True, exist_ok=True)
    manifest = models / "fit.json"
    if manifest.exists():
        existing = read_json(manifest)
        if existing["data_root"] != str(root) or existing["smoke"] != smoke:
            raise ValueError("Existing baseline fit uses a different source or split")
        print(f"Reusing frozen baseline fit at {manifest}", flush=True)
        return
    start = time.perf_counter()
    x, files = images(root, "train", 512 if smoke else None)
    write_json(models / "train_files.json", files)
    # The pixel and sum maps have no fitted parameters. Persist training pixels once.
    pixels = directory / "pixels/eval/final/embeddings"
    pixels.mkdir(parents=True, exist_ok=True)
    np.save(pixels / "train.npy", x)
    write_json(pixels / "train_files.json", files)
    space = ColumnSpace(x)
    fit = space.project(x, fit=True)
    vals, axes = spectrum(fit)
    center = fit.mean(axis=0)
    eig_full = np.pad(vals, (0, x.shape[1] - len(vals)))
    cum = eig_full.cumsum() / eig_full.sum() if eig_full.sum() else np.zeros_like(eig_full)
    joblib.dump(dict(space=space, center=center, axes=axes[:, :max(PCA_DIMS)]), models / "pca.joblib")
    p = eig_full / max(eig_full.sum(), 1e-8)
    write_json(models / "pca_spectrum.json", dict(eigenvalues=eig_full.tolist(), cumulative_variance=cum.tolist(),
                effective_rank=float(np.exp(-np.sum(p * np.log(p + 1e-8)))),
                train_count=len(x), num_unique_column_groups=len(center)))
    print(f"PCA fitted on {len(x)} training images; {len(vals)} distinct pixel-column groups", flush=True)
    n_fit = min(len(x), 256 if smoke else 1024)
    chosen = np.sort(np.random.default_rng(42).choice(len(x), n_fit, replace=False))
    iso_x = x[chosen]
    iso_space = ColumnSpace(iso_x)
    train_input = isomap_input(iso_space, iso_x, fit=True)
    recorded_warnings = {}
    for k in ISOMAP_K:
        # ARPACK's initialization in sklearn uses the global NumPy RNG.
        np.random.seed(42)
        model = Isomap(n_neighbors=k, n_components=max(ISOMAP_DIMS), eigen_solver="arpack",
                       path_method="D", neighbors_algorithm="kd_tree", n_jobs=1)
        with warnings.catch_warnings(record=True) as messages:
            warnings.simplefilter("always")
            model.fit(train_input)
        recorded_warnings[str(k)] = sorted({str(m.message) for m in messages})
        joblib.dump(dict(space=iso_space, model=model, chosen=chosen), models / f"isomap_k{k}.joblib")
        print(f"Isomap k={k} fitted on {n_fit} training images", flush=True)
    write_json(manifest, dict(data_root=str(root), smoke=smoke, train_count=len(x),
                              pca_dims=PCA_DIMS, isomap_dims=ISOMAP_DIMS, isomap_k=ISOMAP_K,
                              isomap_fit_seed=42, isomap_fit_count=n_fit,
                              isomap_training_files=[files[i] for i in chosen], isomap_warnings=recorded_warnings,
                              isomap_method="sorted uniform sample without replacement; Euclidean equivalent orthonormal column pooling; OOS geodesic extension",
                              seconds=time.perf_counter()-start))


def transform_isomap(state, arrays):
    result = {}
    for s in SPLITS:
        blocks = []
        for start in range(0, len(arrays[s]), 256):
            x = arrays[s][start:start + 256]
            blocks.append(state["model"].transform(isomap_input(state["space"], x)))
        result[s] = np.concatenate(blocks)
        if s == "train":
            result[s][state["chosen"]] = state["model"].embedding_
    return result


def analyze_models(directory, root, smoke):
    from scripts.analyze_structure import analyze

    models = directory / "models"
    manifest = read_json(models / "fit.json")
    if manifest["data_root"] != str(root) or manifest["smoke"] != smoke:
        raise ValueError("Frozen models and evaluation inputs differ")
    pixel_dir = directory / "pixels/eval/final/embeddings"
    arrays = {"train": np.load(pixel_dir / "train.npy", mmap_mode="r")}
    files = {"train": read_json(models / "train_files.json")}
    for s in ("val", "test"):
        arrays[s], files[s] = images(root, s, 128 if smoke else None)
        np.save(pixel_dir / f"{s}.npy", arrays[s])
        write_json(pixel_dir / f"{s}_files.json", files[s])

    def evaluate_one(name, z, info):
        target = directory / name / "eval/final"
        if (target / "metrics.json").exists() and read_json(target / "metrics.json").get("status") == "ok":
            print(f"Already analyzed {name}", flush=True)
            return
        if name != "pixels":
            store_embeddings(target / "embeddings", z, files)
        meta = dict(identifier=name, group=name, seed=None, checkpoint="final", epoch=None, p=2,
                    phase="smoke" if smoke else "formal", fit=info)
        write_json(target / "analysis_input.json", dict(data_root=str(root), metadata=meta))
        analyze(target, root, arrays["test"], meta)
        print(f"Analyzed {name}", flush=True)

    evaluate_one("pixels", arrays, {"method": "identity"})
    evaluate_one("gray_sum", {s: x.sum(axis=1, dtype=np.float64)[:, None] for s, x in arrays.items()},
                 {"method": "normalized pixel sum"})
    pca = joblib.load(models / "pca.joblib")
    pcs = {}
    for s in SPLITS:
        pc = (pca["space"].project(arrays[s], fit=s == "train") - pca["center"]) @ pca["axes"]
        pcs[s] = np.pad(pc, ((0, 0), (0, max(0, max(PCA_DIMS) - pc.shape[1]))))
    for dim in PCA_DIMS:
        evaluate_one(f"pca_{dim}", {s: pcs[s][:, :dim] for s in SPLITS},
                     dict(method="PCA", dimension=dim, fit_count=len(arrays["train"]),
                          train_spectrum=str(models / "pca_spectrum.json")))
    for k in ISOMAP_K:
        state = joblib.load(models / f"isomap_k{k}.joblib")
        embedded = transform_isomap(state, arrays)
        for dim in ISOMAP_DIMS:
            evaluate_one(f"isomap_k{k}_d{dim}", {s: embedded[s][:, :dim] for s in SPLITS},
                         dict(method="Isomap", n_neighbors=k, dimension=dim, fit_count=manifest["isomap_fit_count"],
                              fit_seed=42, fit_manifest=str(models / "fit.json")))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase-dir", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=Path("data/circles_v1"))
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--stage", choices=("fit", "analyze", "both"), required=True)
    args = parser.parse_args()
    directory = args.phase_dir / "baselines"
    if args.stage in ("fit", "both"):
        fit_models(directory, args.data_root.resolve(), args.smoke)
    if args.stage in ("analyze", "both"):
        analyze_models(directory, args.data_root.resolve(), args.smoke)


if __name__ == "__main__":
    main()
