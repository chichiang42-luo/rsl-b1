"""Image-only I/O and train-fitted, lossless compression of repeated feature columns."""
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.linalg import eigh

SPLITS = ("train", "val", "test")
SAMPLE_SEED = 20261124


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False),
                         encoding="utf-8")
    temporary.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def indices(n, count):
    if count is None or count >= n:
        return np.arange(n)
    return np.sort(np.random.default_rng(SAMPLE_SEED).choice(n, count, replace=False))


def images(root, split, count=None):
    from datasets.circles import CircleDataset

    ds = CircleDataset(root, split)
    rows = indices(len(ds), count)
    x = np.empty((len(rows), 4096), dtype=np.float32)
    for i, j in enumerate(rows):
        x[i] = ds[int(j)].numpy().ravel()
    return x, [ds.files[j].name for j in rows]


def store_embeddings(directory, arrays, files):
    directory.mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        np.save(directory / f"{split}.npy", arrays[split], allow_pickle=False)
        write_json(directory / f"{split}_files.json", files[split])


def load_embeddings(directory):
    arrays = {s: np.load(directory / f"{s}.npy", mmap_mode="r") for s in SPLITS}
    files = {s: read_json(directory / f"{s}_files.json") for s in SPLITS}
    for s in SPLITS:
        if len(files[s]) != len(arrays[s]) or len(set(files[s])) != len(files[s]):
            raise ValueError(f"Inconsistent sample map: {directory}, {s}")
    return arrays, files


class ColumnSpace:
    """Orthonormal feature basis pooling columns identical on the fit set.

    Fit data have exactly zero residual. Other data use orthogonal projection,
    which is sufficient for train-fitted PCs/probes and curve predictions.
    Distances and test spectra get their own exact basis when appropriate.
    """
    def __init__(self, fit):
        d = fit.shape[1]
        groups = np.arange(d)
        if d > 512:
            buckets = {}
            for lo in range(0, d, 64):
                block = np.ascontiguousarray(fit[:, lo:lo + 64].T)
                for j, col in enumerate(block, start=lo):
                    digest = hashlib.blake2b(col, digest_size=16).digest()
                    peers = buckets.setdefault(digest, [])
                    for peer in peers:
                        if np.array_equal(fit[:, peer], col):
                            groups[j] = peer
                            break
                    else:
                        peers.append(j)
        self.reps, group_id, count = np.unique(groups, return_inverse=True, return_counts=True)
        self.weights = np.sqrt(count)
        self.map = sparse.csr_matrix((1 / self.weights[group_id], (group_id, np.arange(d))),
                                     shape=(len(count), d)) if len(count) < d else None

    def project(self, x, fit=False):
        if self.map is None:
            return np.asarray(x, dtype=np.float64)
        if fit:
            return np.asarray(x[:, self.reps], dtype=np.float64) * self.weights
        return np.asarray((self.map @ x.T).T)


def spectrum(x):
    centered = x - x.mean(axis=0)
    eigenvalues, axes = eigh(centered.T @ centered / (len(x) - 1))
    eigenvalues = np.maximum(eigenvalues[::-1], 0.0)
    axes = axes[:, ::-1]
    # Fix signs by a training-only convention for reproducible plot orientation.
    signs = np.sign(axes[np.abs(axes).argmax(axis=0), np.arange(axes.shape[1])])
    return eigenvalues, axes * np.where(signs == 0, 1, signs)
