"""Step 2: Generate strictly hash-isolated B1.6 circle pools/tests and 2D ellipse datasets."""
from __future__ import annotations

import numpy as np

from B16.common import (
    B14_DATA,
    B15_DATA,
    B16_DATA,
    axial_xy_curves_batch,
    border_curve_batch,
    digest,
    marginals_batch,
    plane_curve_batch,
    raw_curve_batch,
    save_csv,
    sha,
    trials,
)
from scripts.circle_render import CircleRenderer
from scripts.stage_b1_3.base import F as B13_F, read
from scripts.stage_b1_3.validation import prior


def collect_all_prior_hashes() -> set[str]:
    seen = set(prior())
    for p in sorted(B13_F.glob("*.json")):
        seen.update(read(p)["hashes"])
    assert len(seen) == 56947, len(seen)

    for folder, expected in [(B14_DATA, 6056), (B15_DATA, 11512)]:
        cnt = 0
        for p in sorted(folder.glob("*.npy")):
            if any(p.stem.endswith(suf) for suf in ("_meta", "_curve", "_marg")) or p.stem == "low":
                continue
            arr = np.load(p)
            if arr.ndim == 3 and arr.dtype == np.uint8 and arr.shape[1:] == (64, 64):
                for im in arr:
                    h = digest(im)
                    assert h not in seen, f"Collision in {p}"
                    seen.add(h)
                    cnt += 1
        assert cnt == expected, (folder, cnt, expected)
    assert len(seen) == 74515, len(seen)
    print(f"Loaded exclusion hash set: {len(seen)} (B1.0-B1.5 complete)", flush=True)
    return seen


def render_disk_bp(rng: np.random.Generator, r: float) -> tuple[np.ndarray, list[float]]:
    """Vary ONLY background in [0.0, 0.35] and position cx, cy in [26, 38]; fg fixed at 1.0."""
    cx, cy = rng.uniform(-6.0, 6.0, 2) + 32.0
    bg = float(rng.uniform(0.0, 0.35))
    fg = 1.0
    k = 8
    a = (np.arange(64 * k) + 0.5) / k
    disk = ((a - cx) ** 2 + (a[:, None] - cy) ** 2 <= r * r).reshape(64, k, 64, k).mean((1, 3))
    x = np.floor(255.0 * (bg + (fg - bg) * disk) + 0.5).astype("uint8")
    return x, [float(r), float(cx), float(cy), fg, bg, fg - bg]


def render_ellipse(rx: float, ry: float, k: int = 8) -> np.ndarray:
    """Centered axis-aligned solid ellipse with semi-axes (rx, ry) on 64x64 grid."""
    a = (np.arange(64 * k) + 0.5) / k
    dx2 = ((a - 32.0) / rx) ** 2
    dy2 = ((a[:, None] - 32.0) / ry) ** 2
    mask = (dx2[None, :] + dy2 <= 1.0).reshape(64, k, 64, k).mean((1, 3))
    return np.floor(255.0 * mask + 0.5).astype("uint8")


def build_2d_trials(xy: np.ndarray, n_trials: int = 2048, seed: int = 160568) -> tuple[np.ndarray, np.ndarray]:
    """Construct 2D vector relation transfer quads (A->B applied to C predicts D) with 32 retrieval candidates."""
    rng = np.random.default_rng(seed)
    N = len(xy)
    quads = []
    cands = []
    # Precompute pairwise vector differences for fast candidate lookup
    diffs = xy[None, :, :] - xy[:, None, :]  # (N, N, 2): diffs[i, j] = xy[j] - xy[i]
    # Flatten all valid non-trivial pairs
    ii, jj = np.where((np.arange(N)[:, None] != np.arange(N)[None, :]))
    pair_d = diffs[ii, jj]  # (M, 2)
    pair_norm = np.linalg.norm(pair_d, axis=1)
    valid_p = pair_norm >= 0.8
    ii, jj, pair_d = ii[valid_p], jj[valid_p], pair_d[valid_p]
    M = len(ii)

    attempts = 0
    while len(quads) < n_trials and attempts < n_trials * 50:
        attempts += 1
        idx1 = int(rng.integers(M))
        a, b = int(ii[idx1]), int(jj[idx1])
        dv = pair_d[idx1]  # target delta (2,)
        c = int(rng.integers(N))
        if c == a or c == b or np.linalg.norm(xy[c] - xy[a]) < 1.0:
            continue
        target_d = xy[c] + dv
        dist_to_t = np.linalg.norm(xy - target_d[None, :], axis=1)
        dist_to_t[[a, b, c]] = 1e9
        d = int(np.argmin(dist_to_t))
        if dist_to_t[d] > 0.35:
            continue
        # Sample 31 negative pairs whose delta differs from dv by >= 1.2 px and uses disjoint indices
        used = {a, b, c, d}
        neg = []
        for _ in range(200):
            p_idx = int(rng.integers(M))
            u, v = int(ii[p_idx]), int(jj[p_idx])
            if u in used or v in used:
                continue
            if np.linalg.norm(pair_d[p_idx] - dv) < 1.2:
                continue
            neg.append([u, v])
            if len(neg) == 31:
                break
        if len(neg) < 31:
            continue
        quads.append([a, b, c, d])
        cands.append([[c, d]] + neg)

    assert len(quads) == n_trials, f"Only built {len(quads)}/{n_trials} 2D trials"
    return np.asarray(quads, dtype=np.int64), np.asarray(cands, dtype=np.int64)


def save_circle_split(name: str, ims: list[np.ndarray], meta: list[list[float]], rej: int, seed: int, make_pairs: bool) -> dict:
    x = np.stack(ims).astype(np.uint8)
    attrs = np.asarray(meta, dtype=np.float64)
    np.save(B16_DATA / f"{name}.npy", x)
    np.save(B16_DATA / f"{name}_meta.npy", attrs)
    np.save(B16_DATA / f"{name}_raw_curve.npy", raw_curve_batch(x).astype(np.float32))
    np.save(B16_DATA / f"{name}_corr_curve.npy", border_curve_batch(x).astype(np.float32))
    np.save(B16_DATA / f"{name}_plane_curve.npy", plane_curve_batch(x).astype(np.float32))
    np.save(B16_DATA / f"{name}_marg.npy", marginals_batch(x).astype(np.float32))
    if make_pairs:
        q, c = trials(attrs[:, 0])
        np.savez(B16_DATA / f"{name}_pairs.npz", quad=q, cand=c)
    info = dict(
        split=name,
        n=int(len(x)),
        seed=int(seed),
        rejected=int(rej),
        r_min=float(attrs[:, 0].min()),
        r_max=float(attrs[:, 0].max()),
        sha=sha(B16_DATA / f"{name}.npy"),
    )
    print(info, flush=True)
    return info


def save_ellipse_split(name: str, ims: list[np.ndarray], meta: list[list[float]], rej: int, seed: int, make_pairs: bool) -> dict:
    x = np.stack(ims).astype(np.uint8)
    attrs = np.asarray(meta, dtype=np.float64)
    cx_c, cy_c = axial_xy_curves_batch(x, border_correct=True)
    np.save(B16_DATA / f"{name}.npy", x)
    np.save(B16_DATA / f"{name}_meta.npy", attrs)
    np.save(B16_DATA / f"{name}_cx.npy", cx_c.astype(np.float32))
    np.save(B16_DATA / f"{name}_cy.npy", cy_c.astype(np.float32))
    if make_pairs:
        q, c = build_2d_trials(attrs[:, :2], n_trials=2048, seed=seed + 500)
        np.savez(B16_DATA / f"{name}_pairs.npz", quad=q, cand=c)
    info = dict(
        split=name,
        n=int(len(x)),
        seed=int(seed),
        rejected=int(rej),
        r_min=float(attrs[:, :2].min()),
        r_max=float(attrs[:, :2].max()),
        sha=sha(B16_DATA / f"{name}.npy"),
    )
    print(info, flush=True)
    return info


def main() -> None:
    if (B16_DATA / "data.csv").exists() and (B16_DATA / "ell_test_ood_pairs.npz").exists():
        print("B16 datasets already present.")
        return

    seen = collect_all_prior_hashes()
    init_seen = len(seen)
    renderer = CircleRenderer()
    rows = []

    # 1. gap_left (384, [12, 15)) & gap_right (384, [15, 18]) FIRST so tests get exact bin balance
    for name, seed, lo in [("gap_left", 160002, 12), ("gap_right", 160003, 15)]:
        rng = np.random.default_rng(seed)
        ims, meta, rej = [], [], 0
        for left in rng.permutation(np.repeat(np.arange(lo, lo + 3), 128)):
            for _ in range(500000):
                r = float(rng.uniform(left, left + 1))
                x = renderer.render(r)
                h = digest(x)
                if h not in seen:
                    break
                rej += 1
            else:
                raise RuntimeError(f"Exhausted {name} bin {left}")
            seen.add(h)
            ims.append(x)
            meta.append([r, 32.0, 32.0, 1.0, 0.0, 1.0])
        rows.append(save_circle_split(name, ims, meta, rej, seed, make_pairs=True))

    # 2. sc_gap_left (2048 unlabeled, [12, 15))
    rng = np.random.default_rng(160001)
    ims, meta, rej = [], [], 0
    while len(ims) < 2048:
        for _ in range(500000):
            r = float(rng.uniform(12.0, 15.0))
            x = renderer.render(r)
            h = digest(x)
            if h not in seen:
                break
            rej += 1
        else:
            raise RuntimeError("Exhausted sc_gap_left")
        seen.add(h)
        ims.append(x)
        meta.append([r, 32.0, 32.0, 1.0, 0.0, 1.0])
    rows.append(save_circle_split("sc_gap_left", ims, meta, rej, 160001, make_pairs=False))

    # 3. sc_vis_bp (4096 unlabeled, bg in [0, 0.35], pos in [26, 38], fg=1.0, r outside [12, 18]!)
    rng = np.random.default_rng(160011)
    ims, meta, rej = [], [], 0
    while len(ims) < 4096:
        # Sample r uniformly from [5, 12) U (18, 24] (lengths 7 and 6 -> total 13)
        u = float(rng.uniform(0.0, 13.0))
        r = (5.0 + u) if u < 7.0 else (18.0 + (u - 7.0))
        assert r < 12.0 or r > 18.0
        x, m = render_disk_bp(rng, r)
        h = digest(x)
        if h in seen:
            rej += 1
            continue
        seen.add(h)
        ims.append(x)
        meta.append(m)
    rows.append(save_circle_split("sc_vis_bp", ims, meta, rej, 160011, make_pairs=False))

    # 4. 2D Ellipse suite: near-circular (|log(rx/ry)| <= 0.35) vs elongated (0.45 <= |log(rx/ry)| <= 0.90)
    ell_specs = [
        ("ell_train", 6000, 160101, 0.0, 0.35, False),
        ("ell_val", 512, 160102, 0.0, 0.35, False),
        ("ell_sc_elong", 1536, 160103, 0.45, 0.90, False),
        ("ell_test_id", 512, 160104, 0.0, 0.35, True),
        ("ell_test_ood", 512, 160105, 0.45, 0.90, True),
    ]
    for name, n, seed, alo, ahi, mk_pairs in ell_specs:
        rng = np.random.default_rng(seed)
        ims, meta, rej = [], [], 0
        while len(ims) < n:
            rx = float(rng.uniform(5.0, 22.0))
            ry = float(rng.uniform(5.0, 22.0))
            ar = abs(np.log(rx / ry))
            if not (alo <= ar <= ahi):
                continue
            x = render_ellipse(rx, ry, k=8)
            h = digest(x)
            if h in seen:
                rej += 1
                continue
            seen.add(h)
            ims.append(x)
            meta.append([rx, ry, rx / ry, float(np.log(rx / ry)), float(np.pi * rx * ry)])
        rows.append(save_ellipse_split(name, ims, meta, rej, seed, make_pairs=mk_pairs))

    save_csv(B16_DATA / "data.csv", rows)
    total_new = sum(r["n"] for r in rows)
    assert len(seen) == init_seen + total_new, (len(seen), init_seen, total_new)
    print(f"Generated {total_new} hash-isolated B1.6 images (circles + ellipses). Total unique hashes: {len(seen)}")


if __name__ == "__main__":
    main()
