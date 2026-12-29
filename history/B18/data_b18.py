"""Generate hash-isolated B1.8 datasets (strictly excluding ALL 105,219 historical B1.0-B1.7 unique hashes).

Produces under B18/data/:
  1. b18_newgap_test.npy (384 images, r in [8.0, 12.0) — brand-new gap mechanism NEVER used in B1.4-B1.7 or pilot!)
     + additive & ratio 4-tuple pairs + curves
  2. Multiplicative ratio 4-tuple pairs (*_ratio_pairs.npz) for core circle test sets so raw-scale additive
     and log-scale multiplicative relational transfer are strictly evaluated without conflation (Constraint #14).
  3. b18_rect_train (2,048), b18_rect_val (384), b18_rect_test (384) — rotated & axis-aligned solid rectangles
     with 4-ray curves for Direction E (separable rectangle candidate) & Direction F (multidimensional boundary).
  4. B18/data/data.csv — complete SHA-256 hash & collision audit (0 collisions across 105,219 + new images).
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np

from B16.common import (
    B14_DATA,
    B15_DATA,
    B16_DATA,
    border_curve_batch,
    digest,
    marginals_batch,
    plane_curve_batch,
    raw_curve_batch,
    save_csv,
    sha,
    trials,
)
from B17.common import B17_DATA, four_ray_curves_batch
from B17.data_b17 import collect_all_90499_hashes, render_rotated_rect
from B18.common import B18_DATA, load_b17_or_old_test
from scripts.circle_render import CircleRenderer


def collect_all_105219_hashes() -> set[str]:
    seen = collect_all_90499_hashes()
    for p in sorted(B17_DATA.glob("*.npy")):
        if any(p.stem.endswith(suf) for suf in ("_meta", "_curve", "_marg", "_cx", "_cy", "_4ray", "_lags")):
            continue
        arr = np.load(p)
        if arr.ndim == 3 and arr.dtype == np.uint8 and arr.shape[1:] == (64, 64):
            for im in arr:
                seen.add(digest(im))
    assert len(seen) == 105219, f"Expected 105219 B1.0-B1.7 hashes, got {len(seen)}"
    print(f"Loaded complete B1.0-B1.7 exclusion set: {len(seen):,} unique hashes.", flush=True)
    return seen


def save_circle_b18(name: str, ims: list[np.ndarray], meta: list[list[float]], rej: int, seed: int) -> dict:
    x = np.stack(ims).astype(np.uint8)
    attrs = np.asarray(meta, dtype=np.float64)
    np.save(B18_DATA / f"{name}.npy", x)
    np.save(B18_DATA / f"{name}_meta.npy", attrs)
    np.save(B18_DATA / f"{name}_raw_curve.npy", raw_curve_batch(x).astype(np.float32))
    np.save(B18_DATA / f"{name}_corr_curve.npy", border_curve_batch(x).astype(np.float32))
    np.save(B18_DATA / f"{name}_plane_curve.npy", plane_curve_batch(x).astype(np.float32))
    np.save(B18_DATA / f"{name}_marg.npy", marginals_batch(x).astype(np.float32))
    qa, ca = trials(attrs[:, 0], kind="add", seed=seed % 100000)
    np.savez(B18_DATA / f"{name}_pairs.npz", quad=qa, cand=ca)
    qm, cm = trials(attrs[:, 0], kind="mul", seed=(seed + 777) % 100000)
    np.savez(B18_DATA / f"{name}_ratio_pairs.npz", quad=qm, cand=cm)
    info = dict(
        split=name,
        n=int(len(x)),
        seed=int(seed),
        rejected=int(rej),
        r_min=round(float(attrs[:, 0].min()), 4),
        r_max=round(float(attrs[:, 0].max()), 4),
        sha=sha(B18_DATA / f"{name}.npy"),
    )
    print(f"  saved {name:20s}: n={info['n']:4d} rej={rej:4d} r=[{info['r_min']:.2f}, {info['r_max']:.2f}]", flush=True)
    return info


def save_rect_b18(name: str, ims: list[np.ndarray], meta: list[list[float]], rej: int, seed: int) -> dict:
    x = np.stack(ims).astype(np.uint8)
    attrs = np.asarray(meta, dtype=np.float64)
    rays, lags = four_ray_curves_batch(x, border_mode="plane")
    np.save(B18_DATA / f"{name}.npy", x)
    np.save(B18_DATA / f"{name}_meta.npy", attrs)
    np.save(B18_DATA / f"{name}_4ray.npy", rays)
    np.save(B18_DATA / "four_ray_lags.npy", lags)
    info = dict(
        split=name,
        n=int(len(x)),
        seed=int(seed),
        rejected=int(rej),
        r_min=round(float(attrs[:, :2].min()), 4),
        r_max=round(float(attrs[:, :2].max()), 4),
        sha=sha(B18_DATA / f"{name}.npy"),
    )
    print(f"  saved {name:20s}: n={info['n']:4d} rej={rej:4d} axes=[{info['r_min']:.2f}, {info['r_max']:.2f}]", flush=True)
    return info


def main(overwrite: bool = False) -> None:
    if (not overwrite) and (B18_DATA / "data.csv").exists() and (B18_DATA / "b18_rect_test.npy").exists():
        print("B18 datasets already present (pass --fresh to regenerate).")
        return

    seen = collect_all_105219_hashes()
    init_seen = len(seen)
    renderer = CircleRenderer()
    rows = []

    # 1. Brand-new unseen gap mechanism: b18_newgap_test [8.0, 12.0) (384 images, balanced 4 bins x 96)
    # Training support for this regime is [5, 8) U [12, 24] — NEVER targeted during B1.4-B1.7 or B1.8 pilot!
    rng = np.random.default_rng(180001)
    ims, meta, rej = [], [], 0
    for left in rng.permutation(np.repeat(np.arange(8, 12), 96)):
        while True:
            r = float(rng.uniform(left, left + 1.0))
            x = renderer.render(r)
            h = digest(x)
            if h not in seen:
                break
            rej += 1
        seen.add(h); ims.append(x); meta.append([r, 32.0, 32.0, 1.0, 0.0, 1.0])
    rows.append(save_circle_b18("b18_newgap_test", ims, meta, rej, 180001))

    # 2. Pre-generate multiplicative ratio 4-tuple trials for core circle test sets
    for tname, tseed in [
        ("pilot_val_gap", 181001),
        ("fresh", 181002),
        ("gap_left", 181003),
        ("gap_right", 181004),
        ("gap", 181005),
        ("gap_extrap_lo", 181006),
        ("gap_extrap_hi", 181007),
        ("indep_render_fresh", 181008),
        ("vis_gap_combo", 181009),
        ("disk", 181010),
        ("background", 181011),
        ("foreground", 181012),
        ("contrast", 181013),
        ("gradient", 181014),
        ("position", 181015),
        ("mixed", 181016),
    ]:
        r_te, _, _, _, _, _ = load_b17_or_old_test(tname)
        qm, cm = trials(r_te, kind="mul", seed=tseed)
        np.savez(B18_DATA / f"{tname}_ratio_pairs.npz", quad=qm, cand=cm)

    # 3. Solid Rectangles Suite (axis-aligned & rotated) for Direction E (C6_2D_RectSeparable) & Direction F
    # Axis-aligned train/val/test (theta = 0) + rotated test (unseen angles [30, 60) deg)
    rect_specs = [
        ("b18_rect_axis_train", 2048, 180201, 0.0, 0.45, False),
        ("b18_rect_axis_val", 384, 180202, 0.0, 0.45, False),
        ("b18_rect_axis_ood", 384, 180203, 0.50, 0.90, False),
        ("b18_rect_rot_train", 2048, 180204, 0.0, 0.55, True),
        ("b18_rect_rot_val", 384, 180205, 0.0, 0.55, True),
        ("b18_rect_test", 384, 180206, 0.30, 0.80, True),
    ]
    for name, n, seed, alo, ahi, rotated in rect_specs:
        rng = np.random.default_rng(seed)
        ims, meta, rej = [], [], 0
        while len(ims) < n:
            hx = float(rng.uniform(5.5, 19.0))
            hy = float(rng.uniform(5.5, 19.0))
            ar = abs(math.log(hx / hy))
            if not (alo <= ar <= ahi):
                continue
            if rotated:
                if name == "b18_rect_test":
                    # Strictly held-out angle band [pi/4, pi/2) (45° - 90°)
                    th = float(rng.uniform(math.pi / 4.0, math.pi / 2.0))
                else:
                    # Training angles in [0, pi/4) U [pi/2, pi)
                    u = float(rng.uniform(0.0, 0.75 * math.pi))
                    th = u if u < math.pi / 4.0 else (u + math.pi / 4.0)
            else:
                th = 0.0
            x = render_rotated_rect(hx, hy, th, k=8)
            h = digest(x)
            if h in seen:
                rej += 1
                continue
            seen.add(h); ims.append(x)
            r_maj, r_min = max(hx, hy), min(hx, hy)
            meta.append([hx, hy, th, math.log(r_maj / r_min), r_maj, r_min])
        rows.append(save_rect_b18(name, ims, meta, rej, seed))

    save_csv(B18_DATA / "data.csv", rows)
    total_new = sum(r["n"] for r in rows)
    assert len(seen) == init_seen + total_new, (len(seen), init_seen, total_new)
    print(f"Generated {total_new:,} hash-isolated B1.8 images. Grand total unique hashes: {len(seen):,} (0 collisions).", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fresh", action="store_true")
    args = ap.parse_args()
    main(overwrite=args.fresh)
