"""Generate strictly hash-isolated B1.9 datasets (excluding ALL 111,235 historical B1.0-B1.8 hashes, 0 collisions).

Addresses Section 10 (Strict Unseen Distributions & Preventing Historical Test Overfitting),
Direction D/E (16-ray geometry, mixed-shape domain, dual-object domain), and Direction F (non-saturated co-evolution).

Produces under B19/data/:
  1. b19_dev_val (384 images, r in [12, 18], isolated dev validation ONLY for pilots & model/readout selection)
  2. b19_multigap_test (384 images, disjoint dual gaps [8, 11) U [16, 19))
  3. b19_extrap_lo (192 images, r in [3.5, 5.0)) & b19_extrap_hi (192 images, r in (24.0, 27.5])
  4. b19_indep_render_gap (384 images, r in [12, 18], independent soft Gaussian-antialiased renderer)
  5. b19_res96_down64_gap (384 images, r in [12, 18], rendered at 96x96 and area-downsampled to 64x64)
  6. 16-ray curves for Circles, AxisEllipses, RotEllipses, Rectangles (cached cleanly under B19/data/)
  7. b19_shape_mix_{train,val,test} (1600 / 320 / 384 images mixing Circles, AxisEllipses, RotEllipses, Rectangles)
  8. b19_two_obj_{train,val,test} (1024 / 256 / 256 dual-disk images with radii (r1, r2) & separation d)
  9. B19/data/data.csv — complete SHA-256 hash & zero-collision audit across all historical + new images.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np

from B16.common import (
    B14_DIR,
    B16_DATA,
    OOD,
    border_curve_batch,
    digest,
    marginals_batch,
    plane_curve_batch,
    radii,
    raw_curve_batch,
    save_csv,
    sha,
    trials,
)
from B17.common import B17_DATA
from B17.data_b17 import render_rotated_ellipse, render_rotated_rect
from B18.common import B18_DATA
from B18.data_b18 import collect_all_105219_hashes
from B19.common import B19_DATA, multi_ray_curves_batch
from scripts.circle_render import CircleRenderer


def collect_all_111235_hashes() -> set[str]:
    seen = collect_all_105219_hashes()
    for p in sorted(B18_DATA.glob("*.npy")):
        if any(p.stem.endswith(suf) for suf in ("_meta", "_curve", "_marg", "_cx", "_cy", "_4ray", "_lags")):
            continue
        arr = np.load(p)
        if arr.ndim == 3 and arr.dtype == np.uint8 and arr.shape[1:] == (64, 64):
            for im in arr:
                seen.add(digest(im))
    assert len(seen) == 111235, f"Expected 111235 B1.0-B1.8 hashes, got {len(seen)}"
    print(f"[B19 Data] Loaded complete B1.0-B1.8 exclusion set: {len(seen):,} unique hashes.", flush=True)
    return seen


def render_soft_gaussian_circle(r: float, fg: float = 1.0, bg: float = 0.0, sigma: float = 0.45) -> np.ndarray:
    """Independent rendering mechanism: continuous erf-like smooth logistic edge profile (no supersample grid)."""
    yy, xx = np.mgrid[0:64, 0:64].astype(np.float64)
    dist = np.sqrt((xx + 0.5 - 32.0) ** 2 + (yy + 0.5 - 32.0) ** 2)
    # Smooth anti-aliased edge via logistic CDF with width sigma
    cov = 1.0 / (1.0 + np.exp(np.clip((dist - r) / sigma, -30.0, 30.0)))
    img = np.clip(bg + (fg - bg) * cov, 0.0, 1.0)
    return np.rint(img * 255.0).astype(np.uint8)


def render_res96_down64_circle(r: float) -> np.ndarray:
    """Different native rendering resolution: 96x96 (scaled radius 1.5*r) area-averaged to 64x64 via 192x192 LCM grid."""
    # Exact 96x96 pixel grid with 4x4 subsampling -> 96x96 uint8 image -> box-filter to 64x64
    yy, xx = np.mgrid[0:96, 0:96].astype(np.float64)
    # 4x4 supersample on 96x96
    offs = (np.arange(4) + 0.5) / 4.0
    r96 = r * 1.5
    acc = np.zeros((96, 96), dtype=np.float64)
    for oy in offs:
        for ox in offs:
            d2 = (xx + ox - 48.0) ** 2 + (yy + oy - 48.0) ** 2
            acc += (d2 <= r96 * r96)
    img96 = acc / 16.0
    # Area-preserving resample 96x96 -> 64x64 via 192x192 (repeat 2x, block-average 3x3)
    up = np.repeat(np.repeat(img96, 2, axis=0), 2, axis=1)
    img64 = up.reshape(64, 3, 64, 3).mean(axis=(1, 3))
    return np.rint(np.clip(img64, 0.0, 1.0) * 255.0).astype(np.uint8)


def render_two_disks(r1: float, r2: float, d: float, angle: float) -> np.ndarray:
    """Render two non-overlapping solid disks centered symmetrically at +- (d/2)*(cos, sin) with 4x4 supersampling."""
    yy, xx = np.mgrid[0:64, 0:64].astype(np.float64)
    c1x = 32.0 - 0.5 * d * math.cos(angle)
    c1y = 32.0 - 0.5 * d * math.sin(angle)
    c2x = 32.0 + 0.5 * d * math.cos(angle)
    c2y = 32.0 + 0.5 * d * math.sin(angle)
    offs = (np.arange(4) + 0.5) / 4.0
    acc = np.zeros((64, 64), dtype=np.float64)
    for oy in offs:
        for ox in offs:
            px = xx + ox
            py = yy + oy
            in1 = ((px - c1x) ** 2 + (py - c1y) ** 2) <= r1 * r1
            in2 = ((px - c2x) ** 2 + (py - c2y) ** 2) <= r2 * r2
            acc += (in1 | in2)
    return np.rint(np.clip(acc / 16.0, 0.0, 1.0) * 255.0).astype(np.uint8)


def save_circle_b19(name: str, ims: list[np.ndarray], meta: list[list[float]], rej: int, seed: int) -> dict:
    x = np.stack(ims).astype(np.uint8)
    attrs = np.asarray(meta, dtype=np.float64)
    np.save(B19_DATA / f"{name}.npy", x)
    np.save(B19_DATA / f"{name}_meta.npy", attrs)
    np.save(B19_DATA / f"{name}_raw_curve.npy", raw_curve_batch(x).astype(np.float32))
    np.save(B19_DATA / f"{name}_corr_curve.npy", border_curve_batch(x).astype(np.float32))
    np.save(B19_DATA / f"{name}_plane_curve.npy", plane_curve_batch(x).astype(np.float32))
    np.save(B19_DATA / f"{name}_marg.npy", marginals_batch(x).astype(np.float32))
    qa, ca = trials(attrs[:, 0], kind="add", seed=seed % 100000)
    np.savez(B19_DATA / f"{name}_pairs.npz", quad=qa, cand=ca)
    qm, cm = trials(attrs[:, 0], kind="mul", seed=(seed + 777) % 100000)
    np.savez(B19_DATA / f"{name}_ratio_pairs.npz", quad=qm, cand=cm)
    info = dict(
        split=name, n=int(len(x)), seed=int(seed), rejected=int(rej),
        r_min=round(float(attrs[:, 0].min()), 4), r_max=round(float(attrs[:, 0].max()), 4),
        sha=sha(B19_DATA / f"{name}.npy"),
    )
    print(f"  saved {name:24s}: n={info['n']:4d} rej={rej:4d} r=[{info['r_min']:.2f}, {info['r_max']:.2f}]", flush=True)
    return info


def main(overwrite: bool = False) -> None:
    if (not overwrite) and (B19_DATA / "data.csv").exists() and (B19_DATA / "b19_two_obj_test.npy").exists():
        print("[B19 Data] All B19 datasets already exist (pass --fresh to regenerate).", flush=True)
        return

    seen = collect_all_111235_hashes()
    init_seen = len(seen)
    renderer = CircleRenderer()
    rows = []

    # 1. Isolated dev validation split for pilots & readout selection (NEVER formal test!)
    rng = np.random.default_rng(190001)
    ims, meta, rej = [], [], 0
    for left in rng.permutation(np.repeat(np.arange(12, 18), 64)):
        while True:
            r = float(rng.uniform(left, left + 1.0))
            x = renderer.render(r)
            h = digest(x)
            if h not in seen:
                break
            rej += 1
        seen.add(h); ims.append(x); meta.append([r, 32.0, 32.0, 1.0, 0.0, 1.0])
    rows.append(save_circle_b19("b19_dev_val", ims, meta, rej, 190001))

    # 2. Brand-new disjoint dual-gap holdout: [8, 11) U [16, 19) (384 images: 6 bins x 64)
    rng = np.random.default_rng(190002)
    ims, meta, rej = [], [], 0
    bins = np.repeat(np.array([8, 9, 10, 16, 17, 18]), 64)
    for left in rng.permutation(bins):
        while True:
            r = float(rng.uniform(left, left + 1.0))
            x = renderer.render(r)
            h = digest(x)
            if h not in seen:
                break
            rej += 1
        seen.add(h); ims.append(x); meta.append([r, 32.0, 32.0, 1.0, 0.0, 1.0])
    rows.append(save_circle_b19("b19_multigap_test", ims, meta, rej, 190002))

    # 3. Strict lower & upper boundary extrapolation: [3.5, 5.0) & (24.0, 27.5]
    # Note: CircleRenderer supports up to 24.0; for [3.5, 5.0) and (24.0, 27.5] use exact 16x16 subpixel supersampling
    def render_exact_circle(r: float) -> np.ndarray:
        yy, xx = np.mgrid[0:64, 0:64].astype(np.float64)
        offs = (np.arange(16) + 0.5) / 16.0
        acc = np.zeros((64, 64), dtype=np.float64)
        r2 = r * r
        for oy in offs:
            dy2 = (yy + oy - 32.0) ** 2
            for ox in offs:
                acc += (dy2 + (xx + ox - 32.0) ** 2 <= r2)
        return np.rint(np.clip(acc / 256.0, 0.0, 1.0) * 255.0).astype(np.uint8)

    for split_name, lo, hi, n_cnt, sd in [
        ("b19_extrap_lo", 3.5, 5.0, 192, 190003),
        ("b19_extrap_hi", 24.05, 27.5, 192, 190004),
    ]:
        rng = np.random.default_rng(sd)
        ims, meta, rej = [], [], 0
        while len(ims) < n_cnt:
            r = float(rng.uniform(lo, hi))
            x = render_exact_circle(r)
            h = digest(x)
            if h in seen:
                rej += 1
                continue
            seen.add(h); ims.append(x); meta.append([r, 32.0, 32.0, 1.0, 0.0, 1.0])
        rows.append(save_circle_b19(split_name, ims, meta, rej, sd))

    # 4. Independent smooth Gaussian-antialiased renderer in [12, 18]
    rng = np.random.default_rng(190005)
    ims, meta, rej = [], [], 0
    for left in rng.permutation(np.repeat(np.arange(12, 18), 64)):
        while True:
            r = float(rng.uniform(left, left + 1.0))
            fg = float(rng.uniform(0.75, 1.0))
            bg = float(rng.uniform(0.0, 0.15))
            x = render_soft_gaussian_circle(r, fg=fg, bg=bg, sigma=0.45)
            h = digest(x)
            if h not in seen:
                break
            rej += 1
        seen.add(h); ims.append(x); meta.append([r, 32.0, 32.0, fg, bg, fg - bg])
    rows.append(save_circle_b19("b19_indep_render_gap", ims, meta, rej, 190005))

    # 5. Different native resolution (96x96 -> 64x64) in [12, 18]
    rng = np.random.default_rng(190006)
    ims, meta, rej = [], [], 0
    for left in rng.permutation(np.repeat(np.arange(12, 18), 64)):
        while True:
            r = float(rng.uniform(left, left + 1.0))
            x = render_res96_down64_circle(r)
            h = digest(x)
            if h not in seen:
                break
            rej += 1
        seen.add(h); ims.append(x); meta.append([r, 32.0, 32.0, 1.0, 0.0, 1.0])
    rows.append(save_circle_b19("b19_res96_down64_gap", ims, meta, rej, 190006))

    # 6. Mixed-shape dataset (Circles=0, AxisEllipses=1, RotEllipses=2, Rectangles=3)
    # Used for Direction D active verification, Direction E5 mixed-shape, and Direction F non-saturated co-evolution!
    for split_name, n_per_cls, sd, unseen_mode in [
        ("b19_shape_mix_train", 384, 190101, False),
        ("b19_shape_mix_val", 96, 190102, False),
        ("b19_shape_mix_test", 96, 190103, True),
    ]:
        rng = np.random.default_rng(sd)
        ims, meta, rej = [], [], 0
        # meta columns: [cls_id, r_maj, r_min, theta, log_ar]
        for cls_id in range(4):
            got = 0
            while got < n_per_cls:
                if cls_id == 0:  # Circle
                    r = float(rng.uniform(12.0, 18.0) if unseen_mode else (rng.uniform(5.5, 11.8) if rng.random() < 0.5 else rng.uniform(18.2, 22.5)))
                    x = renderer.render(r)
                    m = [0.0, r, r, 0.0, 0.0]
                elif cls_id == 1:  # AxisEllipse
                    rx = float(rng.uniform(6.0, 20.0))
                    ry = float(rng.uniform(6.0, 20.0))
                    ar = abs(math.log(rx / ry))
                    if (not unseen_mode and not (0.25 <= ar <= 0.65)) or (unseen_mode and not (0.68 <= ar <= 1.05)):
                        continue
                    x = render_rotated_ellipse(rx, ry, 0.0, k=8)
                    rmaj, rmin = max(rx, ry), min(rx, ry)
                    th = 0.0 if rx >= ry else math.pi / 2.0
                    m = [1.0, rmaj, rmin, th, math.log(rmaj / rmin)]
                elif cls_id == 2:  # RotEllipse
                    rx = float(rng.uniform(6.0, 19.5))
                    ry = float(rng.uniform(6.0, 19.5))
                    ar = abs(math.log(rx / ry))
                    if not (0.30 <= ar <= 0.85):
                        continue
                    th = float(rng.uniform(math.pi / 3.0, 2.0 * math.pi / 3.0)) if unseen_mode else float(rng.uniform(0.0, math.pi / 3.0) if rng.random() < 0.5 else rng.uniform(2.0 * math.pi / 3.0, math.pi))
                    x = render_rotated_ellipse(rx, ry, th, k=8)
                    rmaj, rmin = max(rx, ry), min(rx, ry)
                    th_maj = th if rx >= ry else (th + math.pi / 2.0) % math.pi
                    m = [2.0, rmaj, rmin, th_maj, math.log(rmaj / rmin)]
                else:  # Rotated Solid Rectangle
                    hx = float(rng.uniform(5.5, 18.5))
                    hy = float(rng.uniform(5.5, 18.5))
                    ar = abs(math.log(hx / hy))
                    if not (0.25 <= ar <= 0.80):
                        continue
                    th = float(rng.uniform(math.pi / 4.0, math.pi / 2.0)) if unseen_mode else float(rng.uniform(0.0, math.pi / 4.0) if rng.random() < 0.5 else rng.uniform(math.pi / 2.0, math.pi))
                    x = render_rotated_rect(hx, hy, th, k=8)
                    rmaj, rmin = max(hx, hy), min(hx, hy)
                    th_maj = th if hx >= hy else (th + math.pi / 2.0) % math.pi
                    m = [3.0, rmaj, rmin, th_maj, math.log(rmaj / rmin)]
                h = digest(x)
                if h in seen:
                    rej += 1
                    continue
                seen.add(h); ims.append(x); meta.append(m); got += 1
        x_arr = np.stack(ims).astype(np.uint8)
        m_arr = np.asarray(meta, dtype=np.float64)
        c16, lags16 = multi_ray_curves_batch(x_arr, n_rays=16, n_lags=32, border_mode="plane")
        np.save(B19_DATA / f"{split_name}.npy", x_arr)
        np.save(B19_DATA / f"{split_name}_meta.npy", m_arr)
        np.save(B19_DATA / f"{split_name}_16ray.npy", c16)
        np.save(B19_DATA / "sixteen_ray_lags.npy", lags16)
        info = dict(
            split=split_name, n=int(len(x_arr)), seed=int(sd), rejected=int(rej),
            r_min=round(float(m_arr[:, 2].min()), 4), r_max=round(float(m_arr[:, 1].max()), 4),
            sha=sha(B19_DATA / f"{split_name}.npy"),
        )
        rows.append(info)
        print(f"  saved {split_name:24s}: n={info['n']:4d} rej={rej:4d}", flush=True)

    # 7. Dual-object relational domain (two solid disks: r1, r2, separation d, ratio r2/r1)
    for split_name, n_cnt, sd, unseen_d in [
        ("b19_two_obj_train", 1024, 190201, False),
        ("b19_two_obj_val", 256, 190202, False),
        ("b19_two_obj_test", 256, 190203, True),
    ]:
        rng = np.random.default_rng(sd)
        ims, meta, rej = [], [], 0
        while len(ims) < n_cnt:
            r1 = float(rng.uniform(4.0, 9.0))
            r2 = float(rng.uniform(4.0, 9.0))
            if r1 < r2:
                r1, r2 = r2, r1  # canonical ordering r1 >= r2 for unambiguous evaluation
            # Non-overlapping inside 64x64 with margin >= 3 px:
            d_min = r1 + r2 + 2.5
            d_max = min(56.0 - 2.0 * r1, 34.0)
            if d_max <= d_min + 1.0:
                continue
            if unseen_d:
                # Hold out mid separation band [21, 27]
                d = float(rng.uniform(max(d_min, 21.0), min(d_max, 27.0)))
                if not (21.0 <= d <= 27.0 and d >= d_min and d <= d_max):
                    continue
            else:
                d = float(rng.uniform(d_min, d_max))
                if 21.0 <= d <= 27.0:
                    continue
            ang = float(rng.uniform(0.0, math.pi))
            x = render_two_disks(r1, r2, d, ang)
            h = digest(x)
            if h in seen:
                rej += 1
                continue
            seen.add(h); ims.append(x)
            meta.append([r1, r2, d, r1 / r2, ang])
        x_arr = np.stack(ims).astype(np.uint8)
        m_arr = np.asarray(meta, dtype=np.float64)
        c16, _ = multi_ray_curves_batch(x_arr, n_rays=16, n_lags=32, border_mode="plane")
        np.save(B19_DATA / f"{split_name}.npy", x_arr)
        np.save(B19_DATA / f"{split_name}_meta.npy", m_arr)
        np.save(B19_DATA / f"{split_name}_16ray.npy", c16)
        info = dict(
            split=split_name, n=int(len(x_arr)), seed=int(sd), rejected=int(rej),
            r_min=round(float(m_arr[:, 2].min()), 4), r_max=round(float(m_arr[:, 2].max()), 4),
            sha=sha(B19_DATA / f"{split_name}.npy"),
        )
        rows.append(info)
        print(f"  saved {split_name:24s}: n={info['n']:4d} rej={rej:4d} d=[{info['r_min']:.2f}, {info['r_max']:.2f}]", flush=True)

    # 8. Precompute 16-ray curves for existing 4 geometry domains (strictly read-only inputs, saved under B19/data/)
    print("[B19 Data] Precomputing 16-ray curves for Direction D & E (read-only inputs)...", flush=True)
    ray_sources = [
        ("circles_tr", np.load(B14_DIR / "pilot_train.npy")[:1024]),
        ("circles_va", np.load(B14_DIR / "pilot_val.npy")[:384]),
        ("axisell_tr", np.concatenate([np.load(B16_DATA / "ell_train.npy")[:640], np.load(B17_DATA / "ell2_sc_mid.npy")[:384]], 0)),
        ("axisell_va", np.load(B17_DATA / "ell2_test_mid.npy")[:384]),
        ("rotell_tr", np.concatenate([np.load(B17_DATA / "ell3_train.npy")[:512], np.load(B17_DATA / "ell3_sc_pool.npy")[:512]], 0)),
        ("rotell_va", np.concatenate([np.load(B17_DATA / "ell3_val.npy")[:192], np.load(B17_DATA / "ell3_sc_pool.npy")[1024:1216]], 0)),
        ("rotell_te", np.load(B17_DATA / "ell3_test_unseen_angle.npy")[:384]),
        ("rect_tr", np.load(B18_DATA / "b18_rect_rot_train.npy")[:1024]),
        ("rect_va", np.load(B18_DATA / "b18_rect_rot_val.npy")[:384]),
        ("rect_te", np.load(B18_DATA / "b18_rect_test.npy")[:384]),
    ]
    for rkey, x_arr in ray_sources:
        c16, lags16 = multi_ray_curves_batch(x_arr, n_rays=16, n_lags=32, border_mode="plane")
        np.save(B19_DATA / f"ray16_{rkey}.npy", c16)
    np.save(B19_DATA / "sixteen_ray_lags.npy", lags16)

    save_csv(B19_DATA / "data.csv", rows)
    total_new = sum(r["n"] for r in rows)
    assert len(seen) == init_seen + total_new, (len(seen), init_seen, total_new)
    print(f"[B19 Data] Generated {total_new:,} hash-isolated B1.9 images. Grand total unique hashes: {len(seen):,} (0 collisions!).", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fresh", action="store_true")
    args = ap.parse_args()
    main(overwrite=args.fresh)
