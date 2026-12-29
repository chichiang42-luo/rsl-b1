"""Phase 4 (Data Module): Generate strictly hash-isolated B1.7 datasets (excluding all 90,499 B1.0-B1.6 hashes).

Covers:
  - Isolated pilot validation splits (pilot_val_gap, pilot_val_vis) — NEVER overlap formal tests
  - Mirror gap pool (sc_gap_right [15,18]), true extrapolation (gap_extrap_lo, gap_extrap_hi),
    independent analytical AA renderer (indep_render_fresh), unseen visual x radius combo (vis_gap_combo)
  - Direction C unseen nonlinear background & local illumination (vis_nonlin_bg, vis_local_illum)
  - Direction E Level 2 extreme-OOD axis-aligned ellipses, Level 3/4 rotated+translated ellipses with
    held-out angle band [60°, 120°), and Level 5 exploratory solid rectangles (applicability boundary).
"""
from __future__ import annotations

import math
from pathlib import Path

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
from B16.data_new import build_2d_trials, render_ellipse
from B17.common import B17_DATA, four_ray_curves_batch
from scripts.circle_render import CircleRenderer
from scripts.stage_b1_3.base import F as B13_F, read as b13_read
from scripts.stage_b1_3.validation import prior


def collect_all_90499_hashes() -> set[str]:
    seen = set(prior())
    for p in sorted(B13_F.glob("*.json")):
        seen.update(b13_read(p)["hashes"])
    for folder in (B14_DATA, B15_DATA, B16_DATA):
        for p in sorted(folder.glob("*.npy")):
            if any(p.stem.endswith(suf) for suf in ("_meta", "_curve", "_marg", "_cx", "_cy", "_4ray")) or p.stem == "low":
                continue
            arr = np.load(p)
            if arr.ndim == 3 and arr.dtype == np.uint8 and arr.shape[1:] == (64, 64):
                for im in arr:
                    seen.add(digest(im))
    assert len(seen) == 90499, f"Expected 90499 historical unique hashes, got {len(seen)}"
    print(f"Loaded complete historical exclusion set: {len(seen):,} hashes (B1.0-B1.6)", flush=True)
    return seen


def render_disk_supersample(r: float, cx: float = 32.0, cy: float = 32.0, fg: float = 1.0, bg: float = 0.0, k: int = 8) -> np.ndarray:
    a = (np.arange(64 * k) + 0.5) / k
    disk = ((a - cx) ** 2 + (a[:, None] - cy) ** 2 <= r * r).reshape(64, k, 64, k).mean((1, 3))
    return np.floor(255.0 * np.clip(bg + (fg - bg) * disk, 0.0, 1.0) + 0.5).astype("uint8")


def render_disk_analytical_aa(r: float, cx: float = 32.0, cy: float = 32.0) -> np.ndarray:
    """Completely independent analytical signed-distance AA renderer (zero shared code with CircleRenderer)."""
    yy, xx = np.mgrid[0:64, 0:64]
    dist = np.sqrt((xx + 0.5 - cx) ** 2 + (yy + 0.5 - cy) ** 2)
    cov = np.clip(0.5 + (r - dist), 0.0, 1.0)
    return np.floor(255.0 * cov + 0.5).astype("uint8")


def render_disk_complex_vis(rng: np.random.Generator, r: float, mode: str) -> tuple[np.ndarray, list[float]]:
    k = 8
    a = (np.arange(64 * k) + 0.5) / k
    yy, xx = np.mgrid[0:64, 0:64]
    u = (xx + 0.5 - 32.0) / 32.0
    v = (yy + 0.5 - 32.0) / 32.0

    if mode == "combo":
        cx, cy = rng.uniform(26.0, 38.0, 2)
        bg = float(rng.uniform(0.0, 0.30))
        fg = float(rng.uniform(0.55, 0.95))
        gx, gy = rng.uniform(-0.08, 0.08, 2)
        disk = ((a - cx) ** 2 + (a[:, None] - cy) ** 2 <= r * r).reshape(64, k, 64, k).mean((1, 3))
        img = bg + gx * u + gy * v + (fg - bg) * disk
    elif mode == "nonlin_bg":
        cx, cy = 32.0, 32.0
        bg = float(rng.uniform(0.05, 0.25))
        fg = float(rng.uniform(0.75, 1.0))
        c2 = float(rng.uniform(-0.12, 0.12))
        disk = ((a - cx) ** 2 + (a[:, None] - cy) ** 2 <= r * r).reshape(64, k, 64, k).mean((1, 3))
        img = bg + c2 * (u * u + v * v) + (fg - bg) * disk
    elif mode == "local_illum":
        cx, cy = 32.0, 32.0
        bg = float(rng.uniform(0.05, 0.20))
        fg = float(rng.uniform(0.65, 0.95))
        phi = float(rng.uniform(0, 2 * math.pi))
        illum = 0.78 + 0.22 * np.cos(math.pi * u + phi) * np.cos(0.7 * math.pi * v)
        disk = ((a - cx) ** 2 + (a[:, None] - cy) ** 2 <= r * r).reshape(64, k, 64, k).mean((1, 3))
        img = illum * (bg + (fg - bg) * disk)
    elif mode == "pilot_vis":
        cx, cy = rng.uniform(26.0, 38.0, 2)
        bg = float(rng.uniform(0.0, 0.35))
        fg = float(rng.uniform(0.45, 1.0))
        if fg - bg < 0.20:
            fg = min(1.0, bg + 0.35)
        gx, gy = rng.uniform(-0.10, 0.10, 2)
        disk = ((a - cx) ** 2 + (a[:, None] - cy) ** 2 <= r * r).reshape(64, k, 64, k).mean((1, 3))
        img = bg + gx * u + gy * v + (fg - bg) * disk
    else:
        raise ValueError(mode)
    x = np.floor(255.0 * np.clip(img, 0.0, 1.0) + 0.5).astype("uint8")
    return x, [float(r), float(cx), float(cy), float(fg), float(bg), float(fg - bg)]


def render_rotated_ellipse(
    r_maj: float, r_min: float, theta: float, cx: float = 32.0, cy: float = 32.0, fg: float = 1.0, bg: float = 0.0, k: int = 8
) -> np.ndarray:
    a = (np.arange(64 * k) + 0.5) / k
    dx = a[None, :] - cx
    dy = a[:, None] - cy
    ct, st = math.cos(theta), math.sin(theta)
    xr = ct * dx + st * dy
    yr = -st * dx + ct * dy
    mask = ((xr / r_maj) ** 2 + (yr / r_min) ** 2 <= 1.0).reshape(64, k, 64, k).mean((1, 3))
    return np.floor(255.0 * np.clip(bg + (fg - bg) * mask, 0.0, 1.0) + 0.5).astype("uint8")


def render_rotated_rect(
    hx: float, hy: float, theta: float, cx: float = 32.0, cy: float = 32.0, k: int = 8
) -> np.ndarray:
    a = (np.arange(64 * k) + 0.5) / k
    dx = a[None, :] - cx
    dy = a[:, None] - cy
    ct, st = math.cos(theta), math.sin(theta)
    xr = ct * dx + st * dy
    yr = -st * dx + ct * dy
    mask = ((np.abs(xr) <= hx) & (np.abs(yr) <= hy)).reshape(64, k, 64, k).mean((1, 3))
    return np.floor(255.0 * mask + 0.5).astype("uint8")


def save_circle_split(name: str, ims: list[np.ndarray], meta: list[list[float]], rej: int, seed: int, make_pairs: bool) -> dict:
    x = np.stack(ims).astype(np.uint8)
    attrs = np.asarray(meta, dtype=np.float64)
    np.save(B17_DATA / f"{name}.npy", x)
    np.save(B17_DATA / f"{name}_meta.npy", attrs)
    np.save(B17_DATA / f"{name}_raw_curve.npy", raw_curve_batch(x).astype(np.float32))
    np.save(B17_DATA / f"{name}_corr_curve.npy", border_curve_batch(x).astype(np.float32))
    np.save(B17_DATA / f"{name}_plane_curve.npy", plane_curve_batch(x).astype(np.float32))
    np.save(B17_DATA / f"{name}_marg.npy", marginals_batch(x).astype(np.float32))
    if make_pairs:
        q, c = trials(attrs[:, 0], seed=seed % 100000)
        np.savez(B17_DATA / f"{name}_pairs.npz", quad=q, cand=c)
    info = dict(
        split=name,
        n=int(len(x)),
        seed=int(seed),
        rejected=int(rej),
        r_min=float(attrs[:, 0].min()),
        r_max=float(attrs[:, 0].max()),
        sha=sha(B17_DATA / f"{name}.npy"),
    )
    print(f"  saved {name:22s}: n={info['n']:4d} rej={rej:5d} r=[{info['r_min']:.2f}, {info['r_max']:.2f}]", flush=True)
    return info


def save_ell2_split(name: str, ims: list[np.ndarray], meta: list[list[float]], rej: int, seed: int, make_pairs: bool) -> dict:
    x = np.stack(ims).astype(np.uint8)
    attrs = np.asarray(meta, dtype=np.float64)
    cx_c, cy_c = axial_xy_curves_batch(x, border_correct=True)
    rays, lags = four_ray_curves_batch(x, border_mode="plane")
    np.save(B17_DATA / f"{name}.npy", x)
    np.save(B17_DATA / f"{name}_meta.npy", attrs)
    np.save(B17_DATA / f"{name}_cx.npy", cx_c.astype(np.float32))
    np.save(B17_DATA / f"{name}_cy.npy", cy_c.astype(np.float32))
    np.save(B17_DATA / f"{name}_4ray.npy", rays)
    np.save(B17_DATA / "four_ray_lags.npy", lags)
    if make_pairs:
        q, c = build_2d_trials(attrs[:, :2], n_trials=2048, seed=seed + 500)
        np.savez(B17_DATA / f"{name}_pairs.npz", quad=q, cand=c)
    info = dict(
        split=name,
        n=int(len(x)),
        seed=int(seed),
        rejected=int(rej),
        r_min=float(attrs[:, :2].min()),
        r_max=float(attrs[:, :2].max()),
        sha=sha(B17_DATA / f"{name}.npy"),
    )
    print(f"  saved {name:22s}: n={info['n']:4d} rej={rej:5d}", flush=True)
    return info


def save_rot_split(name: str, ims: list[np.ndarray], meta: list[list[float]], rej: int, seed: int) -> dict:
    x = np.stack(ims).astype(np.uint8)
    attrs = np.asarray(meta, dtype=np.float64)
    rays, lags = four_ray_curves_batch(x, border_mode="plane")
    np.save(B17_DATA / f"{name}.npy", x)
    np.save(B17_DATA / f"{name}_meta.npy", attrs)
    np.save(B17_DATA / f"{name}_4ray.npy", rays)
    np.save(B17_DATA / "four_ray_lags.npy", lags)
    info = dict(
        split=name,
        n=int(len(x)),
        seed=int(seed),
        rejected=int(rej),
        r_min=float(attrs[:, :2].min()),
        r_max=float(attrs[:, :2].max()),
        sha=sha(B17_DATA / f"{name}.npy"),
    )
    print(f"  saved {name:22s}: n={info['n']:4d} rej={rej:5d}", flush=True)
    return info


def main() -> None:
    if (B17_DATA / "data.csv").exists() and (B17_DATA / "shape5_rect_test.npy").exists():
        print("B17 datasets already present.")
        return

    seen = collect_all_90499_hashes()
    init_seen = len(seen)
    renderer = CircleRenderer()
    rows = []

    # 1. Isolated pilot validation splits (NEVER touch formal test sets!)
    rng = np.random.default_rng(170091)
    ims, meta, rej = [], [], 0
    while len(ims) < 256:
        r = float(rng.uniform(15.0, 18.0))
        x = renderer.render(r)
        h = digest(x)
        if h in seen:
            rej += 1
            continue
        seen.add(h); ims.append(x); meta.append([r, 32.0, 32.0, 1.0, 0.0, 1.0])
    rows.append(save_circle_split("pilot_val_gap", ims, meta, rej, 170091, make_pairs=True))

    rng = np.random.default_rng(170092)
    ims, meta, rej = [], [], 0
    while len(ims) < 256:
        r = float(rng.uniform(6.0, 22.0))
        x, m = render_disk_complex_vis(rng, r, "pilot_vis")
        h = digest(x)
        if h in seen:
            rej += 1
            continue
        seen.add(h); ims.append(x); meta.append(m)
    rows.append(save_circle_split("pilot_val_vis", ims, meta, rej, 170092, make_pairs=True))

    # 2. Mirror gap unlabeled pool: sc_gap_right [15, 18] (2,048 images, 64x supersample)
    rng = np.random.default_rng(170001)
    ims, meta, rej = [], [], 0
    while len(ims) < 2048:
        r = float(rng.uniform(15.0, 18.0))
        x = renderer.render(r)
        h = digest(x)
        if h in seen:
            rej += 1
            continue
        seen.add(h); ims.append(x); meta.append([r, 32.0, 32.0, 1.0, 0.0, 1.0])
    rows.append(save_circle_split("sc_gap_right", ims, meta, rej, 170001, make_pairs=False))

    # 3. True extrapolation splits: gap_extrap_hi (24, 27.5] and gap_extrap_lo [3.2, 5.0)
    for name, seed, lo, hi, kss in [("gap_extrap_hi", 170002, 24.05, 27.50, 8), ("gap_extrap_lo", 170003, 3.20, 4.98, 16)]:
        rng = np.random.default_rng(seed)
        ims, meta, rej = [], [], 0
        while len(ims) < 384:
            r = float(rng.uniform(lo, hi))
            x = render_disk_supersample(r, k=kss)
            h = digest(x)
            if h in seen:
                rej += 1
                continue
            seen.add(h); ims.append(x); meta.append([r, 32.0, 32.0, 1.0, 0.0, 1.0])
        rows.append(save_circle_split(name, ims, meta, rej, seed, make_pairs=True))

    # 4. Independent analytical AA renderer test set (Section 4 B2 #7)
    rng = np.random.default_rng(170004)
    ims, meta, rej = [], [], 0
    while len(ims) < 384:
        r = float(rng.uniform(5.2, 23.8))
        x = render_disk_analytical_aa(r)
        h = digest(x)
        if h in seen:
            rej += 1
            continue
        seen.add(h); ims.append(x); meta.append([r, 32.0, 32.0, 1.0, 0.0, 1.0])
    rows.append(save_circle_split("indep_render_fresh", ims, meta, rej, 170004, make_pairs=True))

    # 5. Unseen visual x unseen radius [15, 18] combo (Section 4 B2 #6)
    rng = np.random.default_rng(170005)
    ims, meta, rej = [], [], 0
    while len(ims) < 384:
        r = float(rng.uniform(15.0, 18.0))
        x, m = render_disk_complex_vis(rng, r, "combo")
        h = digest(x)
        if h in seen:
            rej += 1
            continue
        seen.add(h); ims.append(x); meta.append(m)
    rows.append(save_circle_split("vis_gap_combo", ims, meta, rej, 170005, make_pairs=True))

    # 6. Direction C: Nonlinear background & local illumination stress tests (384 each)
    for name, seed, mode in [("vis_nonlin_bg", 170011, "nonlin_bg"), ("vis_local_illum", 170012, "local_illum")]:
        rng = np.random.default_rng(seed)
        ims, meta, rej = [], [], 0
        while len(ims) < 384:
            r = float(rng.uniform(6.0, 22.0))
            x, m = render_disk_complex_vis(rng, r, mode)
            h = digest(x)
            if h in seen:
                rej += 1
                continue
            seen.add(h); ims.append(x); meta.append(m)
        rows.append(save_circle_split(name, ims, meta, rej, seed, make_pairs=True))

    # 7. Direction E Level 2: Strictly separated mid-pool [0.40, 0.70] vs extreme OOD (0.70, 1.05]
    for name, n, seed, alo, ahi, mk_p in [
        ("ell2_sc_mid", 1536, 170101, 0.40, 0.70, False),
        ("ell2_test_mid", 384, 170102, 0.40, 0.70, True),
        ("ell2_test_extreme", 384, 170103, 0.70, 1.05, True),
    ]:
        rng = np.random.default_rng(seed)
        ims, meta, rej = [], [], 0
        while len(ims) < n:
            rx = float(rng.uniform(5.0, 22.0))
            ry = float(rng.uniform(5.0, 22.0))
            ar = abs(math.log(rx / ry))
            if not (alo <= ar <= ahi):
                continue
            x = render_ellipse(rx, ry, k=8)
            h = digest(x)
            if h in seen:
                rej += 1
                continue
            seen.add(h); ims.append(x)
            meta.append([rx, ry, rx / ry, math.log(rx / ry), math.pi * rx * ry])
        rows.append(save_ell2_split(name, ims, meta, rej, seed, make_pairs=mk_p))

    # 8. Direction E Level 3 & Level 4: Rotated ellipses (with held-out angle band [60°, 120°)!)
    def sample_angle(rng, unseen_band: bool) -> float:
        if unseen_band:
            return float(rng.uniform(math.pi / 3.0, 2.0 * math.pi / 3.0))
        u = float(rng.uniform(0.0, 2.0 * math.pi / 3.0))
        return u if u < math.pi / 3.0 else (u + math.pi / 3.0)

    rot_specs = [
        ("ell3_train", 4096, 170201, 0.0, 0.40, False, False),
        ("ell3_val", 384, 170202, 0.0, 0.40, False, False),
        ("ell3_sc_pool", 1536, 170203, 0.40, 0.75, False, False),
        ("ell3_test_id", 384, 170204, 0.0, 0.40, False, False),
        ("ell3_test_unseen_angle", 384, 170205, 0.40, 0.85, True, False),
        ("ell4_test_pos_rot", 384, 170206, 0.40, 0.85, True, True),
    ]
    for name, n, seed, alo, ahi, unseen_ang, with_pos_vis in rot_specs:
        rng = np.random.default_rng(seed)
        ims, meta, rej = [], [], 0
        while len(ims) < n:
            r1 = float(rng.uniform(6.0, 20.0))
            r2 = float(rng.uniform(6.0, 20.0))
            r_maj, r_min = max(r1, r2), min(r1, r2)
            ar = math.log(r_maj / r_min)
            if not (alo <= ar <= ahi):
                continue
            th = sample_angle(rng, unseen_ang)
            if with_pos_vis:
                cx, cy = float(rng.uniform(27.0, 37.0)), float(rng.uniform(27.0, 37.0))
                bg = float(rng.uniform(0.0, 0.25))
                fg = float(rng.uniform(0.65, 1.0))
            else:
                cx, cy, fg, bg = 32.0, 32.0, 1.0, 0.0
            x = render_rotated_ellipse(r_maj, r_min, th, cx=cx, cy=cy, fg=fg, bg=bg, k=8)
            h = digest(x)
            if h in seen:
                rej += 1
                continue
            seen.add(h); ims.append(x)
            # Store Q = R(th) diag(1/rmaj^2, 1/rmin^2) R(th)^T entries q11, q12, q22
            ct, st = math.cos(th), math.sin(th)
            q11 = (ct / r_maj) ** 2 + (st / r_min) ** 2
            q22 = (st / r_maj) ** 2 + (ct / r_min) ** 2
            q12 = ct * st * (1.0 / (r_maj ** 2) - 1.0 / (r_min ** 2))
            meta.append([r_maj, r_min, th, ar, cx, cy, fg, bg, q11, q12, q22])
        rows.append(save_rot_split(name, ims, meta, rej, seed))

    # 9. Direction E Level 5: Exploratory solid rectangles (applicability domain boundary!)
    rng = np.random.default_rng(170301)
    ims, meta, rej = [], [], 0
    while len(ims) < 384:
        r1 = float(rng.uniform(6.0, 18.0))
        r2 = float(rng.uniform(6.0, 18.0))
        hx, hy = max(r1, r2), min(r1, r2)
        th = float(rng.uniform(0.0, math.pi))
        x = render_rotated_rect(hx, hy, th, k=8)
        h = digest(x)
        if h in seen:
            rej += 1
            continue
        seen.add(h); ims.append(x)
        ct, st = math.cos(th), math.sin(th)
        q11 = (ct / hx) ** 2 + (st / hy) ** 2
        q22 = (st / hx) ** 2 + (ct / hy) ** 2
        q12 = ct * st * (1.0 / (hx ** 2) - 1.0 / (hy ** 2))
        meta.append([hx, hy, th, math.log(hx / hy), 32.0, 32.0, 1.0, 0.0, q11, q12, q22])
    rows.append(save_rot_split("shape5_rect_test", ims, meta, rej, 170301))

    save_csv(B17_DATA / "data.csv", rows)
    total_new = sum(r["n"] for r in rows)
    assert len(seen) == init_seen + total_new, (len(seen), init_seen, total_new)
    print(f"Generated {total_new:,} hash-isolated B1.7 images. Grand total unique hashes: {len(seen):,}", flush=True)


if __name__ == "__main__":
    main()
