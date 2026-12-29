"""Step 4: Generate hash-isolated selection sets (sel_gap, sel_full) and 10k/1k mixed datasets."""
from __future__ import annotations

import numpy as np

from B15.common import (
    B14_DATA,
    B15_DATA,
    border_curve_batch,
    digest,
    marginals_batch,
    raw_curve_batch,
    save_csv,
    sha,
)
from scripts.circle_render import CircleRenderer
from scripts.stage_b1_3.base import F as B13_F, read
from scripts.stage_b1_3.validation import prior


def collect_exclusion_hashes() -> set[str]:
    seen = set(prior())
    for p in sorted(B13_F.glob("*.json")):
        seen.update(read(p)["hashes"])
    assert len(seen) == 56947, f"Expected 56947 historical hashes, got {len(seen)}"

    b14_count = 0
    for p in sorted(B14_DATA.glob("*.npy")):
        if p.stem.endswith("_meta") or p.stem.endswith("_curve") or p.stem == "low":
            continue
        arr = np.load(p)
        if arr.ndim == 3 and arr.dtype == np.uint8 and arr.shape[1:] == (64, 64):
            for im in arr:
                h = digest(im)
                assert h not in seen, f"Unexpected collision inside B14/{p.name}"
                seen.add(h)
                b14_count += 1
    assert b14_count == 6056, f"Expected 6056 B14 images, got {b14_count}"
    print(f"Loaded exclusion hash set: {len(seen)} (56947 historical + {b14_count} B14)", flush=True)
    return seen


def generate_mixed(rng: np.random.Generator, r: float):
    """Exact copy of B14/data.py generate(r, 'mixed')."""
    cx, cy = rng.uniform(-6, 6, 2) + 32.0
    bg = float(rng.uniform(0.08, 0.35))
    fg = float(rng.uniform(0.52, 1.0))
    k = 8
    a = (np.arange(64 * k) + 0.5) / k
    disk = ((a - cx) ** 2 + (a[:, None] - cy) ** 2 <= r * r).reshape(64, k, 64, k).mean((1, 3))
    x = np.floor(255.0 * (bg + (fg - bg) * disk) + 0.5).astype("uint8")
    return x, [float(r), float(cx), float(cy), fg, bg, fg - bg]


def save_split(name: str, ims: list[np.ndarray], meta: list[list[float]], rej: int, seed: int) -> dict:
    x = np.stack(ims).astype(np.uint8)
    attrs = np.asarray(meta, dtype=np.float64)
    np.save(B15_DATA / f"{name}.npy", x)
    np.save(B15_DATA / f"{name}_meta.npy", attrs)
    np.save(B15_DATA / f"{name}_raw_curve.npy", raw_curve_batch(x).astype(np.float32))
    np.save(B15_DATA / f"{name}_corr_curve.npy", border_curve_batch(x).astype(np.float32))
    np.save(B15_DATA / f"{name}_marg.npy", marginals_batch(x).astype(np.float32))
    info = dict(
        split=name,
        n=int(len(x)),
        seed=int(seed),
        rejected=int(rej),
        r_min=float(attrs[:, 0].min()),
        r_max=float(attrs[:, 0].max()),
        sha=sha(B15_DATA / f"{name}.npy"),
    )
    print(info, flush=True)
    return info


def main() -> None:
    if (B15_DATA / "data.csv").exists() and (B15_DATA / "mixval1k_marg.npy").exists():
        print("B15 datasets already generated; verifying existence.")
        return

    seen = collect_exclusion_hashes()
    init_seen = len(seen)
    renderer = CircleRenderer()
    rows = []

    # 1. sel_gap: 256 images, r ~ U[12, 18], standard black-bg 64x supersampling, seed 150021
    for name, n, lo, hi, seed in [
        ("sel_gap", 256, 12.0, 18.0, 150021),
        ("sel_full", 256, 5.0, 24.0, 150022),
    ]:
        rng = np.random.default_rng(seed)
        ims, meta, rej = [], [], 0
        while len(ims) < n:
            for _ in range(200000):
                r = float(rng.uniform(lo, hi))
                x = renderer.render(r)
                h = digest(x)
                if h not in seen:
                    break
                rej += 1
            else:
                raise RuntimeError(f"Exhausted hash-free sampling for {name}")
            seen.add(h)
            ims.append(x)
            meta.append([r, 32.0, 32.0, 1.0, 0.0, 1.0])
        rows.append(save_split(name, ims, meta, rej, seed))

    # 2. mixtrain10k (10000, seed 150012) and mixval1k (1000, seed 150013)
    for name, n, seed in [("mixtrain10k", 10000, 150012), ("mixval1k", 1000, 150013)]:
        rng = np.random.default_rng(seed)
        ims, meta, rej = [], [], 0
        while len(ims) < n:
            r = float(rng.uniform(5.0, 24.0))
            x, m = generate_mixed(rng, r)
            h = digest(x)
            if h in seen:
                rej += 1
                continue
            seen.add(h)
            ims.append(x)
            meta.append(m)
        rows.append(save_split(name, ims, meta, rej, seed))

    save_csv(B15_DATA / "data.csv", rows)
    total_new = sum(r["n"] for r in rows)
    assert len(seen) == init_seen + total_new, (len(seen), init_seen, total_new)
    print(f"Generated {total_new} hash-isolated B1.5 images. Total unique hashes: {len(seen)}")


if __name__ == "__main__":
    main()
