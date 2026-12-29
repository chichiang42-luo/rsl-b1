"""Evaluation-only plots built from validated, decoded data."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


def save_previews(root: Path, samples: dict, seed: int) -> list[str]:
    out = root / "previews"
    out.mkdir(exist_ok=True)
    files = []

    def save(fig, name):
        fig.savefig(out / name, dpi=150, bbox_inches="tight", pad_inches=0.12)
        plt.close(fig)
        files.append(f"previews/{name}")

    def pixels(record):
        with Image.open(root / "train" / record[0]) as im:
            return np.array(im)

    def show(ax, image):
        ax.imshow(image, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
        ax.set_axis_off()

    train = samples["train"]
    rng = np.random.default_rng(seed)
    fig, axes = plt.subplots(8, 8, figsize=(8, 8))
    for ax in axes.flat:
        ax.set_axis_off()
    for ax, i in zip(axes.flat, rng.choice(len(train), min(64, len(train)), replace=False)):
        show(ax, pixels(train[i]))
    fig.subplots_adjust(wspace=0.05, hspace=0.05)
    save(fig, "train_grid.png")

    ordered = sorted(train, key=lambda item: item[1])
    fig, axes = plt.subplots(2, 8, figsize=(12, 3.6))
    for ax in axes.flat:
        ax.set_axis_off()
    for ax, i in zip(axes.flat, np.linspace(0, len(train)-1, min(16, len(train)), dtype=int)):
        show(ax, pixels(ordered[i]))
        ax.set_title(f"r = {ordered[i][1]:.2f}", fontsize=9)
    fig.tight_layout()
    save(fig, "radius_order.png")

    edges = np.linspace(5, 24, 20)
    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(8, 6), layout="constrained")
    for ax, (split, sample) in zip(axes, samples.items()):
        radii = [item[1] for item in sample]
        ax.hist(radii, bins=edges, color="#297073", edgecolor="white")
        ax.axhline(len(radii)/19, color="#943d25", linestyle="--", label="Uniform expectation")
        ax.set_ylabel("Count")
        ax.set_title(f"{split}   (n = {len(radii):,})", loc="left")
    axes[0].legend(frameon=False)
    axes[-1].set_xlabel("Radius (px)")
    save(fig, "radius_histograms.png")

    fig, (ax, res) = plt.subplots(2, 1, sharex=True, figsize=(8, 6),
                                  gridspec_kw={"height_ratios": [2, 1]}, layout="constrained")
    for split, sample in samples.items():
        theory = np.pi * np.square([item[1] for item in sample])
        area = np.array([item[2] for item in sample])
        ax.scatter(theory, area, s=4, alpha=0.4, label=split)
        res.scatter(theory, area-theory, s=3, alpha=0.35)
    lim = np.pi * np.square([5, 24])
    ax.plot(lim, lim, color="black", linestyle="--", linewidth=1, label="Identity")
    ax.set_ylabel("Gray-sum area (px²)")
    ax.legend(frameon=False)
    res.axhline(0, color="black", linewidth=0.8)
    res.set_ylabel("Residual (px²)")
    res.set_xlabel("Theoretical area πr² (px²)")
    save(fig, "area_comparison.png")

    fig, axes = plt.subplots(1, 4, figsize=(8, 2.5), layout="constrained")
    for ax, i in zip(axes, np.linspace(0, len(train)-1, 4, dtype=int)):
        record = ordered[i]
        # Crop around the boundary at 45 degrees and enlarge without smoothing.
        center = int(32 + record[1] / np.sqrt(2))
        crop = pixels(record)[center-4:center+5, center-4:center+5]
        show(ax, crop)
        ax.set_title(f"r = {record[1]:.3f} px")
    fig.suptitle("9 × 9 native pixels at the circle boundary")
    save(fig, "edge_zoom.png")
    return files
