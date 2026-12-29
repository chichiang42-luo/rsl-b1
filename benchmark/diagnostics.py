"""Post hoc diagnostics. These are outside the registered B1.9b decisions."""

import argparse
import sys

sys.dont_write_bytecode = True

import numpy as np
import torch

from evaluate import SEEDS, STRICT, trials, xy
from minimal_core import Model, cfg, curves, fit_curve, solve
from minimal_core.core import signature
from provenance import read_csv, verify_inputs


def area_radius(images):
    """Estimate radius from foreground area on an affine background."""
    x = images.astype(float) / 255
    y, u = np.mgrid[0:64, 0:64] - 31.5
    rim = np.maximum(abs(y), abs(u)) == 31.5
    design = np.column_stack((np.ones(rim.sum()), u[rim], y[rim]))
    offset, gx, gy = np.linalg.lstsq(design, x[:, rim].T, rcond=None)[0]
    plane = offset[:, None, None] + u * gx[:, None, None] + y * gy[:, None, None]
    v = x - plane
    peak = v.max((1, 2))
    if (peak <= 0).any() or (v.sum((1, 2)) <= 0).any():
        raise ValueError("Expected a bright foreground on a clean background")
    return np.sqrt(v.sum((1, 2)) / (np.pi * peak))


def ranks(values):
    """Midranks, with equal values assigned the mean rank of the tie."""
    _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    return (counts.cumsum() - (counts - 1) / 2)[inverse]


def correlations(values, reference):
    pearson = np.corrcoef(values, reference)[0, 1]
    rho = np.corrcoef(ranks(values), ranks(reference))[0, 1]
    return f"Spearman {rho:.9f}  Pearson {pearson:.9f}"


def teacher_check(all_seeds):
    # Start the law fit from the original initialization for each seed.
    # Radius labels enter only the final correlations.
    images, labels = xy("train")
    c = curves(images)
    print(f"\nTraining targets vs true radius on {len(images)} images")
    records = read_csv("training_runs.csv")
    for seed in SEEDS if all_seeds else SEEDS[:1]:
        model = Model(seed, "A6")
        initial = fit_curve(model, c, seed, cfg["law_steps"])
        model.F.requires_grad_(False)
        if seed == SEEDS[0]:
            print("Half-width  ", correlations(initial.numpy().ravel(), labels[:, 0]))
        expected, = [r for r in records if r["group"] == "A6" and int(r["seed"]) == seed]
        same = signature(model.F) == expected["law_hash"]
        target = solve(model, c, initial, wrong=True)
        print(f"A6 {seed}    ", correlations(target.numpy().ravel(), labels[:, 0]),
              f" curve hash matches archive: {same}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true", help="fit the curve from scratch for all five seeds")
    args = parser.parse_args()
    torch.set_num_threads(cfg["threads"])
    verify_inputs()
    print("Post hoc diagnostics only. Registered decisions are unchanged.")
    print("Area estimator, no labels for calibration. RMSE in pixels.")
    print("       domain       single          add          mul            R")
    results = []
    for name in STRICT:
        images, labels = xy(name)
        row = trials(area_radius(images), labels[:, 0], lambda z: z, {"origin": 0}, name)
        results.append([row[k] for k in ("single", "add", "mul", "relation")])
        print(f"{name:>13}", *(f"{v:12.7f}" for v in results[-1]))
    print(f"{'mean':>13}", *(f"{v:12.7f}" for v in np.mean(results, axis=0)))
    teacher_check(args.all)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError) as error:
        sys.exit(str(error))
