# Single-circle benchmark

How much of a learned size relation survives a change of renderer, illumination or radius? This release trains the **B1.9b circle experiment** from scratch on CPU using the original train, support and test arrays. All commands below run from the repository root.

## Run one seed offline

With NumPy and PyTorch installed, this command trains the encoder and fits its operator entirely in memory. It needs no network access or GPU.

```sh
python benchmark/run.py
```

The tested reference environment was Python 3.12.3, NumPy 1.26.4 and PyTorch 2.5.1 on CPU. For the pinned dependencies, use Python 3.11 or 3.12 and leave assertions enabled. The console prints the local scores, the original values below and the difference between them, in pixels.

| Seed | Group | Strict R | Double gap, addition | Double gap, multiplication | Frozen probe R |
| --- | --- | ---: | ---: | ---: | ---: |
| 31901 | A1 | 0.175962 | 0.088259 | 0.120758 | 0.164604 |
| 31901 | A3 | 0.173602 | 0.088259 | 0.115241 | 0.164604 |

Seed 31901 was first on the registered list. A3 applies a different operator to the same A1 encoder. Both rows share a frozen probe. The default command fits one model, scores 42 detailed rows across seven domains and reports two strict summaries. Nothing is saved by default.

## Train the five paired seeds

```sh
python benchmark/run.py --all
```

The full command performs 30 separate CPU training runs, one for each of six groups and five seeds. A3 reuses A1. To shorten the run, select a specific seed and group, all seeds for one group or every group for one seed.

```sh
python benchmark/run.py --seed 31903 --group A2
python benchmark/run.py --all --group A3
python benchmark/run.py --all --seed 31903
```

Add `--save trial1` to keep a JSON record of each local fit in a new `runs/trial1/` folder at the repository root. Each record contains training metadata, the loss trace, all seven domains, frozen probes, the local summaries and the corresponding reference scores. Existing folders are rejected. The runner never serializes a fitted model or changes the reference tables.

The full run recomputes **1,120 detailed rows and 35 strict summaries**. The four reference scores in each row are means over the five original seeds. A4 uses all 4,096 training radii. The remaining groups receive pixels during encoder training. Every calibrated score also uses a shared support set of 256 labeled images.

| Group | Training target or operator | Strict R | Double add | Double multiply | Frozen probe R |
| --- | --- | ---: | ---: | ---: | ---: |
| A0 | Three losses, matched linear head | 0.298545 | 0.091243 | 0.106863 | 0.274195 |
| A1 | Direct curve fit, original operator | 0.146455 | 0.058577 | 0.073303 | 0.128734 |
| A2 | Fit the five-step inverse estimate | 0.138124 | 0.055968 | 0.068107 | 0.133507 |
| A3 | A1 with a fitted origin | 0.143622 | 0.058577 | 0.065033 | 0.128734 |
| A4 | Supervised radius | 0.160071 | 0.061525 | 0.073687 | 0.152411 |
| A5 | Reconstruct an 8 × 8 pooled image | 0.568743 | 0.388323 | 0.421027 | 0.539009 |
| A6 | A2 with distorted lags | 0.398753 | 0.252397 | 0.501563 | 0.117296 |

## What the scores measure

Each image shows one complete bright disk. Given radii a, b and c, an additive transfer predicts c + b − a. A multiplicative transfer predicts cb/a. Each test file contains 2,048 quadruples per operation, matched using ground truth. The predicted endpoint is evaluated against the fourth image's true radius. The matching tolerance creates a small residual even for perfect radius estimates.

The **strict R** score is the unweighted mean of the two operation RMSEs within each of three domains, followed by the unweighted mean over domains. The **frozen probe R** repeats this calculation after removing the learned readout and fitting a ridge regression to the frozen 128-dimensional features using the support set. All support images carry five labels each. Radius and the four appearance attributes are fitted in separate output columns.

| Split | Images | Role |
| --- | ---: | --- |
| train | 4,096 | Radii from [5, 24) excluding [8, 10), [15, 18) and [19, 21) |
| dev | 192 | Pilot and uncalibrated demo inputs |
| support | 256 | Calibration and independent probes |
| double | 384 | Strict domain with two held-out intervals [8, 10) and [19, 21) |
| independent | 384 | Strict domain with a different edge renderer and new radii in the same intervals |
| combo | 384 | Strict domain with the same radii as double and shifts in position, illumination and contrast |
| gap_right | 384 | Historical holdout, reported separately |
| low, high | 192 each | Extrapolation to smaller and larger radii, reported separately |
| appearance | 256 | Changed appearance within the training range |

The three strict domains share one training dataset. The paired seeds vary training randomness. The two renderings of each double-gap radius are paired across `double` and `combo`. Generalization to natural scenes remains untested.

## Interpretation and checks

The registered minimum-mechanism test **H1 failed**. Its four-step stability rule required fewer than 1% invalid paths. With perfect input radii, 280 of 2,048 addition-first double-gap paths and 215 of 2,048 multiplication-first paths already cross zero. The [feasibility audit](reference/truth_feasibility.csv) preserves the original denominators. Four-step RMSE uses endpoints inside the observed minimum and maximum. The invalid-path rate counts every path.

The frozen encoder test **H2 was partial**. A1 beat pooled reconstruction under the specified probe but did not beat A6. The feedback test **H3 was partial** and belongs to the mixed-shape experiment outside this executable subset. The [paired statistics](reference/paired_stats.csv) provide the original confidence intervals, Holm corrections within each family and sensitivity tests. Five paired seeds provide limited precision. A3 met a noninferiority margin of +0.05 px against A4 on strict R. The paired difference interval includes zero.

The runner checks [data hashes](data/formal_index.json) and [release checksums](reference/checksums.json) before training. It compares local numeric fields with the archived [operation scores](reference/operation_compatibility.csv) and [frozen probes](reference/encoder_internalization.csv). It computes the maximum absolute difference across detailed numeric fields and prints local and reference summaries separately. These fields use different units. Read the printed metric differences when judging the magnitude of a change. Missing rows, nonfinite differences and corrupted inputs cause an error. A finite difference is reported without a pass threshold. CPU kernels and linear algebra libraries can lead to different training trajectories even at a fixed seed.

[The original registration](registered.json) documents the historical experiment and references its larger archive. The [per-seed summaries](reference/minimal_core.csv) and [training ledger](reference/training_runs.csv) retain the original identifiers for provenance. Only the tabulated measurements enter the comparisons. The public [evaluation module](evaluate.py) receives the newly trained model in memory. The [core implementation](minimal_core/core.py) factors the original curve fit into a reusable function for the diagnostic below. The release hashes describe this version of the files. Neither these checks nor a successful replay provide an independent timestamp for the original registration.

## Two post hoc diagnostics

```sh
python benchmark/diagnostics.py
python benchmark/diagnostics.py --all
```

Both commands work offline. The first refits one curve from the training pixels. The second refits all five curves. Both diagnostics were added after the experiment closed and leave the registered decisions unchanged.

1. **Can geometry alone solve this task?** Fit a plane to the outer pixel border and subtract it from the image to obtain residuals v. Estimate radius as √(sum(v) / (π max(v))). The estimator uses no training or calibration labels. Its strict R is **0.027619 px** on the same quadruples. It assumes a complete bright disk on a planar background with an unobstructed border.
2. **What does the distorted teacher preserve?** Reconstruct the five-step A6 teacher targets using the frozen curve, distorted lags and the original half-height initializer. The Spearman correlation with true training radius is approximately **0.999995** for every seed. The distortion preserves nearly all of the radius ordering. The script reports whether each freshly fitted curve matches its historical parameter hash. It computes the correlations even if floating-point differences change that hash. The labels enter only the final correlation.

See the [minimal core](minimal_core/README.md) for the uncalibrated three-image example, training command and model assumptions.
