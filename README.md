# RSL B1 · Learning relations from images

[中文说明](README.zh-CN.md) · [Eleven studies](docs/stages/README.md) · [Code and evidence](history/README.md) · [CPU benchmark](benchmark/README.md)

**If a disk grows from radius 6 to 9, what should happen to a disk of radius 12?** Preserving the difference gives 15. Preserving the ratio gives 18. RSL B1 tests whether a visual encoder represents size in a way that supports both operations when the starting point changes.

![A radius changes from 6 to 9. The same increment applied to 12 gives 15, and the same ratio gives 18.](assets/transfer.svg)

The model sees complete 64 × 64 grayscale images. Researchers specify the operations and the image statistics used during training. The experiment asks how well the learned coordinates support those operations. It also tests whether a new readout can recover information that the original readout uses poorly.

## What changed under distribution shift?

The B1.9b candidate performed well on two unseen intervals *inside* the training range. Errors grew when the disks were larger than any in training.

| Test condition | Additive RMSE (px) | Multiplicative RMSE (px) |
| --- | ---: | ---: |
| Two held-out intervals | 0.059 | 0.065 |
| New edge renderer | 0.073 | 0.075 |
| New appearance and held-out radii | 0.308 | 0.282 |
| Smaller than the training range | 0.423 | 0.414 |
| Larger than the training range | 1.717 | 1.658 |

Each entry averages five paired training seeds on one fixed dataset. [Per-seed scores](history/B19b/results/ood_generalization.csv) · [Split definitions](docs/stages/B1.9b/protocol.md)

## Get a result in one command

From the repository root, Python 3.11 or 3.12 can verify the recorded hashes for all 100 jobs and recompute the main means with the standard library.

~~~sh
python tools/summarize.py
~~~

This reads 30 training records and 1,185 evaluation rows. To **train a new model**, use a clean Python environment. The commands below install the CPU build and run the first registered seed. The data is included. There are no pretrained weights or model downloads.

~~~sh
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python benchmark/run.py
~~~

The runner prints local values, archived values and differences. For seed 31901 the archived A3 strict score is **0.173602 px**. The five-seed mean is **0.143622 px**. CPU libraries can change the training trajectory. See the [benchmark guide](benchmark/README.md) for the seven domains, group definitions, label budget and optional JSON output.

| To explore | Command |
| --- | --- |
| Repeat all 30 single-disk training runs | `python benchmark/run.py --all` |
| Check the analytical area baseline and the distorted teacher | `python benchmark/diagnostics.py --all` |
| Train the two-disk distance models | `python tools/run_extended.py bridge` |
| Train the mixed-shape feedback groups | `python tools/run_extended.py feedback` |
| Check the archive, data and train/test splits | `python -m unittest discover -s tests -v` |

For the two extended tasks, install `python -m pip install -r requirements-extended.txt` first. Each runs seed 31901 by default. Add `--all` for the five seeds. These tasks unpack verified image and measurement arrays and train in a temporary directory. The scripts remove temporary checkpoints on normal exit.

## Can the encoder use what we can read from it?

We measured the same relation task in two ways. The **primary score** follows the specified readout and operator for each group. The **frozen probe** removes the original head and fits the same ridge regression to each frozen representation. Lower scores are better.

| B1.9b group | Primary (px) | Frozen probe (px) |
| --- | ---: | ---: |
| A1 · Direct structure training | 0.146 | 0.129 |
| A3 · A1 with a fitted operator origin | 0.144 | 0.129 |
| A4 · Supervised training | 0.160 | 0.152 |
| A5 · Pooled image reconstruction | 0.569 | 0.539 |
| A6 · Deliberately distorted teacher | 0.399 | 0.117 |

The strict score averages the two operation RMSEs equally over the first three test conditions above. A1 and A3 share one encoder. A1 uses no training radii for gradient updates, but the method uses geometric priors and 256 labeled support images for calibration. A4 sees all 4,096 training radii.

**A6 is the useful surprise.** Its original readout performed poorly, yet a linear probe recovered radius relations well. A follow-up diagnostic found that the distorted targets still rank the 4,096 training radii almost perfectly (Spearman ρ ≈ 0.999995). The experiment leaves open how much of the gain requires the correct mathematical law.

### What failed?

- **H1 · Minimal mechanism — FAIL.** Some four-step requests cross zero even with true radii. The [feasibility audit](history/B19b/results/truth_feasibility.csv) explains why the registered stability threshold could fail. The recorded verdict stands.
- **H2 · Internalization — PARTIAL.** Direct structure training outperformed reconstruction on the frozen probe. Its advantage over the distorted teacher was inconclusive.
- **H3 · Feedback — PARTIAL.** The extracted law improved over initialization but lost to independent law training on all five seeds.

In the two-disk experiment, a simple centroid calculation reached 0.0113 px distance RMSE, compared with 0.7721 px for the RSL probe. These synthetic tasks measure specific behaviors. Transfer to natural scenes and autonomous discovery of mathematical concepts remain open.

## Find the evidence

- [B1 through B1.9b](docs/stages/README.md) includes a bilingual index, the original Chinese reports, protocols, figures and corrections. Read the [series synthesis](docs/stages/B1.9b/final.md) for the full argument.
- [Research archive](history/README.md) maps the eleven stages to source code and selected result tables. Earlier studies depended on large intermediate files and frozen representations that are omitted here.
- [B1.9b paired statistics](history/B19b/results/paired_stats.csv), [label ledger](history/B19b/results/label_ledger.csv) and [final decisions](history/B19b/results/verdicts.json) document the checks behind the claims. Local digests support integrity checks without providing independent timestamp certification.

The executable experiments focus on B1.9b. Historical reports retain their original file references and decisions. Corrections and later diagnostics are labeled separately.

## License

No license has been selected.
