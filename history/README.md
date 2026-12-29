# B1 research archive

This directory pairs each stage’s research code with selected measurements and the decision recorded at the time. It is a **review archive**. Use the [benchmark](../benchmark/) to train new models and the [stage reports and corrections](../docs/stages/README.md) to interpret earlier claims. Most experiment notes and some table entries are in Chinese.

**No trained checkpoints or weight downloads are provided.** You can inspect historical scores here or train fresh models locally. Some records refer to original checkpoint names, model sizes and file digests for provenance.

The central question is whether a model can infer a change from images A and B and apply it to a new starting image C. In the simplest case, the target radius is the radius of C plus the difference between B and A. The later experiments ask where this ability resides, whether it transfers to unseen sizes and whether a model still needs an explicit solver.

## Stage index

| Stage | Code to inspect | Evidence | What the stage established or left open |
| --- | --- | --- | --- |
| B1 | [Learning](scripts/stage_b1/train.py) · [controls](scripts/stage_b1/controls.py) | [Decision](outputs/rsl_v02/stage_b1/summary.json) · [scores](outputs/rsl_v02/stage_b1/metrics_by_seed.csv) | Both primary transfer methods failed the combined in-distribution tests in all six architecture and seed pairs. |
| B1.1 | [Grouping](scripts/stage_b1_1/prepare.py) · [learning](scripts/stage_b1_1/learn.py) | [Decision](outputs/rsl_v02/stage_b1_1/summary.json) · [criteria](outputs/rsl_v02/stage_b1_1/gates.csv) | Grouping examples by equal radius changes helped. Static-image methods remained sensitive to the sampling distribution. |
| B1.2 | [Image statistics](scripts/stage_b1_2/stats.py) · [learning](scripts/stage_b1_2/learn.py) | [Decision](outputs/rsl_v02/stage_b1_2/summary.json) · [scores](outputs/rsl_v02/stage_b1_2/metrics_summary.csv) | A fixed autocorrelation integral exposed scale. Predicting the same measurements left significant transfer error. |
| B1.3 | [Constraints](scripts/stage_b1_3/train.py) · [design](scripts/stage_b1_3/design.py) | [Decision](outputs/rsl_v02/stage_b1_3/summary.json) · [equivalence](outputs/rsl_v02/stage_b1_3/equivalent_operation_metrics.csv) | The ratio constraint improved transfer on new images. Across distribution shifts, performance varied by architecture and seed. |
| B1.4 | [Training](B14/train.py) · [scoring](B14/score.py) | [Decision](B14/verdict.json) · [criteria](B14/gates.csv) · [scores](B14/summary.csv) | Denser measurements improved accuracy under standard conditions. The full distribution and appearance tests still failed. |
| B1.5 | [Inversion](B15/invert.py) · [heads](B15/heads.py) | [Decision](B15/results/verdict.json) · [criteria](B15/results/gates.csv) | Explicit inversion recovered scales in a held-out interval where the learned forward predictor struggled. |
| B1.6 | [Correction](B16/correction.py) · [internalization](B16/internalize.py) | [Decision](B16/results/verdict.json) · [criteria](B16/results/gates.csv) | Iterative correction worked under the tested conditions. Gains after removing the solver did not transfer reliably to a second interval. |
| B1.7 | [Generalization](B17/dir_ab.py) · [appearance](B17/dir_c.py) · [shapes](B17/dir_e.py) | [Decision](B17/results/recommendation.json) · [hypotheses](B17/results/hypotheses_summary.csv) | The experiments measured changes in appearance, extrapolation, feedback and shape complexity. No full progression to B2 followed. |
| B1.8 | [Readout heads](B18/exp_head_causal.py) · [supervision](B18/exp_supervision.py) | [Hypotheses](B18/results/hypotheses_summary.csv) · [later audit](B19/audit/calibration_audit.csv) | Changing a frozen encoder’s readout had a large effect. Later audits identified selection and calibration issues. |
| B1.9 | [Operators](B19/exp_op_compat.py) · [structure selection](B19/exp_structure_competition.py) | [Original decisions](B19/results/recommendation.json) · [corrected decisions](B19b/audit/historical_verdicts.csv) | Operation compatibility depended on the coordinate and calibration. The later audit revised the H2 decision from PASS to PARTIAL. |
| B1.9b | [Model](B19b/minimal_core/core.py) · [evaluation](B19b/evaluate.py) · [feedback](B19b/feedback.py) · [two objects](B19b/bridge.py) | [Criteria](B19b/results/verdicts.json) · [paired tests](B19b/results/paired_stats.csv) · [series decision](B19b/results/decisions.json) | H1 failed. H2 and H3 received partial support. The series closed with formal B2 on hold. |

Stage labels, group names and hypothesis numbers are local to each experiment. For example, B1.9 H2 and B1.9b H2 address different questions. Follow the [corrections](../docs/stages/README.md) when a historical verdict and its audit differ.

## Check one result without model weights

B1.9b tested how much radius information an independent linear readout could recover from a frozen encoder after removing the original prediction head. The probe used 256 labeled support images. For each seed, the score averages the addition and multiplication RMSEs across the double gap, independent renderer and combined appearance shift, with equal weight for each domain. Lower scores are better.

Run this Python snippet from the repository root. It reads only the stored scores and uses the standard library.

```python
import json
from pathlib import Path
from statistics import mean

raw = Path("history/B19b/raw")
domains = {"double", "independent", "combo"}
for group in ("A1", "A5", "A6"):
    scores = []
    for seed in range(31901, 31906):
        path = raw / f"probe_{seed}_{group}.json"
        rows = json.loads(path.read_text(encoding="utf-8"))
        subset = [row for row in rows if row["test"] in domains]
        assert len(subset) == 3 and {row["test"] for row in subset} == domains
        scores.append(mean((row["add"] + row["mul"]) / 2 for row in subset))
    print(group, f"{mean(scores):.6f} px")
```

| Frozen encoder | Five-seed mean |
| --- | ---: |
| A1, direct structure training | 0.128734 px |
| A5, reconstruction | 0.539009 px |
| A6, deliberately distorted lag rule | 0.117296 px |

A1 improved on reconstruction in all five paired seeds. A6 also retained useful geometry. The A1 versus A6 difference was inconclusive. See the H2 rows in [paired statistics](B19b/results/paired_stats.csv) and the [label ledger](B19b/results/label_ledger.csv). These scores describe the full encoder with a newly fitted probe. [Forward predictions](B19b/results/ood_generalization.csv) answer a different question.

## Inputs and provenance

- The shared [circle renderer](scripts/circle_render.py), [generator](scripts/generate_circles.py), [split generator](scripts/stage2_data.py), [datasets](datasets/), [model definitions](models/), [losses](losses/) and [configs](configs/) document the early experiments. The first stages used frozen CNN and ViT features from earlier runs. Later stages reused historical images, weights, split indices and calibration rules.
- B1.9b records [which images were reused](B19b/data/isolation.json) and the [original array digests](B19b/data/formal_index.json). Its [100 job records](B19b/raw/) cover training, scalar readouts, probes, feedback and two-object evaluation. A1 and A3 share weights. Files and repeated evaluations do not count as independent seeds.
- The [run registry](B19b/experiment_registry.json) maps jobs to their original file digests. The [B1.9 manifest](B19/manifest.json) and registration records describe the original working directories, including files omitted here. These local records lack independent timestamp certification. The [B1.9 source comparison](B19b/audit/seal_comparison.csv) documents three historical mismatches.
- Read [test feasibility](B19b/results/truth_feasibility.csv) alongside the H1 stability criterion. Some four-step requests leave the positive domain even with exact radii. The later audit retained the original decision and denominators.

## Scope of this copy

The directory layout follows the original project. This selection omits image arrays, checkpoints, cached representations, the fitted B1.2 transform library, most logs, report-building utilities and many large intermediate tables. The [B1.2 fitting procedure](scripts/stage_b1_2/power.py) is included. The original workflows assume those inputs and a particular working directory. Some research modules write files when imported. This directory alone cannot replay the full series.

The archived source replaces the original machine paths in [B1.5 utilities](B15/common.py) and the [B1.7 disk-space check](B17/audit/run_audit.py) with paths derived from the module location. The included historical scores, configuration values and experiment decisions retain their original values. Reading the recorded scores checks the arithmetic. Independent retraining requires the corresponding data, software and training procedure.
