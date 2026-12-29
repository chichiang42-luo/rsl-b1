"""Train the B1.9b circle models from scratch and compare with archived scores."""

import argparse
from collections import defaultdict
import json
import math
import platform
import re
from statistics import fmean
import sys

sys.dont_write_bytecode = True

import numpy as np
import torch

from evaluate import GROUPS, SEEDS, STRICT, TESTS, cfg, evaluate, fit_once
from provenance import P, read_csv, verify_inputs

MAIN = {
    "A0": "Op3", "A1": "Op0", "A2": "Op3", "A3": "Op3",
    "A4": "physical", "A5": "physical", "A6": "Op3",
}
METRICS = ("strict R", "double add", "double mul", "probe R")


def index(rows):
    by_key = {}
    for row in rows:
        key = (row["test"], row["group"], row.get("method", "probe"))
        if key in by_key:
            raise ValueError(f"Duplicate result {key}")
        by_key[key] = row
    return by_key


def maximum_difference(actual, archived):
    """Compare detailed numeric results without imposing a cross-platform tolerance."""
    current, original = index(actual), index(archived)
    if current.keys() != original.keys():
        raise ValueError(f"Unexpected evaluation rows: {current.keys() ^ original.keys()}")
    maximum = 0.0
    for key, row in current.items():
        for field, value in row.items():
            if value is None or isinstance(value, (bool, str)):
                continue
            delta = abs(float(value) - float(original[key][field]))
            if not math.isfinite(delta):
                raise ValueError(f"Nonfinite difference at {key}, field {field}")
            maximum = max(maximum, delta)
    return maximum


def metrics(scores, probes, arm):
    ops = index(scores)
    features = index(probes)
    group = "A1" if arm == "A3" else arm
    op = MAIN[arm]
    double = ops["double", arm, op]
    return (
        fmean(float(ops[domain, arm, op]["relation"]) for domain in STRICT),
        float(double["add"]),
        float(double["mul"]),
        fmean(float(features[domain, group, "probe"]["relation"]) for domain in STRICT),
    )


def train_and_compare(seed, group, refs):
    model, train = fit_once(seed, group)
    scores = evaluate(model, train)
    probes = evaluate(model, train, probe=True)
    run = f"{group}_{seed}"
    old_scores, old_probes = [[r for r in tab if r["run"] == run] for tab in refs]
    diff = max(maximum_difference(scores, old_scores), maximum_difference(probes, old_probes))
    comparisons = {}
    for arm in ("A1", "A3") if group == "A1" else (group,):
        fresh = metrics(scores, probes, arm)
        original = metrics(old_scores, old_probes, arm)
        comparisons[arm] = dict(local=fresh, archive=original)
    return dict(source="fresh local training", training=train["meta"], trace=train["trace"],
                scores=scores, probes=probes, metrics=METRICS, comparisons=comparisons,
                max_abs_numeric_difference=diff)


def output_directory(name):
    if name is None:
        return None
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", name):
        raise ValueError("Choose a short run name with letters, numbers, hyphens or underscores.")
    root = P.parent / "runs"
    if root.resolve() != root:
        raise ValueError("The runs directory must be local to this repository.")
    out = root / name
    out.mkdir(parents=True, exist_ok=False)
    return out


def report(arm, rows):
    local, archive = [[fmean(col) for col in zip(*(row[k] for row in rows))]
                      for k in ("local", "archive")]
    delta = [v - ref for v, ref in zip(local, archive)]
    print(f"  {arm:>2}                 strict R   double add   double mul      probe R")
    for label, values in (("local", local), ("archive", archive), ("local - archive", delta)):
        print(f"     {label:<15}" + " ".join(f"{v:12.6f}" for v in values), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true", help="all groups and seeds unless filtered")
    parser.add_argument("--group", choices=sorted(MAIN), help="A3 shares the A1 training run")
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--save", metavar="NAME", help="write local scores only under a new runs/NAME")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Use Python without -O to keep the original assertions active.")
    seeds = [args.seed] if args.seed else SEEDS if args.all else SEEDS[:1]
    groups = [args.group] if args.group else GROUPS if args.all else ["A1"]
    groups = ["A1" if g == "A3" else g for g in groups]
    torch.set_num_threads(cfg["threads"])
    verify_inputs()
    out = output_directory(args.save)
    refs = [read_csv(name + ".csv") for name in ("operation_compatibility", "encoder_internalization")]
    print(f"Fresh local CPU training. {len(seeds) * len(groups)} fit(s), "
          f"{len(TESTS)} test domains. Errors in pixels.", flush=True)
    summary = defaultdict(list)
    total = 0
    maximum = 0.0
    for seed in seeds:
        for group in groups:
            print(f"Training {group}, seed {seed} ...", flush=True)
            result = train_and_compare(seed, group, refs)
            total += len(result["scores"]) + len(result["probes"])
            maximum = max(maximum, result["max_abs_numeric_difference"])
            for arm, row in result["comparisons"].items():
                report(arm, [row])
                summary[arm].append(row)
            if out is not None:
                result["environment"] = dict(python=platform.python_version(), numpy=np.__version__,
                                             torch=torch.__version__, threads=torch.get_num_threads())
                with (out / f"local_{group}_{seed}.json").open("x", encoding="utf-8") as stream:
                    json.dump(result, stream, indent=2, allow_nan=False)
    if len(seeds) > 1:
        print("Mean over the selected paired seeds")
        for arm, rows in sorted(summary.items()):
            report(arm, rows)
    print(f"Compared {total} detailed rows. Maximum absolute numeric field difference {maximum:.6g}.")
    if "A1" in summary:
        print("A3 uses A1's encoder. Both rows share one head-free probe per seed.")
    if out is not None:
        print(f"Local scores saved in {out}")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError) as error:
        sys.exit(str(error))
