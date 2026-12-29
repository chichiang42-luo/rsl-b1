"""Recompute the headline B1.9b means from the archived records with standard Python."""
from collections import Counter, defaultdict
from csv import DictReader
from hashlib import sha256
import json
from math import isclose
from pathlib import Path
from statistics import fmean

STUDY = Path(__file__).resolve().parents[1] / "history" / "B19b"
DOMAINS = ("double", "independent", "combo")
METHOD = {"A0": "Op3", "A1": "Op0", "A2": "Op3", "A3": "Op3",
          "A4": "physical", "A5": "physical", "A6": "Op3"}


def checked_json(path, digest):
    data = path.read_bytes()
    if sha256(data).hexdigest() != digest:
        raise ValueError(f"Digest mismatch in {path.name}")
    return json.loads(data)


def records():
    registry = json.loads((STUDY / "experiment_registry.json").read_bytes())
    design = checked_json(STUDY / "registered.json", registry["seal"])
    jobs = registry["runs"]
    if len(jobs) != 100 or set(jobs) != {p.stem for p in (STUDY / "raw").glob("*.json")}:
        raise ValueError("Incomplete set of B1.9b jobs")
    parts = defaultdict(list)
    for name, info in jobs.items():
        task, seed, arm = name.split("_")
        rows = checked_json(STUDY / "raw" / f"{name}.json", info["sha"])
        if not info["done"] or any(r["seed"] != int(seed) for r in rows):
            raise ValueError(f"Incomplete or mismatched job {name}")
        parts[task].extend(rows)
    lengths = {k: len(v) for k, v in parts.items()}
    if lengths != {"fit": 30, "scalar": 910, "probe": 210, "feedback": 45, "bridge": 20}:
        raise ValueError(f"Unexpected row counts {lengths}")
    return design["seeds"], parts


def strict(rows, seed, group, method=None):
    sample = [r for r in rows if r["seed"] == seed and r["group"] == group
              and r.get("method") == method and r["test"] in DOMAINS]
    if Counter(r["test"] for r in sample) != Counter(DOMAINS):
        raise ValueError(f"Missing or duplicate test for {seed}/{group}/{method}")
    return fmean((r["add"] + r["mul"]) / 2 for r in sample)


def summaries(seeds, parts):
    with (STUDY / "results" / "minimal_core.csv").open(encoding="utf-8-sig", newline="") as stream:
        reference = {(int(r["seed"]), r["group"]): float(r["relation"]) for r in DictReader(stream)}
    result = {}
    for group, method in METHOD.items():
        native = [strict(parts["scalar"], s, group, method) for s in seeds]
        for seed, value in zip(seeds, native):
            if not isclose(value, reference[seed, group], rel_tol=1e-10):
                raise ValueError(f"Disagreement with archived table at {seed}/{group}")
        arm = "A1" if group == "A3" else group
        probe = [strict(parts["probe"], s, arm) for s in seeds]
        result[group] = (fmean(native), fmean(probe))
    return result


def by_domain(seeds, parts):
    result = {}
    for test in ("double", "independent", "combo", "low", "high"):
        rows = [r for r in parts["scalar"] if r["group"] == "A3"
                and r["method"] == "Op3" and r["test"] == test]
        if sorted(r["seed"] for r in rows) != sorted(seeds):
            raise ValueError(f"Incomplete seed set for {test}")
        result[test] = tuple(fmean(r[k] for r in rows) for k in ("add", "mul"))
    return result


def main():
    seeds, parts = records()
    print("Checked 100 job records against their recorded hashes.")
    print("30 fits, 1,185 score rows. A1 and A3 share each trained encoder.")
    print("\nStrict mean relation RMSE (px)     primary    frozen probe")
    for arm, (primary, probe) in summaries(seeds, parts).items():
        print(f"{arm:31} {primary:10.6f}   {probe:12.6f}")
    print("\nA3 by domain (px)                   add        multiply")
    for key, (add, mul) in by_domain(seeds, parts).items():
        print(f"{key:31} {add:10.6f}   {mul:12.6f}")
    print("\nTwo-disk distance RMSE (px)")
    for group in ("SUP", "SSL", "RSL", "ANALYTIC"):
        avg = fmean(row["rmse"] for row in parts["bridge"] if row["group"] == group)
        print(f"{group:31} {avg:10.6f}")
    print("The analytical prediction is identical across seeds.")
    verdicts = json.loads((STUDY / "results" / "verdicts.json").read_bytes())["verdict"]
    print("\nRecorded decisions", verdicts)


if __name__ == "__main__":
    main()
