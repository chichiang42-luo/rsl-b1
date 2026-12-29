"""Train the B1.9b mixed-shape or two-disk experiment in a temporary directory."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

sys.dont_write_bytecode = True
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
HISTORY = ROOT / "history"
STUDY = HISTORY / "B19b"
SEEDS = tuple(range(31901, 31906))
METRICS = {"bridge": ("rmse",), "feedback": ("law_mse", "encoder_mse", "system_mse")}


def prepare_inputs(work):
    """Recover the original .npy bytes, checking the registered digest before use."""
    registered = json.loads((STUDY / "registered.json").read_text(encoding="utf-8"))["sha256"]
    inputs = {Path(k).name: v for k, v in registered.items()
              if k.startswith("B19/data/") and k.endswith(".npy") and "_val" not in k}
    dest = work / "B19" / "data"
    dest.mkdir(parents=True)
    with ZipFile(ROOT / "assets" / "shape_inputs.npz") as archive:
        if sorted(archive.namelist()) != sorted(inputs):
            raise ValueError("Unexpected set of shape inputs")
        for name, expected in inputs.items():
            data = archive.read(name)
            if hashlib.sha256(data).hexdigest() != expected:
                raise ValueError(f"Changed input {name}")
            (dest / name).write_bytes(data)
    # The historical bridge also checks its own B1.9 manifest at runtime.
    manifest = (HISTORY / "B19" / "manifest.json").read_bytes()
    if hashlib.sha256(manifest).hexdigest() != registered["B19/manifest.json"]:
        raise ValueError("Unexpected B1.9 manifest")
    (dest.parent / "manifest.json").write_bytes(manifest)
    return dest


def compare(task, seed, rows):
    path = STUDY / "raw" / f"{task}_{seed}_all.json"
    saved = {row["group"]: row for row in json.loads(path.read_text(encoding="utf-8"))}
    if sorted(r["group"] for r in rows) != sorted(saved):
        raise ValueError("Mismatched experimental groups")
    print("Group   metric           fresh          recorded       difference")
    for row in rows:
        group = row["group"]
        for key in METRICS[task]:
            value, reference = row[key], saved[group][key]
            if value is None and reference is None:
                continue
            if not math.isfinite(value):
                raise ValueError(f"Non-finite result {group} {key}")
            print(f"{group:7s} {key:16s} {value:13.7g}  {reference:13.7g}  {value-reference:+.3g}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=METRICS)
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--seed", type=int, choices=SEEDS, default=SEEDS[0])
    options.add_argument("--all", action="store_true", help="run all five training seeds")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run without -O to keep the original validation checks active.")
    sys.path.insert(0, str(HISTORY))
    import torch
    from B19b import bridge, feedback

    torch.set_num_threads(4)
    with TemporaryDirectory(prefix="rsl-b1-") as scratch:
        work = Path(scratch)
        bridge.ROOT = work
        bridge.DATA = feedback.DATA = prepare_inputs(work)
        experiment = bridge if args.task == "bridge" else feedback
        for seed in SEEDS if args.all else [args.seed]:
            print(f"Training {args.task} on CPU, seed {seed}", flush=True)
            rows = experiment.run(seed, work / "local", mode="train")
            compare(args.task, seed, rows)
    print("Local run finished. Temporary checkpoints removed.")


if __name__ == "__main__":
    main()
