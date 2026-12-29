"""Generate the complete CPU-only dataset into a staged directory."""
import argparse
import csv
import hashlib
import io
import json
import shutil
import sys
import tempfile
import uuid
from collections import defaultdict, deque
from pathlib import Path

import numpy as np
from PIL import Image

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.circle_render import BIN_EDGES, HIGH, LOW, SPLITS, CircleRenderer

FULL = dict(zip(SPLITS, (10000, 1000, 1000)))
SMALL = dict(zip(SPLITS, (128, 32, 32)))


def distribution(values: list[float] | np.ndarray) -> dict:
    sample = np.asarray(values)
    return dict(count=len(sample), min=float(sample.min()), max=float(sample.max()),
                mean=float(sample.mean()), std=float(sample.std()),
                histogram=np.histogram(sample, BIN_EDGES)[0].tolist())


def generate_split(root: Path, split: str, initial: np.ndarray, rng: np.random.Generator,
                   renderer: CircleRenderer, seen: dict, audit: csv.writer) -> dict:
    directory = root / split
    directory.mkdir()
    count = len(initial)
    accepted = np.empty(count)
    pending = defaultdict(deque)
    proposed = []
    within = cross = skipped = 0

    def try_slot(slot: int, radius: float, phase: str) -> bool:
        nonlocal within, cross
        proposed.append(radius)
        buffer = io.BytesIO()
        Image.fromarray(renderer.render(radius)).save(buffer, format="PNG", compress_level=6)
        buffer.seek(0)
        with Image.open(buffer) as decoded:
            key = hashlib.sha256(decoded.tobytes()).digest()
        previous = seen.get(key)
        audit.writerow((split, f"{slot:06d}", phase, repr(float(radius)), previous or "accepted"))
        if previous is not None:
            within += int(previous == split)
            cross += int(previous != split)
            return False
        seen[key] = split
        (directory / f"{slot:06d}.png").write_bytes(buffer.getvalue())
        accepted[slot] = radius
        return True

    # Assign IDs before de-duplication. Only a colliding slot needs a replacement.
    for slot, radius in enumerate(initial):
        if not try_slot(slot, radius, "initial"):
            pending[int((radius - LOW) * 4)].append(slot)
    budget = max(50000, count * 250)
    draws = 0
    while pending:
        for radius in rng.uniform(LOW, HIGH, 512):
            if not pending:
                break
            draws += 1
            if draws > budget:
                raise ValueError(f"{split}: exhausted retry budget at S={renderer.scale}. "
                                 "Increase --supersample for this many unique images.")
            group = int((radius - LOW) * 4)
            if group not in pending:
                skipped += 1
                continue
            slots = pending[group]
            if try_slot(slots[0], radius, "retry"):
                slots.popleft()
                if not slots:
                    del pending[group]

    with (root / "metadata" / f"{split}.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(("image_id", "filename", "radius"))
        for slot, radius in enumerate(accepted):
            writer.writerow((f"{slot:06d}", f"{slot:06d}.png", repr(float(radius))))
    return dict(initial=distribution(initial), rendered_proposals=distribution(proposed),
                final=distribution(accepted), rejected_within=within, rejected_cross=cross,
                skipped_full_bins=skipped)


def generate(output: Path, sizes: dict[str, int], seed: int = 42,
             scale: int = 64, overwrite: bool = False) -> None:
    if set(sizes) != set(SPLITS) or any(n <= 0 or n > 1000000 for n in sizes.values()):
        raise ValueError("Give positive split counts with at most six-digit file IDs")
    if seed < 0:
        raise ValueError("seed must be nonnegative")
    output = Path(output).absolute()
    output.parent.mkdir(parents=True, exist_ok=True)
    lock = output.with_name(output.name + ".generate.lock")
    with lock.open("x"):
        pass
    try:
        if output.exists() or output.is_symlink():
            if not overwrite:
                raise FileExistsError(f"{output} already exists (use --overwrite explicitly)")
            if output.is_symlink() or not (output / "config.json").is_file():
                raise ValueError(f"Refusing to replace an unrecognized dataset at {output}")
            old = json.loads((output / "config.json").read_text(encoding="utf-8"))
            if old.get("format") != "circles_v1":
                raise ValueError(f"Unrecognized dataset format at {output}")
        renderer = CircleRenderer(scale)
        config = dict(format="circles_v1", seed=seed, rng="PCG64 / SeedSequence.spawn(3)",
                      size=[64, 64], mode="L", bit_depth=8, encoding="PNG",
                      center=[32., 32.], pixel_center="(column + 0.5, row + 0.5)",
                      radius_range=[LOW, HIGH], radius_sampling="continuous uniform",
                      supersample=scale, renderer="regular subpixel centers, box average, round half up",
                      foreground=255, background=0, counts=sizes, hash="SHA-256 decoded L bytes",
                      bin_edges=BIN_EDGES.tolist(), statistics={})
        streams = np.random.SeedSequence(seed).spawn(3)
        generators = [np.random.Generator(np.random.PCG64(stream)) for stream in streams]
        initial = [rng.uniform(LOW, HIGH, sizes[split]) for split, rng in zip(SPLITS, generators)]
        needed = np.histogram(np.concatenate(initial), BIN_EDGES)[0]
        capacity = renderer.bin_capacities()
        if np.any(needed > capacity):
            i = int(np.argmax(needed - capacity))
            raise ValueError(f"S={scale}: [{BIN_EDGES[i]}, {BIN_EDGES[i+1]}) needs "
                             f"{needed[i]} images but admits only {capacity[i]}. "
                             "Increase --supersample or reduce split counts.")
        seen = {}
        with tempfile.TemporaryDirectory(dir=output.parent, prefix=".circle-stage-") as temp:
            stage = Path(temp) / "dataset"
            (stage / "metadata").mkdir(parents=True)
            with (stage / "metadata/sampling_audit.csv").open("w", newline="", encoding="utf-8") as f:
                audit = csv.writer(f)
                audit.writerow(("split", "image_id", "phase", "radius", "result"))
                for split, radii, rng in zip(SPLITS, initial, generators):
                    stats = generate_split(stage, split, radii, rng, renderer, seen, audit)
                    config["statistics"][split] = stats
                    print(f"{split}: {sizes[split]} saved, "
                          f"{stats['rejected_within'] + stats['rejected_cross']} duplicates rejected",
                          flush=True)
            (stage / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
            backup = None
            if output.exists():
                if not overwrite:
                    raise FileExistsError(output)
                backup = output.with_name(f".{output.name}-backup-{uuid.uuid4().hex}")
                output.rename(backup)
            try:
                stage.rename(output)
            except BaseException:
                if backup is not None:
                    backup.rename(output)
                raise
            if backup is not None:
                shutil.rmtree(backup)
    finally:
        lock.unlink()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--supersample", type=int, default=64)
    parser.add_argument("--small", action="store_true", help="128 train, 32 val, 32 test")
    parser.add_argument("--overwrite", action="store_true")
    for split in SPLITS:
        parser.add_argument(f"--{split}-count", type=int)
    args = parser.parse_args()
    sizes = (SMALL if args.small else FULL).copy()
    for split in SPLITS:
        value = getattr(args, f"{split}_count")
        if value is not None:
            sizes[split] = value
    output = args.output or Path("data/circles_smoke" if args.small else "data/circles_v1")
    try:
        generate(output, sizes, args.seed, args.supersample, args.overwrite)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Generation failed: {error}\n")


if __name__ == "__main__":
    main()
