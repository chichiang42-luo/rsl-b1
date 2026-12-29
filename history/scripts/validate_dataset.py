"""Audit a circle dataset from disk and save its report and diagnostic plots."""
import argparse
import csv
import hashlib
import io
import json
import math
import struct
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from datasets.circles import CircleDataset
from scripts.circle_render import BIN_EDGES, HIGH, LOW, SPLITS


class Findings:
    def __init__(self):
        self.count = 0
        self.examples = []

    def add(self, message: str) -> None:
        self.count += 1
        if len(self.examples) < 100:
            self.examples.append(message)


class ReferenceRaster:
    """Independent scanline calculation: count horizontal subpixels inside each disk."""
    def __init__(self, scale: int):
        if not 2 <= scale <= 256:
            raise ValueError("Invalid supersampling factor")
        self.scale = scale
        self.row, self.col = np.tril_indices(32)
        self.near = self.row**2 + self.col**2
        self.far = (self.row + 1)**2 + (self.col + 1)**2
        self.subrows = (np.arange(scale) + .5) / scale
        self.dist = np.arange(64) + .5 - 32

    def agrees(self, pixels: np.ndarray, radius: float) -> bool:
        white = self.far <= radius**2
        edge = (self.near < radius**2) & ~white
        y = self.row[edge, None] + self.subrows
        extent = np.sqrt(np.maximum(0, radius**2 - y**2))
        widths = np.floor(extent * self.scale + .5) - self.col[edge, None] * self.scale
        counts = widths.clip(0, self.scale).sum(axis=1)
        expected = white.astype(np.uint8) * 255
        expected[edge] = np.floor(255 * counts / self.scale**2 + .5)
        # Symmetry of all eight octants is checked separately.
        return np.array_equal(pixels[32 + self.row, 32 + self.col], expected)


def read_png(path: Path) -> np.ndarray:
    data = path.read_bytes()
    if data[:8] != b"\x89PNG\r\n\x1a\n" or data[24:26] != bytes((8, 0)):
        raise ValueError("Expected 8-bit grayscale PNG")
    offset = 8
    chunks = []
    while offset + 12 <= len(data):
        length = struct.unpack_from(">I", data, offset)[0]
        tag = data[offset+4:offset+8]
        if tag not in (b"IHDR", b"IDAT", b"IEND"):
            raise ValueError(f"Unexpected PNG chunk {tag!r}")
        chunks.append(tag)
        offset += 12 + length
        if tag == b"IEND":
            break
    if offset != len(data) or chunks[-1:] != [b"IEND"]:
        raise ValueError("Invalid PNG termination or trailing data")
    with Image.open(io.BytesIO(data)) as im:
        im.verify()
    with Image.open(io.BytesIO(data)) as im:
        if im.mode != "L" or im.size != (64, 64):
            raise ValueError(f"Unexpected {im.mode} {im.size}")
        return np.array(im)


def ks_uniform(radii: np.ndarray) -> float:
    u = (np.sort(radii) - LOW) / (HIGH - LOW)
    i = np.arange(1, len(u) + 1)
    return float(max(np.max(i / len(u) - u), np.max(u - (i-1) / len(u))))


def area_errors(sample: list) -> dict:
    theory = np.pi * np.square([row[1] for row in sample])
    err = np.array([row[2] for row in sample]) - theory
    absolute = np.abs(err)
    return dict(mean_signed_px2=float(err.mean()), mae_px2=float(absolute.mean()),
                rmse_px2=float(np.sqrt(np.mean(err**2))), p95_abs_px2=float(np.quantile(absolute, .95)),
                max_abs_px2=float(absolute.max()), mean_abs_relative_pct=float(np.mean(absolute/theory)*100),
                max_abs_relative_pct=float(np.max(absolute/theory)*100))


def read_rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def inspect_split(root, split, count, reference, hashes, issues):
    rows = read_rows(root / "metadata" / f"{split}.csv")
    names = [row["filename"] for row in rows]
    expected = {f"{i:06d}.png" for i in range(count)}
    paths = sorted((root / split).iterdir())
    if (len(rows) != count or set(names) != expected or {p.name for p in paths} != expected
            or any(row["image_id"] + ".png" != row["filename"] for row in rows)):
        issues.add(f"{split}: counts, IDs or filename mapping differ from expected")
    radii = {row["filename"]: float(row["radius"]) for row in rows}
    sample, edges, centers = [], [], []
    train = CircleDataset(root) if split == "train" else None
    train_indices = {p.name: i for i, p in enumerate(train.files)} if train is not None else {}
    checked = 0
    for path in paths:
        try:
            pixels = read_png(path)
            digest = hashlib.sha256(pixels.tobytes()).digest()
            hashes[digest][split] += 1
            radius = radii[path.name]
            if not LOW <= radius <= HIGH:
                raise ValueError("Radius out of range")
            if (pixels.dtype != np.uint8 or pixels.min() != 0 or pixels.max() != 255
                    or not np.array_equal(pixels, pixels.T)
                    or not np.array_equal(pixels, pixels[::-1])
                    or not np.array_equal(pixels, pixels[:, ::-1])):
                raise ValueError("Invalid pixel range or disk symmetry")
            if not reference.agrees(pixels, radius):
                raise ValueError("Pixels disagree with independent scanline render of CSV radius")
            edge = int(np.count_nonzero((pixels > 0) & (pixels < 255)))
            if edge == 0:
                raise ValueError("Missing antialiased edge")
            weights = pixels.sum()
            cx = pixels.sum(axis=0) @ reference.dist / weights
            cy = pixels.sum(axis=1) @ reference.dist / weights
            offset = math.hypot(cx, cy)
            if offset > 1e-10:
                raise ValueError(f"Centroid offset {offset}")
            area = float(weights / 255.)
            # Boundary band half a subcell diagonal wide + boundary quantization.
            d = math.sqrt(.5) / reference.scale
            tolerance = 2 * math.pi * radius * d + math.pi * d*d + edge / 510.
            if abs(area - math.pi * radius**2) > tolerance:
                raise ValueError("Gray area departs from theoretical area beyond boundary tolerance")
            if train is not None:
                item = train[train_indices[path.name]]
                expected_tensor = torch.from_numpy(pixels).float().unsqueeze(0) / 255.
                if (not isinstance(item, torch.Tensor) or item.dtype != torch.float32
                        or item.shape != (1, 64, 64) or not torch.equal(item, expected_tensor)):
                    raise ValueError("Training loader contract violated")
                checked += 1
            sample.append((path.name, radius, area))
            centers.append(offset)
            edges.append(edge)
        except (OSError, ValueError, KeyError, IndexError, RuntimeError, SyntaxError) as exc:
            issues.add(f"{split}/{path.name}: {exc}")
    stats = dict(expected=count, files=len(paths), metadata_rows=len(rows), checked_images=len(sample),
                 checked_training_tensors=checked)
    if sample:
        values = np.array([s[1] for s in sample])
        ks = ks_uniform(values)
        limit = math.sqrt(math.log(2000) / (2 * len(sample)))
        if ks > limit:
            issues.add(f"{split}: radius uniform CDF deviation {ks:.5f} exceeds {limit:.5f}")
        if len(values) >= 10 and (np.all(np.diff(values) >= 0) or np.all(np.diff(values) <= 0)):
            issues.add(f"{split}: filenames appear ordered by radius")
        stats.update(radius_min=float(values.min()), radius_max=float(values.max()),
                     radius_mean=float(values.mean()), radius_std=float(values.std()),
                     ks_uniform=ks, cdf_screen_threshold=limit, area=area_errors(sample),
                     center_max_offset_px=max(centers), edge_gray_pixel_range=[min(edges), max(edges)],
                     pixel_range=[0, 255])
    return stats, sample, radii


def check_audit(root, config, metadata, report, issues):
    groups = defaultdict(list)
    for row in read_rows(root / "metadata/sampling_audit.csv"):
        groups[row["split"]].append(row)
    if set(groups) != set(SPLITS):
        issues.add("Audit split names do not match configuration")
    streams = np.random.SeedSequence(config["seed"]).spawn(3)
    for split, stream in zip(SPLITS, streams):
        rows = groups[split]
        initial = [r for r in rows if r["phase"] == "initial"]
        final = [r for r in rows if r["result"] == "accepted"]
        original = np.array([float(r["radius"]) for r in initial])
        retained = np.array([float(r["radius"]) for r in final])
        count = config["counts"][split]
        expected = np.random.Generator(np.random.PCG64(stream)).uniform(LOW, HIGH, count)
        if not np.array_equal(original, expected):
            issues.add(f"{split}: initial draws do not reproduce from recorded seed")
        final_map = {r["image_id"]+".png": float(r["radius"]) for r in final}
        if len(final) != count or final_map != metadata[split]:
            issues.add(f"{split}: accepted audit records differ from metadata")
        stats = config["statistics"][split]
        before, after = (np.histogram(a, BIN_EDGES)[0] for a in (original, retained))
        attempted = np.histogram([float(r["radius"]) for r in rows], BIN_EDGES)[0]
        if (not np.array_equal(before, after) or before.tolist() != stats["initial"]["histogram"]
                or after.tolist() != stats["final"]["histogram"]
                or attempted.tolist() != stats["rendered_proposals"]["histogram"]):
            issues.add(f"{split}: sampling histograms inconsistent")
        within = sum(r["result"] == split for r in rows)
        cross = len(rows) - len(final) - within
        if within != stats["rejected_within"] or cross != stats["rejected_cross"]:
            issues.add(f"{split}: rejection counters inconsistent")
        if not len(original) or not len(retained):
            raise ValueError(f"{split}: empty sampling audit")
        grid = np.sort(np.concatenate([original, retained]))
        delta = np.abs(np.searchsorted(np.sort(original), grid, side="right")/len(original)
                       - np.searchsorted(np.sort(retained), grid, side="right")/len(retained))
        report["splits"][split]["sampling_audit"] = dict(rendered=len(rows), rejected_within=within,
            rejected_cross=cross, max_bin_count_change=int(np.abs(after-before).max()),
            cdf_before_after_max=float(delta.max()), ks_initial=ks_uniform(original),
            mean_before=float(original.mean()), mean_after=float(retained.mean()))


def validate(root: Path, previews: bool = True) -> dict:
    root = Path(root)
    issues = Findings()
    report = dict(passed=False, splits={}, duplicates={}, previews=[])
    samples, metadata = {}, {}
    hashes = defaultdict(Counter)
    try:
        config = json.loads((root / "config.json").read_text(encoding="utf-8"))
        if (config["format"] != "circles_v1" or config["size"] != [64, 64]
                or config["radius_range"] != [LOW, HIGH] or config["center"] != [32., 32.]
                or config["mode"] != "L" or config["bit_depth"] != 8 or config["encoding"] != "PNG"
                or config["foreground"] != 255 or config["background"] != 0
                or config["bin_edges"] != BIN_EDGES.tolist() or set(config["counts"]) != set(SPLITS)):
            issues.add("Configuration differs from circle dataset specification")
        reference = ReferenceRaster(config["supersample"])
        for split in SPLITS:
            report["splits"][split], samples[split], metadata[split] = inspect_split(
                root, split, config["counts"][split], reference, hashes, issues)
        within = {s: sum(h[s]*(h[s]-1)//2 for h in hashes.values()) for s in SPLITS}
        pairs = {f"{a}/{b}": sum(h[a]*h[b] for h in hashes.values())
                 for i, a in enumerate(SPLITS) for b in SPLITS[i+1:]}
        report["duplicates"] = dict(within_split=within, cross_split=sum(pairs.values()),
                                    cross_pairs=pairs, unique_pixel_hashes=len(hashes))
        if any(within.values()) or any(pairs.values()):
            issues.add("Duplicate decoded images detected")
        check_audit(root, config, metadata, report, issues)
        all_samples = [s for split in SPLITS for s in samples[split]]
        if all_samples:
            report["area_all"] = area_errors(all_samples)
        if previews and not issues.count:
            from scripts.previews import save_previews
            report["previews"] = save_previews(root, samples, config["seed"])
    except (OSError, ValueError, KeyError, IndexError, TypeError, csv.Error, ImportError) as exc:
        issues.add(str(exc))
    report.update(passed=not issues.count, anomaly_count=issues.count, anomalies=issues.examples)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/circles_v1"))
    parser.add_argument("--report", type=Path, help="Default: ROOT/validation_report.json")
    parser.add_argument("--no-previews", action="store_true")
    args = parser.parse_args()
    result = validate(args.root, previews=not args.no_previews)
    path = args.report or args.root / "validation_report.json"
    try:
        path.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    except OSError as exc:
        parser.exit(1, f"Could not write report: {exc}\n")
    print(json.dumps(dict(passed=result["passed"], anomalies=result["anomaly_count"],
                          duplicates=result["duplicates"], area=result.get("area_all")), indent=2))
    print(f"Report: {path}")
    if not result["passed"]:
        parser.exit(1, "\n".join(result["anomalies"][:5]) + "\n")


if __name__ == "__main__":
    main()
