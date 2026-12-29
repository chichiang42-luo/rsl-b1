"""Opt-in evaluation interface. The image-only module never imports this module."""
import csv
from pathlib import Path

import torch
from torch.utils.data import Dataset

from .circles import CircleDataset


class CircleEvaluationDataset(Dataset):
    def __init__(self, root: str | Path, split: str = "test"):
        self.images = CircleDataset(root, split)
        with (Path(root) / "metadata" / f"{split}.csv").open(encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        radii = {row["filename"]: float(row["radius"]) for row in rows}
        if len(radii) != len(rows) or set(radii) != {p.name for p in self.images.files}:
            raise ValueError(f"Image/metadata mismatch in {split}")
        self.radii = [radii[path.name] for path in self.images.files]

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, float]:
        return self.images[index], self.radii[index]
