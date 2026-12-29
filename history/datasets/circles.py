"""Training input. Its only data source is the chosen image directory."""
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


class CircleDataset(Dataset):
    def __init__(self, root: str | Path, split: str = "train"):
        if split not in ("train", "val", "test"):
            raise ValueError(f"Unknown split {split!r}")
        directory = Path(root) / split
        if not directory.is_dir():
            raise FileNotFoundError(directory)
        self.files = sorted(directory.glob("*.png"))

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, index: int) -> torch.Tensor:
        with Image.open(self.files[index]) as im:
            if im.format != "PNG" or im.mode != "L" or im.size != (64, 64):
                raise ValueError(f"Expected grayscale 64x64 PNG at {self.files[index]}")
            pixels = np.array(im, dtype=np.uint8)
        return torch.from_numpy(pixels).unsqueeze(0).to(torch.float32).div_(255)
