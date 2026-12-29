"""Train on pixels, inspect three uncalibrated coordinates and optionally check structure."""
import argparse
from pathlib import Path
import sys

sys.dont_write_bytecode = True

import numpy as np
import torch

if __package__:
    from .core import cfg, operator, tensor
    from .train import DEFAULT_IMAGES, train
else:
    from core import cfg, operator, tensor
    from train import DEFAULT_IMAGES, train


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-images", type=Path, default=DEFAULT_IMAGES)
    parser.add_argument("--images", type=Path, default=Path(__file__).with_name("demo.npy"))
    parser.add_argument("--seed", type=int, default=cfg["seed"])
    parser.add_argument("--verify-structure", action="store_true")
    args = parser.parse_args()
    images = np.load(args.images, allow_pickle=False)[:3]
    if images.shape != (3, 64, 64) or images.dtype != np.uint8:
        parser.error("Expected at least three 64 x 64 uint8 images")
    print(f"Training A1 from scratch, seed {args.seed} ...", flush=True)
    model, op, _, _ = train(args.train_images, args.seed)
    with torch.no_grad():
        coord, z = model(tensor(images))
        print("Tier 1 | coordinate (uncalibrated)", coord.ravel().tolist())
        print("native / structure / appearance", z.shape, z[:, :64].shape, z[:, 64:].shape)
        a, b, c = coord.ravel().tolist()
        if min(a, b, c) <= op["origin"] or a - op["origin"] <= 1e-6:
            raise ValueError("Outside operator domain")
        for kind in ("add", "mul"):
            answer = operator(a, b, c, op, kind)
            print("Tier 2 |", kind, answer if answer > op["origin"] else "outside domain")
        if args.verify_structure:
            print("Separate structure check | MSE", model.verify_structure(images, coord).tolist())


if __name__ == "__main__":
    main()
