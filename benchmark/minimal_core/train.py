"""Train a local A1 encoder and fit its optional A3 operator in memory."""
import argparse
from pathlib import Path
import sys

sys.dont_write_bytecode = True

import numpy as np
import torch

if __package__:
    from .core import cfg, fit, train_operator
else:
    from core import cfg, fit, train_operator

DEFAULT_IMAGES = Path(__file__).resolve().parents[1] / "data" / "train.npy"


def train(images=DEFAULT_IMAGES, seed=cfg["seed"]):
    torch.set_num_threads(cfg["threads"])
    x = np.load(images, allow_pickle=False)
    if x.dtype != np.uint8 or x.shape[1:] != (64, 64) or len(x) < 1024 or len(x) % cfg["batch"]:
        raise ValueError("Expected N x 64 x 64 uint8, N >= 1024 divisible by 32")
    model, meta, trace = fit(x, seed)
    op = train_operator(model, x[:1024], seed)
    return model.eval().requires_grad_(False), op, meta, trace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", type=Path, nargs="?", default=DEFAULT_IMAGES)
    parser.add_argument("--seed", type=int, default=cfg["seed"])
    args = parser.parse_args()
    print(f"Fitting A1 and its operator from scratch, seed {args.seed} ...", flush=True)
    _, _, meta, trace = train(args.images, args.seed)
    print(f"Images {meta['images']}, steps {meta['steps']}, final structure loss {trace[-1][1]:.6g}.")
    print("Finished in memory. No model files were written.")


if __name__ == "__main__":
    main()
