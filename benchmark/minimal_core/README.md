# RSL minimal core

This directory contains training code for the single-circle CNN, its optional A3 operator and three development images. Every example fits a new model in memory using the 4,096 training images in `../data/`. The model returns an uncalibrated scalar and a 128-dimensional embedding. Run these commands from the repository root with NumPy and PyTorch installed.

```sh
python benchmark/minimal_core/example.py
python benchmark/minimal_core/example.py --verify-structure
```

The first command prints the three internal coordinates, the feature shapes and two transferred coordinates. Internal coordinates do not have pixel units. The second command also checks the residual between the model's structure curve and the observed image autocorrelation. This diagnostic runs separately from the forward pass.

For calibrated scores and the frozen-feature probe, use [the benchmark runner](../README.md).

```sh
python benchmark/run.py
```

## Train on your own images

```sh
python benchmark/minimal_core/train.py benchmark/data/train.npy --seed 31901
python benchmark/minimal_core/example.py --train-images benchmark/data/train.npy --images benchmark/minimal_core/demo.npy
```

Replace the two arrays with your training and example inputs as needed. Training requires N × 64 × 64 uint8 images with N at least 1,024 and divisible by 32. The example takes the first three 64 × 64 uint8 images in the example array. Each command fits a new encoder and operator and discards them on exit. The training command prints the last structure loss. To inspect the fitted model and training trace in a Python session started at the repository root, call the same training function directly.

```python
from benchmark.minimal_core.train import train

model, operator, metadata, loss_trace = train(seed=31901)
```

## How the coordinate is learned

The structure stream removes an affine brightness plane and normalizes contrast. The appearance stream sees the original image. Two three-layer convolutional networks produce 64 features each. A batch-normalized linear head maps the structure features to a scalar a. A separate training head reconstructs image marginals and normalization statistics.

The training signal uses a normalized axial autocorrelation curve C. A half-height crossing divided by 0.808 supplies an initial scale estimate derived from the disk prior. The shared curve F is fitted first and frozen. A1 then minimizes the mean squared difference between F(s/a) and C(s), scaled by 0.3 before squaring, with a lower-scale penalty and the appearance loss. It uses no radius labels in training. The benchmark fits a physical scale on 256 labeled support images.

A3 shares the encoder and fits an origin o and a positive scale. The scale cancels in the transferred coordinate. Addition returns c + b − a. Multiplication returns o + (c − o)(b − o)/(a − o). Inputs and intermediate values must exceed o, and the denominator must stay away from zero. These formulas are explicit design choices.

The model was evaluated on complete synthetic disks. Illumination, occlusion, clutter or radii outside the training range can change the error substantially. The original minimum-mechanism test failed its four-step stability condition. See the [benchmark interpretation](../README.md#interpretation-and-checks) before interpreting the scores.
