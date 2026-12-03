# Reproduction guide

This guide describes what can be reproduced from the supplied paper and what
still requires author-provided artifacts.

## 1. Environment

- Python 3.10 or 3.11
- PyTorch 2.1 or newer
- Optional GPU for training; the repository tests run on CPU

```bash
python -m pip install -e .
python -m unittest discover -s tests -v
```

The provided code checks model structure and metric behavior. It is not a
complete training pipeline because the paper does not provide every detail
needed to reproduce its exact optimizer schedules, loss composition,
augmentation implementation, pruning schedule, calibration tensors, or model
exports.

## 2. Data

### MobileCrack

The paper describes 25,740 overlapping 256x256 patches derived from 639
selected road images. It states that data are available on request. Do not
redistribute images without the authors' permission.

### CrackVision12K

Obtain the public dataset from the source cited by the paper:

> June, M. G., Milidonis, X., Artusi, A., Boehm, J., & Ciliberto, C. (2025).
> Hybrid-segmentor: Hybrid approach for automated fine-grained crack
> segmentation in civil infrastructure. *Automation in Construction, 170*,
> 105960.

### BCD

Obtain BCD from the source cited by the paper:

> Çelik, F., & König, M. (2022). A sigmoid-optimized encoder-decoder network
> for crack segmentation with copy-edit-paste transfer learning.
> *Computer-Aided Civil and Infrastructure Engineering, 37*(14), 1875-1890.

Review each dataset's own license before use.

## 3. Reference model check

```bash
python -m crackseg --image-size 256
```

Expected behavior:

- the trainable parameter count is printed;
- a `1 x 3 x 256 x 256` tensor is accepted;
- a `1 x 1 x 256 x 256` logits tensor is returned.

The default reference model has about 0.813M trainable parameters. It is
intentionally conservative because the paper does not disclose every
block-level channel width, secondary fusion branch, and normalization detail
needed to reconstruct the exact 2.4M model. Parameter count alone is not a
valid reproduction check.

## 4. Training experiment

A complete reproduction should record:

1. Dataset version, split manifest, and deterministic seed.
2. Input size, crop policy, normalization, and augmentation parameters.
3. Loss function, class-balancing method, optimizer, learning-rate schedule,
   batch size, and epoch count.
4. Original, pruned, and quantized model checkpoints.
5. Calibration set selection and INT8 operator coverage.
6. Per-image metrics, confidence intervals, and hardware details.

The paper reports 30 epochs, batch size 12, initial learning rate 0.001,
weight regularization 0.001, and a factor-of-10 learning-rate reduction every
18 epochs with SGDM. It does not specify every training detail needed for exact
replication.

## 5. Compression

### Taylor pruning

For each output channel, compute:

```text
importance_i = abs(sum(grad_i * weight_i)) * ||weight_i||_2
```

The exact aggregation varies with implementation. The repository deliberately
does not ship an unverified pruning routine. Any implementation should:

- remove whole channels consistently across dependent layers;
- fine-tune after each pruning round;
- record the per-round compression budget;
- report both parameter and memory reductions.

### INT8 quantization

Use a representative calibration split covering crack width, lighting,
shadows, road markings, and backgrounds. Verify that the exported runtime
supports every operator in the model. The paper lists convolution,
depthwise-separable convolution, batch normalization, ReLU, and bilinear
upsampling as the required operators.

## 6. Evidence checklist

Before publishing new results, distinguish these categories:

- **Paper-reported measurement**: measured by the authors and published.
- **Paper-reported estimate**: calculated from FLOPs or hardware throughput.
- **This repository's smoke test**: structure or metric validation only.
- **New reproduction result**: generated from a documented local pipeline.

Do not label the analytical 7ms latency or 4x speedup as an on-device
measurement.
