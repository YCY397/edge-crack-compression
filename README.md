# Edge Crack Compression

Reference project for the paper **"Collaborative compression framework for
edge-deployed infrastructure crack segmentation"**.

[![DOI](https://img.shields.io/badge/DOI-10.1016%2Fj.engappai.2026.116151-blue)](https://doi.org/10.1016/j.engappai.2026.116151)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB)](https://www.python.org/)
[![License](https://img.shields.io/badge/code-MIT-green)](LICENSE)

This repository organizes the paper's method and headline evidence, and
provides a compact PyTorch reference implementation of the main model blocks.
It is not an official release of the authors' training code, data, or weights.

## Why this project

Thin, low-contrast cracks are difficult to compress: aggressive channel
pruning can break their topology, and symmetric quantization can erase faint
edge responses. The paper studies these failure modes together and proposes a
three-stage pipeline:

```mermaid
flowchart LR
    A[MobileNetV2 encoder<br/>16x downsampling] --> B[MSFAD decoder]
    B --> C[Taylor structured pruning]
    C --> D[INT8 post-training quantization]
    B --> E[2.4M parameters<br/>4.6 GFLOPs]
    D --> F[1.37M parameters<br/>1.34 MB INT8 model]
```

The decoder combines three blocks:

- **FEM** - spatial and channel attention with parallel grouped 3x3, 5x5,
  and 7x7 convolution branches.
- **UsB** - parameter-free bilinear upsampling followed by grouped refinement.
- **IAGM** - grouped-convolution attention gating for cross-scale fusion.

## Headline results

The following values are reported in the paper. They are not results produced
by this reference implementation.

| Experiment | Metric | LightNet | Context |
| --- | ---: | ---: | --- |
| MobileCrack | F1-score | **0.7593** | 2.4M parameters, 4.6 GFLOPs |
| MobileCrack | F1-IoU | **0.7507** | 21.68 FPS on the reported CPU setup |
| CrackVision12K | F1-IoU | **0.7433** | Cross-dataset evaluation |
| BCD | F1-IoU | **0.7908** | Cross-dataset evaluation |
| Pruned + INT8 | mIoU@0.5 | **0.7048** | 1.37M parameters, 1.34 MB |

The paper reports an 85.39% parameter-memory reduction at the 128-filter
compression setting and estimates about 7 ms inference per 256x256 frame on
edge INT8 hardware. Those speed figures are analytical estimates, not physical
device measurements.

## Quick start

Python 3.10+ and PyTorch are required.

```bash
python -m pip install -e .
python -m crackseg --image-size 256
python -m unittest discover -s tests -v
```

Use the model from Python:

```python
import torch

from crackseg import LightNet

model = LightNet().eval()
image = torch.randn(1, 3, 256, 256)

with torch.no_grad():
    logits = model(image)

mask = torch.sigmoid(logits) >= 0.5
print(mask.shape)  # torch.Size([1, 1, 256, 256])
```

## Repository map

| Path | Purpose |
| --- | --- |
| `src/crackseg/models.py` | LightNet, MSFAD, FEM, UsB, and IAGM reference modules |
| `src/crackseg/metrics.py` | Dice, IoU, F1-IoU, average IoU, and ODS helpers |
| `docs/paper-notes.zh-CN.md` | Structured Chinese summary of the paper |
| `docs/reproduction.md` | Dataset, experiment, and reproduction notes |
| `scripts/publish.ps1` | Authenticated private-repository publishing helper |
| `CITATION.cff` | Machine-readable citation |

## Scope and limitations

- The repository contains no Elsevier PDF. Read the article through its DOI.
- MobileCrack is described by the paper as available on request. Its images
  are not redistributed here.
- The published study evaluates edge deployment through model size,
  compatibility, and theoretical latency. Full power and long-duration tests
  on physical edge devices are listed as future work.
- The model code here is a documented reference implementation. Exact
  training recipes, preprocessing details, pruning checkpoints, and the
  authors' deployment export are not included in the supplied PDF.
- The default reference network is smaller than the published model because
  some block-level channel and fusion details are not specified. The quick
  start tests wiring and tensor shapes, not paper-level accuracy.

## Paper

Jia Liang, Chuanyu Yang, Xiaowei Wang, Qi Liu, Xingyu Gu, and Chao Sun.
*Collaborative compression framework for edge-deployed infrastructure crack
segmentation.* Engineering Applications of Artificial Intelligence, 182
(2026), 116151.

[https://doi.org/10.1016/j.engappai.2026.116151](https://doi.org/10.1016/j.engappai.2026.116151)

## Project status

The project page, reference modules, documentation, and tests are in place.
Dataset integration and training recipes should be added only after the
original data-access conditions and authors' code are confirmed.

## License and copyright

Code in this repository is released under the [MIT License](LICENSE). The
article and its figures remain subject to the publisher's copyright. See
[NOTICE.md](NOTICE.md).
