# Adaptive 3D Visual Token Pruning

Supporting repository for **Adaptive 3D Visual Token Pruning via Importance Prediction and Weighted Spectral Entropy**.

## Release scope

This is a **partial public release**, not the full implementation. It contains general-purpose inference accounting utilities and their standalone tests. The importance predictor, weighted spectral-entropy budget policy, object selection implementation, training pipeline, checkpoints, datasets, and precomputed features are **not included**. This repository cannot train or reproduce the full method on its own.

## Overview

The research studies question-conditioned object-level visual input compression for 3D scene question answering, using Chat-Scene with a Tiny-Vicuna-1B language backbone. Importance prediction determines object priority, while importance-weighted spectral entropy regulates the retention budget. Evaluation focuses on ScanQA and SQA3D.

Visual input compression reduces sequence-dependent computation; it does not reduce the language model's parameter count.

## Public contents

| Path | Description |
| --- | --- |
| `utils/inference_metrics.py` | Dense decoder prefill FLOP estimate, KV tensor payload accounting, and per-rank scalar aggregation |
| `tests/test_inference_metrics.py` | Standalone accounting tests using synthetic tensor-like objects |
| `docs/measurement.md` | Measurement scope, limitations, and integration notes |

The utility is extracted from the research engineering code. Tests use synthetic fixtures, not benchmark predictions. No model weights or dataset files are downloaded or loaded.

## Run the tests

Python 3.9 or newer is sufficient; no third-party Python packages or GPU are required.

```bash
python -m unittest discover -s tests -v
```

## Measurement boundaries

FLOPs are analytical estimates of dense GQA/SwiGLU decoder prefill operations, not hardware throughput. KV measurements cover tensor payload only, not the entire process footprint. The utility does not time inference or measure GPU memory itself; callers must provide those measurements. See [measurement notes](docs/measurement.md).

## Related resources

- [Chat-Scene](https://github.com/ZzZZCHS/Chat-Scene)
- [Fast3D](https://github.com/wencan25/Fast3D)
- [ScanQA](https://github.com/ATR-DBI/ScanQA)
- [SQA3D](https://github.com/SilongYong/SQA3D)

Third-party code, datasets, model weights, and features are not redistributed here. Obtain them from their respective providers and follow their terms.

## Availability

Core research code and model checkpoints are not publicly released in this repository. No future release date is committed. This page does not claim journal acceptance or publication.
