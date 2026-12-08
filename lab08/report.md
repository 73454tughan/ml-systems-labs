# Lab 08: Quantization and Portable Model Selection

**Student:** Tughan Bulut Kurtulus (ID: 73454)  
**Evaluation data:** Fashion-MNIST test set, 10,000 images  
**Calibration:** 500 seeded Fashion-MNIST training images  
**Quantized CPU backend:** oneDNN

## Goal and method

This lab compares the Lab 07 teacher, pruned model, and distilled student with dynamic and static post-training quantization. It also measures symmetric manual 8-, 4-, and 2-bit weight round-trips with per-tensor and per-output-channel scales, exports the selected model to ONNX, and records the Adult Census project milestone from Lab 04.

All latency values below are single-image p50 measurements after warm-up. Quantized runs used the oneDNN engine available in this CPU build. Dynamic quantization targets linear layers; the pruning artifact retains dense tensor shapes, so masked zeros do not automatically reduce serialized size.

## Results

### Model trade-offs

| Variant | Accuracy | p50 latency (ms) | State size (bytes) |
|---|---:|---:|---:|
| Baseline FP32 | 89.20% | 0.863 | 4,079,896 |
| Pruned FP32 | 90.58% | 2.852 | 4,079,896 |
| Distilled FP32 | 88.41% | 0.380 | 444,376 |
| Dynamic quantization | 89.19% | 1.958 | 1,252,940 |
| Static quantization | 89.22% | 0.666 | 1,035,517 |
| Pruned + dynamic quantization | 90.57% | 1.314 | 1,252,940 |
| Distilled + dynamic quantization | 88.42% | 0.823 | 161,804 |

The pruned model had the highest accuracy but did not shrink as a dense state dictionary. The distilled FP32 student was selected for serving because it combines a small artifact with the lowest measured latency. Dynamic quantization made the student smaller, but increased p50 latency on this host.

### Manual weight quantization error

| Signed width | Per-tensor MSE | Per-channel MSE |
|---:|---:|---:|
| 8-bit | 8.25e-7 | 4.35e-7 |
| 4-bit | 2.69e-4 | 1.41e-4 |
| 2-bit | 1.58e-2 | 8.13e-3 |

Per-channel scaling lowered reconstruction error at all three tested widths.

### ONNX parity and project milestone

The selected student exported to a 437,666-byte ONNX graph. Maximum absolute logit difference from PyTorch was `2.86e-6`, passing the `1e-4` tolerance.

The Lab 04 Adult Census Logistic Regression baseline was retrained and serialized as `results/adult_baseline_bundle.joblib`. Its held-out metrics are recorded in `results/metrics.json`: accuracy 85.85%, F1 0.6712, precision 0.7555, and recall 0.6038. This project milestone is separate from the Fashion-MNIST compression comparison.

## Conclusions

1. The distilled student provides the best measured size/latency balance for this CPU deployment, with a modest accuracy cost against the teacher.
2. Pruning improved accuracy in this run but did not reduce dense checkpoint size or latency, so a sparse inference path would be needed to realize pruning’s storage benefits.
3. Per-channel scaling preserved weights better than per-tensor scaling, and the exported ONNX graph matched PyTorch well within the required tolerance.

Full metrics, CSV comparisons, model artifacts, plots, and the Adult project milestone are in `results/`.
