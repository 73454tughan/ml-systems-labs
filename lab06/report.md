# Lab 06: Reproducible Training and Performance Study

**Student:** Tughan Bulut Kurtulus (ID: 73454)  
**Model:** `TughanConvNet` from Lab 03  
**Data:** Fashion-MNIST, 16,000 training examples and 10,000 test examples  
**Seed:** 42

## Goal and method

This study makes the Lab 03 training run repeatable, profiles one epoch, compares input workers and batch sizes, evaluates optimizer and scheduler combinations, checks gradient accumulation, and exercises checkpoint recovery. `config.yaml` holds the run settings. Metrics are written to CSV/JSON and logged to a local MLflow store.

The host was CPU-only for these runs. Phase shares use wall-clock timers alongside a CPU operator profile. Memory is the Python process RSS high-water mark, not GPU memory. The worker sweep is a data-loader pass; the batch sweep trains for five epochs per setting, and the optimizer/scheduler grid trains for ten epochs per setting.

## Results

### One-epoch profile

| Phase | Share of epoch |
|---|---:|
| Data input | 50.2% |
| Forward pass | 22.0% |
| Backward pass | 24.4% |
| Optimizer step | 3.3% |

### Data-loader worker sweep

| Workers | Images/s |
|---:|---:|
| 0 | 2,943 |
| 1 | 719 |
| 2 | 1,045 |
| 4 | 1,077 |
| 8 | 858 |

On this Windows laptop, launching worker processes cost more than it saved for this dataset and transform.

### Five-epoch batch-size sweep

| Batch | Images/s | Test accuracy | Peak RSS (MB) |
|---:|---:|---:|---:|
| 32 | 1,156 | 87.29% | 356.6 |
| 64 | 1,905 | 87.08% | 350.5 |
| 128 | 2,767 | 85.56% | 245.8 |
| 256 | 1,510 | 84.23% | 151.9 |
| 512 | 1,544 | 82.68% | 176.4 |

Batch 128 was fastest in this measured sweep; batch 32 reached the highest five-epoch accuracy. Larger batches did not improve throughput consistently.

### Ten-epoch optimizer and scheduler grid

| Optimizer | Scheduler | Test accuracy | Validation loss |
|---|---|---:|---:|
| SGD | StepLR | 85.95% | 0.4019 |
| SGD | Cosine | 86.11% | 0.4003 |
| SGD | ReduceLROnPlateau | 86.22% | 0.3891 |
| Adam | StepLR | 86.64% | 0.3830 |
| Adam | Cosine | 86.41% | 0.3892 |
| Adam | ReduceLROnPlateau | 86.73% | 0.3698 |

Adam with ReduceLROnPlateau had the best final score in this grid. The outcomes are from one seeded run per combination, not multiple-seed confidence intervals.

### Accumulation and resume

Four micro-batches of 64 emulated a batch of 256. The largest parameter difference after the matched update was `7.45e-09`. A checkpoint saved at epoch 3 restored both model and optimizer state; the resumed accuracy curve reached 85.57% at epoch 5.

## Conclusions

1. The input path consumed about half of the profiled epoch, but adding Windows data-loader workers made this small in-memory workload slower.
2. Batch 128 gave the best throughput in the tested range, while smaller batches retained better accuracy after five epochs.
3. Checkpointing preserved optimizer state, and gradient accumulation closely matched a physical batch update.

The Lab 06 individual-project proposal was left untouched, as requested. Supporting outputs are in `results/`, including the profiler summary, sweep CSVs, accumulation check, resume curve, checkpoint, and run manifest.
