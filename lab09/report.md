# Lab 09: CPU Inference and System Measurements

**Student:** Tughan Bulut Kurtulus (ID: 73454)  
**Model:** distilled `StudentCompactCNN` from Lab 08  
**Protocol:** seed 42, 10 warm-ups, 100 latency repetitions, one PyTorch intra-op thread for the single-image test

## Measurement setup

The host reported a 12th Gen Intel Core i9-12900H with 14 physical and 20 logical cores. Intel lists six P-cores, eight E-cores, and a 5.00 GHz maximum P-core turbo. The CPU does not have a vendor-listed direct FLOP/s figure, so the report uses an explicitly optimistic nominal P-core AVX2 estimate: `6 × 5 GHz × 32 FP32 FLOP/cycle = 960 GFLOP/s`. It assumes two 256-bit FMA operations per P-core cycle and maximum turbo; this is an upper bound, not sustained all-core performance. Intel specifies two memory channels and DDR5 up to 4800 MT/s; `76.8 GB/s` is the derived dual-channel bandwidth ceiling if that memory configuration is installed. See [Intel's processor specifications](https://www.intel.com/content/www/us/en/products/sku/132214/intel-core-i912900h-processor-24m-cache-up-to-5-00-ghz/specifications.html) and [Intel's optimization reference manual](https://cdrdv2-public.intel.com/821612/248966-Optimization-Reference-Manual-V1-050.pdf#page=58).

Measurements ran on CPU and AC power. The IDE and other applications stayed open, so background load may affect timings. CodeCarbon ran in offline mode; its energy and emissions are estimates for the measured workload, not wall-power readings.

## Results

### Single-image latency

| p50 | p95 | p99 | Mean |
|---:|---:|---:|---:|
| 1.401 ms | 3.199 ms | 4.069 ms | 1.627 ms |

### Batch throughput

| Batch | Images/s |
|---:|---:|
| 1 | 757 |
| 2 | 770 |
| 4 | 998 |
| 8 | 1,995 |
| 16 | 2,202 |
| 32 | 1,944 |
| 64 | 2,097 |
| 128 | 2,674 |

The highest measured throughput was at batch 128, while batches 32 and 64 were less efficient in this run.

### Thread scaling and roofline probes

| Threads | Mean p50 (ms) | Speedup vs. one thread |
|---:|---:|---:|
| 1 | 0.355 | 1.00× |
| 2 | 0.465 | 0.76× |
| 4 | 0.793 | 0.45× |
| 8 | 0.473 | 0.75× |
| 20 | 1.252 | 0.28× |

Small-model latency did not benefit from additional intra-op threads. The 2,048-square GEMM reached 49.81 GFLOP/s. The eight-million-element add probe measured 7.23 GB/s, below the theoretical memory ceiling above.

### Runtime and energy comparison

| Runtime | Mean trial p50 |
|---|---:|
| PyTorch | 0.504 ms |
| ONNX Runtime | 0.137 ms |

The 0.367 ms gap exceeded pooled trial variation of 0.047 ms. CodeCarbon estimated 0.000289 kWh and 0.000183 kg CO₂e for the 16,000-image training workload, and 0.000125 kWh and 0.0000792 kg CO₂e for the 10,000-image inference workload.

## Conclusions

1. ONNX Runtime was faster than PyTorch in the repeated runtime comparison, by more than the observed between-trial variation.
2. The single-image model was latency-bound; additional PyTorch threads made its p50 worse, while batch inference raised throughput.
3. Measured GEMM and vector-add rates were well below nominal hardware ceilings, and background applications plus laptop power limits make the estimates environment-specific.

The protocol, CSV measurements, JSON summary, emissions estimates, and plots are saved under `results/`.
