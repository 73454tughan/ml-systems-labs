# Benchmark protocol

- **Workload:** single-image Fashion-MNIST inference with the distilled StudentCompactCNN
- **Warmup Calls:** 10
- **Latency Repetitions:** 100
- **Seed:** 42
- **Conditions:** CPU, one PyTorch intra-op thread, laptop on AC power; IDE and other applications remained open, so background load may affect timings
- **Test Images:** 10000
- **Batch Throughput Repetitions:** 20

The protocol is saved before the measurements in `results/`.
