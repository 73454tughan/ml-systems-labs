# Machine Learning Systems Architecture & Hardware-Aware Optimization

**Author:** Tughan Bulut Kurtulus  
**Student ID:** 73454  
**Track:** Systems & Software Engineering, Vistula University  
**Academic Year:** 2025/2026  
**Curriculum Reference:** *Machine Learning Systems* (Vijay Janapa Reddi, Harvard University)  

---

## 1. Executive Overview

This portfolio documents four hands-on systems investigations addressing the computational boundaries of deep learning and data engineering:

```
├── lab01/  # Microsecond latency benchmarking & TinyML deployment tier classification
├── lab02/  # First-principles tensor backpropagation with numerical finite-difference verification
├── lab03/  # FLOPs derivation, profiler analysis (thop), and Pareto efficiency frontiers
├── lab04/  # Production-grade tabular pipeline with strict zero-leakage enforcement
├── lab05/  # Dynamic scalar autograd DAG, PyTorch verification, graph compilation & memory contiguity
└── lab07/  # Model compression: global/layer-wise/structured pruning, hardware latency & knowledge distillation
```

## 2. Laboratory Modules & Key Systems Telemetry

| Module | Core Investigation | Systems Method | Key Findings |
| :--- | :--- | :--- | :--- |
| **Lab 01** | Baseline Profiling | High-resolution wall-clock timer & memory profiler | Logistic Regression fits in 1.05 KB Flash; 0.027 ms latency enables sub-milliwatt TinyML. |
| **Lab 02** | NumPy Neural Engine | Analytical calculus vs two-sided finite difference | Relative error < 1e-7; 2.1x backward/forward workload ratio confirms GEMM doubling. |
| **Lab 03** | Architectural Cost | Theoretical FLOP derivations + `thop` MAC profiling | CNN delivers supreme parameter efficiency (89.88% acc, 20.4k weights vs MLP 235k). |
| **Lab 04** | Data Quality Pipeline | Zero-silent-drop schema validation + training-isolated scalers | Feature synthesis (`capital_net`, `hours_per_age`) expands linear decision surface. |
| **Lab 05** | Autodiff & Compilers | Tape-free dynamic DAG + TorchDynamo benchmarking | Analytical vs PyTorch gradient error < 1e-6; memory contiguity affects cache stride locality. |
| **Lab 07** | Model Compression | Magnitude/Filter Pruning & Knowledge Distillation (T=4.0) | 95% global pruning recovers to 89.69% via FT; 8x gzip size drop; dense CPU latency is invariant without sparse hardware. |

## 3. Environment Replication

```bash
# Set up isolated virtual environment
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate

# Install strictly pinned dependencies
pip install -r requirements.txt
```

## 4. Later Laboratory Modules

- **Lab 06:** YAML-driven training, MLflow runs, profiling, worker and batch-size studies, optimizer/scheduler comparison, gradient accumulation, and checkpoint resume. The individual project proposal is left untouched.
- **Lab 08:** Manual tensor quantization, dynamic/static post-training quantization, model variant trade-offs, and ONNX parity checks.
- **Lab 09:** Fixed-protocol latency and throughput benchmarks, CPU thread scaling, roofline-style measurements, CodeCarbon estimates, and ONNX Runtime comparison.
- **Lab 10:** FastAPI inference, request summaries, drift alerts, regression/API tests, Locust load testing, and GitHub Actions.

Each module follows the existing `labXX/src`, `labXX/results`, and `labXX/report.md` layout. See the `lab06`, `lab08`, `lab09`, and `lab10` directories for scripts and recorded evidence.
