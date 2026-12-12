# Benchmark protocol (written before measuring)

Written: 2026-12-12T09:07:33. All later measurements follow this protocol; deviations are reported next to the result.

Structure follows the benchmark components of Reddi Ch. 12.4: task, dataset, model, metrics,
harness / run rules, system under test, and reporting.

## 1. Task (workload)
- **Primary workload:** single-sample (batch 1) inference of the Fashion-MNIST CNN, i.e. one forward pass
  of one 1×28×28 image, the request a deployed classifier serves.
- Secondary workloads: batched inference (batch 1–128), thread scaling, matrix multiply and element-wise add
  micro-benchmarks (roofline), one training run and one inference run (energy).

## 2. Dataset / input
- Fashion-MNIST test set (`torchvision.datasets.FashionMNIST`, normalised with mean 0.2860, std 0.3530).
- Latency input: always the same real test image(s) (the first *b* test images for batch *b*), so the input does not vary.

## 3. Model
- Lab 3 CNN: Conv(1→16)–ReLU–Pool–Conv(16→32)–ReLU–Pool–Linear(1568→10), 20,490 parameters, fp32.
- Weights: trained once by `train_energy.py` (Lab 3 recipe, 5 epochs, seed 42) and
  then frozen (`model.eval()`, `torch.inference_mode()`).

## 4. Run rules (harness)
| Rule | Value |
|---|---|
| Seed | 42 for `random`, `numpy`, `torch` |
| Warm-up | 10 untimed iterations before every measurement (timed separately only to show cold start) |
| Repetitions | 100 timed iterations per measurement; matmul: {128: 100, 256: 100, 512: 50, 1024: 20, 2048: 10}; add: 50 |
| Independent trials | 5 trials per measurement; run-to-run variation = spread of the per-trial medians |
| Timer | `time.perf_counter()` around each call, wall clock, ms |
| Statistics | p50, p95, p99, mean, std, min, max. The median is the headline number, never a single run |
| Threads | PyTorch default (4) unless the experiment varies it. ONNX Runtime uses the same count |
| Cold start | 5 fresh Python processes: import, model load and first calls timed separately |
| Comparison | interleaved trials (PyTorch, ORT, PyTorch, …) so that slow drift hits both equally |

## 5. Controlled conditions (checked automatically before every script)
- Laptop **plugged in** (battery mode throttles the CPU). Checked with `psutil.sensors_battery()`.
- **Other applications closed** (browser, IDE indexing, sync clients, games). Background CPU load must be below
  15% over 2 s before a run starts. The measured load is recorded.
- Same power plan for all runs (recorded on Windows via `powercfg /getactivescheme`). No other heavy jobs at the same time.
- Each script logs these checks next to its results. A warning is printed and stored if a condition is not met.

Pre-run check at protocol time: plugged in = True, CPU load = 39.7%,
processes = 267. Warnings: background CPU load 40% > 15% - close other apps.

## 6. System under test
| Item | Value |
|---|---|
| CPU | 11th Gen Intel(R) Core(TM) i5-1135G7 @ 2.40GHz |
| Cores | 4 physical / 8 logical, max 2419.0 MHz |
| RAM | 7.7 GB |
| OS | Windows-10-10.0.19045-SP0 |
| Software | Python 3.11.8, torch 2.3.1+cpu (MKL True, oneDNN True), onnxruntime 1.18.0, codecarbon 2.4.2 |
| Published peak (task 5) | to be filled in settings.PEAK GFLOP/s FP32, to be filled GB/s (source: manufacturer spec sheet) |

## 7. Metrics and reporting
- Latency: p50 / p95 / p99 in ms plus a histogram. Throughput: samples/s = batch / median batch latency.
- Scaling: throughput vs batch size and speed-up vs threads, shown against ideal linear speed-up.
- Roofline: achieved GFLOP/s (matmul 2n³/t) and GB/s (add 3·4·N/t) vs the published peak, plus arithmetic intensity.
- Energy/carbon: CodeCarbon (offline, country POL), reported as an **estimate** with its limitations.
- Runtime comparison: a difference is only reported as real if it exceeds the run-to-run variation
  (non-overlapping per-trial medians and Welch t-test p < 0.05).
