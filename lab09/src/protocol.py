"""Task 1 - write the benchmark protocol BEFORE any measurement is taken.

Writes results/protocol.md (the rules every later script follows) and results/protocol.json
(system-under-test snapshot + pre-run condition check). Run it first; the other scripts
only read the constants it documents (settings.CFG).

Usage (from the repo root): python lab09/src/protocol.py
"""
import datetime as dt

from common import CFG, PEAK, conditions, env_info, write_json, write_text


def main():
    env = env_info()
    cond = conditions("protocol")
    written = dt.datetime.now().isoformat(timespec="seconds")
    write_json("protocol.json", {"written_at": written, "env": env, "conditions": cond, "cfg": CFG})

    text = f"""# Benchmark protocol (written before measuring)

Written: {written}. All later measurements follow this protocol; deviations are reported next to the result.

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
- Weights: trained once by `train_energy.py` (Lab 3 recipe, {CFG['train_epochs']} epochs, seed {CFG['seed']}) and
  then frozen (`model.eval()`, `torch.inference_mode()`).

## 4. Run rules (harness)
| Rule | Value |
|---|---|
| Seed | {CFG['seed']} for `random`, `numpy`, `torch` |
| Warm-up | {CFG['warmup']} untimed iterations before every measurement (timed separately only to show cold start) |
| Repetitions | {CFG['reps']} timed iterations per measurement; matmul: {CFG['matmul_reps']}; add: {CFG['add_reps']} |
| Independent trials | {CFG['trials']} trials per measurement; run-to-run variation = spread of the per-trial medians |
| Timer | `time.perf_counter()` around each call, wall clock, ms |
| Statistics | p50, p95, p99, mean, std, min, max. The median is the headline number, never a single run |
| Threads | PyTorch default ({env['torch_default_threads']}) unless the experiment varies it. ONNX Runtime uses the same count |
| Cold start | {CFG['cold_processes']} fresh Python processes: import, model load and first calls timed separately |
| Comparison | interleaved trials (PyTorch, ORT, PyTorch, …) so that slow drift hits both equally |

## 5. Controlled conditions (checked automatically before every script)
- Laptop **plugged in** (battery mode throttles the CPU). Checked with `psutil.sensors_battery()`.
- **Other applications closed** (browser, IDE indexing, sync clients, games). Background CPU load must be below
  {CFG['max_idle_cpu_percent']}% over 2 s before a run starts. The measured load is recorded.
- Same power plan for all runs (recorded on Windows via `powercfg /getactivescheme`). No other heavy jobs at the same time.
- Each script logs these checks next to its results. A warning is printed and stored if a condition is not met.

Pre-run check at protocol time: plugged in = {cond['power_plugged']}, CPU load = {cond['cpu_load_percent_before']:.1f}%,
processes = {cond['processes']}. Warnings: {'; '.join(cond['warnings']) or 'none'}.

## 6. System under test
| Item | Value |
|---|---|
| CPU | {env['cpu']} |
| Cores | {env['physical_cores']} physical / {env['logical_cores']} logical, max {env['cpu_max_mhz']} MHz |
| RAM | {env['ram_gb']} GB |
| OS | {env['os']} |
| Software | Python {env['python']}, torch {env['torch']} (MKL {env['mkl']}, oneDNN {env['mkldnn']}), onnxruntime {env['onnxruntime']}, codecarbon {env['codecarbon']} |
| Published peak (task 5) | {PEAK['fp32_gflops'] or 'to be filled in settings.PEAK'} GFLOP/s FP32, {PEAK['mem_bandwidth_gbs'] or 'to be filled'} GB/s ({PEAK['source'] or 'source: manufacturer spec sheet'}) |

## 7. Metrics and reporting
- Latency: p50 / p95 / p99 in ms plus a histogram. Throughput: samples/s = batch / median batch latency.
- Scaling: throughput vs batch size and speed-up vs threads, shown against ideal linear speed-up.
- Roofline: achieved GFLOP/s (matmul 2n³/t) and GB/s (add 3·4·N/t) vs the published peak, plus arithmetic intensity.
- Energy/carbon: CodeCarbon (offline, country {CFG['country_iso_code']}), reported as an **estimate** with its limitations.
- Runtime comparison: a difference is only reported as real if it exceeds the run-to-run variation
  (non-overlapping per-trial medians and Welch t-test p < 0.05).
"""
    write_text("protocol.md", text)


if __name__ == "__main__":
    main()
