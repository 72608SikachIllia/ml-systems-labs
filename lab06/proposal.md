# Individual Project Proposal

**Student:** Illia Sikach  **Student ID:** 72608
**Title:** Real-time traffic-sign recognition on a CPU-only edge device

## Problem
Driver-assistance systems on low-cost hardware need to recognise traffic signs from a dash-camera
crop in real time, without a GPU or network connection. The task is to classify a cropped
traffic-sign image into one of 43 classes on a CPU-only device (Raspberry Pi 4 class) within a
strict latency and storage budget.

## Dataset
**GTSRB** (German Traffic Sign Recognition Benchmark), available as `torchvision.datasets.GTSRB`:
about 26.6k training and 12.6k test images, 43 classes, real-world lighting, blur and occlusion.
Images are resized to 32×32 RGB. 10% of the training set is held out (seeded) for validation.
Augmentation: small rotations, brightness/contrast jitter. There are no horizontal flips, because they change
the meaning of some signs.

## Success metric
- **Primary:** top-1 test accuracy **≥ 95%** after optimization, losing at most 1 percentage point vs. the
  FP32 baseline.
- **Secondary:** macro-F1 (rare classes matter for safety), latency and model size below.

## Deployment constraints
| Constraint | Target | How it is measured |
|---|---|---|
| Latency | **≤ 50 ms** per image (batch 1) | median of 100 runs after warm-up, CPU, `torch.set_num_threads(1)` as an edge-device proxy |
| Model size | **≤ 5 MB** | size of the saved model file on disk |
| Hardware | CPU only, no GPU | — |

## Baseline model
A compact CNN, either 3 conv blocks (32-64-128 channels, BatchNorm, ReLU, MaxPool) + global average
pooling + linear layer, or MobileNetV2-0.5 adapted to 32×32. About 0.3–0.7M parameters, i.e.
1.2–2.8 MB in FP32. Training reuses the Lab 6 pipeline (YAML config, seed, checkpoints, MLflow).

## Planned optimization: quantization
1. **Post-training static INT8 quantization** (PyTorch eager mode / FX: fuse Conv+BN+ReLU,
   calibrate on about 500 training images). This gives a 4× size reduction and faster integer kernels on CPU.
2. If accuracy drops by more than 1 pp, switch to **quantization-aware training** for a few epochs.
3. Report FP32 vs INT8: accuracy, macro-F1, median/p95 latency, file size, and an accuracy-vs-latency plot.

## Risks and mitigation
- *Accuracy drop after INT8:* mitigated by per-channel weight quantization and QAT.
- *Laptop CPU is not a Raspberry Pi:* single-thread latency is used as a conservative proxy, and the
  measurement protocol is documented so it can be repeated on target hardware.

## Deliverables
Training and quantization code in `ml-systems-labs/project/`, MLflow runs, benchmark table, and final report.
