# Individual Project Proposal

**Student:** Illia Sikach  **Student ID:** 72608
**Title:** On-device clothing-category classifier for a CPU-only edge device

## Problem
A retail or warehouse kiosk sorts returned items: a camera captures a centred, grey-scale
product image, and the device must assign one of 10 clothing categories in real time. It runs on
a small CPU-only box with no GPU and no network connection, so the model must meet a strict latency
and storage budget while staying accurate on the hard, visually similar categories (shirt vs
T-shirt vs pullover vs coat).

## Dataset
**Fashion-MNIST** (course default project dataset), loaded with `torchvision.datasets.FashionMNIST`.
- Source: Zalando Research (Xiao, Rasul & Vollgraf, 2017), MIT licence.
- Size: 70,000 grey-scale 28×28 images, 10 balanced classes (60,000 train / 10,000 test), about 30 MB.
- Split: 55,000 train / 5,000 validation (seed 42, the same split as Labs 3, 6 and 7) / official 10,000 test.
  Normalisation statistics come from the train split only.
- Known biases and limits: these are catalogue photos of Zalando products (mostly Western fashion), centred
  on a clean background at a fixed scale. Real camera images will differ in lighting, background, pose and
  resolution (domain shift). Classes 0, 2, 4 and 6 (T-shirt, pullover, coat, shirt) are visually close and
  cause most errors.

## Success metric
- **Primary:** top-1 test accuracy **≥ 92%** for the final optimized (INT8) model, losing at most 1 percentage point
  vs. the FP32 baseline.
- **Secondary:** macro-F1, and recall of the hardest class (**shirt**) ≥ 70%.

## Deployment constraints
| Constraint | Target | How it is measured |
|---|---|---|
| Latency | **≤ 50 ms** per image (batch 1) | median of 100 runs after warm-up, CPU, `torch.set_num_threads(1)` as an edge proxy |
| Model size | **≤ 5 MB** | size of the saved model file on disk |
| Hardware | CPU only, no GPU | — |

## Baseline model
A compact CNN: 5 Conv-BN-ReLU layers (32-32 | pool | 64-64 | pool | 128), global average pooling,
dropout, and FC to 10 classes. About 0.14M parameters, roughly 0.6 MB in FP32. Trained with the Lab 6 pipeline
practices (seed 42, Adam + cosine LR, light augmentation: random crop with 2-px padding and horizontal flip).

## Planned optimization: quantization
1. **Post-training static INT8 quantization** (FX graph mode, fuse Conv+BN+ReLU, calibrate on 500 random
   training images, fbgemm backend). This gives about 4× smaller weights and integer kernels on CPU.
2. If accuracy drops by more than 1 pp, switch to **quantization-aware training** for a few epochs.
3. Report FP32 vs INT8 accuracy, macro-F1, shirt recall, median/p95 latency, file size, and an accuracy-vs-latency plot.

## Risks and mitigation
- *Shirt/T-shirt/pullover confusion:* tracked with per-class recall and error-slice analysis (Lab 11).
- *Laptop CPU differs from the target box:* single-thread latency is used as a conservative proxy, with a documented protocol.
- *Domain shift to real photos:* the corruption tests in Lab 11 (noise, blur, brightness) estimate the sensitivity.

## Milestones
Lab 8: data pipeline + baseline + `metrics.json` · Lab 10: deployed prototype (FastAPI) ·
Lab 11: hardening, `model_card.md`. Code lives in `project/`.
