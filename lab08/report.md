# Lab 8: Quantization and export

Student: Illia Sikach, ID 72608

Run from the repo root: `python lab08/src/run_all.py` (needs the Lab 7 checkpoints in `lab07/checkpoints/`).
Code: `lab08/src/`, outputs: `lab08/results/`, environment: `results/versions.txt`.
Models: the Lab 7 baseline CNN (997k params, Fashion-MNIST), its structurally pruned version (50% filters)
and the distilled student (106k params). Test set: 10k images, same split as Labs 3, 6 and 7.

## 1. Manual quantization of one weight tensor

Tensor `conv2.weight` of the Lab 7 baseline, shape (64, 32, 3, 3) (18,432 weights), max|W| = 0.52268. Baseline test accuracy 0.9287. Model accuracy is measured with only this tensor replaced by its reconstruction.

| Bits | Scale | q range ± | MSE | MSE theory (Δ²/12) | SQNR (dB) | Max |error| | Weights → 0 | Distinct codes | Model test acc | Acc drop (pp) |
|---|---|---|---|---|---|---|---|---|---|---|
| 8 | per-tensor | 127 | 1.402e-06 | 1.412e-06 | 36.9 | 0.0021 | 2.3% | 164 | 0.9285 | +0.02 |
| 8 | per-channel | 127 | 4.807e-07 | 4.840e-07 | 41.5 | 0.0020 | 1.3% | 244 | 0.9285 | +0.02 |
| 4 | per-tensor | 7 | 4.670e-04 | 4.646e-04 | 11.6 | 0.0373 | 37.6% | 13 | 0.9286 | +0.01 |
| 4 | per-channel | 7 | 1.600e-04 | 1.593e-04 | 16.3 | 0.0370 | 21.9% | 15 | 0.9295 | -0.08 |
| 2 | per-tensor | 1 | 6.512e-03 | 2.277e-02 | 0.2 | 0.2612 | 99.4% | 3 | 0.1000 | +82.87 |
| 2 | per-channel | 1 | 4.877e-03 | 7.806e-03 | 1.4 | 0.2593 | 91.9% | 3 | 0.9072 | +2.15 |

Worked example (int8, per-tensor, scale = 0.004116):

| # | W | W / scale | q = round(.) | W_hat = q·scale | error |
|---|---|---|---|---|---|
| 0 | -0.042522 | -10.332 | -10 | -0.041156 | +1.37e-03 |
| 1 | +0.012303 | +2.989 | 3 | +0.012347 | +4.35e-05 |
| 2 | +0.089412 | +21.725 | 22 | +0.090543 | +1.13e-03 |
| 3 | +0.034693 | +8.430 | 8 | +0.032925 | -1.77e-03 |
| 4 | -0.021191 | -5.149 | -5 | -0.020578 | +6.13e-04 |
| 5 | -0.029387 | -7.140 | -7 | -0.028809 | +5.78e-04 |

![manual quantization](results/manual_quant.png)

- **8-bit** (codes −127…+127): MSE per-tensor 1.40e-06 vs per-channel 4.81e-07 (2.9x lower). 2% / 1% of the weights round to 0. Model accuracy 92.85% / 92.85%.
- **4-bit** (codes −7…+7): MSE per-tensor 4.67e-04 vs per-channel 1.60e-04 (2.9x lower). 38% / 22% of the weights round to 0. Model accuracy 92.86% / 92.95%.
- **2-bit** (codes −1…+1): MSE per-tensor 6.51e-03 vs per-channel 4.88e-03 (1.3x lower). 99% / 92% of the weights round to 0. Model accuracy 10.00% / 90.72%.
- Each bit removed roughly doubles the step Δ, so MSE ≈ Δ²/12 grows about 4x per bit (8→4 bits: measured 333x; the step grows by 127/7, so Δ²/12 predicts (127/7)² ≈ 329x). The Δ²/12 model fits 8 and 4 bits well. At 2 bits it breaks down because the codes are only −1/0/+1: 99% of the weights collapse to zero and the rest are clipped to ±scale.
- **Per-channel scaling helps** because output channels have very different ranges (right plot). With one per-tensor scale, the channel with the largest |w| sets Δ for everyone, and channels with small weights get only a few levels or are zeroed entirely. A per-channel scale fits each filter's own range. This is why real int8 backends quantize weights per channel.
- **int8 is practically lossless** for this tensor (SQNR 37 dB, accuracy change +0.02 pp). 4-bit per-channel is usable, and 2-bit needs quantization-aware training or a learned non-uniform codebook.

## 2. Post-training dynamic quantization

Backend: **fbgemm** (machine `AMD64`). `torch.ao.quantization.quantize_dynamic(model, {nn.Linear}, dtype=torch.qint8)`: Linear weights are stored as int8. Activations are quantized on the fly for every batch, using the observed min/max of that batch. Conv layers stay fp32 because PyTorch has no dynamic conv. Linear layers hold 90.7% of the parameters.

| Variant | Test acc | Size | Latency B=1 (ms) | Latency B=128 (ms) |
|---|---|---|---|---|
| Baseline fp32 | 92.87% | 3.81 MB | 1.087 | 74.86 |
| Dynamic int8 (Linear) | 92.84% | 1.22 MB | 1.148 | 66.11 |

Size: 3.12x smaller. Latency B=128: 1.13x. Accuracy change: -0.03 pp.

Quantized modules: `conv1: Conv2d`, `conv2: Conv2d`, `conv3: Conv2d`, `pool: MaxPool2d`, `fc1: Linear`, `fc2: Linear`, `dropout: Dropout`

- Size 3.81 MB → 1.22 MB: Linear layers hold 91% of the weights, and their fp32 → int8 conversion is 4x smaller.
- Latency B=128 74.86 → 66.11 ms. Only the FC layers run in int8. The convolutions, which do most of the MACs, stay fp32, so the speed-up is limited. Computing activation ranges at run time also adds overhead, which shows most at B=1.
- Dynamic quantization needs no calibration data, so it is the easiest first step. It is ideal for Linear/LSTM-heavy models (transformers, RNNs) where weight loading dominates.

## 3. Post-training static quantization

Backend **fbgemm**, FX graph mode: `prepare_fx` (fuses conv+ReLU and linear+ReLU, inserts observers) → forward pass over 500 random training images → `convert_fx`. Weights and activations are int8; weights use per-channel symmetric scales and activations use per-tensor affine scales.

| Variant | Test acc | Size | Latency B=1 (ms) | Latency B=128 (ms) |
|---|---|---|---|---|
| Baseline fp32 | 92.87% | 3.81 MB | 1.010 | 75.40 |
| Static int8 (train calib) | 92.84% | 990.2 KB | 0.560 | 20.07 |

Size 3.94x smaller, B=128 latency 3.76x faster, accuracy -0.03 pp.

**Effect of the calibration data** (same model, same procedure):

| Calibration set | Test acc | Drop vs fp32 (pp) |
|---|---|---|
| 500 random training images | 0.9284 | +0.03 |
| 500 images of one class (trouser) | 0.9282 | +0.05 |
| 500 Gaussian-noise images | 0.9282 | +0.05 |

Activation scale per quantized layer (larger scale = wider observed range = coarser steps):

| Layer | 500 random training images | 500 images of one class (trouser) | 500 Gaussian-noise images |
|---|---|---|---|
| conv1 | 0.0195 | 0.0202 | 0.0241 |
| conv2 | 0.0331 | 0.0387 | 0.0490 |
| conv3 | 0.0602 | 0.0626 | 0.0794 |
| fc1 | 0.3008 | 0.1875 | 0.2416 |
| fc2 | 0.6166 | 0.4373 | 0.4478 |

- Static int8: 92.84% vs fp32 92.87%, 3.81 MB → 990.2 KB, B=128 latency 75.40 → 20.07 ms (3.8x). Unlike dynamic quantization, the convolutions also run as int8 kernels, and conv+ReLU are fused, so the speed-up covers the whole network.

**Why the calibration subset must represent real data.** Static quantization fixes the
activation scale and zero-point of every layer once, from the min/max (histogram) that the
observers see during calibration. At inference time these ranges are frozen. If the calibration
images do not look like deployment data:

- the observed ranges are **too narrow**. Real activations then fall outside the range and are **clipped**
  to the extreme int8 value (saturation), which destroys large, often important activations; or
- the ranges are **too wide**. The step Δ = range/255 becomes coarse, and typical activations are squeezed
  into a few int8 levels (large rounding error).

Both errors add up layer after layer. The experiment above shows this directly: the
same model calibrated on noise or on a single class gets different activation scales and loses accuracy,
while 500 random training images (all classes, real intensity statistics) match fp32 closely.
The calibration set should be a random, class-balanced sample from the training distribution (never the
test set). It should also be large enough to cover rare but realistic inputs, and it should be refreshed if the deployment data drifts.

## 4. ONNX export and validation

`torch.onnx.export` (opset 17, dynamic batch axis), validated with `onnx.checker`, run with ONNX Runtime 1.18.0 (CPUExecutionProvider). Outputs were compared on all 10,000 test images; tolerance 0.0001.

| Model | .onnx size | Max |Δlogit| | Mean |Δlogit| | < 0.0001 | Same prediction | Acc PyTorch | Acc ORT |
|---|---|---|---|---|---|---|---|
| baseline | 3.81 MB | 7.63e-06 | 7.22e-07 | PASS | 100.0000% | 0.9287 | 0.9287 |
| distilled | 415.0 KB | 1.14e-05 | 1.10e-06 | PASS | 100.0000% | 0.9113 | 0.9113 |

Latency (CPU, median):

| Model | PyTorch B=1 (ms) | ORT B=1 (ms) | PyTorch B=128 (ms) | ORT B=128 (ms) |
|---|---|---|---|---|
| baseline | 1.141 | 0.318 | 73.38 | 31.30 |
| distilled | 0.330 | 0.061 | 11.51 | 2.47 |

- **baseline**: max |Δlogit| = 7.6e-06 (within the 0.0001 tolerance), 100.00% identical predictions. ORT latency B=1 0.318 ms vs PyTorch 1.141 ms (3.6x).
- **distilled**: max |Δlogit| = 1.1e-05 (within the 0.0001 tolerance), 100.00% identical predictions. ORT latency B=1 0.061 ms vs PyTorch 0.330 ms (5.4x).
- The remaining differences are floating-point rounding: ORT fuses ops and uses different kernels, and the summation order changes. ONNX Runtime is usually faster at small batches because it has less per-call Python/dispatcher overhead than eager PyTorch.

## 5. Combining compression with quantization

Quantized backend: **fbgemm**. CPU latency, median of 100 (B=1) / 20 (B=128) runs. Static quant uses 500 random training images for calibration. Pruned = Lab 7 structured 50% filters, distilled = Lab 7 KD student.

| Variant | Precision | Runtime | Params | Test acc | Δ acc (pp) | Size | Smaller | B=1 (ms) | Faster B=1 | B=128 (ms) | Faster B=128 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Baseline | fp32 | PyTorch | 997,434 | 92.87% | +0.00 | 3.81 MB | 1.0x | 1.101 | 1.00x | 75.66 | 1.00x |
| Pruned (structured 50%) | fp32 | PyTorch | 476,474 | 93.08% | +0.21 | 1.82 MB | 2.1x | 0.488 | 2.26x | 30.86 | 2.45x |
| Distilled (KD student) | fp32 | PyTorch | 105,866 | 91.13% | -1.74 | 416.2 KB | 9.4x | 0.211 | 5.23x | 11.70 | 6.47x |
| Dynamic quant | int8 dyn | PyTorch | 997,434 | 92.84% | -0.03 | 1.22 MB | 3.1x | 1.120 | 0.98x | 66.83 | 1.13x |
| Static quant | int8 | PyTorch | 997,434 | 92.84% | -0.03 | 990.2 KB | 3.9x | 0.485 | 2.27x | 19.23 | 3.93x |
| Pruned + static quant | int8 | PyTorch | 476,474 | 93.02% | +0.15 | 479.4 KB | 8.1x | 0.429 | 2.57x | 10.60 | 7.14x |
| Distilled + static quant | int8 | PyTorch | 105,866 | 91.26% | -1.61 | 113.1 KB | 34.5x | 0.384 | 2.87x | 5.17 | 14.63x |
| Pruned + dynamic quant *(extra)* | int8 dyn | PyTorch | 476,474 | 93.05% | +0.18 | 538.5 KB | 7.2x | 0.630 | 1.75x | 30.55 | 2.48x |
| Distilled + dynamic quant *(extra)* | int8 dyn | PyTorch | 105,866 | 91.19% | -1.68 | 121.7 KB | 32.0x | 0.350 | 3.15x | 12.37 | 6.12x |
| Baseline fp32 (ONNX Runtime) *(extra)* | fp32 | ONNX Runtime | 997,434 | 92.87% | +0.00 | 3.81 MB | 1.0x | 0.318 | 3.46x | 31.30 | 2.42x |
| Distilled fp32 (ONNX Runtime) *(extra)* | fp32 | ONNX Runtime | 105,866 | 91.13% | -1.74 | 415.0 KB | 9.4x | 0.061 | 18.16x | 2.47 | 30.59x |

![variants](results/variants.png)

### Which variant to deploy where

- **Cloud:** **Pruned + static quant** (93.02%, 479.4 KB, B=1 0.429 ms, B=128 10.60 ms). In the cloud, memory and storage are cheap, and requests are batched, so accuracy comes first and throughput (B=128 latency) second. Among the variants within 0.2 pp of the best accuracy, this one has the highest throughput.
- **Edge:** **Pruned + static quant** (93.02%, 479.4 KB, B=1 0.429 ms, B=128 10.60 ms). For an edge CPU (Raspberry Pi / gateway class), the size budget is ≤ 1.00 MB, the device answers single requests (B=1), and int8 kernels (fbgemm/qnnpack) are available. This is the most accurate model under the budget, then the fastest at B=1.
- **Mobile:** **Pruned + static quant** (93.02%, 479.4 KB, B=1 0.429 ms, B=128 10.60 ms). On a phone, the app download size, battery and per-frame latency matter, and qnnpack/XNNPACK int8 kernels are fast on ARM. Among the int8 models within 1.5 pp of the best accuracy, this one has the lowest B=1 latency.
- **TinyML:** **Distilled + static quant** (91.26%, 113.1 KB, B=1 0.384 ms, B=128 5.17 ms). A microcontroller has no OS, often no FPU, and about 256.0 KB of flash for weights, so the model must be fully int8 (static quantization, int8 activations too) and fit the budget. In practice it would be converted to TFLite Micro / CMSIS-NN. Dynamic quant is ruled out because it keeps float activations and float convs.

Quantization stacks with pruning and distillation. Those two reduce the **number** of weights and MACs,
while quantization reduces the **bits** per weight and makes each operation cheaper. The combinations therefore
reach the smallest size and lowest latency. Static quantization is preferred for deployment because it also
converts the activations and convolutions to int8.

## 6. Project milestone

The project data pipeline (Lab 4 structure), the trained baseline model and `metrics.json` are committed in
`project/`. See `project/README.md` and `project/metrics.json`.
