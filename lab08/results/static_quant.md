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
