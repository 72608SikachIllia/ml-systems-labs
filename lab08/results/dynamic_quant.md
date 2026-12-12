Backend: **fbgemm** (machine `AMD64`). `torch.ao.quantization.quantize_dynamic(model, {nn.Linear}, dtype=torch.qint8)`: Linear weights are stored as int8. Activations are quantized on the fly for every batch, using the observed min/max of that batch. Conv layers stay fp32 because PyTorch has no dynamic conv. Linear layers hold 90.7% of the parameters.

| Variant | Test acc | Size | Latency B=1 (ms) | Latency B=128 (ms) |
|---|---|---|---|---|
| Baseline fp32 | 92.87% | 3.81 MB | 1.087 | 74.86 |
| Dynamic int8 (Linear) | 92.84% | 1.22 MB | 1.148 | 66.11 |

Size: 3.12x smaller. Latency B=128: 1.13x. Accuracy change: -0.03 pp.

Quantized modules: `conv1: Conv2d`, `conv2: Conv2d`, `conv3: Conv2d`, `pool: MaxPool2d`, `fc1: Linear`, `fc2: Linear`, `dropout: Dropout`
