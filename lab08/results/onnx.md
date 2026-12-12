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
