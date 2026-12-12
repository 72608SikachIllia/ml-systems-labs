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
