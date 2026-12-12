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
