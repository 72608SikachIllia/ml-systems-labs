CPU latency, median of 100 (B=1) / 20 (B=128) runs after warm-up, 4 threads, torch 2.3.1+cpu.

**Unstructured (global) pruning:**

| Global sparsity | Dense kernels B=1 (ms) | Dense B=128 (ms) | Speed-up B=128 | CSR FC B=1 (ms) | CSR FC B=128 (ms) | Speed-up B=128 | Dense .pt | CSR int64 idx | CSR int32 idx | Dense + gzip |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.00 | 0.950 | 76.73 | 1.00x | 2.112 | 82.49 | 0.93x | 3.81 MB | 11.42 MB | 7.62 MB | 3.54 MB |
| 0.25 | 1.057 | 76.85 | 1.00x | 1.792 | 82.89 | 0.93x | 3.81 MB | 8.57 MB | 5.71 MB | 2.89 MB |
| 0.50 | 0.963 | 76.00 | 1.01x | 1.522 | 79.69 | 0.96x | 3.81 MB | 5.71 MB | 3.81 MB | 2.07 MB |
| 0.75 | 1.019 | 77.58 | 0.99x | 1.342 | 77.48 | 0.99x | 3.81 MB | 2.86 MB | 1.91 MB | 1.20 MB |
| 0.90 | 1.006 | 74.47 | 1.03x | 1.095 | 76.17 | 1.01x | 3.81 MB | 1.15 MB | 787.3 KB | 664.3 KB |
| 0.95 | 0.974 | 76.50 | 1.00x | 1.173 | 77.47 | 0.99x | 3.81 MB | 594.0 KB | 397.7 KB | 451.6 KB |

**Structured pruning (filters physically removed):**

| Filters removed | Params | B=1 (ms) | B=128 (ms) | Speed-up B=128 | Dense .pt | Test acc |
|---|---|---|---|---|---|---|
| 0% | 997,434 | 1.079 | 78.18 | 1.00x | 3.81 MB | 0.9308 |
| 10% | 888,665 | 1.050 | 73.62 | 1.06x | 3.39 MB | 0.9293 |
| 25% | 731,194 | 0.672 | 56.79 | 1.38x | 2.79 MB | 0.9316 |
| 50% | 476,474 | 0.481 | 31.28 | 2.50x | 1.82 MB | 0.9308 |
