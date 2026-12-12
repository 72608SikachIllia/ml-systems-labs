| Model | Test acc | DATA: training samples processed (M, incl. teacher) | DATA: supervision | MODEL: params | MODEL: non-zero params | MODEL: dense size | MODEL: best format size | COMPUTE: MMACs/img (dense) | COMPUTE: MMACs/img (non-zero) | COMPUTE: latency B=1 (ms) | COMPUTE: latency B=128 (ms) | ENERGY: µJ/img dense exec (est.) | ENERGY: µJ/img ideal sparse (est.) | ENERGY: total training time (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Baseline (teacher) | 92.87% | 0.44 | hard | 997,434 | 997,434 | 3.81 MB | 3.81 MB | 30.0 | 30.0 | 0.987 | 75.24 | 776.5 | 776.5 | 693 |
| Unstructured global 90% | 93.31% | 0.60 | hard | 997,434 | 100,084 | 3.81 MB | 787.3 KB | 30.0 | 9.1 | 1.006 | 74.47 | 776.5 | 169.9 | 953 |
| Unstructured global 95% | 92.52% | 0.60 | hard | 997,434 | 50,231 | 3.81 MB | 397.7 KB | 30.0 | 5.6 | 0.974 | 76.50 | 776.5 | 90.2 | 954 |
| Structured -25% filters | 93.16% | 0.60 | hard | 731,194 | 731,194 | 2.79 MB | 2.79 MB | 17.1 | 17.1 | 0.672 | 56.79 | 546.6 | 546.6 | 877 |
| Structured -50% filters | 93.08% | 0.60 | hard | 476,474 | 476,474 | 1.82 MB | 1.82 MB | 7.8 | 7.8 | 0.481 | 31.28 | 340.8 | 340.8 | 795 |
| Student, plain | 90.92% | 0.55 | hard | 105,866 | 105,866 | 416.7 KB | 416.7 KB | 1.1 | 1.1 | 0.230 | 11.96 | 72.9 | 72.9 | 110 |
| Student, distilled | 91.13% | 0.99 | hard + teacher soft | 105,866 | 105,866 | 416.7 KB | 416.7 KB | 1.1 | 1.1 | 0.223 | 11.97 | 72.9 | 72.9 | 1132 |
