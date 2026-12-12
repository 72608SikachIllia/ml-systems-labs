T = 4.0, alpha = 0.5, 10 epochs, Adam lr 0.001, same initial weights and data order for both students.

| Model | Params | Test acc | Size | MMACs / image | Latency B=1 (ms) | Latency B=128 (ms) | Smaller than teacher | Faster than teacher (B=128) |
|---|---|---|---|---|---|---|---|---|
| Teacher (baseline) | 997,434 | 92.87% | 3.81 MB | 30.03 | 0.987 | 75.24 | 1.0x | 1.0x |
| Student, plain CE | 105,866 | 90.92% | 416.7 KB | 1.12 | 0.230 | 11.96 | 9.4x | 6.3x |
| Student, distilled (KD) | 105,866 | 91.13% | 416.7 KB | 1.12 | 0.223 | 11.97 | 9.4x | 6.3x |

KD vs plain student: +0.21 percentage points. Gap to the teacher: plain 1.95 pp, distilled 1.74 pp.
