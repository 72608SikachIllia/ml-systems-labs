Whole filters with the smallest L2 norm removed from conv1, conv2 and conv3; the next layer's matching input channels (and fc1 input columns) are removed too, so the result is a smaller dense network.

| Filters removed / conv layer | Conv channels | Params | Params removed | MMACs / image | Size | Test acc after pruning | Test acc after fine-tune | Latency B=1 (ms) | Latency B=128 (ms) |
|---|---|---|---|---|---|---|---|---|---|
| 0% | 32-64-128 | 997,434 | 0.0% | 30.0 | 3.81 MB | 0.9287 | 0.9308 | 1.079 | 78.18 |
| 10% | 29-58-115 | 888,665 | 10.9% | 24.7 | 3.39 MB | 0.9264 | 0.9293 | 1.050 | 73.62 |
| 25% | 24-48-96 | 731,194 | 26.7% | 17.1 | 2.79 MB | 0.9176 | 0.9316 | 0.672 | 56.79 |
| 50% | 16-32-64 | 476,474 | 52.2% | 7.8 | 1.82 MB | 0.8828 | 0.9308 | 0.481 | 31.28 |
