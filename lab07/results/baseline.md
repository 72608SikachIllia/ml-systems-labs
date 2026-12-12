Oversized baseline CNN: conv 1→32→64→128 (3x3, pool after conv2 and conv3), FC 6272→144→10, dropout 0.3. Adam lr 0.001, batch 128, 8 epochs.

| Model | Parameters | Test acc | Size on disk | MMACs / image | Latency B=1 (ms) | Latency B=128 (ms) |
|---|---|---|---|---|---|---|
| Baseline | 997,434 | 92.87% | 3.81 MB | 30.0 | 0.987 | 75.24 |

Parameters per layer:

| Tensor | Parameters | Share |
|---|---|---|
| conv1.weight | 288 | 0.0% |
| conv1.bias | 32 | 0.0% |
| conv2.weight | 18,432 | 1.8% |
| conv2.bias | 64 | 0.0% |
| conv3.weight | 73,728 | 7.4% |
| conv3.bias | 128 | 0.0% |
| fc1.weight | 903,168 | 90.5% |
| fc1.bias | 144 | 0.0% |
| fc2.weight | 1,440 | 0.1% |
| fc2.bias | 10 | 0.0% |
