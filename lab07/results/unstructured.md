Magnitude pruning of all Conv2d/Linear weights (biases kept). Fine-tune: Adam lr 0.0005, 3 epochs, mask fixed (gradients of pruned weights zeroed and weights re-masked after every step).

| Scope | Target weight sparsity | Share of all params zero (incl. biases) | Non-zero params | Test acc after pruning | Test acc after 3-epoch fine-tune | Non-zero MACs / image |
|---|---|---|---|---|---|---|
| global | 0.00 | 0.000 | 997,434 | 0.9287 | 0.9318 | 30,031,776 |
| global | 0.25 | 0.250 | 748,170 | 0.9288 | 0.9312 | 27,815,823 |
| global | 0.50 | 0.500 | 498,906 | 0.9291 | 0.9319 | 24,813,846 |
| global | 0.75 | 0.750 | 249,642 | 0.9265 | 0.9339 | 17,124,819 |
| global | 0.90 | 0.900 | 100,084 | 0.9068 | 0.9331 | 9,077,686 |
| global | 0.95 | 0.950 | 50,231 | 0.8455 | 0.9252 | 5,630,900 |
| layerwise | 0.00 | 0.000 | 997,434 | 0.9287 | 0.9318 | 30,031,776 |
| layerwise | 0.25 | 0.250 | 748,170 | 0.9264 | 0.9330 | 22,523,832 |
| layerwise | 0.50 | 0.500 | 498,906 | 0.9012 | 0.9333 | 15,015,888 |
| layerwise | 0.75 | 0.750 | 249,642 | 0.8125 | 0.9293 | 7,507,944 |
| layerwise | 0.90 | 0.900 | 100,084 | 0.1361 | 0.9033 | 3,003,217 |
| layerwise | 0.95 | 0.950 | 50,230 | 0.1000 | 0.8466 | 1,501,510 |

Per-layer sparsity produced by **global** pruning (one threshold for the whole network):

| Layer | global 0.25 | global 0.50 | global 0.75 | global 0.90 | global 0.95 |
|---|---|---|---|---|---|
| conv1.weight | 0.00 | 0.01 | 0.06 | 0.16 | 0.22 |
| conv2.weight | 0.06 | 0.15 | 0.39 | 0.66 | 0.78 |
| conv3.weight | 0.07 | 0.18 | 0.46 | 0.73 | 0.84 |
| fc1.weight | 0.27 | 0.53 | 0.78 | 0.92 | 0.96 |
| fc2.weight | 0.04 | 0.11 | 0.31 | 0.62 | 0.78 |
