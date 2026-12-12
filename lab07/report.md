# Lab 7: Compression: pruning and distillation

Student: Illia Sikach, ID 72608

Run from the repo root: `python lab07/src/run_all.py` (re-running regenerates this report).
Code: `lab07/src/`, outputs: `lab07/results/`, environment: `results/versions.txt`.
Data: Fashion-MNIST, same 55k/5k/10k split as Labs 3 and 6 (seed 42), kept as in-memory tensors.

## 1. Oversized baseline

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

## 2. Magnitude pruning

### 2a. Unstructured (global and per layer)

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

### 2b. Structured (whole filters by L2 norm)

Whole filters with the smallest L2 norm removed from conv1, conv2 and conv3; the next layer's matching input channels (and fc1 input columns) are removed too, so the result is a smaller dense network.

| Filters removed / conv layer | Conv channels | Params | Params removed | MMACs / image | Size | Test acc after pruning | Test acc after fine-tune | Latency B=1 (ms) | Latency B=128 (ms) |
|---|---|---|---|---|---|---|---|---|---|
| 0% | 32-64-128 | 997,434 | 0.0% | 30.0 | 3.81 MB | 0.9287 | 0.9308 | 1.079 | 78.18 |
| 10% | 29-58-115 | 888,665 | 10.9% | 24.7 | 3.39 MB | 0.9264 | 0.9293 | 1.050 | 73.62 |
| 25% | 24-48-96 | 731,194 | 26.7% | 17.1 | 2.79 MB | 0.9176 | 0.9316 | 0.672 | 56.79 |
| 50% | 16-32-64 | 476,474 | 52.2% | 7.8 | 1.82 MB | 0.8828 | 0.9308 | 0.481 | 31.28 |

### Accuracy vs sparsity

![sparsity curves](results/sparsity_curves.png)

- **global**: up to 95% of the weights can be removed with ≤ 1 pp accuracy loss after fine-tuning (92.52% vs baseline 92.87%). At 95%, accuracy is 84.55% right after pruning and 92.52% after fine-tuning.
- **layerwise**: up to 75% of the weights can be removed with ≤ 1 pp accuracy loss after fine-tuning (92.93% vs baseline 92.87%). At 95%, accuracy is 10.00% right after pruning and 84.66% after fine-tuning.
- At 95% sparsity, global pruning is +7.86 pp vs layer-wise. The global threshold takes most weights from the huge, redundant fc1 (≈ 90% of all weights) and spares the small conv1 and the classifier fc2. Layer-wise pruning forces the same sparsity on tiny layers, where every weight matters (see the per-layer table).
- Accuracy right after pruning (dashed lines) shows the damage. The 3-epoch fine-tune with the mask fixed recovers most of it, because the remaining weights re-adapt.
- **Structured:** removing 50% of the filters in every conv layer removes 52% of the parameters and 74% of the MACs. Test accuracy after fine-tuning is 93.08% (vs 93.08% for the 0% reference). Per removed weight, structured pruning hurts accuracy much more than unstructured pruning, because whole feature maps disappear. In exchange, it reduces real compute.

## 3. Latency and on-disk size: dense vs sparse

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

![latency and size](results/latency_size.png)

- Unstructured pruning, dense kernels: B=128 latency is 76.73 ms at 0% and 76.50 ms at 95% sparsity (1.00x). There is **no real speed-up**: the masked model has the same tensor shapes, so the same multiplications are executed.
- CSR sparse matmul for the FC layers: 77.47 ms at 95% (B=128), 1.173 ms at B=1 vs dense 0.974 ms. Any gain is limited to fc1/fc2, because the convolutions (where most of the MACs are) have no sparse CPU kernel and stay dense.
- Structured pruning at 50% filters: 78.18 → 31.28 ms at B=128 (2.50x). This is a real speed-up, because the tensors are physically smaller and the same dense kernels do less work.
- Storage: the dense file is always 3.81 MB, because zeros are stored explicitly. CSR stores each non-zero value plus its column index (4 + 8 bytes with int64, 4 + 4 bytes with int32), so it only wins below a density of about 1/3 (int64) or 1/2 (int32). Here CSR int64 is first smaller at 75% sparsity and int32 at 75%. At 95% sparsity: dense 3.81 MB, CSR int32 397.7 KB, gzip 451.6 KB.

**Why unstructured sparsity rarely speeds up dense CPU kernels:**

1. **Dense kernels do not skip zeros.** PyTorch on CPU calls oneDNN/MKL GEMM and convolution
   kernels. They work on fixed tensor shapes and multiply every element, so `0 × w` costs exactly as
   much as any other multiply-add. Masking changes values, not shapes, so the work is identical.
2. **Sparse formats add overhead.** CSR needs an index per non-zero and indirect, irregular
   memory access (gathers). This breaks SIMD vectorisation and cache-friendly blocking, so each
   non-zero costs several times a dense MAC. Sparse kernels only break even at very high sparsity
   (often > 90–95%), and at batch 1 the per-call overhead dominates for small layers.
3. **The convolutions stay dense.** PyTorch has no general sparse-convolution kernel for CPU. In this
   network the convolutions do most of the MACs (fc1 has most of the weights but little compute),
   so even a perfect sparse FC layer saves little time.
4. **Irregular sparsity does not map to hardware.** Speed-ups need structure the hardware can exploit:
   whole filters or channels (structured pruning, shown above), blocks, or N:M patterns such as
   NVIDIA 2:4 sparse tensor cores. Unstructured sparsity is mainly a **storage and transfer** win
   (smaller compressed or sparse files), not a latency win, unless specialised sparse
   hardware or libraries are used.

## 4. Knowledge distillation

T = 4.0, alpha = 0.5, 10 epochs, Adam lr 0.001, same initial weights and data order for both students.

| Model | Params | Test acc | Size | MMACs / image | Latency B=1 (ms) | Latency B=128 (ms) | Smaller than teacher | Faster than teacher (B=128) |
|---|---|---|---|---|---|---|---|---|
| Teacher (baseline) | 997,434 | 92.87% | 3.81 MB | 30.03 | 0.987 | 75.24 | 1.0x | 1.0x |
| Student, plain CE | 105,866 | 90.92% | 416.7 KB | 1.12 | 0.230 | 11.96 | 9.4x | 6.3x |
| Student, distilled (KD) | 105,866 | 91.13% | 416.7 KB | 1.12 | 0.223 | 11.97 | 9.4x | 6.3x |

KD vs plain student: +0.21 percentage points. Gap to the teacher: plain 1.95 pp, distilled 1.74 pp.

![distillation](results/distill.png)

Loss: `alpha * CE(student, y) + (1 - alpha) * T^2 * KL`, with T = 4.0 and alpha = 0.5.
The manual writes the KL term as `KL(softmax(student/T) || softmax(teacher/T))`. The implementation
uses the standard Hinton et al. direction `KL(p_teacher || p_student)`
(`F.kl_div(log_softmax(s/T), log_softmax(t/T), log_target=True)`). This direction is what
`F.kl_div` computes in the usual KD recipe, and its gradient with respect to the student logits is
`(p_s - p_t) / T`, which the `T^2` factor rescales to the same magnitude as the CE term. The
literal direction is also available (`CFG["kl_direction"] = "student||teacher"` in `settings.py`).

- Student: 105,866 params (9.4x fewer than the teacher), 416.7 KB, B=128 latency 11.96 ms vs teacher 75.24 ms (6.3x faster).
- Test accuracy: teacher 92.87%, plain student 90.92%, distilled student 91.13% (+0.21 pp from KD).
- The distilled student beats the plain student trained from the same initial weights and data order, so the teacher's soft targets add information beyond the hard labels: similarities between classes, such as shirt vs T-shirt vs pullover.
- Size and latency of the two students are identical (same architecture). Distillation only changes training cost: the teacher must exist and runs one forward pass per training batch.

## 5. Summary by Ch. 9 efficiency pillars

| Model | Test acc | DATA: training samples processed (M, incl. teacher) | DATA: supervision | MODEL: params | MODEL: non-zero params | MODEL: dense size | MODEL: best format size | COMPUTE: MMACs/img (dense) | COMPUTE: MMACs/img (non-zero) | COMPUTE: latency B=1 (ms) | COMPUTE: latency B=128 (ms) | ENERGY: µJ/img dense exec (est.) | ENERGY: µJ/img ideal sparse (est.) | ENERGY: total training time (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Baseline (teacher) | 92.87% | 0.44 | hard | 997,434 | 997,434 | 3.81 MB | 3.81 MB | 30.0 | 30.0 | 0.987 | 75.24 | 776.5 | 776.5 | 693 |
| Unstructured global 90% | 93.31% | 0.60 | hard | 997,434 | 100,084 | 3.81 MB | 787.3 KB | 30.0 | 9.1 | 1.006 | 74.47 | 776.5 | 169.9 | 953 |
| Unstructured global 95% | 92.52% | 0.60 | hard | 997,434 | 50,231 | 3.81 MB | 397.7 KB | 30.0 | 5.6 | 0.974 | 76.50 | 776.5 | 90.2 | 954 |
| Structured -25% filters | 93.16% | 0.60 | hard | 731,194 | 731,194 | 2.79 MB | 2.79 MB | 17.1 | 17.1 | 0.672 | 56.79 | 546.6 | 546.6 | 877 |
| Structured -50% filters | 93.08% | 0.60 | hard | 476,474 | 476,474 | 1.82 MB | 1.82 MB | 7.8 | 7.8 | 0.481 | 31.28 | 340.8 | 340.8 | 795 |
| Student, plain | 90.92% | 0.55 | hard | 105,866 | 105,866 | 416.7 KB | 416.7 KB | 1.1 | 1.1 | 0.230 | 11.96 | 72.9 | 72.9 | 110 |
| Student, distilled | 91.13% | 0.99 | hard + teacher soft | 105,866 | 105,866 | 416.7 KB | 416.7 KB | 1.1 | 1.1 | 0.223 | 11.97 | 72.9 | 72.9 | 1132 |

Energy columns are an analytic estimate per image: 4.6 pJ per fp32 MAC + 640 pJ per 32-bit
weight read from DRAM (Horowitz, 45 nm). They are useful for comparing models, not as absolute
numbers. Real CPUs keep a 4 MB model largely in cache, which lowers the memory term.

### Conclusion

- **Model pillar (size):** the best compression of storage is *Unstructured global 95%* (397.7 KB vs 3.81 MB).
- **Compute pillar (latency):** the fastest model is *Student, plain* (11.96 ms vs 75.24 ms at B=128, 1.95 pp accuracy cost).
- **Unstructured pruning** gives large storage savings at almost no accuracy cost, but no CPU speed-up and no energy saving with dense kernels. Its "ideal sparse" energy column is only reachable on hardware or libraries that really skip zeros.
- **Structured pruning** is the only pruning method that cuts latency and energy on a normal CPU, at a higher accuracy cost per removed parameter.
- **Distillation** gives the best all-round deployment model: about 10x smaller, much faster and cheaper per inference, with accuracy close to the teacher. The price is paid in the **data/training** pillar (a teacher must be trained first and queried during training).
- Conclusion: if the target is size, prune unstructured (and store sparse or compressed). If the target is CPU latency or energy, change the shapes (structured pruning or a distilled small model). The pillars trade off against each other, and no single technique wins all four.
