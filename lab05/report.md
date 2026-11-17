# Lab 5: Frameworks and automatic differentiation

**Author:** Illia Sikach (ID 72608)

Run everything with one command from the repository root:

```bash
python lab05/src/run_all.py
```

## Environment

Python 3.11.8, PyTorch 2.3.1+cpu, NumPy 1.26.4, scikit-learn 1.5.0, Windows-10-10.0.19045-SP0, PyTorch threads: 4.

## 1. Autograd engine (tasks 1-3)

The engine is in `src/engine.py`. Every `Value` is one node of the computation graph. It stores four things:

- `data`: the number from the forward pass;
- `grad`: the derivative of the final output with respect to this node;
- `_prev`: the parent nodes it was computed from;
- `_backward`: the local derivative rule. It takes `out.grad` and adds the right amount to each parent.

Addition, multiplication, power and ReLU (plus exp, log and sigmoid for task 5) each create a new `Value` and link it to its inputs. So the graph is built automatically during the forward pass.

`backward()` does four steps. It sorts the graph topologically with an iterative DFS (no recursion limit on big graphs). It sets the output gradient to 1. It visits the nodes in reverse order. Each rule uses `+=`, so a node that is used several times gets the sum of all its contributions instead of only the last one.

## 2. Gradient check (task 4)

Inputs a, b, c are 5 random numbers each (seed 42). Tolerance: 1e-06. Numerical gradients use central differences with h = 1e-6. PyTorch uses float64 tensors.

| Test | Max abs diff vs PyTorch | Max abs diff vs numerical | Result |
|---|---|---|---|
| `main ((a*b + c)**2).relu().sum()` | 0.00e+00 | 6.72e-10 | PASS |
| `reuse (x*x + x*y + x)` | 4.44e-16 | 4.88e-10 | PASS |
| `all ops` | 1.11e-16 | 2.97e-10 | PASS |

The first row is the expression from the manual. The `reuse` test uses the same node several times and checks that gradients are accumulated. The `all ops` test covers every operation of the engine. Full per-element gradients are in `results/grad_check.csv`.

Note: in the manual's expression, the input to ReLU is a square, so it is never negative and ReLU acts as the identity there. ReLU with negative inputs is tested in `all ops`.

## 3. make_moons: our engine vs PyTorch (task 5)

Data: `make_moons(n_samples=100, noise=0.1, random_state=42)`. Model: 2 -> 8 (ReLU) -> 1 (sigmoid), BCE loss, full-batch gradient descent, lr 1.0, 100 epochs, float64. Both versions start from the same weights. Time is the median of 5 full training runs.

| Implementation | Median time (s) | Final loss | Train accuracy |
|---|---|---|---|
| Our engine (scalar Value) | 5.299 | 0.2443 | 0.870 |
| PyTorch (tensors) | 0.040 | 0.2443 | 0.870 |

PyTorch is **133x faster**. The two loss curves differ by at most 2.2e-16, so the engine trains the model in the same way as PyTorch. My engine is slow because every multiply and add is a Python object and a Python function call. PyTorch does the whole batch in one C++ call per layer.

![loss curve](results/moons_loss_curve.png)

## 4. PyTorch graph inspection (task 6)

Model: Linear(64,256)-ReLU-Linear(256,256)-ReLU-Linear(256,10), float32, eval.

The `torch.fx` forward graph has 7 nodes: `placeholder:input`, `call_module:0`, `call_module:1`, `call_module:2`, `call_module:3`, `call_module:4`, `output:output`. The autograd graph of `model(x).sum()` has 4 nodes. Full graphs are in `results/graph_fx.txt` and `results/graph_autograd.txt`. The autograd graph is the same idea as `_prev` and `_backward` in my engine, but each node works on a whole tensor, not on one number.

| Tensor | Shape | dtype | Contiguous | Stride |
|---|---|---|---|---|
| input x | [4, 64] | torch.float32 | True | [64, 1] |
| 0.weight | [256, 64] | torch.float32 | True | [64, 1] |
| 0.bias | [256] | torch.float32 | True | [1] |
| 2.weight | [256, 256] | torch.float32 | True | [256, 1] |
| 2.bias | [256] | torch.float32 | True | [1] |
| 4.weight | [10, 256] | torch.float32 | True | [256, 1] |
| 4.bias | [10] | torch.float32 | True | [1] |

## 5. Eager vs compiled execution (task 6)

Inference time per call after 10 warm-up calls, median of 5 runs. PyTorch threads: 4.

| Batch | Mode | Median time per call (us) | Speedup vs eager | First call / trace time (s) | Status |
|---|---|---|---|---|---|
| 1 | eager | 44.4 | 1.00 | n/a | ok |
| 1 | torch.compile | 55.3 | 0.80 | 0.00 | ok |
| 1 | torch.jit.trace | 34.9 | 1.27 | 0.13 | ok |
| 32 | eager | 100.8 | 1.00 | n/a | ok |
| 32 | torch.compile | 113.1 | 0.89 | 0.00 | ok |
| 32 | torch.jit.trace | 86.8 | 1.16 | 0.02 | ok |
| 1024 | eager | 1154.2 | 1.00 | n/a | ok |
| 1024 | torch.compile | 1225.7 | 0.94 | 0.00 | ok |
| 1024 | torch.jit.trace | 1152.3 | 1.00 | 0.03 | ok |

## 6. Non-contiguous tensors (task 6)

x is a 2048x2048 float32 tensor. Each view is compared with a contiguous copy of the same shape and values. Time per op, median of 5 runs.

| Tensor | Shape | Contiguous | Stride | Shares memory with x |
|---|---|---|---|---|
| x | [2048, 2048] | True | [2048, 1] | n/a |
| x.t() (transpose) | [2048, 2048] | False | [1, 2048] | 1 |
| x.t() (transpose) .contiguous() | [2048, 2048] | True | [2048, 1] | 0 |
| x[:, ::2] (step slice) | [2048, 1024] | False | [2048, 2] | 1 |
| x[:, ::2] (step slice) .contiguous() | [2048, 1024] | True | [1024, 1] | 0 |

| View | Op | Contiguous (ms) | Non-contiguous (ms) | Slowdown |
|---|---|---|---|---|
| x.t() (transpose) | add (t + 1) | 2.388 | 1.830 | 0.77 |
| x.t() (transpose) | sum(dim=1) | 1.361 | 4.920 | 3.62 |
| x.t() (transpose) | exp | 1.920 | 1.878 | 0.98 |
| x.t() (transpose) | matmul (t @ W) | 9.624 | 10.743 | 1.12 |
| x.t() (transpose) | .contiguous() copy | n/a | 6.520 | n/a |
| x[:, ::2] (step slice) | add (t + 1) | 0.798 | 1.178 | 1.48 |
| x[:, ::2] (step slice) | sum(dim=1) | 0.530 | 0.865 | 1.63 |
| x[:, ::2] (step slice) | exp | 0.775 | 1.317 | 1.70 |
| x[:, ::2] (step slice) | matmul (t @ W) | 4.315 | 6.648 | 1.54 |
| x[:, ::2] (step slice) | .contiguous() copy | n/a | 1.207 | n/a |

The biggest slowdown was 3.6x for `sum(dim=1)` on `x.t() (transpose)`. A view is free to create because it only changes the strides. But the elements are not next to each other in memory anymore, so the CPU cache and vector instructions work worse. Matmul libraries can read a transposed matrix directly, so for matmul the difference can be small.

## 7. When does compilation help?

In my runs, torch.compile compared to eager was 0.80x at batch 1, 0.89x at batch 32, 0.94x at batch 1024. The first call took 0.00 s because the model is traced and compiled at that moment.

- Batch 1: the compiled version was not faster, so compilation never pays back here.
- Batch 32: the compiled version was not faster, so compilation never pays back here.
- Batch 1024: the compiled version was not faster, so compilation never pays back here.

My conclusions:

- Compilation helps when the same model with the same input shapes runs many times, for example in a training loop or in a server. The one-time compile cost is then shared across many calls.
- It helps most when there are many small ops that can be fused (for example bias + ReLU after a matmul) and when Python overhead per op is large compared to the math, which is the case for small batches. On a GPU the gain is usually bigger because launching each kernel is expensive.
- It helps little when one big matmul takes almost all the time, because eager PyTorch already calls an optimized library (MKL/oneDNN) for it.
- It does not pay off for a script that runs only a few times, when input shapes change often (each new shape can trigger a recompile), or while debugging, because eager mode is easier to inspect.
