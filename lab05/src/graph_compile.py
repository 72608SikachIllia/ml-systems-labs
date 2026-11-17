"""Task 6 (part 1): inspect the graph of a small PyTorch model and compare
eager execution against torch.compile and torch.jit.trace.

Graph inspection
  * torch.fx.symbolic_trace -> the forward graph (one node per operation)
  * walking loss.grad_fn    -> the autograd (backward) graph PyTorch builds,
    the same idea as Value._prev in our engine

Timing (inference, after warm-up, median of 5 runs) for several batch sizes:
  * eager           - normal PyTorch, one Python call per layer
  * torch.compile   - TorchDynamo + Inductor; may fail on Windows without a
                      C++ compiler, then it is reported as unsupported
  * torch.jit.trace - records the ops once and replays them (TorchScript)
"""
import csv
import time
import traceback

from common import N_RUNS, RESULTS, SEED, require_torch, save_json

BATCH_SIZES = [1, 32, 1024]
WARMUP = 10
ITERS = {1: 500, 32: 300, 1024: 50}   # calls per timed run


def make_model(torch):
    from torch import nn
    torch.manual_seed(SEED)
    return nn.Sequential(
        nn.Linear(64, 256), nn.ReLU(),
        nn.Linear(256, 256), nn.ReLU(),
        nn.Linear(256, 10),
    ).eval()


def inspect_graphs(torch, model):
    import torch.fx

    gm = torch.fx.symbolic_trace(model)
    fx_lines = ["# torch.fx forward graph", str(gm.graph), "", "# generated code", gm.code]
    (RESULTS / "graph_fx.txt").write_text("\n".join(fx_lines))

    x = torch.randn(4, 64)
    loss = model(x).sum()
    lines, seen, stack = ["# autograd graph of model(x).sum() (from loss.grad_fn)"], set(), [(loss.grad_fn, 0)]
    while stack:
        fn, depth = stack.pop()
        if fn is None or id(fn) in seen:
            continue
        seen.add(id(fn))
        name = type(fn).__name__
        if name == "AccumulateGrad":
            p = fn.variable
            name += f"  -> parameter {tuple(p.shape)}"
        lines.append("  " * depth + name)
        for nxt, _ in reversed(fn.next_functions):
            stack.append((nxt, depth + 1))
    (RESULTS / "graph_autograd.txt").write_text("\n".join(lines))

    tensors = {"input x": x}
    for pname, p in model.named_parameters():
        tensors[pname] = p
    info = [{"tensor": k, "shape": list(t.shape), "dtype": str(t.dtype),
             "is_contiguous": t.is_contiguous(), "stride": list(t.stride()),
             "requires_grad": t.requires_grad} for k, t in tensors.items()]
    print(f"fx graph: {len(list(gm.graph.nodes))} nodes; autograd graph: {len(seen)} nodes")
    return {"fx_nodes": [f"{n.op}:{n.target}" for n in gm.graph.nodes],
            "autograd_nodes": len(seen), "tensors": info}


def bench(torch, fn, x, iters):
    with torch.inference_mode():
        for _ in range(WARMUP):
            fn(x)
        times = []
        for _ in range(N_RUNS):
            t0 = time.perf_counter()
            for _ in range(iters):
                fn(x)
            times.append((time.perf_counter() - t0) / iters)
    times.sort()
    return times[len(times) // 2], times


def first_call(torch, fn, x):
    """Time of the very first call = tracing/compilation cost."""
    with torch.inference_mode():
        t0 = time.perf_counter()
        out = fn(x)
    return time.perf_counter() - t0, out


def main():
    torch = require_torch()
    model = make_model(torch)
    graph_info = inspect_graphs(torch, model)

    rows, notes = [], {}
    for bs in BATCH_SIZES:
        x = torch.randn(bs, 64)
        with torch.inference_mode():
            ref = model(x)
        iters = ITERS[bs]

        eager_med, _ = bench(torch, model, x, iters)
        rows.append({"batch": bs, "mode": "eager", "median_us": eager_med * 1e6,
                     "speedup_vs_eager": 1.0, "first_call_s": "", "status": "ok"})

        # torch.compile
        try:
            torch._dynamo.reset()
            compiled = torch.compile(model, dynamic=False)
            t_first, out = first_call(torch, compiled, x)
            assert torch.allclose(out, ref, atol=1e-5), "compiled output differs"
            med, _ = bench(torch, compiled, x, iters)
            rows.append({"batch": bs, "mode": "torch.compile", "median_us": med * 1e6,
                         "speedup_vs_eager": eager_med / med, "first_call_s": t_first,
                         "status": "ok"})
        except Exception as e:  # noqa: BLE001 - we want to record any failure
            msg = f"{type(e).__name__}: {str(e).splitlines()[0][:200] if str(e) else ''}"
            notes.setdefault("torch.compile", msg)
            (RESULTS / "compile_error.txt").write_text(traceback.format_exc())
            rows.append({"batch": bs, "mode": "torch.compile", "median_us": "",
                         "speedup_vs_eager": "", "first_call_s": "",
                         "status": "unsupported: " + msg})

        # torch.jit.trace (fallback the manual asks for, measured always)
        try:
            t0 = time.perf_counter()
            with torch.no_grad():
                traced = torch.jit.trace(model, x)
            t_trace = time.perf_counter() - t0
            with torch.inference_mode():
                assert torch.allclose(traced(x), ref, atol=1e-5), "traced output differs"
            med, _ = bench(torch, traced, x, iters)
            rows.append({"batch": bs, "mode": "torch.jit.trace", "median_us": med * 1e6,
                         "speedup_vs_eager": eager_med / med, "first_call_s": t_trace,
                         "status": "ok"})
        except Exception as e:  # noqa: BLE001
            msg = f"{type(e).__name__}: {str(e).splitlines()[0][:200] if str(e) else ''}"
            notes.setdefault("torch.jit.trace", msg)
            rows.append({"batch": bs, "mode": "torch.jit.trace", "median_us": "",
                         "speedup_vs_eager": "", "first_call_s": "",
                         "status": "unsupported: " + msg})

    for r in rows:
        if r["median_us"] != "":
            print(f"batch {r['batch']:5d}  {r['mode']:16s} {r['median_us']:10.1f} us  "
                  f"x{r['speedup_vs_eager']:.2f} vs eager")
        else:
            print(f"batch {r['batch']:5d}  {r['mode']:16s} {r['status']}")

    with open(RESULTS / "compile_timing.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    save_json({"model": "Linear(64,256)-ReLU-Linear(256,256)-ReLU-Linear(256,10), float32, eval",
               "warmup_calls": WARMUP, "runs": N_RUNS, "iters_per_run": ITERS,
               "torch_threads": torch.get_num_threads(), "errors": notes,
               "graph": graph_info, "timing": rows}, "compile_summary.json")


if __name__ == "__main__":
    main()
