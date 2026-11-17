"""Build lab05/report.md from the files in lab05/results/."""
from common import GRAD_TOL, LAB_DIR, load_json

AUTHOR = "Illia Sikach"
STUDENT_ID = "72608"


def fmt(v, spec=".3g"):
    if v is None or v == "":
        return "n/a"
    return format(v, spec) if isinstance(v, (int, float)) else str(v)


def section_env(lines):
    v = load_json("versions.json") or {}
    lines += ["## Environment", "",
              f"Python {v.get('python', '?')}, PyTorch {v.get('torch', '?')}, "
              f"NumPy {v.get('numpy', '?')}, scikit-learn {v.get('sklearn', '?')}, "
              f"{v.get('platform', '?')}, PyTorch threads: {v.get('torch_threads', '?')}.", ""]


def section_engine(lines):
    lines += [
        "## 1. Autograd engine (tasks 1-3)", "",
        "The engine is in `src/engine.py`. Every `Value` is one node of the computation graph. "
        "It stores four things:", "",
        "- `data`: the number from the forward pass;",
        "- `grad`: the derivative of the final output with respect to this node;",
        "- `_prev`: the parent nodes it was computed from;",
        "- `_backward`: the local derivative rule. It takes `out.grad` and adds the right amount to each parent.", "",
        "Addition, multiplication, power and ReLU (plus exp, log and sigmoid for task 5) each create a new "
        "`Value` and link it to its inputs. So the graph is built automatically during the forward pass.", "",
        "`backward()` does four steps. It sorts the graph topologically with an iterative DFS "
        "(no recursion limit on big graphs). It sets the output gradient to 1. It visits the nodes in "
        "reverse order. Each rule uses `+=`, so a node that is used several times gets the sum of all "
        "its contributions instead of only the last one.", ""]


def section_grads(lines):
    g = load_json("grad_check.json")
    lines += ["## 2. Gradient check (task 4)", ""]
    if not g:
        lines += ["Not run.", ""]
        return
    lines += [f"Inputs a, b, c are 5 random numbers each (seed 42). Tolerance: {GRAD_TOL:g}. "
              "Numerical gradients use central differences with h = 1e-6. "
              "PyTorch uses float64 tensors.", "",
              "| Test | Max abs diff vs PyTorch | Max abs diff vs numerical | Result |",
              "|---|---|---|---|"]
    for name, t in g["tests"].items():
        lines.append(f"| `{name}` | {fmt(t['max_abs_diff_vs_torch'], '.2e')} | "
                     f"{fmt(t['max_abs_diff_vs_numerical'], '.2e')} | "
                     f"{'PASS' if t['pass'] else 'FAIL'} |")
    lines += ["", "The first row is the expression from the manual. The `reuse` test uses the same "
              "node several times and checks that gradients are accumulated. The `all ops` test covers "
              "every operation of the engine. Full per-element gradients are in `results/grad_check.csv`.", ""]
    lines += ["Note: in the manual's expression, the input to ReLU is a square, so it is never negative "
              "and ReLU acts as the identity there. ReLU with negative inputs is tested in `all ops`.", ""]


def section_moons(lines):
    m = load_json("moons_summary.json")
    lines += ["## 3. make_moons: our engine vs PyTorch (task 5)", ""]
    if not m:
        lines += ["Not run.", ""]
        return
    c = m["config"]
    lines += [f"Data: `make_moons(n_samples={c['n_samples']}, noise={c['noise']}, random_state=42)`. "
              f"Model: {c['architecture']}, {c['loss']} loss, {c['optimizer']}, lr {c['lr']}, "
              f"{c['epochs']} epochs, {c['dtype']}. Both versions start from the same weights. "
              f"Time is the median of {c['runs']} full training runs.", "",
              "| Implementation | Median time (s) | Final loss | Train accuracy |",
              "|---|---|---|---|"]
    for key, label in (("engine", "Our engine (scalar Value)"), ("torch", "PyTorch (tensors)")):
        if key in m:
            r = m[key]
            lines.append(f"| {label} | {r['median_s']:.3f} | {r['final_loss']:.4f} | {r['accuracy']:.3f} |")
    lines.append("")
    if "torch" in m:
        lines += [f"PyTorch is **{m['speedup_torch_vs_engine']:.0f}x faster**. The two loss curves "
                  f"differ by at most {m['max_loss_curve_diff']:.1e}, so the engine trains the model in "
                  "the same way as PyTorch. My engine is slow because every multiply and add is a "
                  "Python object and a Python function call. PyTorch does the whole batch in one "
                  "C++ call per layer.", ""]
    lines += ["![loss curve](results/moons_loss_curve.png)", ""]


def section_graph(lines):
    s = load_json("compile_summary.json")
    lines += ["## 4. PyTorch graph inspection (task 6)", ""]
    if not s:
        lines += ["Not run (PyTorch missing).", ""]
        return
    gi = s["graph"]
    lines += [f"Model: {s['model']}.", "",
              f"The `torch.fx` forward graph has {len(gi['fx_nodes'])} nodes: "
              + ", ".join(f"`{n}`" for n in gi["fx_nodes"]) + ". "
              f"The autograd graph of `model(x).sum()` has {gi['autograd_nodes']} nodes. "
              "Full graphs are in `results/graph_fx.txt` and `results/graph_autograd.txt`. "
              "The autograd graph is the same idea as `_prev` and `_backward` in my engine, "
              "but each node works on a whole tensor, not on one number.", "",
              "| Tensor | Shape | dtype | Contiguous | Stride |", "|---|---|---|---|---|"]
    for t in gi["tensors"]:
        lines.append(f"| {t['tensor']} | {t['shape']} | {t['dtype']} | {t['is_contiguous']} | {t['stride']} |")
    lines.append("")


def section_compile(lines):
    s = load_json("compile_summary.json")
    lines += ["## 5. Eager vs compiled execution (task 6)", ""]
    if not s:
        lines += ["Not run (PyTorch missing).", ""]
        return
    lines += [f"Inference time per call after {s['warmup_calls']} warm-up calls, "
              f"median of {s['runs']} runs. PyTorch threads: {s['torch_threads']}.", "",
              "| Batch | Mode | Median time per call (us) | Speedup vs eager | First call / trace time (s) | Status |",
              "|---|---|---|---|---|---|"]
    for r in s["timing"]:
        lines.append(f"| {r['batch']} | {r['mode']} | {fmt(r['median_us'], '.1f')} | "
                     f"{fmt(r['speedup_vs_eager'], '.2f')} | {fmt(r['first_call_s'], '.2f')} | {r['status']} |")
    lines.append("")
    if s.get("errors"):
        lines += ["Errors: " + "; ".join(f"{k}: `{v}`" for k, v in s["errors"].items()), ""]


def section_contig(lines):
    s = load_json("contiguity_summary.json")
    lines += ["## 6. Non-contiguous tensors (task 6)", ""]
    if not s:
        lines += ["Not run (PyTorch missing).", ""]
        return
    lines += [f"x is a {s['size']}x{s['size']} float32 tensor. Each view is compared with a contiguous "
              "copy of the same shape and values. Time per op, median of 5 runs.", "",
              "| Tensor | Shape | Contiguous | Stride | Shares memory with x |", "|---|---|---|---|---|"]
    for t in s["tensors"]:
        lines.append(f"| {t['tensor']} | {t['shape']} | {t['is_contiguous']} | {t['stride']} | "
                     f"{fmt(t['shares_memory_with_x'])} |")
    lines += ["", "| View | Op | Contiguous (ms) | Non-contiguous (ms) | Slowdown |", "|---|---|---|---|---|"]
    for r in s["timing"]:
        lines.append(f"| {r['view']} | {r['op']} | {fmt(r['contiguous_ms'], '.3f')} | "
                     f"{fmt(r['non_contiguous_ms'], '.3f')} | {fmt(r['slowdown'], '.2f')} |")
    worst = max((r for r in s["timing"] if r["slowdown"] != ""), key=lambda r: r["slowdown"])
    lines += ["", f"The biggest slowdown was {worst['slowdown']:.1f}x for `{worst['op']}` on "
              f"`{worst['view']}`. A view is free to create because it only changes the strides. "
              "But the elements are not next to each other in memory anymore, so the CPU cache and "
              "vector instructions work worse. Matmul libraries can read a transposed matrix directly, "
              "so for matmul the difference can be small.", ""]


def section_note(lines):
    s = load_json("compile_summary.json")
    lines += ["## 7. When does compilation help?", ""]
    if s:
        ok = [r for r in s["timing"] if r["mode"] == "torch.compile" and r["status"] == "ok"]
        mode = "torch.compile"
        if not ok:
            ok = [r for r in s["timing"] if r["mode"] == "torch.jit.trace" and r["status"] == "ok"]
            mode = "torch.jit.trace"
            lines += ["`torch.compile` did not work on my machine (see the error above), "
                      "so I used `torch.jit.trace` as the manual allows.", ""]
        if ok:
            parts = [f"{r['speedup_vs_eager']:.2f}x at batch {r['batch']}" for r in ok]
            lines += [f"In my runs, {mode} compared to eager was " + ", ".join(parts) + ". "
                      f"The first call took {ok[0]['first_call_s']:.2f} s because the model is "
                      "traced and compiled at that moment.", ""]
            eager = {r["batch"]: r["median_us"] for r in s["timing"] if r["mode"] == "eager"}
            for r in ok:
                gain_us = eager[r["batch"]] - r["median_us"]
                if gain_us > 0:
                    calls = r["first_call_s"] * 1e6 / gain_us
                    lines += [f"- Batch {r['batch']}: compilation pays back after about "
                              f"{calls:,.0f} calls.".replace(",", " ")]
                else:
                    lines += [f"- Batch {r['batch']}: the compiled version was not faster, "
                              "so compilation never pays back here."]
            lines.append("")
    lines += [
        "My conclusions:", "",
        "- Compilation helps when the same model with the same input shapes runs many times, "
        "for example in a training loop or in a server. The one-time compile cost is then shared "
        "across many calls.",
        "- It helps most when there are many small ops that can be fused (for example bias + ReLU after "
        "a matmul) and when Python overhead per op is large compared to the math, which is the case "
        "for small batches. On a GPU the gain is usually bigger because launching each kernel is expensive.",
        "- It helps little when one big matmul takes almost all the time, because eager PyTorch already "
        "calls an optimized library (MKL/oneDNN) for it.",
        "- It does not pay off for a script that runs only a few times, when input shapes change often "
        "(each new shape can trigger a recompile), or while debugging, because eager mode is easier to "
        "inspect.", ""]


def main():
    lines = ["# Lab 5: Frameworks and automatic differentiation", "",
             f"**Author:** {AUTHOR} (ID {STUDENT_ID})", "",
             "Run everything with one command from the repository root:", "",
             "```bash", "python lab05/src/run_all.py", "```", ""]
    section_env(lines)
    section_engine(lines)
    section_grads(lines)
    section_moons(lines)
    section_graph(lines)
    section_compile(lines)
    section_contig(lines)
    section_note(lines)
    (LAB_DIR / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {LAB_DIR / 'report.md'}")


if __name__ == "__main__":
    main()
