"""Task 7 - PyTorch vs ONNX Runtime under the same protocol.

Same model, same input, same thread count, 10 warm-up + 100 timed calls per trial,
5 trials per runtime, INTERLEAVED (torch, ort, ort, torch, torch, ...) so drift affects both.
A difference counts as real only if it exceeds run-to-run variation: the per-trial medians
of the two runtimes must not overlap AND Welch's t-test on the per-trial medians gives p < 0.05.

Usage (from the repo root): python lab09/src/compare_runtimes.py
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy import stats

from common import (CFG, EXPORT, RESULTS, conditions, load_model, md_table, sample_input, summarize,
                    time_calls, write_json, write_text)


def export(model):
    path = EXPORT / "cnn.onnx"
    torch.onnx.export(model, (sample_input(1),), str(path), input_names=["input"], output_names=["logits"],
                      dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}}, opset_version=17)
    return path


def main():
    import onnxruntime as ort
    cond = conditions("runtime comparison")
    model = load_model()
    path = export(model)
    so = ort.SessionOptions()
    so.intra_op_num_threads = torch.get_num_threads()   # same thread budget as PyTorch
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])

    results, check = {}, {}
    with torch.inference_mode():
        for b in (1, CFG["thread_batch"]):
            xt = sample_input(b)
            xn = xt.numpy()
            check[b] = float(np.abs(sess.run(None, {"input": xn})[0] - model(xt).numpy()).max())
            fns = {"PyTorch": lambda: model(xt), "ONNX Runtime": lambda: sess.run(None, {"input": xn})}
            per = {k: {"p50s": [], "all": []} for k in fns}
            for t in range(CFG["trials"]):
                order = list(fns) if t % 2 == 0 else list(fns)[::-1]
                for k in order:
                    _, timed = time_calls(fns[k])
                    per[k]["p50s"].append(summarize(timed)["p50"])
                    per[k]["all"] += timed
            a, o = per["PyTorch"]["p50s"], per["ONNX Runtime"]["p50s"]
            p = float(stats.ttest_ind(a, o, equal_var=False).pvalue) if len(a) > 1 else None
            overlap = not (max(a) < min(o) or max(o) < min(a))
            diff = float(np.median(o) - np.median(a))
            results[b] = {"per_trial_p50": {k: v["p50s"] for k, v in per.items()},
                          "pooled": {k: summarize(v["all"]) for k, v in per.items()},
                          "median_of_trials": {"PyTorch": float(np.median(a)), "ONNX Runtime": float(np.median(o))},
                          "run_to_run_range": {"PyTorch": float(max(a) - min(a)), "ONNX Runtime": float(max(o) - min(o))},
                          "diff_ms_ort_minus_torch": diff, "ratio_torch_over_ort": float(np.median(a) / np.median(o)),
                          "welch_p": p, "ranges_overlap": overlap,
                          "significant": (not overlap) and (p is not None and p < 0.05),
                          "max_abs_output_diff": check[b]}
            r = results[b]
            print(f"batch {b}: torch {r['median_of_trials']['PyTorch']:.4f} ms vs ORT {r['median_of_trials']['ONNX Runtime']:.4f} ms "
                  f"(p={p}, overlap={overlap}) -> {'REAL difference' if r['significant'] else 'within noise'}")

    write_json("runtimes.json", {"results": {str(k): v for k, v in results.items()}, "threads": torch.get_num_threads(),
                                 "onnxruntime": ort.__version__, "conditions": cond})
    rows = []
    for b, r in results.items():
        for k in ("PyTorch", "ONNX Runtime"):
            s = r["pooled"][k]
            rows.append({"batch": b, "rt": k, "med": r["median_of_trials"][k], "p50": s["p50"], "p95": s["p95"],
                         "p99": s["p99"], "range": r["run_to_run_range"][k]})
    verdicts = "\n".join(
        f"- **Batch {b}:** ORT − PyTorch = {r['diff_ms_ort_minus_torch']:+.4f} ms (PyTorch/ORT = {r['ratio_torch_over_ort']:.2f}×). "
        f"Run-to-run range: PyTorch {r['run_to_run_range']['PyTorch']:.4f} ms, ORT {r['run_to_run_range']['ONNX Runtime']:.4f} ms. "
        f"Per-trial medians {'overlap' if r['ranges_overlap'] else 'do not overlap'}, Welch p = {r['welch_p']:.2g}. "
        f"→ {'**the difference exceeds run-to-run variation**' if r['significant'] else '**not distinguishable from run-to-run variation**'}. "
        f"Outputs agree to {r['max_abs_output_diff']:.1e}."
        for b, r in results.items())
    write_text("runtimes.md", f"{torch.get_num_threads()} threads for both runtimes, {CFG['trials']} interleaved trials × "
               f"({CFG['warmup']} warm-up + {CFG['reps']} timed). Latency in ms.\n\n"
               + md_table(rows, [("batch", None), ("rt", None), ("med", "{:.4f}"), ("p50", "{:.4f}"), ("p95", "{:.4f}"),
                                 ("p99", "{:.4f}"), ("range", "{:.4f}")],
                          ["Batch", "Runtime", "Median of trial p50s", "Pooled p50", "p95", "p99",
                           "Range of trial p50s (run-to-run)"])
               + "\n" + verdicts + "\n")

    fig, ax = plt.subplots(1, len(results), figsize=(6 * len(results), 4.3))
    for a, (b, r) in zip(np.atleast_1d(ax), results.items()):
        for j, k in enumerate(("PyTorch", "ONNX Runtime")):
            v = r["per_trial_p50"][k]
            a.scatter([j] * len(v), v, s=40, alpha=0.8)
            a.hlines(np.median(v), j - 0.2, j + 0.2, colors="black")
        a.set_xticks([0, 1]); a.set_xticklabels(["PyTorch", "ONNX Runtime"]); a.set_ylabel("per-trial p50 (ms)")
        a.set_title(f"Batch {b}: {'significant' if r['significant'] else 'within noise'} (p={r['welch_p']:.2g})")
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(RESULTS / "runtimes.png", dpi=150)


if __name__ == "__main__":
    main()
