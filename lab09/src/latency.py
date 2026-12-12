"""Task 2 - single-sample latency: p50 / p95 / p99, histogram, cold-start effects.

* Warm measurement: 5 trials x (10 warm-up + 100 timed) single-image forward passes.
* Cold start: 5 fresh Python processes. Each one times `import torch`, model load,
  and the first 20 calls, to show how much slower the very first requests are.

Usage (from the repo root): python lab09/src/latency.py
"""
import json
import subprocess
import sys
import time

T_START = time.perf_counter()  # for the cold-start child: time before importing torch

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def cold_child():
    t0 = time.perf_counter()
    import torch
    from common import load_model, sample_input
    t_import = time.perf_counter() - t0
    t1 = time.perf_counter()
    model = load_model()
    x = sample_input(1)
    t_load = time.perf_counter() - t1
    calls = []
    with torch.inference_mode():
        for _ in range(20):
            t = time.perf_counter()
            model(x)
            calls.append((time.perf_counter() - t) * 1000)
    print("COLD_JSON " + json.dumps({"import_torch_ms": t_import * 1000, "load_model_and_data_ms": t_load * 1000,
                                     "first_calls_ms": calls}))


def main():
    import torch
    from common import (CFG, RESULTS, conditions, load_model, md_table, sample_input, set_seed, summarize,
                        time_calls, write_json, write_text)

    cond = conditions("latency")
    set_seed()
    model = load_model()
    x = sample_input(1)
    trials, warm_all, timed_all = [], [], []
    with torch.inference_mode():
        for t in range(CFG["trials"]):
            warm, timed = time_calls(lambda: model(x))
            warm_all.append(warm)
            timed_all += timed
            trials.append({"trial": t + 1, **summarize(timed)})
            print(f"trial {t + 1}: p50 {trials[-1]['p50']:.4f} ms  p95 {trials[-1]['p95']:.4f}  p99 {trials[-1]['p99']:.4f}")
    pooled = summarize(timed_all)

    cold = []
    for i in range(CFG["cold_processes"]):
        out = subprocess.run([sys.executable, __file__, "--cold-child"], capture_output=True, text=True, check=True)
        line = next(l for l in out.stdout.splitlines() if l.startswith("COLD_JSON "))
        cold.append(json.loads(line[len("COLD_JSON "):]))
        print(f"cold process {i + 1}: first call {cold[-1]['first_calls_ms'][0]:.3f} ms, "
              f"import torch {cold[-1]['import_torch_ms']:.0f} ms")
    first = [c["first_calls_ms"][0] for c in cold]
    second = [c["first_calls_ms"][1] for c in cold]
    res = {"pooled": pooled, "trials": trials, "warmup_ms": warm_all, "cold": cold,
           "cold_summary": {"first_call_median_ms": float(sorted(first)[len(first) // 2]),
                            "second_call_median_ms": float(sorted(second)[len(second) // 2]),
                            "import_torch_median_ms": float(sorted(c["import_torch_ms"] for c in cold)[len(cold) // 2]),
                            "load_model_median_ms": float(sorted(c["load_model_and_data_ms"] for c in cold)[len(cold) // 2]),
                            "first_call_vs_warm_p50": float(sorted(first)[len(first) // 2] / pooled["p50"])},
           "conditions": cond, "threads": torch.get_num_threads()}
    write_json("latency.json", res)

    cols = [("trial", None), ("p50", "{:.4f}"), ("p95", "{:.4f}"), ("p99", "{:.4f}"), ("mean", "{:.4f}"),
            ("std", "{:.4f}"), ("min", "{:.4f}"), ("max", "{:.4f}")]
    rows = trials + [{"trial": f"**pooled ({pooled['n']} runs)**", **pooled}]
    cs = res["cold_summary"]
    write_text("latency.md", f"Batch 1, {torch.get_num_threads()} threads, {CFG['trials']} trials × "
               f"({CFG['warmup']} warm-up + {CFG['reps']} timed). Latency in ms.\n\n"
               + md_table(rows, cols, ["Trial", "p50", "p95", "p99", "Mean", "Std", "Min", "Max"])
               + f"\nRun-to-run variation of p50 across trials: {min(t['p50'] for t in trials):.4f}–"
                 f"{max(t['p50'] for t in trials):.4f} ms.\n\n**Cold start** ({len(cold)} fresh processes, medians): "
                 f"`import torch` {cs['import_torch_median_ms']:.0f} ms, model + test-data load {cs['load_model_median_ms']:.0f} ms, "
                 f"1st call {cs['first_call_median_ms']:.3f} ms ({cs['first_call_vs_warm_p50']:.1f}× warm p50), "
                 f"2nd call {cs['second_call_median_ms']:.3f} ms.\n")

    fig, ax = plt.subplots(1, 2, figsize=(14, 4.6))
    hi = pooled["p99"] * 1.5
    ax[0].hist([v for v in timed_all if v <= hi], bins=60, color="tab:blue", alpha=0.8)
    for k, c in (("p50", "black"), ("p95", "tab:orange"), ("p99", "tab:red")):
        ax[0].axvline(pooled[k], c=c, ls="--", label=f"{k} = {pooled[k]:.3f} ms")
    ax[0].set_xlabel("latency (ms)"); ax[0].set_ylabel("count")
    ax[0].set_title(f"Single-sample latency, {pooled['n']} timed runs (tail > {hi:.2f} ms not drawn)")
    ax[0].legend()
    for i, c in enumerate(cold):
        ax[1].plot(range(1, len(c["first_calls_ms"]) + 1), c["first_calls_ms"], "o-", ms=3, alpha=0.7,
                   label=f"fresh process {i + 1}")
    ax[1].axhline(pooled["p50"], c="black", ls="--", label="warm p50")
    ax[1].set_yscale("log"); ax[1].set_xlabel("call number in a fresh process"); ax[1].set_ylabel("latency (ms, log)")
    ax[1].set_title("Cold start: first calls after process start"); ax[1].legend(fontsize=7)
    for a in ax:
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(RESULTS / "latency.png", dpi=150)


if __name__ == "__main__":
    if "--cold-child" in sys.argv:
        cold_child()
    else:
        main()
