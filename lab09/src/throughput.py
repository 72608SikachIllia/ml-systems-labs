"""Task 3 - throughput vs batch size [1, 2, 4, ..., 128].

Throughput = batch / median batch latency (samples/s), per trial; the plot shows the median
over trials with min-max error bars. "Stops improving" = smallest batch that reaches 95% of
the best throughput (later batches add < 5%).

Usage (from the repo root): python lab09/src/throughput.py
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from common import (CFG, RESULTS, conditions, load_model, md_table, sample_input, set_seed, summarize,
                    time_calls, write_json, write_text)


def main():
    cond = conditions("throughput")
    set_seed()
    model = load_model()
    rows = []
    with torch.inference_mode():
        for b in CFG["batch_sizes"]:
            x = sample_input(b)
            per_trial, lat = [], []
            for _ in range(CFG["trials"]):
                _, timed = time_calls(lambda: model(x))
                s = summarize(timed)
                per_trial.append(b / (s["p50"] / 1000))
                lat += timed
            st = summarize(lat)
            rows.append({"batch": b, "throughput": float(np.median(per_trial)), "tput_min": min(per_trial),
                         "tput_max": max(per_trial), "lat_p50": st["p50"], "lat_p95": st["p95"],
                         "lat_per_sample_us": 1000 * st["p50"] / b})
            print(f"batch {b:4d}: {rows[-1]['throughput']:,.0f} samples/s (p50 {st['p50']:.3f} ms)")
    best = max(r["throughput"] for r in rows)
    knee = next(r for r in rows if r["throughput"] >= 0.95 * best)
    for i, r in enumerate(rows):
        r["gain_vs_prev"] = None if i == 0 else r["throughput"] / rows[i - 1]["throughput"] - 1
        r["speedup_vs_b1"] = r["throughput"] / rows[0]["throughput"]
    write_json("throughput.json", {"rows": rows, "knee_batch": knee["batch"], "best_throughput": best,
                                   "threads": torch.get_num_threads(), "conditions": cond})
    cols = [("batch", None), ("throughput", "{:,.0f}"), ("tput_min", "{:,.0f}"), ("tput_max", "{:,.0f}"),
            ("gain_vs_prev", "{:+.0%}"), ("speedup_vs_b1", "{:.1f}x"), ("lat_p50", "{:.3f}"),
            ("lat_p95", "{:.3f}"), ("lat_per_sample_us", "{:.1f}")]
    write_text("throughput.md", f"{torch.get_num_threads()} threads, {CFG['trials']} trials × {CFG['reps']} runs per batch size.\n\n"
               + md_table(rows, cols, ["Batch", "Throughput (samples/s, median of trials)", "Min trial", "Max trial",
                                       "Gain vs previous", "vs batch 1", "Batch latency p50 (ms)", "p95 (ms)",
                                       "Per-sample time (µs)"])
               + f"\nThroughput reaches 95% of its maximum ({best:,.0f} samples/s) at batch **{knee['batch']}**; "
                 "larger batches add less than 5%.\n")

    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    b = [r["batch"] for r in rows]
    t = [r["throughput"] for r in rows]
    ax[0].errorbar(b, t, yerr=[[r["throughput"] - r["tput_min"] for r in rows], [r["tput_max"] - r["throughput"] for r in rows]],
                   fmt="o-", capsize=3)
    ax[0].axvline(knee["batch"], c="gray", ls=":", label=f"95% of max at batch {knee['batch']}")
    ax[0].set_ylabel("samples / s"); ax[0].set_title("Throughput vs batch size"); ax[0].legend()
    ax[1].plot(b, [r["lat_p50"] for r in rows], "s-", c="tab:red", label="batch latency p50")
    ax[1].plot(b, [r["lat_per_sample_us"] / 1000 for r in rows], "^--", c="tab:green", label="per-sample time")
    ax[1].set_yscale("log"); ax[1].set_ylabel("ms (log)"); ax[1].set_title("Latency vs batch size"); ax[1].legend()
    for a in ax:
        a.set_xscale("log", base=2); a.set_xticks(b); a.set_xticklabels(b); a.set_xlabel("batch size"); a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(RESULTS / "throughput.png", dpi=150)


if __name__ == "__main__":
    main()
