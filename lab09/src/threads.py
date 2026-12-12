"""Task 4 - CPU thread scaling [1, 2, 4, 8, max] vs ideal linear speed-up.

Measured for two workloads: batch 64 (throughput, enough work to split) and batch 1
(latency, very little work per call). Thread counts above the number of logical cores
are skipped; "max" = os.cpu_count() (logical cores).

Usage (from the repo root): python lab09/src/threads.py
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from common import (CFG, RESULTS, conditions, env_info, load_model, md_table, sample_input, set_seed,
                    summarize, time_calls, write_json, write_text)


def thread_list():
    mx = os.cpu_count() or 1
    out = []
    for t in CFG["thread_counts"]:
        t = mx if t == "max" else int(t)
        if t <= mx and t not in out:
            out.append(t)
    return out


def main():
    cond = conditions("threads")
    env = env_info()
    default = torch.get_num_threads()
    set_seed()
    model = load_model()
    workloads = {"batch64": sample_input(CFG["thread_batch"]), "batch1": sample_input(1)}
    rows = []
    with torch.inference_mode():
        for t in thread_list():
            torch.set_num_threads(t)
            row = {"threads": t}
            for name, x in workloads.items():
                p50s = []
                for _ in range(CFG["trials"]):
                    _, timed = time_calls(lambda: model(x))
                    p50s.append(summarize(timed)["p50"])
                row[f"{name}_p50"] = float(np.median(p50s))
                row[f"{name}_tput"] = x.shape[0] / (row[f"{name}_p50"] / 1000)
            rows.append(row)
            print(f"{t} threads: batch64 {row['batch64_tput']:,.0f} samples/s, batch1 {row['batch1_p50']:.4f} ms")
    torch.set_num_threads(default)

    b0 = rows[0]
    for r in rows:
        r["speedup64"] = b0["batch64_p50"] / r["batch64_p50"]
        r["speedup1"] = b0["batch1_p50"] / r["batch1_p50"]
        r["eff64"] = r["speedup64"] / r["threads"]
        r["eff1"] = r["speedup1"] / r["threads"]
    best = max(rows, key=lambda r: r["speedup64"])
    # Amdahl fit on batch 64: speedup = 1 / ((1-p) + p/n) -> parallel fraction p
    fits = [(1 - 1 / r["speedup64"]) / (1 - 1 / r["threads"]) for r in rows if r["threads"] > 1]
    p_par = float(np.clip(np.median(fits), 0, 1)) if fits else None
    write_json("threads.json", {"rows": rows, "default_threads": default, "physical_cores": env["physical_cores"],
                                "logical_cores": env["logical_cores"], "amdahl_parallel_fraction": p_par,
                                "best": best, "conditions": cond})
    cols = [("threads", None), ("batch64_tput", "{:,.0f}"), ("speedup64", "{:.2f}x"), ("eff64", "{:.0%}"),
            ("batch1_p50", "{:.4f}"), ("speedup1", "{:.2f}x"), ("eff1", "{:.0%}")]
    write_text("threads.md", f"CPU: {env['cpu']}, {env['physical_cores']} physical / {env['logical_cores']} logical cores "
               f"(PyTorch default: {default} threads). Median over {CFG['trials']} trials.\n\n"
               + md_table(rows, cols, ["Threads", "Batch 64 throughput (samples/s)", "Speed-up", "Efficiency",
                                       "Batch 1 latency p50 (ms)", "Speed-up", "Efficiency"])
               + f"\nBest batch-64 speed-up: {best['speedup64']:.2f}× at {best['threads']} threads (ideal "
                 f"{best['threads']}×)."
               + (f" Amdahl fit: parallel fraction ≈ {p_par:.2f}.\n" if p_par is not None else "\n"))

    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    th = [r["threads"] for r in rows]
    ax.plot(th, th, "k--", label="ideal linear")
    ax.plot(th, [r["speedup64"] for r in rows], "o-", label=f"batch {CFG['thread_batch']} (throughput)")
    ax.plot(th, [r["speedup1"] for r in rows], "s-", label="batch 1 (latency)")
    if p_par is not None:
        ax.plot(th, [1 / ((1 - p_par) + p_par / n) for n in th], ":", c="gray", label=f"Amdahl p={p_par:.2f}")
    if env["physical_cores"]:
        ax.axvline(env["physical_cores"], c="tab:red", ls=":", label="physical cores")
    ax.set_xlabel("threads"); ax.set_ylabel("speed-up vs 1 thread"); ax.set_xticks(th)
    ax.set_title("Thread scaling"); ax.grid(alpha=0.3); ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS / "threads.png", dpi=150)


if __name__ == "__main__":
    main()
