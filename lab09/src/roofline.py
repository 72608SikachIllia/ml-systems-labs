"""Task 5 - roofline-style experiment.

* Matmul n x n (fp32), n in [128, ..., 2048]: achieved FLOP/s = 2 n^3 / t.
  Arithmetic intensity (ideal, each matrix moved once) = 2n^3 / (3 * 4 n^2) = n / 6 FLOP/byte.
* Element-wise add c = a + b with N floats: achieved bandwidth = 3 * 4 * N / t (read a, b; write c).
  Arithmetic intensity = N / (12 N) = 1/12 FLOP/byte.
* The Lab 3 CNN (batch 64) as a third point.
Each workload is classified by comparing its intensity with the ridge point
peak FLOP/s / peak bandwidth of the CPU (settings.PEAK; estimated if not filled in).

Usage (from the repo root): python lab09/src/roofline.py
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

from common import (CFG, PEAK, RESULTS, conditions, env_info, load_model, md_table, sample_input, set_seed,
                    summarize, time_calls, write_json, write_text)


def peak_values(env):
    """Published peak if filled in settings.PEAK, else a labelled estimate."""
    if PEAK["fp32_gflops"] and PEAK["mem_bandwidth_gbs"]:
        return PEAK["fp32_gflops"], PEAK["mem_bandwidth_gbs"], f"published ({PEAK['source'] or 'spec sheet'})"
    cap = getattr(torch.backends.cpu, "get_cpu_capability", lambda: "unknown")()
    flops_per_cycle = 64 if "512" in cap else 32 if "AVX2" in cap.upper() else 16  # FP32, 2 FMA units
    ghz = (env["cpu_max_mhz"] or 3000) / 1000
    gflops = (env["physical_cores"] or 1) * ghz * flops_per_cycle
    bw = PEAK["mem_bandwidth_gbs"] or 51.2  # dual-channel DDR4-3200 assumption
    src = (f"ESTIMATE: {env['physical_cores']} cores × {ghz:.2f} GHz × {flops_per_cycle} FLOP/cycle ({cap}); "
           f"bandwidth {'from settings' if PEAK['mem_bandwidth_gbs'] else 'assumed dual-channel DDR4-3200 = 51.2 GB/s'}. "
           "Replace with the published values in settings.PEAK")
    return PEAK["fp32_gflops"] or gflops, bw, src


def cnn_point(model, batch):
    """FLOPs (2 x MACs of conv/linear) and bytes moved (weights + every layer's input and output)."""
    flops, act_bytes = 0, 0
    hooks = []

    def hook(m, inp, out):
        nonlocal flops, act_bytes
        if isinstance(m, nn.Conv2d):
            flops += 2 * m.weight.numel() * out.shape[2] * out.shape[3] * out.shape[0]
        elif isinstance(m, nn.Linear):
            flops += 2 * m.weight.numel() * out.shape[0]
        act_bytes += inp[0].numel() * 4 + out.numel() * 4

    for m in model.modules():
        if len(list(m.children())) == 0:
            hooks.append(m.register_forward_hook(hook))
    with torch.inference_mode():
        model(sample_input(batch))
    for h in hooks:
        h.remove()
    w_bytes = sum(p.numel() * 4 for p in model.parameters())
    return flops, act_bytes + w_bytes


def main():
    cond = conditions("roofline")
    env = env_info()
    set_seed()
    peak_gflops, peak_bw, peak_src = peak_values(env)
    ridge = peak_gflops / peak_bw

    def classify(ai):
        return "memory-bound" if ai < ridge else "compute-bound"

    mm = []
    for n in CFG["matmul_sizes"]:
        a, b, c = torch.randn(n, n), torch.randn(n, n), torch.empty(n, n)
        p50s = []
        for _ in range(CFG["trials"]):
            _, timed = time_calls(lambda: torch.mm(a, b, out=c), warmup=CFG["warmup"], reps=CFG["matmul_reps"][n])
            p50s.append(summarize(timed)["p50"])
        t = sorted(p50s)[len(p50s) // 2] / 1000
        g = 2 * n ** 3 / t / 1e9
        ai = n / 6
        mm.append({"n": n, "time_ms": t * 1000, "gflops": g, "ai": ai, "pct_peak": 100 * g / peak_gflops,
                   "roof": min(peak_gflops, ai * peak_bw), "class": classify(ai)})
        print(f"matmul {n}: {g:.1f} GFLOP/s ({mm[-1]['pct_peak']:.0f}% of peak)")

    add = []
    for N in CFG["add_sizes"]:
        a, b, c = torch.randn(N), torch.randn(N), torch.empty(N)
        p50s = []
        for _ in range(CFG["trials"]):
            _, timed = time_calls(lambda: torch.add(a, b, out=c), warmup=CFG["warmup"], reps=CFG["add_reps"])
            p50s.append(summarize(timed)["p50"])
        t = sorted(p50s)[len(p50s) // 2] / 1000
        bw = 3 * 4 * N / t / 1e9
        add.append({"N": N, "mb": 3 * 4 * N / 2 ** 20, "time_ms": t * 1000, "gbs": bw, "gflops": N / t / 1e9,
                    "ai": 1 / 12, "pct_peak_bw": 100 * bw / peak_bw, "class": classify(1 / 12)})
        print(f"add N={N:>9,}: {bw:.1f} GB/s ({add[-1]['pct_peak_bw']:.0f}% of peak bandwidth)")

    model = load_model()
    flops, bytes_ = cnn_point(model, CFG["thread_batch"])
    x = sample_input(CFG["thread_batch"])
    with torch.inference_mode():
        p50s = [summarize(time_calls(lambda: model(x))[1])["p50"] for _ in range(CFG["trials"])]
    t = sorted(p50s)[len(p50s) // 2] / 1000
    cnn = {"batch": CFG["thread_batch"], "flops": flops, "bytes": bytes_, "ai": flops / bytes_,
           "gflops": flops / t / 1e9, "time_ms": t * 1000, "pct_peak": 100 * flops / t / 1e9 / peak_gflops,
           "class": classify(flops / bytes_)}

    write_json("roofline.json", {"peak_gflops": peak_gflops, "peak_bw_gbs": peak_bw, "peak_source": peak_src,
                                 "ridge_flop_per_byte": ridge, "matmul": mm, "add": add, "cnn": cnn,
                                 "cpu": env["cpu"], "threads": torch.get_num_threads(), "conditions": cond})
    big = add[-1]
    text = (f"CPU: **{env['cpu']}**, {torch.get_num_threads()} threads. Peak: **{peak_gflops:.0f} GFLOP/s FP32**, "
            f"**{peak_bw:.1f} GB/s** ({peak_src}). Ridge point = {ridge:.1f} FLOP/byte: below it a workload is "
            "memory-bound, above it compute-bound.\n\n**Matrix multiply** (median of "
            f"{CFG['trials']} trials):\n\n"
            + md_table(mm, [("n", None), ("time_ms", "{:.3f}"), ("gflops", "{:.1f}"), ("pct_peak", "{:.0f}%"),
                            ("ai", "{:.1f}"), ("class", None)],
                       ["n", "Time (ms)", "Achieved GFLOP/s", "% of peak", "Intensity (FLOP/byte)", "Class"])
            + "\n**Element-wise add** (3 × 4 × N bytes moved):\n\n"
            + md_table(add, [("N", "{:,}"), ("mb", "{:.1f}"), ("time_ms", "{:.4f}"), ("gbs", "{:.1f}"),
                             ("pct_peak_bw", "{:.0f}%"), ("class", None)],
                       ["N", "Working set (MB)", "Time (ms)", "Achieved GB/s", "% of peak BW", "Class"])
            + f"\n**Lab 3 CNN**, batch {cnn['batch']}: {cnn['flops'] / 1e6:.1f} MFLOP and about {cnn['bytes'] / 2 ** 20:.1f} MB "
              f"moved per batch, so intensity is {cnn['ai']:.1f} FLOP/byte and {cnn['gflops']:.1f} GFLOP/s is achieved "
              f"({cnn['pct_peak']:.1f}% of peak), which classifies it as **{cnn['class']}**. The largest add (N = {big['N']:,}, "
              f"{big['mb']:.0f} MB) reaches {big['gbs']:.1f} GB/s.\n")
    write_text("roofline.md", text)

    fig, ax = plt.subplots(1, 2, figsize=(14, 5))
    xs = [1 / 64, 1000]
    grid = np.logspace(np.log10(xs[0]), np.log10(xs[1]), 200)
    ax[0].plot(grid, np.minimum(peak_gflops, grid * peak_bw), "k-", lw=2, label="roofline (peak)")
    ax[0].axvline(ridge, c="gray", ls=":", label=f"ridge {ridge:.1f} FLOP/B")
    ax[0].scatter([m["ai"] for m in mm], [m["gflops"] for m in mm], c="tab:blue", s=50, label="matmul n×n", zorder=3)
    for m in mm:
        ax[0].annotate(str(m["n"]), (m["ai"], m["gflops"]), textcoords="offset points", xytext=(5, -10), fontsize=8)
    ax[0].scatter([r["ai"] for r in add], [r["gflops"] for r in add], c="tab:orange", s=40,
                  label="element-wise add (various N)", zorder=3)
    ax[0].scatter([cnn["ai"]], [cnn["gflops"]], c="tab:green", marker="*", s=200, label="Lab 3 CNN (batch 64)", zorder=3)
    ax[0].set_xscale("log"); ax[0].set_yscale("log")
    ax[0].set_xlabel("arithmetic intensity (FLOP/byte)"); ax[0].set_ylabel("GFLOP/s")
    ax[0].set_title("Roofline (log-log)"); ax[0].legend(fontsize=8); ax[0].grid(alpha=0.3, which="both")
    ax[1].plot([a["mb"] for a in add], [a["gbs"] for a in add], "o-", c="tab:orange")
    ax[1].axhline(peak_bw, c="k", ls="--", label="peak DRAM bandwidth")
    ax[1].set_xscale("log"); ax[1].set_xlabel("working set 3·4·N (MB, log)"); ax[1].set_ylabel("achieved GB/s")
    ax[1].set_title("Element-wise add bandwidth vs size (cache effects)"); ax[1].legend(); ax[1].grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(RESULTS / "roofline.png", dpi=150)


if __name__ == "__main__":
    main()
