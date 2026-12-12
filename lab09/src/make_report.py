"""Assemble lab09/report.md from lab09/results/.

Usage (from the repo root): python lab09/src/make_report.py
Re-running overwrites report.md. Check that the observations match your numbers.
"""
from settings import CFG, LAB_DIR, QUICK, RESULTS, read_json, write_text


def read(name):
    p = RESULTS / name
    return p.read_text(encoding="utf-8") if p.exists() else f"_missing: results/{name}_\n"


def safe(fn):
    try:
        return fn()
    except (FileNotFoundError, KeyError, StopIteration, ValueError, ZeroDivisionError, IndexError, TypeError) as e:
        return f"_(observations unavailable: {type(e).__name__} {e})_\n"


def obs_latency():
    d = read_json("latency.json")
    p, c = d["pooled"], d["cold_summary"]
    return (f"- Warm single-sample latency: **p50 {p['p50']:.4f} ms, p95 {p['p95']:.4f} ms, p99 {p['p99']:.4f} ms** "
            f"(p99/p50 = {p['p99'] / p['p50']:.2f}). The distribution is right-skewed. Most calls sit near the "
            "minimum, and a tail of slow calls comes from OS scheduling and interrupts, other processes, CPU frequency "
            "changes, cache/TLB misses, and Python garbage collection. Reporting only a mean or one run hides this tail, "
            "which is why the protocol uses p95/p99.\n"
            f"- **Cold start:** in a fresh process, `import torch` takes about {c['import_torch_median_ms']:.0f} ms and loading "
            f"model + data about {c['load_model_median_ms']:.0f} ms. The first forward pass takes {c['first_call_median_ms']:.3f} ms, "
            f"{c['first_call_vs_warm_p50']:.1f}× the warm p50, and the second {c['second_call_median_ms']:.3f} ms. The first call pays for "
            "one-time work: oneDNN/MKL kernel selection and JIT, allocator warm-up, page faults on fresh memory, and cold "
            "instruction/data caches. This is why the protocol discards 10 warm-up calls, and why a deployed service "
            "should run a few dummy requests at start-up.\n")


def obs_throughput():
    d = read_json("throughput.json")
    r = d["rows"]
    return (f"- Throughput rises from {r[0]['throughput']:,.0f} samples/s at batch 1 to {d['best_throughput']:,.0f} "
            f"({d['best_throughput'] / r[0]['throughput']:.1f}×). It reaches 95% of the maximum at **batch {d['knee_batch']}**, "
            "after which it stops improving.\n"
            "- Small batches are dominated by fixed per-call overhead (Python and the dispatcher, kernel launch, and "
            "threading synchronisation), so a bigger batch spreads that cost over more samples. Once the conv kernels "
            "are large enough to keep all cores and SIMD units busy, the cost per sample becomes constant and throughput "
            "plateaus. Activations then grow past the caches, and larger batches can even get slightly slower.\n"
            "- Trade-off: batch latency keeps growing with batch size, so a latency-bound service (batch 1) and a "
            "throughput-bound offline job should pick different batch sizes.\n")


def obs_threads():
    d = read_json("threads.json")
    r, b = d["rows"], d["best"]
    last = r[-1]
    return (f"- Batch {CFG['thread_batch']}: best speed-up **{b['speedup64']:.2f}× at {b['threads']} threads**, against an "
            f"ideal {b['threads']}× (efficiency {b['eff64']:.0%}). The Amdahl fit gives a parallel fraction of about "
            f"{d['amdahl_parallel_fraction']:.2f}. At {last['threads']} threads the speed-up is {last['speedup64']:.2f}×.\n"
            f"- Batch 1: the speed-up is only {max(x['speedup1'] for x in r):.2f}× at best. One 28×28 image is too little work to "
            "split, and the cost of waking and synchronising threads cancels the gain or makes it worse.\n"
            f"- The scaling is sub-linear because of serial parts (Python, layer boundaries, pooling), thread synchronisation "
            f"per operator, and shared memory bandwidth and caches. Beyond {d['physical_cores']} physical cores, the extra "
            "hyper-threads share the same execution units and add little.\n")


def obs_roofline():
    d = read_json("roofline.json")
    mm, add, cnn = d["matmul"], d["add"], d["cnn"]
    best = max(mm, key=lambda m: m["gflops"])
    ridge = d["ridge_flop_per_byte"]
    cb = [m["n"] for m in mm if m.get("class", "compute-bound" if m["ai"] >= ridge else "memory-bound") == "compute-bound"]
    head = ("**Matmul is compute-bound** for every size" if len(cb) == len(mm) else
            f"**Matmul is compute-bound** for n ≥ {min(cb)}" if cb else "**Matmul is memory-bound** at all sizes")
    return (f"- {head} (intensity n/6 = {mm[0]['ai']:.0f}–{mm[-1]['ai']:.0f} FLOP/byte vs ridge "
            f"{d['ridge_flop_per_byte']:.1f}). It peaks at {best['gflops']:.0f} GFLOP/s ({best['pct_peak']:.0f}% of peak) at "
            f"n = {best['n']}. Small matrices stay below the roof because of call overhead and too little work per thread. "
            "Large ones approach the compute roof, since MKL blocks them for the cache.\n"
            f"- **Element-wise add is memory-bound** (1/12 FLOP/byte, far left of the ridge). Small arrays that fit in cache "
            f"show 'bandwidth' above DRAM speed, up to {max(a['gbs'] for a in add):.0f} GB/s, because they are served from cache. "
            f"The largest array ({add[-1]['mb']:.0f} MB) gets {add[-1]['gbs']:.1f} GB/s ({add[-1]['pct_peak_bw']:.0f}% of the DRAM peak). "
            "Its FLOP/s are tiny however fast the CPU is.\n"
            f"- **The Lab 3 CNN (batch {cnn['batch']})** has an intensity of about {cnn['ai']:.1f} FLOP/byte and reaches only "
            f"{cnn['gflops']:.1f} GFLOP/s ({cnn['pct_peak']:.1f}% of peak), which classifies it as **{cnn['class']}**. In practice "
            "it sits well below both roofs: small layers, ReLU/pool (zero-FLOP memory passes) and per-layer overhead dominate. "
            "Such a model gains more from fusion, batching and lower precision (fewer bytes) than from a faster ALU.\n"
            f"- Peak values: {d['peak_source']}.\n")


ENERGY_WHY = """**Why these are estimates, not measurements:**
- **CPU power is modelled, not metered** unless Intel RAPL or Power Gadget is available. On most Windows laptops
  CodeCarbon falls back to a TDP-based model (a fixed share of the CPU's rated TDP) and cannot see the real
  per-moment power, turbo boost or idle states.
- **RAM power** comes from a rule of thumb (watts per GB installed), not a measurement.
- **Attribution:** CodeCarbon measures the whole machine or CPU package, not only this Python process. Background
  activity is counted too, and other work is not separated out.
- **Carbon intensity** is the annual-average grid mix of one country (offline mode, here set to the value in
  `settings.py`). The real intensity depends on the hour, the season and the supplier's contract.
- **Missing parts:** no PUE (cooling or power supply losses), no screen or peripherals, and no embodied carbon from
  manufacturing the hardware.
- **Sampling:** power is sampled about once per second, so very short jobs are poorly resolved. That is why the
  inference run is repeated for a minute and averaged.
The useful output is the *relative* comparison (training vs inference, model A vs B on the same machine). The
absolute grams of CO₂eq carry an uncertainty that can easily be ±50% or more.

**Training vs inference (Ch. 18.3.4).** One training run costs more than one inference pass, but a deployed model is
queried continuously, so total inference energy overtakes training after the break-even number of predictions shown
above. For a popular service this happens within days, and inference then dominates the model's lifetime footprint.
That is why inference efficiency (quantization, small models, batching) matters for sustainability.
"""


def obs_runtimes():
    d = read_json("runtimes.json")["results"]
    lines = []
    for b, r in d.items():
        faster = "ONNX Runtime" if r["diff_ms_ort_minus_torch"] < 0 else "PyTorch"
        lines.append(f"- Batch {b}: {faster} is faster by {abs(r['diff_ms_ort_minus_torch']):.4f} ms "
                     f"({max(r['ratio_torch_over_ort'], 1 / r['ratio_torch_over_ort']):.2f}×). "
                     + ("This **exceeds** the run-to-run variation (separated per-trial medians, p < 0.05), so the "
                        "difference is real on this machine." if r["significant"] else
                        "This is **within** run-to-run variation, so no honest claim of a difference can be made."))
    lines.append("- An honest comparison needs: the same input, threads and warm-up, interleaved trials, several "
                 "independent trials, and a test against the spread of the trials rather than a single pair of numbers. "
                 "ORT usually wins at batch 1 because it has less per-call framework overhead and fuses operators. At large "
                 "batch, both call similar optimised kernels and the gap shrinks.")
    return "\n".join(lines) + "\n"


def main():
    quick = "\n> **QUICK smoke-test run: numbers are not meaningful.**\n" if QUICK else ""
    report = f"""# Lab 9: Benchmarking and acceleration concepts

Student: Illia Sikach, ID 72608
{quick}
Run from the repo root: `python lab09/src/run_all.py` (re-running regenerates this report).
Code: `lab09/src/`, outputs: `lab09/results/`, environment: `results/versions.txt`.

## 1. Benchmark protocol

The protocol was written before any measurement, by `protocol.py` (first step of `run_all.py`).
The full text is below and in `results/protocol.md`.

{read("protocol.md").replace("# Benchmark protocol (written before measuring)", "").strip()}

## 2. Single-sample latency

{read("latency.md")}
![latency](results/latency.png)

{safe(obs_latency)}
## 3. Throughput vs batch size

{read("throughput.md")}
![throughput](results/throughput.png)

{safe(obs_throughput)}
## 4. Thread scaling

{read("threads.md")}
![threads](results/threads.png)

{safe(obs_threads)}
## 5. Roofline-style experiment

{read("roofline.md")}
![roofline](results/roofline.png)

{safe(obs_roofline)}
## 6. Energy and carbon (CodeCarbon)

{read("energy.md")}
{ENERGY_WHY}
## 7. PyTorch vs ONNX Runtime

{read("runtimes.md")}
![runtimes](results/runtimes.png)

{safe(obs_runtimes)}"""
    write_text(LAB_DIR / "report.md", report)


if __name__ == "__main__":
    main()
