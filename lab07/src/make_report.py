"""Assemble lab07/report.md from lab07/results/ (tables, plots, number-driven observations).

Usage (from the repo root): python lab07/src/make_report.py
Re-running overwrites report.md. Check that the wording of the observations matches your numbers.
"""
from settings import CFG, LAB_DIR, QUICK, RESULTS, fmt_bytes, read_json, write_text


def read(name):
    p = RESULTS / name
    return p.read_text(encoding="utf-8") if p.exists() else f"_missing: results/{name}_\n"


def safe(fn):
    try:
        return fn()
    except (FileNotFoundError, KeyError, StopIteration, ValueError, ZeroDivisionError) as e:
        return f"_(observations unavailable: {type(e).__name__} {e})_\n"


def obs_pruning():
    base = read_json("baseline.json")["test_acc"]
    un = read_json("unstructured.json")
    st = read_json("structured.json")
    out = []
    for scope in ("global", "layerwise"):
        rs = [r for r in un if r["scope"] == scope]
        ok = [r for r in rs if base - r["acc_after_finetune"] <= 0.01]
        best = max(ok, key=lambda r: r["sparsity"]) if ok else None
        worst = rs[-1]
        out.append(f"- **{scope}**: up to {best['sparsity']:.0%} of the weights can be removed with ≤ 1 pp "
                   f"accuracy loss after fine-tuning ({100 * best['acc_after_finetune']:.2f}% vs baseline "
                   f"{100 * base:.2f}%). At {worst['sparsity']:.0%}, accuracy is "
                   f"{100 * worst['acc_after_prune']:.2f}% right after pruning and "
                   f"{100 * worst['acc_after_finetune']:.2f}% after fine-tuning." if best else
                   f"- **{scope}**: no sparsity level stays within 1 pp of the baseline.")
    g = {r["sparsity"]: r for r in un if r["scope"] == "global"}
    l = {r["sparsity"]: r for r in un if r["scope"] == "layerwise"}
    hi = max(s for s in g if s in l)
    diff = 100 * (g[hi]["acc_after_finetune"] - l[hi]["acc_after_finetune"])
    out.append(f"- At {hi:.0%} sparsity, global pruning is {diff:+.2f} pp vs layer-wise. The global "
               "threshold takes most weights from the huge, redundant fc1 (≈ 90% of all weights) and "
               "spares the small conv1 and the classifier fc2. Layer-wise pruning forces the same "
               "sparsity on tiny layers, where every weight matters (see the per-layer table).")
    out.append("- Accuracy right after pruning (dashed lines) shows the damage. The 3-epoch fine-tune "
               "with the mask fixed recovers most of it, because the remaining weights re-adapt.")
    s50 = st[-1]
    s0 = st[0]
    out.append(f"- **Structured:** removing {s50['filters_removed']:.0%} of the filters in every conv layer "
               f"removes {s50['params_removed']:.0%} of the parameters and "
               f"{1 - s50['macs'] / s0['macs']:.0%} of the MACs. Test accuracy after fine-tuning is "
               f"{100 * s50['acc_after_finetune']:.2f}% (vs {100 * s0['acc_after_finetune']:.2f}% for the "
               "0% reference). Per removed weight, structured pruning hurts accuracy much more than unstructured "
               "pruning, because whole feature maps disappear. In exchange, it reduces real compute.")
    return "\n".join(out) + "\n"


def obs_latency():
    d = read_json("latency_size.json")
    rows, st = d["unstructured_global"], d["structured"]
    r0, rmax = rows[0], rows[-1]
    out = [f"- Unstructured pruning, dense kernels: B=128 latency is {r0['dense_b128']:.2f} ms at 0% and "
           f"{rmax['dense_b128']:.2f} ms at {rmax['sparsity']:.0%} sparsity "
           f"({r0['dense_b128'] / rmax['dense_b128']:.2f}x). There is **no real speed-up**: the masked "
           "model has the same tensor shapes, so the same multiplications are executed."]
    if rmax.get("csr_b128"):
        out.append(f"- CSR sparse matmul for the FC layers: {rmax['csr_b128']:.2f} ms at "
                   f"{rmax['sparsity']:.0%} (B=128), {rmax['csr_b1']:.3f} ms at B=1 vs dense "
                   f"{rmax['dense_b1']:.3f} ms. Any gain is limited to fc1/fc2, because the convolutions "
                   "(where most of the MACs are) have no sparse CPU kernel and stay dense.")
    s = st[-1]
    out.append(f"- Structured pruning at {s['filters_removed']:.0%} filters: {st[0]['lat_b128_ms']:.2f} → "
               f"{s['lat_b128_ms']:.2f} ms at B=128 ({st[0]['lat_b128_ms'] / s['lat_b128_ms']:.2f}x). This is a "
               "real speed-up, because the tensors are physically smaller and the same dense kernels do less work.")
    cross64 = next((r for r in rows if r["size_csr_int64"] < r["size_dense"]), None)
    cross32 = next((r for r in rows if r["size_csr_int32"] < r["size_dense"]), None)
    out.append(f"- Storage: the dense file is always {fmt_bytes(r0['size_dense'])}, because zeros are stored "
               f"explicitly. CSR stores each non-zero value plus its column index (4 + 8 bytes with int64, "
               f"4 + 4 bytes with int32), so it only wins below a density of about 1/3 (int64) or 1/2 (int32). "
               f"Here CSR int64 is first smaller at "
               f"{(cross64['sparsity'] if cross64 else float('nan')):.0%} sparsity and int32 at "
               f"{(cross32['sparsity'] if cross32 else float('nan')):.0%}. At {rmax['sparsity']:.0%} sparsity: "
               f"dense {fmt_bytes(rmax['size_dense'])}, CSR int32 {fmt_bytes(rmax['size_csr_int32'])}, "
               f"gzip {fmt_bytes(rmax['size_dense_gzip'])}.")
    return "\n".join(out) + "\n"


WHY_TEXT = """**Why unstructured sparsity rarely speeds up dense CPU kernels:**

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
"""


def obs_distill():
    d = read_json("distill.json")
    t, p, k = d["teacher"], d["student_plain"], d["student_kd"]
    gain = 100 * (k["test_acc"] - p["test_acc"])
    verdict = ("The distilled student beats the plain student trained from the same initial weights and "
               "data order, so the teacher's soft targets add information beyond the hard labels: "
               "similarities between classes, such as shirt vs T-shirt vs pullover." if gain > 0.05 else
               "Here distillation gives almost no gain over the plain student. On an easy dataset with a "
               "small capacity gap, the hard labels already carry most of the signal. Longer training, "
               "or tuning T and alpha, usually makes the gap clearer.")
    return (f"- Student: {p['params']:,} params ({t['params'] / p['params']:.1f}x fewer than the teacher), "
            f"{fmt_bytes(p['size_bytes'])}, B=128 latency {p['lat_b128_ms']:.2f} ms vs teacher "
            f"{t['lat_b128_ms']:.2f} ms ({t['lat_b128_ms'] / p['lat_b128_ms']:.1f}x faster).\n"
            f"- Test accuracy: teacher {100 * t['test_acc']:.2f}%, plain student {100 * p['test_acc']:.2f}%, "
            f"distilled student {100 * k['test_acc']:.2f}% ({gain:+.2f} pp from KD).\n"
            f"- {verdict}\n"
            "- Size and latency of the two students are identical (same architecture). Distillation only "
            "changes training cost: the teacher must exist and runs one forward pass per training batch.\n")


def conclusion():
    rows = read_json("efficiency.json")
    base = rows[0]
    fastest = min(rows[1:], key=lambda r: (round(r["b128"], 2), -r["acc"]))
    smallest = min(rows[1:], key=lambda r: r["best_size"])
    return (f"- **Model pillar (size):** the best compression of storage is *{smallest['model']}* "
            f"({fmt_bytes(smallest['best_size'])} vs {fmt_bytes(base['size'])}).\n"
            f"- **Compute pillar (latency):** the fastest model is *{fastest['model']}* "
            f"({fastest['b128']:.2f} ms vs {base['b128']:.2f} ms at B=128, "
            f"{100 * (base['acc'] - fastest['acc']):.2f} pp accuracy cost).\n"
            "- **Unstructured pruning** gives large storage savings at almost no accuracy cost, but no CPU "
            "speed-up and no energy saving with dense kernels. Its \"ideal sparse\" energy column is only "
            "reachable on hardware or libraries that really skip zeros.\n"
            "- **Structured pruning** is the only pruning method that cuts latency and energy on a normal CPU, "
            "at a higher accuracy cost per removed parameter.\n"
            "- **Distillation** gives the best all-round deployment model: about 10x smaller, much "
            "faster and cheaper per inference, with accuracy close to the teacher. The price is paid in "
            "the **data/training** pillar (a teacher must be trained first and queried during training).\n"
            "- Conclusion: if the target is size, prune unstructured (and store sparse or compressed). If "
            "the target is CPU latency or energy, change the shapes (structured pruning or a "
            "distilled small model). The pillars trade off against each other, and no single technique wins all four.\n")


def main():
    quick = "\n> **QUICK smoke-test run (tiny subset, 1 epoch): numbers are not meaningful.**\n" if QUICK else ""
    report = f"""# Lab 7: Compression: pruning and distillation

Student: Illia Sikach, ID 72608
{quick}
Run from the repo root: `python lab07/src/run_all.py` (re-running regenerates this report).
Code: `lab07/src/`, outputs: `lab07/results/`, environment: `results/versions.txt`.
Data: Fashion-MNIST, same 55k/5k/10k split as Labs 3 and 6 (seed 42), kept as in-memory tensors.

## 1. Oversized baseline

{read("baseline.md")}
## 2. Magnitude pruning

### 2a. Unstructured (global and per layer)

{read("unstructured.md")}
### 2b. Structured (whole filters by L2 norm)

{read("structured.md")}
### Accuracy vs sparsity

![sparsity curves](results/sparsity_curves.png)

{safe(obs_pruning)}
## 3. Latency and on-disk size: dense vs sparse

{read("latency_size.md")}
![latency and size](results/latency_size.png)

{safe(obs_latency)}
{WHY_TEXT}
## 4. Knowledge distillation

{read("distill.md")}
![distillation](results/distill.png)

Loss: `alpha * CE(student, y) + (1 - alpha) * T^2 * KL`, with T = {CFG['T']} and alpha = {CFG['alpha']}.
The manual writes the KL term as `KL(softmax(student/T) || softmax(teacher/T))`. The implementation
uses the standard Hinton et al. direction `KL(p_teacher || p_student)`
(`F.kl_div(log_softmax(s/T), log_softmax(t/T), log_target=True)`). This direction is what
`F.kl_div` computes in the usual KD recipe, and its gradient with respect to the student logits is
`(p_s - p_t) / T`, which the `T^2` factor rescales to the same magnitude as the CE term. The
literal direction is also available (`CFG["kl_direction"] = "student||teacher"` in `settings.py`).

{safe(obs_distill)}
## 5. Summary by Ch. 9 efficiency pillars

{read("efficiency_table.md")}
Energy columns are an analytic estimate per image: 4.6 pJ per fp32 MAC + 640 pJ per 32-bit
weight read from DRAM (Horowitz, 45 nm). They are useful for comparing models, not as absolute
numbers. Real CPUs keep a 4 MB model largely in cache, which lowers the memory term.

### Conclusion

{safe(conclusion)}"""
    write_text(LAB_DIR / "report.md", report)


if __name__ == "__main__":
    main()
