"""Assemble lab08/report.md from lab08/results/.

Usage (from the repo root): python lab08/src/make_report.py
Re-running overwrites report.md. Check that the observations match your numbers.
"""
from settings import CFG, LAB_DIR, QUICK, RESULTS, fmt_bytes, read_json, write_text


def read(name):
    p = RESULTS / name
    return p.read_text(encoding="utf-8") if p.exists() else f"_missing: results/{name}_\n"


def safe(fn):
    try:
        return fn()
    except (FileNotFoundError, KeyError, StopIteration, ValueError, ZeroDivisionError, IndexError) as e:
        return f"_(observations unavailable: {type(e).__name__} {e})_\n"


def obs_manual():
    d = read_json("manual_quant.json")
    r = {(x["bits"], x["scheme"]): x for x in d["rows"]}
    out = []
    for b in CFG["manual_bits"]:
        t, c = r[(b, "per-tensor")], r[(b, "per-channel")]
        out.append(f"- **{b}-bit** (codes −{t['qmax']}…+{t['qmax']}): MSE per-tensor {t['mse']:.2e} vs "
                   f"per-channel {c['mse']:.2e} ({t['mse'] / c['mse']:.1f}x lower). "
                   f"{t['zero_frac']:.0%} / {c['zero_frac']:.0%} of the weights round to 0. "
                   f"Model accuracy {100 * t['acc']:.2f}% / {100 * c['acc']:.2f}%.")
    r8, r4 = r[(8, "per-tensor")], r[(4, "per-tensor")]
    out.append(f"- Each bit removed roughly doubles the step Δ, so MSE ≈ Δ²/12 grows about 4x per bit "
               f"(8→4 bits: measured {r4['mse'] / r8['mse']:.0f}x; the step grows by 127/7, so Δ²/12 predicts "
               "(127/7)² ≈ 329x). The Δ²/12 model fits 8 and 4 bits well. At 2 bits it breaks down "
               f"because the codes are only −1/0/+1: {r[(2, 'per-tensor')]['zero_frac']:.0%} of the weights "
               "collapse to zero and the rest are clipped to ±scale.")
    out.append("- **Per-channel scaling helps** because output channels have very different ranges (right plot). "
               "With one per-tensor scale, the channel with the largest |w| sets Δ for everyone, and channels with "
               "small weights get only a few levels or are zeroed entirely. A per-channel scale fits each filter's own range. "
               "This is why real int8 backends quantize weights per channel.")
    out.append("- **int8 is practically lossless** for this tensor (SQNR "
               f"{r8['sqnr_db']:.0f} dB, accuracy change {r8['acc_drop_pp']:+.2f} pp). 4-bit per-channel is usable, "
               "and 2-bit needs quantization-aware training or a learned non-uniform codebook.")
    return "\n".join(out) + "\n"


def obs_dynamic():
    d = read_json("dynamic_quant.json")
    f, q = d["fp32"], d["dynamic"]
    return (f"- Size {fmt_bytes(f['size_bytes'])} → {fmt_bytes(q['size_bytes'])}: Linear layers hold "
            f"{d['linear_param_share']:.0%} of the weights, and their fp32 → int8 conversion is 4x smaller.\n"
            f"- Latency B=128 {f['lat_b128_ms']:.2f} → {q['lat_b128_ms']:.2f} ms. Only the FC layers run in int8. "
            "The convolutions, which do most of the MACs, stay fp32, so the speed-up is limited. Computing "
            "activation ranges at run time also adds overhead, which shows most at B=1.\n"
            "- Dynamic quantization needs no calibration data, so it is the easiest first step. It is ideal for "
            "Linear/LSTM-heavy models (transformers, RNNs) where weight loading dominates.\n")


CALIB_WHY = """**Why the calibration subset must represent real data.** Static quantization fixes the
activation scale and zero-point of every layer once, from the min/max (histogram) that the
observers see during calibration. At inference time these ranges are frozen. If the calibration
images do not look like deployment data:

- the observed ranges are **too narrow**. Real activations then fall outside the range and are **clipped**
  to the extreme int8 value (saturation), which destroys large, often important activations; or
- the ranges are **too wide**. The step Δ = range/255 becomes coarse, and typical activations are squeezed
  into a few int8 levels (large rounding error).

Both errors add up layer after layer. The experiment above shows this directly: the
same model calibrated on noise or on a single class gets different activation scales and loses accuracy,
while 500 random training images (all classes, real intensity statistics) match fp32 closely.
The calibration set should be a random, class-balanced sample from the training distribution (never the
test set). It should also be large enough to cover rare but realistic inputs, and it should be refreshed if the deployment data drifts.
"""


def obs_static():
    d = read_json("static_quant.json")
    f, s = d["fp32"], d["static"]
    return (f"- Static int8: {100 * s['test_acc']:.2f}% vs fp32 {100 * f['test_acc']:.2f}%, "
            f"{fmt_bytes(f['size_bytes'])} → {fmt_bytes(s['size_bytes'])}, B=128 latency "
            f"{f['lat_b128_ms']:.2f} → {s['lat_b128_ms']:.2f} ms ({f['lat_b128_ms'] / s['lat_b128_ms']:.1f}x). "
            "Unlike dynamic quantization, the convolutions also run as int8 kernels, and conv+ReLU are fused, so "
            "the speed-up covers the whole network.\n")


def obs_onnx():
    rows = read_json("onnx.json")
    out = []
    for r in rows:
        out.append(f"- **{r['model']}**: max |Δlogit| = {r['max_abs_diff']:.1e} "
                   f"({'within' if r['passes_tol'] else 'OUTSIDE'} the {CFG['onnx_tol']:g} tolerance), "
                   f"{r['argmax_agreement']:.2%} identical predictions. ORT latency B=1 {r['ort_b1']:.3f} ms vs "
                   f"PyTorch {r['torch_b1']:.3f} ms ({r['torch_b1'] / r['ort_b1']:.1f}x).")
    out.append("- The remaining differences are floating-point rounding: ORT fuses ops and uses different kernels, "
               "and the summation order changes. ONNX Runtime is usually faster at small batches because it has "
               "less per-call Python/dispatcher overhead than eager PyTorch.")
    return "\n".join(out) + "\n"


def main():
    quick = "\n> **QUICK smoke-test run: numbers are not meaningful.**\n" if QUICK else ""
    report = f"""# Lab 8: Quantization and export

Student: Illia Sikach, ID 72608
{quick}
Run from the repo root: `python lab08/src/run_all.py` (needs the Lab 7 checkpoints in `lab07/checkpoints/`).
Code: `lab08/src/`, outputs: `lab08/results/`, environment: `results/versions.txt`.
Models: the Lab 7 baseline CNN (997k params, Fashion-MNIST), its structurally pruned version (50% filters)
and the distilled student (106k params). Test set: 10k images, same split as Labs 3, 6 and 7.

## 1. Manual quantization of one weight tensor

{read("manual_quant.md")}
![manual quantization](results/manual_quant.png)

{safe(obs_manual)}
## 2. Post-training dynamic quantization

{read("dynamic_quant.md")}
{safe(obs_dynamic)}
## 3. Post-training static quantization

{read("static_quant.md")}
{safe(obs_static)}
{CALIB_WHY}
## 4. ONNX export and validation

{read("onnx.md")}
{safe(obs_onnx)}
## 5. Combining compression with quantization

{read("variants.md")}
![variants](results/variants.png)

### Which variant to deploy where

{read("deployment.md")}
Quantization stacks with pruning and distillation. Those two reduce the **number** of weights and MACs,
while quantization reduces the **bits** per weight and makes each operation cheaper. The combinations therefore
reach the smallest size and lowest latency. Static quantization is preferred for deployment because it also
converts the activations and convolutions to int8.

## 6. Project milestone

The project data pipeline (Lab 4 structure), the trained baseline model and `metrics.json` are committed in
`project/`. See `project/README.md` and `project/metrics.json`.
"""
    write_text(LAB_DIR / "report.md", report)


if __name__ == "__main__":
    main()
