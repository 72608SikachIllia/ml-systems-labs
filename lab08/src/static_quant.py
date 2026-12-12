"""Task 3 - post-training static quantization, calibrated on 500 random training images.

Also shows WHY the calibration set must look like real data: the same model is calibrated
on (a) 500 random training images, (b) 500 images of one class only, (c) Gaussian noise,
and the observed activation scales and test accuracy are compared.

Usage (from the repo root): python lab08/src/static_quant.py
"""
from common import (CFG, calibration_images, env_info, evaluate, load_lab07, md_table, measure,
                    pick_backend, quantize_static_model, write_json, write_text, fmt_bytes)

CALIB_KINDS = [("train", "500 random training images"),
               ("one_class", "500 images of one class (trouser)"),
               ("noise", "500 Gaussian-noise images")]


def activation_scales(qmodel):
    """Output scale of every quantized layer (range observed during calibration / 255)."""
    return {n: float(m.scale) for n, m in qmodel.named_modules() if hasattr(m, "scale") and n}


def main():
    backend = pick_backend()
    model = load_lab07(CFG["models"]["baseline"])
    fp32 = measure(model, "Baseline fp32")

    q = quantize_static_model(model, calibration_images(kind="train"), backend)
    static = measure(q, "Static int8 (train calib)")
    scales = {"train": activation_scales(q)}

    calib_rows = [{"calib": CALIB_KINDS[0][1], "acc": static["test_acc"]}]
    for kind, label in CALIB_KINDS[1:]:
        qk = quantize_static_model(model, calibration_images(kind=kind), backend)
        scales[kind] = activation_scales(qk)
        calib_rows.append({"calib": label, "acc": evaluate(qk)})
        print(f"  calibration on {label}: acc {calib_rows[-1]['acc']:.4f}")
    for r in calib_rows:
        r["drop"] = 100 * (fp32["test_acc"] - r["acc"])

    write_json("static_quant.json", {"backend": backend, "fp32": fp32, "static": static,
                                     "calibration": calib_rows, "scales": scales,
                                     "env": env_info(backend)})
    rows = [fp32, static]
    for r in rows:
        r["size"] = fmt_bytes(r["size_bytes"])
        r["acc_pct"] = 100 * r["test_acc"]
    layers = list(scales["train"])
    scale_rows = [{"layer": l, **{k: scales[k].get(l) for k, _ in CALIB_KINDS}} for l in layers]
    text = (f"Backend **{backend}**, FX graph mode: `prepare_fx` (fuses conv+ReLU and linear+ReLU, inserts "
            f"observers) → forward pass over {CFG['calib_size']} random training images → `convert_fx`. "
            "Weights and activations are int8; weights use per-channel symmetric scales and activations use "
            "per-tensor affine scales.\n\n"
            + md_table(rows, [("variant", None), ("acc_pct", "{:.2f}%"), ("size", None),
                              ("lat_b1_ms", "{:.3f}"), ("lat_b128_ms", "{:.2f}")],
                       ["Variant", "Test acc", "Size", "Latency B=1 (ms)", "Latency B=128 (ms)"])
            + f"\nSize {fp32['size_bytes'] / static['size_bytes']:.2f}x smaller, B=128 latency "
              f"{fp32['lat_b128_ms'] / static['lat_b128_ms']:.2f}x faster, accuracy "
              f"{100 * (static['test_acc'] - fp32['test_acc']):+.2f} pp.\n"
            + "\n**Effect of the calibration data** (same model, same procedure):\n\n"
            + md_table(calib_rows, [("calib", None), ("acc", "{:.4f}"), ("drop", "{:+.2f}")],
                       ["Calibration set", "Test acc", "Drop vs fp32 (pp)"])
            + "\nActivation scale per quantized layer (larger scale = wider observed range = coarser steps):\n\n"
            + md_table(scale_rows, [("layer", None)] + [(k, "{:.4f}") for k, _ in CALIB_KINDS],
                       ["Layer"] + [lbl for _, lbl in CALIB_KINDS]))
    write_text("static_quant.md", text)


if __name__ == "__main__":
    main()
