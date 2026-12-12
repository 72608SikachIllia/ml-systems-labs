"""Task 2 - post-training dynamic quantization of the Lab 7 baseline.

Backend: fbgemm on Intel/AMD, qnnpack on Apple Silicon (chosen automatically, recorded).

Usage (from the repo root): python lab08/src/dynamic_quant.py
"""
import torch.nn as nn

from common import (CFG, count_params, env_info, load_lab07, md_table, measure, pick_backend,
                    quantize_dynamic_model, write_json, write_text, fmt_bytes)


def main():
    backend = pick_backend()
    print(f"quantized backend: {backend}")
    model = load_lab07(CFG["models"]["baseline"])
    linear_params = sum(p.numel() for m in model.modules() if isinstance(m, nn.Linear) for p in m.parameters())
    share = linear_params / count_params(model)

    fp32 = measure(model, "Baseline fp32")
    qmodel = quantize_dynamic_model(model, backend)
    dyn = measure(qmodel, "Dynamic int8 (Linear)")
    layers = [f"{n}: {type(m).__name__}" for n, m in qmodel.named_children()]

    write_json("dynamic_quant.json", {"backend": backend, "fp32": fp32, "dynamic": dyn,
                                      "linear_param_share": share, "layers": layers,
                                      "env": env_info(backend)})
    rows = [fp32, dyn]
    for r in rows:
        r["size"] = fmt_bytes(r["size_bytes"])
        r["acc_pct"] = 100 * r["test_acc"]
    text = (f"Backend: **{backend}** (machine `{env_info()['machine']}`). "
            f"`torch.ao.quantization.quantize_dynamic(model, {{nn.Linear}}, dtype=torch.qint8)`: Linear weights "
            f"are stored as int8. Activations are quantized on the fly for every batch, using the observed min/max of "
            f"that batch. Conv layers stay fp32 because PyTorch has no dynamic conv. Linear layers hold "
            f"{share:.1%} of the parameters.\n\n"
            + md_table(rows, [("variant", None), ("acc_pct", "{:.2f}%"), ("size", None),
                              ("lat_b1_ms", "{:.3f}"), ("lat_b128_ms", "{:.2f}")],
                       ["Variant", "Test acc", "Size", "Latency B=1 (ms)", "Latency B=128 (ms)"])
            + f"\nSize: {fp32['size_bytes'] / dyn['size_bytes']:.2f}x smaller. Latency B=128: "
              f"{fp32['lat_b128_ms'] / dyn['lat_b128_ms']:.2f}x. Accuracy change: "
              f"{100 * (dyn['test_acc'] - fp32['test_acc']):+.2f} pp.\n\nQuantized modules: "
            + ", ".join(f"`{l}`" for l in layers) + "\n")
    write_text("dynamic_quant.md", text)


if __name__ == "__main__":
    main()
