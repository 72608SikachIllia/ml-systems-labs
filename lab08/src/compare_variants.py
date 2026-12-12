"""Task 5 - measure every deployment variant under the same conditions.

Required rows: baseline, pruned, distilled, dynamic quant, static quant, pruned+quant,
distilled+quant. Extra rows: dynamic-quant combos and the ONNX Runtime fp32 models (task 4).
Writes results/variants.json; plot_variants.py builds the table, plots and recommendations.

Usage (from the repo root): python lab08/src/compare_variants.py
"""
from common import (CFG, RESULTS, calibration_images, count_params, env_info, load_lab07, measure,
                    pick_backend, quantize_dynamic_model, quantize_static_model, read_json, write_json)


def main():
    backend = pick_backend()
    calib = calibration_images(kind="train")
    base = load_lab07(CFG["models"]["baseline"])
    pruned = load_lab07(CFG["models"]["pruned"])
    dist = load_lab07(CFG["models"]["distilled"])

    def row(model, name, src, precision, required, params_model):
        return measure(model, name, source=src, precision=precision, required=required,
                       runtime="PyTorch", params=count_params(params_model))

    rows = [
        row(base, "Baseline", "baseline", "fp32", True, base),
        row(pruned, "Pruned (structured 50%)", "pruned", "fp32", True, pruned),
        row(dist, "Distilled (KD student)", "distilled", "fp32", True, dist),
        row(quantize_dynamic_model(base, backend), "Dynamic quant", "baseline", "int8 dyn", True, base),
        row(quantize_static_model(base, calib, backend), "Static quant", "baseline", "int8", True, base),
        row(quantize_static_model(pruned, calib, backend), "Pruned + static quant", "pruned", "int8", True, pruned),
        row(quantize_static_model(dist, calib, backend), "Distilled + static quant", "distilled", "int8", True, dist),
        row(quantize_dynamic_model(pruned, backend), "Pruned + dynamic quant", "pruned", "int8 dyn", False, pruned),
        row(quantize_dynamic_model(dist, backend), "Distilled + dynamic quant", "distilled", "int8 dyn", False, dist),
    ]
    onnx_path = RESULTS / "onnx.json"
    if onnx_path.exists():
        params = {"baseline": count_params(base), "distilled": count_params(dist)}
        for o in read_json("onnx.json"):
            rows.append({"variant": f"{'Baseline' if o['model'] == 'baseline' else 'Distilled'} fp32 (ONNX Runtime)",
                         "test_acc": o["acc_ort"], "size_bytes": o["onnx_bytes"], "lat_b1_ms": o["ort_b1"],
                         "lat_b128_ms": o["ort_b128"], "source": o["model"], "precision": "fp32",
                         "required": False, "runtime": "ONNX Runtime", "params": params[o["model"]]})
    write_json("variants.json", {"backend": backend, "rows": rows, "env": env_info(backend)})


if __name__ == "__main__":
    main()
