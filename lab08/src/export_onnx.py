"""Task 4 - export to ONNX with torch.onnx.export, check outputs match PyTorch within 1e-4,
run in ONNX Runtime and measure latency.

Exports the Lab 7 baseline (required) and the distilled student (deployment candidate),
fp32, dynamic batch dimension. Agreement is checked on the full 10k test set.

Usage (from the repo root): python lab08/src/export_onnx.py
Needs: pip install onnx onnxruntime
"""
import inspect

import numpy as np
import torch

from common import (CFG, EXPORT, _median_ms, get_data, latency_pair, load_lab07, md_table,
                    predict_logits, write_json, write_text, fmt_bytes)


def export(model, path):
    kwargs = dict(input_names=["input"], output_names=["logits"],
                  dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
                  opset_version=CFG["onnx_opset"], do_constant_folding=True)
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        kwargs["dynamo"] = False  # classic TorchScript exporter: stable across torch versions
    torch.onnx.export(model, (torch.randn(1, 1, 28, 28),), str(path), **kwargs)


def main():
    import onnx
    import onnxruntime as ort

    x_test, y_test = get_data()["test"]
    x_np = x_test.numpy()
    rows = []
    for key in ("baseline", "distilled"):
        model = load_lab07(CFG["models"][key])
        path = EXPORT / f"{key}.onnx"
        export(model, path)
        onnx.checker.check_model(onnx.load(str(path)))

        sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        bs = CFG["eval_batch_size"]
        ort_out = np.concatenate([sess.run(None, {"input": x_np[i:i + bs]})[0]
                                  for i in range(0, len(x_np), bs)])
        torch_out = predict_logits(model).numpy()
        max_diff = float(np.abs(ort_out - torch_out).max())
        mean_diff = float(np.abs(ort_out - torch_out).mean())
        agree = float((ort_out.argmax(1) == torch_out.argmax(1)).mean())
        acc_ort = float((ort_out.argmax(1) == y_test.numpy()).mean())
        acc_torch = float((torch_out.argmax(1) == y_test.numpy()).mean())

        x1 = np.random.randn(1, 1, 28, 28).astype(np.float32)
        x128 = np.random.randn(128, 1, 28, 28).astype(np.float32)
        o1 = _median_ms(lambda: sess.run(None, {"input": x1}), CFG["latency_runs_b1"])
        o128 = _median_ms(lambda: sess.run(None, {"input": x128}), CFG["latency_runs_b128"])
        t1, t128 = latency_pair(model)
        rows.append({"model": key, "onnx_file": path.name, "onnx_bytes": path.stat().st_size,
                     "max_abs_diff": max_diff, "mean_abs_diff": mean_diff,
                     "passes_tol": max_diff < CFG["onnx_tol"], "argmax_agreement": agree,
                     "acc_torch": acc_torch, "acc_ort": acc_ort,
                     "torch_b1": t1, "torch_b128": t128, "ort_b1": o1, "ort_b128": o128,
                     "ort_version": ort.__version__, "onnx_version": onnx.__version__})
        print(f"{key}: max|diff| {max_diff:.2e} ({'PASS' if max_diff < CFG['onnx_tol'] else 'FAIL'}), "
              f"ORT B=1 {o1:.3f} ms vs torch {t1:.3f} ms, B=128 {o128:.2f} vs {t128:.2f} ms")

    write_json("onnx.json", rows)
    for r in rows:
        r["size"] = fmt_bytes(r["onnx_bytes"])
        r["verdict"] = "PASS" if r["passes_tol"] else "FAIL"
    text = (f"`torch.onnx.export` (opset {CFG['onnx_opset']}, dynamic batch axis), validated with "
            f"`onnx.checker`, run with ONNX Runtime {rows[0]['ort_version']} (CPUExecutionProvider). "
            f"Outputs were compared on all {len(x_np):,} test images; tolerance {CFG['onnx_tol']:g}.\n\n"
            + md_table(rows, [("model", None), ("size", None), ("max_abs_diff", "{:.2e}"),
                              ("mean_abs_diff", "{:.2e}"), ("verdict", None), ("argmax_agreement", "{:.4%}"),
                              ("acc_torch", "{:.4f}"), ("acc_ort", "{:.4f}")],
                       ["Model", ".onnx size", "Max |Δlogit|", "Mean |Δlogit|", f"< {CFG['onnx_tol']:g}",
                        "Same prediction", "Acc PyTorch", "Acc ORT"])
            + "\nLatency (CPU, median):\n\n"
            + md_table(rows, [("model", None), ("torch_b1", "{:.3f}"), ("ort_b1", "{:.3f}"),
                              ("torch_b128", "{:.2f}"), ("ort_b128", "{:.2f}")],
                       ["Model", "PyTorch B=1 (ms)", "ORT B=1 (ms)", "PyTorch B=128 (ms)", "ORT B=128 (ms)"]))
    write_text("onnx.md", text)


if __name__ == "__main__":
    main()
