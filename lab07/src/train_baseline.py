"""Task 1 - train the oversized baseline CNN (~1M params): accuracy, params, size, latency.

Usage (from the repo root): python lab07/src/train_baseline.py
"""
from common import (CFG, count_macs, count_params, env_info, evaluate, fit, latency_pair, n_train,
                    md_table, save_model, set_seed, storage_sizes, write_json, write_text, fmt_bytes)
from models import TeacherCNN


def main():
    set_seed()
    model = TeacherCNN()
    history, train_s = fit(model, CFG["teacher_epochs"], CFG["lr"], label="teacher")
    path = save_model(model, "teacher")
    test_acc = evaluate(model, "test")
    b1, b128 = latency_pair(model)
    macs, _ = count_macs(model)
    res = {"name": "Baseline (teacher)", "params": count_params(model),
           "params_nonzero": count_params(model), "test_acc": test_acc,
           "val_acc": history[-1]["val_acc"], "size_bytes": path.stat().st_size,
           "sizes": storage_sizes(model), "lat_b1_ms": b1, "lat_b128_ms": b128,
           "macs": macs, "macs_nonzero": macs, "train_time_s": train_s,
           "epochs": CFG["teacher_epochs"], "history": history, "n_train": n_train(),
           "layers": {n: p.numel() for n, p in model.named_parameters()}, "env": env_info()}
    write_json("baseline.json", res)

    layer_rows = [{"layer": n, "params": v, "share": 100 * v / res["params"]}
                  for n, v in res["layers"].items()]
    text = (f"Oversized baseline CNN: conv 1→32→64→128 (3x3, pool after conv2 and conv3), "
            f"FC 6272→144→10, dropout 0.3. Adam lr {CFG['lr']}, batch {CFG['batch_size']}, "
            f"{CFG['teacher_epochs']} epochs.\n\n"
            + md_table([{"m": "Baseline", "p": res["params"], "a": 100 * test_acc,
                         "s": fmt_bytes(res["size_bytes"]), "macs": macs / 1e6, "b1": b1, "b128": b128}],
                       [("m", None), ("p", "{:,}"), ("a", "{:.2f}%"), ("s", None), ("macs", "{:.1f}"),
                        ("b1", "{:.3f}"), ("b128", "{:.2f}")],
                       ["Model", "Parameters", "Test acc", "Size on disk", "MMACs / image",
                        "Latency B=1 (ms)", "Latency B=128 (ms)"])
            + "\nParameters per layer:\n\n"
            + md_table(layer_rows, [("layer", None), ("params", "{:,}"), ("share", "{:.1f}%")],
                       ["Tensor", "Parameters", "Share"]))
    write_text("baseline.md", text)
    print(text)


if __name__ == "__main__":
    main()
