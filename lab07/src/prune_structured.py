"""Task 2b - structured pruning: remove whole conv filters by L2 norm at 10/25/50 %.

Filters are physically removed (a smaller dense network is built), then fine-tuned 3
epochs. 0 % is the reference: the same 3-epoch fine-tune without removing anything.

Usage (from the repo root): python lab07/src/prune_structured.py
"""
from common import (CFG, CKPT, count_macs, count_params, evaluate, fit, latency_pair, md_table,
                    save_model, set_seed, storage_sizes, write_json, write_text, fmt_bytes)
from models import load_teacher, prune_filters


def main():
    teacher = load_teacher(CKPT / "teacher.pt")
    total = count_params(teacher)
    rows = []
    for frac in CFG["filter_fracs"]:
        set_seed()
        model = prune_filters(teacher, frac)
        acc_pruned = evaluate(model, "test")
        hist, ft_s = fit(model, CFG["finetune_epochs"], CFG["finetune_lr"],
                         label=f"filters -{int(frac * 100)}%")
        acc_ft = evaluate(model, "test")
        macs, _ = count_macs(model)
        b1, b128 = latency_pair(model)
        name = f"structured_{int(round(frac * 100)):02d}"
        path = save_model(model, name)
        rows.append({"filters_removed": frac, "widths": model.widths, "params": count_params(model),
                     "params_removed": 1 - count_params(model) / total,
                     "acc_after_prune": acc_pruned, "acc_after_finetune": acc_ft,
                     "val_after_finetune": hist[-1]["val_acc"], "macs": macs, "macs_nonzero": macs,
                     "size_bytes": path.stat().st_size, "sizes": storage_sizes(model),
                     "lat_b1_ms": b1, "lat_b128_ms": b128, "finetune_s": ft_s, "checkpoint": name})
        print(f"filters -{frac:.0%}: params {rows[-1]['params']:,}, pruned {acc_pruned:.4f} -> "
              f"fine-tuned {acc_ft:.4f}, B=128 {b128:.2f} ms")

    write_json("structured.json", rows)
    for r in rows:
        w = r["widths"]
        r["arch"] = f"{w['c1']}-{w['c2']}-{w['c3']}"
        r["size"] = fmt_bytes(r["size_bytes"])
        r["mmacs"] = r["macs"] / 1e6
    cols = [("filters_removed", "{:.0%}"), ("arch", None), ("params", "{:,}"),
            ("params_removed", "{:.1%}"), ("mmacs", "{:.1f}"), ("size", None),
            ("acc_after_prune", "{:.4f}"), ("acc_after_finetune", "{:.4f}"),
            ("lat_b1_ms", "{:.3f}"), ("lat_b128_ms", "{:.2f}")]
    headers = ["Filters removed / conv layer", "Conv channels", "Params", "Params removed", "MMACs / image",
               "Size", "Test acc after pruning", "Test acc after fine-tune", "Latency B=1 (ms)",
               "Latency B=128 (ms)"]
    write_text("structured.md", "Whole filters with the smallest L2 norm removed from conv1, conv2 and "
               "conv3; the next layer's matching input channels (and fc1 input columns) are removed "
               "too, so the result is a smaller dense network.\n\n" + md_table(rows, cols, headers))


if __name__ == "__main__":
    main()
