"""Task 2a - unstructured magnitude pruning, global and per layer.

For every sparsity in [0, 0.25, 0.5, 0.75, 0.9, 0.95] and scope in {global, layerwise}:
rank weights by |w|, mask the smallest, measure accuracy right after pruning, fine-tune
3 epochs with the mask fixed, measure again. Checkpoints go to lab07/checkpoints/.

Usage (from the repo root): python lab07/src/prune_unstructured.py
"""
import copy
import csv

from common import (CFG, CKPT, RESULTS, apply_masks, count_macs, count_nonzero, count_params,
                    evaluate, fit, layer_sparsity, magnitude_masks, md_table, save_model, set_seed,
                    write_json, write_text)
from models import load_teacher

SCOPES = ["global", "layerwise"]


def main():
    teacher = load_teacher(CKPT / "teacher.pt")
    total = count_params(teacher)
    rows, layer_rows = [], []
    for scope in SCOPES:
        for s in CFG["sparsities"]:
            set_seed()
            model = copy.deepcopy(teacher)
            masks = magnitude_masks(model, s, scope)
            apply_masks(model, masks)
            acc_pruned = evaluate(model, "test")
            hist, ft_s = fit(model, CFG["finetune_epochs"], CFG["finetune_lr"], masks=masks,
                             label=f"{scope} {s:.2f}")
            acc_ft = evaluate(model, "test")
            macs, macs_nz = count_macs(model)
            nz = count_nonzero(model)
            name = f"unstructured_{scope}_{int(round(s * 100)):02d}"
            save_model(model, name)
            rows.append({"scope": scope, "sparsity": s, "achieved_weight_sparsity":
                         1 - sum(int(m.sum()) for m in masks.values()) / sum(m.numel() for m in masks.values()),
                         "params_removed": 1 - nz / total, "nonzero_params": nz,
                         "acc_after_prune": acc_pruned, "acc_after_finetune": acc_ft,
                         "val_after_finetune": hist[-1]["val_acc"], "macs": macs,
                         "macs_nonzero": macs_nz, "finetune_s": ft_s, "checkpoint": name})
            print(f"{scope:9s} sparsity {s:.2f}: pruned {acc_pruned:.4f} -> fine-tuned {acc_ft:.4f}")
            if scope == "global":
                for layer, sp in layer_sparsity(model).items():
                    layer_rows.append({"target": s, "layer": layer, "sparsity": sp})

    write_json("unstructured.json", rows)
    cols = [("scope", None), ("sparsity", "{:.2f}"), ("params_removed", "{:.3f}"),
            ("nonzero_params", "{:,}"), ("acc_after_prune", "{:.4f}"), ("acc_after_finetune", "{:.4f}"),
            ("macs_nonzero", "{:,}")]
    headers = ["Scope", "Target weight sparsity", "Share of all params zero (incl. biases)",
               "Non-zero params", "Test acc after pruning", "Test acc after 3-epoch fine-tune",
               "Non-zero MACs / image"]
    text = (f"Magnitude pruning of all Conv2d/Linear weights (biases kept). Fine-tune: Adam lr "
            f"{CFG['finetune_lr']}, {CFG['finetune_epochs']} epochs, mask fixed (gradients of pruned "
            "weights zeroed and weights re-masked after every step).\n\n" + md_table(rows, cols, headers))

    # per-layer sparsity chosen by the global ranking
    targets = [s for s in CFG["sparsities"] if s > 0]
    layers = sorted({r["layer"] for r in layer_rows}, key=lambda l: list(teacher.state_dict()).index(l))
    grid = []
    for layer in layers:
        row = {"layer": layer}
        for t in targets:
            row[f"{t}"] = next(r["sparsity"] for r in layer_rows if r["layer"] == layer and r["target"] == t)
        grid.append(row)
    text += ("\nPer-layer sparsity produced by **global** pruning (one threshold for the whole network):\n\n"
             + md_table(grid, [("layer", None)] + [(f"{t}", "{:.2f}") for t in targets],
                        ["Layer"] + [f"global {t:.2f}" for t in targets]))
    write_text("unstructured.md", text)

    with open(RESULTS / "unstructured.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
