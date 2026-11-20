"""Task 6 - gradient accumulation: emulate batch 256 with batch 64 x 4 accumulation steps.

Runs (5 epochs, Adam lr 1e-3, same seed):
  * bs256        : real batch 256              (reference)
  * bs64_accum4  : batch 64, grad_accum_steps=4 (effective 256, same number of updates)
  * bs64         : batch 64, no accumulation    (4x more updates, for contrast)

The shuffle order depends only on the seeded generator, not on batch size, so bs256 and
bs64_accum4 see the same samples in the same groups. The CNN has no BatchNorm, therefore
the accumulated gradient equals the large-batch gradient (up to float rounding) and the
curves should almost coincide.

Usage: python lab06/src/run_grad_accum.py [--reuse]
"""
from common import RESULTS, md_table, reuse_flag, run_train, write_csv, write_text

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RUNS = {
    "bs256": ("Batch 256", ["data.batch_size=256", "train.grad_accum_steps=1"]),
    "bs64_accum4": ("Batch 64 x accum 4", ["data.batch_size=64", "train.grad_accum_steps=4"]),
    "bs64": ("Batch 64 (no accum)", ["data.batch_size=64", "train.grad_accum_steps=1"]),
}


def main():
    res = {k: run_train(k if k != "bs64" else "bs64_noaccum", [*ov, "train.epochs=5"],
                        reuse=reuse_flag())
           for k, (_, ov) in RUNS.items()}

    rows = []
    for k, (label, _) in RUNS.items():
        s = res[k]
        rows.append({"run": label, "updates_per_epoch": -(-55000 // (256 if k != "bs64" else 64)),
                     "final_train_loss": s["history"][-1]["train_loss"],
                     "final_val_acc": s["final_val_acc"], "test_acc": s["test_acc"],
                     "throughput": s["throughput_steady"] or s["throughput"],
                     "peak_mem_mb": s["peak_mem_mb"]})

    ref, acc = res["bs256"]["history"], res["bs64_accum4"]["history"]
    d_loss = max(abs(a["train_loss"] - b["train_loss"]) for a, b in zip(ref, acc))
    d_vacc = max(abs(a["val_acc"] - b["val_acc"]) for a, b in zip(ref, acc))

    cols = [("run", None), ("updates_per_epoch", None), ("final_train_loss", "{:.4f}"),
            ("final_val_acc", "{:.4f}"), ("test_acc", "{:.4f}"), ("throughput", "{:.0f}"),
            ("peak_mem_mb", "{:.1f}")]
    headers = ["Run", "Optimizer steps/epoch", "Final train loss", "Final val acc",
               "Test acc", "Throughput (samples/s)", "Peak memory (MB)"]
    footer = (f"\nMax per-epoch difference, batch 256 vs batch 64 x 4: train loss {d_loss:.5f}, "
              f"val acc {100 * d_vacc:.3f} percentage points.\n")
    write_text(RESULTS / "grad_accum_study.md", md_table(rows, cols, headers) + footer)
    write_csv(rows, [c for c, _ in cols], RESULTS / "grad_accum_study.csv")

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    styles = {"bs256": ("o-", 7), "bs64_accum4": ("x--", 9), "bs64": ("s:", 5)}
    for k, (label, _) in RUNS.items():
        h = res[k]["history"]
        ep = [r["epoch"] for r in h]
        st, ms = styles[k]
        ax[0].plot(ep, [r["train_loss"] for r in h], st, ms=ms, label=label)
        ax[1].plot(ep, [100 * r["val_acc"] for r in h], st, ms=ms, label=label)
    ax[0].set_title("Train loss"); ax[0].set_ylabel("loss")
    ax[1].set_title("Validation accuracy"); ax[1].set_ylabel("%")
    for a in ax:
        a.set_xlabel("epoch"); a.legend(); a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(RESULTS / "grad_accum_study.png", dpi=150)


if __name__ == "__main__":
    main()
