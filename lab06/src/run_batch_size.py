"""Task 4 - batch size study: [32, 64, 128, 256, 512], 5 epochs each.

Records throughput (samples/s), peak memory and final test accuracy after 5 epochs.
Learning rate is kept at 1e-3 for every batch size (only batch size changes).
Each run is a separate train.py process (separate MLflow run, clean peak-memory numbers).

Usage: python lab06/src/run_batch_size.py [--reuse]
"""
from common import RESULTS, md_table, reuse_flag, run_train, write_csv, write_text

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BATCH_SIZES = [32, 64, 128, 256, 512]


def main():
    rows = []
    for bs in BATCH_SIZES:
        s = run_train(f"bs{bs}", [f"data.batch_size={bs}", "train.epochs=5"], reuse=reuse_flag())
        rows.append({"batch_size": bs,
                     "throughput": s["throughput_steady"] or s["throughput"],
                     "peak_mem_mb": s["peak_mem_mb"], "rss_delta_mb": s["rss_delta_mb"],
                     "train_time_s": s["train_time_s"], "final_val_acc": s["final_val_acc"],
                     "test_acc": s["test_acc"], "steps_per_epoch": -(-55000 // bs),
                     "device": s["device"]})

    device = rows[0]["device"]
    mem_label = "Peak GPU memory (MB)" if device.startswith("cuda") else "Peak process RSS (MB)"
    cols = [("batch_size", None), ("steps_per_epoch", None), ("throughput", "{:.0f}"),
            ("peak_mem_mb", "{:.1f}"), ("rss_delta_mb", "{:.1f}"), ("train_time_s", "{:.1f}"),
            ("final_val_acc", "{:.4f}"), ("test_acc", "{:.4f}")]
    headers = ["Batch", "Steps/epoch", "Throughput (samples/s)", mem_label,
               "RSS growth during training (MB)", "Train time 5 ep (s)", "Val acc", "Test acc (5 ep)"]
    note = (f"Device: {device}. Adam lr=1e-3 for all runs. Throughput = mean of epochs 2-5 "
            f"(epoch 1 excluded: worker start-up/warm-up).\n\n")
    write_text(RESULTS / "batch_size_study.md", note + md_table(rows, cols, headers))
    write_csv(rows, [c for c, _ in cols], RESULTS / "batch_size_study.csv")

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    x = [r["batch_size"] for r in rows]
    ax[0].plot(x, [r["throughput"] for r in rows], "o-")
    ax[0].set_ylabel("samples/s"); ax[0].set_title("Training throughput")
    ax[1].plot(x, [r["peak_mem_mb"] for r in rows], "o-", c="tab:red")
    ax[1].set_ylabel("MB"); ax[1].set_title(mem_label)
    ax[2].plot(x, [100 * r["test_acc"] for r in rows], "o-", c="tab:green")
    ax[2].set_ylabel("%"); ax[2].set_title("Test accuracy after 5 epochs")
    for a in ax:
        a.set_xscale("log", base=2); a.set_xticks(x); a.set_xticklabels(x)
        a.set_xlabel("batch size"); a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(RESULTS / "batch_size_study.png", dpi=150)


if __name__ == "__main__":
    main()
