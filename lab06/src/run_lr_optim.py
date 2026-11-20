"""Task 5 - learning-rate schedules x optimizers under an equal 10-epoch budget.

Schedulers: StepLR, CosineAnnealingLR, ReduceLROnPlateau (+ constant LR as a reference)
Optimizers: SGD + momentum 0.9 (lr 0.05) and Adam (lr 1e-3)
Every run: batch 128, 10 epochs, same seed -> same init and data order.

Usage: python lab06/src/run_lr_optim.py [--reuse]
"""
from common import RESULTS, md_table, reuse_flag, run_train, write_csv, write_text

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

EPOCHS = 10
OPTIMIZERS = {"sgd": ["optimizer.name=sgd", "optimizer.lr=0.05", "optimizer.momentum=0.9"],
              "adam": ["optimizer.name=adam", "optimizer.lr=0.001"]}
SCHEDULERS = {"constant": ["scheduler.name=none"],
              "step": ["scheduler.name=step", "scheduler.step_size=4", "scheduler.gamma=0.1"],
              "cosine": ["scheduler.name=cosine"],
              "plateau": ["scheduler.name=plateau", "scheduler.factor=0.5", "scheduler.patience=1"]}
LABEL = {"sgd": "SGD+momentum", "adam": "Adam", "constant": "Constant", "step": "StepLR",
         "cosine": "CosineAnnealingLR", "plateau": "ReduceLROnPlateau"}


def main():
    runs = {}
    rows = []
    for opt, opt_ov in OPTIMIZERS.items():
        for sch, sch_ov in SCHEDULERS.items():
            s = run_train(f"{opt}_{sch}", [*opt_ov, *sch_ov, f"train.epochs={EPOCHS}"],
                          reuse=reuse_flag())
            runs[(opt, sch)] = s
            h = s["history"]
            rows.append({"optimizer": LABEL[opt], "scheduler": LABEL[sch],
                         "best_val_acc": s["best_val_acc"], "final_val_acc": h[-1]["val_acc"],
                         "final_train_loss": h[-1]["train_loss"], "test_acc": s["test_acc"],
                         "final_lr": h[-1]["lr"],
                         "best_epoch": max(h, key=lambda r: r["val_acc"])["epoch"]})

    cols = [("optimizer", None), ("scheduler", None), ("best_val_acc", "{:.4f}"),
            ("best_epoch", None), ("final_val_acc", "{:.4f}"), ("final_train_loss", "{:.4f}"),
            ("test_acc", "{:.4f}"), ("final_lr", "{:.2e}")]
    headers = ["Optimizer", "Scheduler", "Best val acc", "Best epoch", "Final val acc",
               "Final train loss", "Test acc (10 ep)", "LR in last epoch"]
    best = max(rows, key=lambda r: r["test_acc"])
    note = (f"Budget: {EPOCHS} epochs, batch 128. SGD lr=0.05 momentum=0.9; Adam lr=1e-3. "
            f"StepLR step=4 gamma=0.1; Cosine T_max={EPOCHS}; Plateau on val acc, factor 0.5, patience 1.\n\n")
    footer = f"\nBest test accuracy: {best['optimizer']} + {best['scheduler']} ({best['test_acc']:.4f}).\n"
    write_text(RESULTS / "lr_optim_study.md", note + md_table(rows, cols, headers) + footer)
    write_csv(rows, [c for c, _ in cols], RESULTS / "lr_optim_study.csv")

    fig, ax = plt.subplots(2, 2, figsize=(13, 9))
    for j, opt in enumerate(OPTIMIZERS):
        for sch in SCHEDULERS:
            h = runs[(opt, sch)]["history"]
            ep = [r["epoch"] for r in h]
            ax[0, j].plot(ep, [100 * r["val_acc"] for r in h], "o-", ms=3, label=LABEL[sch])
            ax[1, j].plot(ep, [r["lr"] for r in h], "o-", ms=3, label=LABEL[sch])
        ax[0, j].set_title(f"{LABEL[opt]}: validation accuracy")
        ax[0, j].set_ylabel("val acc (%)")
        ax[1, j].set_title(f"{LABEL[opt]}: learning rate per epoch")
        ax[1, j].set_ylabel("lr"); ax[1, j].set_yscale("log")
        for i in range(2):
            ax[i, j].set_xlabel("epoch"); ax[i, j].legend(); ax[i, j].grid(alpha=0.3)
            ax[i, j].set_xticks(range(1, EPOCHS + 1))
    fig.tight_layout()
    fig.savefig(RESULTS / "lr_optim_study.png", dpi=150)


if __name__ == "__main__":
    main()
