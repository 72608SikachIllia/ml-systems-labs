"""Task 7 - interrupt training at epoch 3, resume from checkpoint, compare with an
uninterrupted run.

  1. resume_ref   : 8 epochs without interruption (reference)
  2. resume_test  : same config, process stops after epoch 3 (train.stop_after_epoch=3)
  3. resume_test  : new process, checkpoint.resume_from=checkpoints/resume_test/last.pt
Cosine LR schedule + SGD momentum are used on purpose: if the scheduler or optimizer state
were not restored, the LR / momentum jump would be visible in the curves.

The checkpoint stores model, optimizer, scheduler, epoch, best metric, history, MLflow run
id, Python/NumPy/torch RNG states and the DataLoader generator state, so the resumed run
should reproduce the reference curves (exactly on CPU).

Usage: python lab06/src/run_resume.py
"""
from common import RESULTS, md_table, run_train, write_text

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

EPOCHS, STOP = 8, 3
CFG = [f"train.epochs={EPOCHS}", "optimizer.name=sgd", "optimizer.lr=0.05",
       "optimizer.momentum=0.9", "scheduler.name=cosine"]


def main():
    ref = run_train("resume_ref", CFG)
    part = run_train("resume_test", [*CFG, f"train.stop_after_epoch={STOP}"])
    assert part["interrupted"] and part["epochs_completed"] == STOP
    resumed = run_train("resume_test",
                        [*CFG, "checkpoint.resume_from=checkpoints/resume_test/last.pt"])

    h_ref, h_res = ref["history"], resumed["history"]
    rows = []
    for a, b in zip(h_ref, h_res):
        rows.append({"epoch": a["epoch"], "phase": "before" if a["epoch"] <= STOP else "after resume",
                     "ref_train_loss": a["train_loss"], "res_train_loss": b["train_loss"],
                     "ref_val_acc": a["val_acc"], "res_val_acc": b["val_acc"],
                     "ref_lr": a["lr"], "res_lr": b["lr"]})
    d_loss = max(abs(r["ref_train_loss"] - r["res_train_loss"]) for r in rows)
    d_acc = max(abs(r["ref_val_acc"] - r["res_val_acc"]) for r in rows)
    same_run = part["mlflow_run_id"] == resumed["mlflow_run_id"]

    cols = [("epoch", None), ("phase", None), ("ref_train_loss", "{:.5f}"),
            ("res_train_loss", "{:.5f}"), ("ref_val_acc", "{:.4f}"), ("res_val_acc", "{:.4f}"),
            ("ref_lr", "{:.4e}"), ("res_lr", "{:.4e}")]
    headers = ["Epoch", "Phase", "Train loss (uninterrupted)", "Train loss (interrupted+resumed)",
               "Val acc (uninterrupted)", "Val acc (resumed)", "LR (uninterrupted)", "LR (resumed)"]
    footer = (f"\nInterrupted after epoch {STOP}, resumed in a new process from last.pt.\n"
              f"Max difference: train loss {d_loss:.2e}, val acc {d_acc:.2e}. "
              f"Test acc: uninterrupted {ref['test_acc']:.4f}, resumed {resumed['test_acc']:.4f}. "
              f"Resumed run continued the same MLflow run: {same_run}.\n")
    write_text(RESULTS / "resume_study.md", md_table(rows, cols, headers) + footer)

    fig, ax = plt.subplots(1, 3, figsize=(16, 4.3))
    ep = [r["epoch"] for r in rows]
    for a, key, title in [(ax[0], "train_loss", "Train loss"), (ax[1], "val_acc", "Validation accuracy"),
                          (ax[2], "lr", "Learning rate")]:
        a.plot(ep, [r[f"ref_{key}"] for r in rows], "o-", lw=3, alpha=0.4, label="uninterrupted")
        a.plot(ep[:STOP], [r[f"res_{key}"] for r in rows[:STOP]], "x--", c="tab:red",
               ms=9, label=f"run 1 (stopped at {STOP})")
        a.plot(ep[STOP:], [r[f"res_{key}"] for r in rows[STOP:]], "x--", c="tab:green",
               ms=9, label="run 2 (resumed)")
        a.axvline(STOP + 0.5, c="gray", ls=":", label="interruption")
        a.set_title(title); a.set_xlabel("epoch"); a.grid(alpha=0.3); a.legend()
    fig.tight_layout()
    fig.savefig(RESULTS / "resume_study.png", dpi=150)


if __name__ == "__main__":
    main()
