"""Task 4 - knowledge distillation.

Teacher = oversized baseline (task 1). Student = StudentCNN (~106k params).
Loss = alpha * CE(student, labels) + (1 - alpha) * T^2 * KL(teacher/T, student/T), T=4, alpha=0.5.
The student is trained twice from the SAME initial weights and data order: with the teacher
(KD) and without it (plain cross-entropy), same epochs and optimizer.

Usage (from the repo root): python lab07/src/distill.py
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import (CFG, CKPT, RESULTS, count_macs, count_params, evaluate, fit, latency_pair,
                    md_table, read_json, save_model, set_seed, storage_sizes, write_json,
                    write_text, fmt_bytes)
from models import StudentCNN, load_teacher


def train_student(teacher, label):
    set_seed()                      # identical init + data order for both students
    model = StudentCNN()
    hist, train_s = fit(model, CFG["student_epochs"], CFG["lr"], teacher=teacher, label=label)
    path = save_model(model, label)
    b1, b128 = latency_pair(model)
    macs, _ = count_macs(model)
    return {"name": label, "params": count_params(model), "test_acc": evaluate(model, "test"),
            "val_acc": hist[-1]["val_acc"], "size_bytes": path.stat().st_size,
            "sizes": storage_sizes(model), "lat_b1_ms": b1, "lat_b128_ms": b128, "macs": macs,
            "macs_nonzero": macs, "train_time_s": train_s, "history": hist}


def main():
    teacher = load_teacher(CKPT / "teacher.pt")
    base = read_json("baseline.json")
    plain = train_student(None, "student_plain")
    kd = train_student(teacher, "student_kd")
    write_json("distill.json", {"teacher": base, "student_plain": plain, "student_kd": kd,
                                "T": CFG["T"], "alpha": CFG["alpha"],
                                "kl_direction": CFG["kl_direction"]})

    rows = []
    for label, r in [("Teacher (baseline)", base), ("Student, plain CE", plain),
                     ("Student, distilled (KD)", kd)]:
        rows.append({"model": label, "params": r["params"], "acc": 100 * r["test_acc"],
                     "size": fmt_bytes(r["size_bytes"]), "mmacs": r["macs"] / 1e6,
                     "b1": r["lat_b1_ms"], "b128": r["lat_b128_ms"],
                     "x_smaller": base["params"] / r["params"],
                     "x_faster": base["lat_b128_ms"] / r["lat_b128_ms"]})
    gain = 100 * (kd["test_acc"] - plain["test_acc"])
    gap_plain = 100 * (base["test_acc"] - plain["test_acc"])
    gap_kd = 100 * (base["test_acc"] - kd["test_acc"])
    text = (f"T = {CFG['T']}, alpha = {CFG['alpha']}, {CFG['student_epochs']} epochs, Adam lr {CFG['lr']}, "
            "same initial weights and data order for both students.\n\n"
            + md_table(rows, [("model", None), ("params", "{:,}"), ("acc", "{:.2f}%"), ("size", None),
                              ("mmacs", "{:.2f}"), ("b1", "{:.3f}"), ("b128", "{:.2f}"),
                              ("x_smaller", "{:.1f}x"), ("x_faster", "{:.1f}x")],
                       ["Model", "Params", "Test acc", "Size", "MMACs / image", "Latency B=1 (ms)",
                        "Latency B=128 (ms)", "Smaller than teacher", "Faster than teacher (B=128)"])
            + f"\nKD vs plain student: {gain:+.2f} percentage points. Gap to the teacher: plain "
              f"{gap_plain:.2f} pp, distilled {gap_kd:.2f} pp.\n")
    write_text("distill.md", text)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for r, label, st in [(plain, "student, plain CE", "o-"), (kd, "student, KD", "s-")]:
        ax.plot([h["epoch"] for h in r["history"]], [100 * h["val_acc"] for h in r["history"]],
                st, label=label)
    ax.axhline(100 * base["val_acc"], ls="--", c="gray", label="teacher (val)")
    ax.set_xlabel("epoch"); ax.set_ylabel("validation accuracy (%)")
    ax.set_title(f"Distillation (T={CFG['T']}, alpha={CFG['alpha']})")
    ax.grid(alpha=0.3); ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS / "distill.png", dpi=150)


if __name__ == "__main__":
    main()
