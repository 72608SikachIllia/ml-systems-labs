"""Step 6 - train the project baseline and write project/metrics.json.

Adam + cosine LR, light augmentation (random crop with 2-px padding, horizontal flip).
The best-val checkpoint is kept and evaluated once on the test set. Latency: batch 1,
1 CPU thread (edge-device proxy), median of 100 runs after warm-up.

Usage (from the repo root): python project/src/train_baseline.py
"""
import statistics
import subprocess
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2

from model import ProjectCNN
from settings import CFG, CLASSES, MODELS, PROJ, QUICK, RESULTS, TENSORS, read_json, set_seed, write_json


class FMNIST(Dataset):
    def __init__(self, x, y, mean, std, train):
        self.x, self.y, self.mean, self.std, self.train = x, y, mean, std, train
        aug = [v2.RandomCrop(28, padding=CFG["aug"]["crop_padding"])]
        if CFG["aug"]["hflip"]:
            aug.append(v2.RandomHorizontalFlip())
        self.aug = v2.Compose(aug)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        img = self.aug(self.x[i]) if self.train else self.x[i]
        return (img.float() / 255 - self.mean) / self.std, self.y[i]


@torch.no_grad()
def predict(model, loader):
    model.eval()
    p, ys = [], []
    for x, y in loader:
        p.append(model(x).argmax(1))
        ys.append(y)
    return torch.cat(p), torch.cat(ys)


def per_class(pred, y, k):
    rec, f1 = [], []
    for c in range(k):
        tp = ((pred == c) & (y == c)).sum().item()
        fp = ((pred == c) & (y != c)).sum().item()
        fn = ((pred != c) & (y == c)).sum().item()
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        rec.append(r)
        f1.append(2 * p * r / (p + r) if p + r else 0.0)
    return rec, f1


@torch.no_grad()
def latency_ms(model, threads, runs):
    old = torch.get_num_threads()
    torch.set_num_threads(threads)
    model.eval()
    x = torch.randn(1, 1, 28, 28)
    for _ in range(10):
        model(x)
    t = []
    for _ in range(runs):
        t0 = time.perf_counter()
        model(x)
        t.append((time.perf_counter() - t0) * 1000)
    torch.set_num_threads(old)
    return statistics.median(t)


def git_commit():
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=PROJ)
        return out.stdout.strip() or None
    except OSError:
        return None


def main():
    set_seed()
    d = torch.load(TENSORS, weights_only=False)
    mk = lambda s, train: FMNIST(d[f"x_{s}"], d[f"y_{s}"], d["mean"], d["std"], train)
    g = torch.Generator().manual_seed(CFG["seed"])
    train_loader = DataLoader(mk("train", True), batch_size=CFG["batch_size"], shuffle=True, generator=g)
    val_loader = DataLoader(mk("val", False), batch_size=1000)
    test_loader = DataLoader(mk("test", False), batch_size=1000)

    model = ProjectCNN(CFG["num_classes"])
    opt = torch.optim.Adam(model.parameters(), lr=CFG["lr"], weight_decay=CFG["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=CFG["epochs"])
    history, best_val, best_state, t0 = [], -1.0, None, time.perf_counter()
    for ep in range(1, CFG["epochs"] + 1):
        model.train()
        loss_sum, n = 0.0, 0
        for x, y in train_loader:
            loss = F.cross_entropy(model(x), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            loss_sum += loss.item() * len(y)
            n += len(y)
        sched.step()
        pv, yv = predict(model, val_loader)
        val_acc = (pv == yv).float().mean().item()
        history.append({"epoch": ep, "train_loss": loss_sum / n, "val_acc": val_acc})
        print(f"epoch {ep}/{CFG['epochs']}  loss {loss_sum / n:.4f}  val acc {val_acc:.4f}", flush=True)
        if val_acc > best_val:
            best_val, best_state = val_acc, {k: v.clone() for k, v in model.state_dict().items()}
    train_s = time.perf_counter() - t0

    model.load_state_dict(best_state)
    path = MODELS / "baseline.pt"
    torch.save(model.state_dict(), path)
    pt, yt = predict(model, test_loader)
    test_acc = (pt == yt).float().mean().item()
    rec, f1 = per_class(pt, yt, CFG["num_classes"])
    lat1 = latency_ms(model, 1, CFG["latency_runs"])
    nthr = torch.get_num_threads()
    lat_n = latency_ms(model, nthr, CFG["latency_runs"])
    size_mb = path.stat().st_size / 1024 ** 2
    t = CFG["targets"]
    shirt = rec[CLASSES.index("Shirt")]
    card = read_json(RESULTS / "data_card.json")

    metrics = {
        "model": "ProjectCNN (5x Conv-BN-ReLU, GAP, dropout, FC)",
        "params": sum(p.numel() for p in model.parameters()), "precision": "fp32",
        "checkpoint": path.relative_to(PROJ).as_posix(),
        "test_accuracy": test_acc, "test_macro_f1": sum(f1) / len(f1), "best_val_accuracy": best_val,
        "per_class_recall": {c: rec[i] for i, c in enumerate(CLASSES)}, "shirt_recall": shirt,
        "latency_ms_b1_1thread": lat1, f"latency_ms_b1_{nthr}threads": lat_n, "size_mb": size_mb,
        "train_time_s": train_s, "epochs": CFG["epochs"], "targets": t,
        "meets_targets_fp32": {"test_acc": test_acc >= t["test_acc"], "shirt_recall": shirt >= t["shirt_recall"],
                               "latency_ms_b1": lat1 <= t["latency_ms_b1"], "size_mb": size_mb <= t["size_mb"]},
        "note": "Targets in lab06/proposal.md apply to the final INT8 model; this is the FP32 baseline.",
        "data_fingerprint": card["fingerprints_sha256"], "split_counts": card["counts"],
        "config": CFG, "torch": torch.__version__, "git_commit_at_training": git_commit(), "quick_smoke_test": QUICK,
    }
    write_json(PROJ / ("metrics_quick.json" if QUICK else "metrics.json"), metrics)
    write_json(RESULTS / "history.json", history)

    cm = torch.zeros(10, 10, dtype=torch.long)
    for a, b in zip(yt.tolist(), pt.tolist()):
        cm[a, b] += 1
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.imshow(cm, cmap="Blues")
    for i in range(10):
        for j in range(10):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center", fontsize=7,
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks(range(10)); ax.set_xticklabels(CLASSES, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(10)); ax.set_yticklabels(CLASSES, fontsize=8)
    ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title(f"Baseline confusion matrix (test acc {test_acc:.4f})")
    fig.tight_layout()
    fig.savefig(RESULTS / "confusion_matrix.png", dpi=130)
    print(f"TEST acc {test_acc:.4f}, macro-F1 {sum(f1) / len(f1):.4f}, shirt recall {shirt:.3f}, "
          f"latency (1 thread) {lat1:.2f} ms, size {size_mb:.2f} MB")


if __name__ == "__main__":
    main()
