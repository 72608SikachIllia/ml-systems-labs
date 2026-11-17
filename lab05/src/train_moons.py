"""Task 5: train the 2 -> 8 -> 1 model on make_moons with our engine and with
PyTorch, then compare speed (median of 5 runs).

Both versions use the same data, the same initial weights, float64,
full-batch gradient descent with the same learning rate and the same number
of epochs. So their loss curves must be (almost) identical. That is one more
check that the engine computes correct gradients, now on a real model.
"""
import csv

import numpy as np
from sklearn.datasets import make_moons

from common import N_RUNS, RESULTS, SEED, median_time, save_json, try_import_torch
from engine import Value
from mlp import MLP, init_weights

N_SAMPLES = 100
NOISE = 0.1
EPOCHS = 100
LR = 1.0


def bce(p, t):
    return -(t * p.log() + (1 - t) * (1 - p).log())


def train_engine(X, y, params):
    model = MLP(*params)
    Xl, yl = X.tolist(), y.astype(float).tolist()
    n = len(Xl)
    losses = []
    for _ in range(EPOCHS):
        model.zero_grad()
        loss = sum((bce(model(x), t) for x, t in zip(Xl, yl)), Value(0.0)) * (1.0 / n)
        loss.backward()
        for p in model.parameters():
            p.data -= LR * p.grad
        losses.append(loss.data)
    preds = [1.0 if model(x).data > 0.5 else 0.0 for x in Xl]
    acc = float(np.mean(np.array(preds) == y))
    return losses, acc


def train_torch(X, y, params):
    import torch
    from torch import nn

    W1, b1, W2, b2 = (torch.from_numpy(p.copy()) for p in params)
    model = nn.Sequential(nn.Linear(2, 8), nn.ReLU(), nn.Linear(8, 1)).double()
    with torch.no_grad():
        model[0].weight.copy_(W1)
        model[0].bias.copy_(b1)
        model[2].weight.copy_(W2)
        model[2].bias.copy_(b2)
    Xt = torch.from_numpy(X.astype(np.float64))
    yt = torch.from_numpy(y.astype(np.float64)).unsqueeze(1)
    opt = torch.optim.SGD(model.parameters(), lr=LR)

    losses = []
    for _ in range(EPOCHS):
        opt.zero_grad()
        p = torch.sigmoid(model(Xt))
        loss = -(yt * torch.log(p) + (1 - yt) * torch.log(1 - p)).mean()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    with torch.no_grad():
        acc = ((torch.sigmoid(model(Xt)) > 0.5).double() == yt).double().mean().item()
    return losses, acc


def main():
    X, y = make_moons(n_samples=N_SAMPLES, noise=NOISE, random_state=SEED)
    params = init_weights(SEED)
    torch = try_import_torch()

    out = {}
    eng_losses, eng_acc = train_engine(X, y, params)
    eng_med, eng_times = median_time(lambda: train_engine(X, y, params))
    out["engine"] = {"median_s": eng_med, "runs_s": eng_times,
                     "final_loss": eng_losses[-1], "accuracy": eng_acc}
    print(f"engine : median {eng_med:.3f} s  loss {eng_losses[-1]:.4f}  acc {eng_acc:.3f}")

    torch_losses = None
    if torch is not None:
        torch.set_num_threads(1)  # tiny model: threads only add overhead
        torch_losses, t_acc = train_torch(X, y, params)
        t_med, t_times = median_time(lambda: train_torch(X, y, params))
        out["torch"] = {"median_s": t_med, "runs_s": t_times,
                        "final_loss": torch_losses[-1], "accuracy": t_acc}
        out["speedup_torch_vs_engine"] = eng_med / t_med
        out["max_loss_curve_diff"] = float(np.max(np.abs(np.array(eng_losses) - np.array(torch_losses))))
        print(f"torch  : median {t_med:.3f} s  loss {torch_losses[-1]:.4f}  acc {t_acc:.3f}")
        print(f"PyTorch is {out['speedup_torch_vs_engine']:.1f}x faster; "
              f"max loss-curve difference {out['max_loss_curve_diff']:.2e}")
    else:
        print("WARNING: torch is not installed, PyTorch comparison skipped.")

    out["config"] = {"n_samples": N_SAMPLES, "noise": NOISE, "epochs": EPOCHS, "lr": LR,
                     "architecture": "2 -> 8 (ReLU) -> 1 (sigmoid)", "loss": "BCE",
                     "optimizer": "full-batch gradient descent", "dtype": "float64",
                     "runs": N_RUNS, "torch_threads": 1}
    save_json(out, "moons_summary.json")

    with open(RESULTS / "moons_loss_curve.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["epoch", "engine_loss", "torch_loss"])
        for i, l in enumerate(eng_losses):
            w.writerow([i + 1, l, torch_losses[i] if torch_losses else ""])

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(eng_losses, label="our engine", linewidth=2)
        if torch_losses:
            ax.plot(torch_losses, "--", label="PyTorch")
        ax.set_xlabel("epoch")
        ax.set_ylabel("BCE loss")
        ax.set_title("make_moons, 2-8-1 MLP")
        ax.legend()
        fig.tight_layout()
        fig.savefig(RESULTS / "moons_loss_curve.png", dpi=120)
        plt.close(fig)
    except ImportError:
        pass


if __name__ == "__main__":
    main()
