"""Task 3 - vary num_workers in [0, 1, 2, 4, 8] and find the bottleneck.

For every setting three throughputs (samples/s) are measured:
  * loader-only : iterate one epoch of the DataLoader, no model  -> data pipeline capacity
  * train       : one real training epoch                         -> what we actually get
  * compute-only: train on batches already in memory (measured once) -> model capacity
If train ~ loader-only < compute-only, the run is data-bound; if train ~ compute-only,
it is compute-bound (adding workers cannot help).

Usage: python lab06/src/run_workers.py
"""
import os
import time

from common import RESULTS, md_table, write_csv, write_text

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import torch
import torch.nn as nn

from data import build_loaders
from model import build_model
from train import build_optimizer, train_one_epoch
from utils import get_device, load_config, set_seed, setup_mlflow, sync

WORKERS = [0, 1, 2, 4, 8]


def loader_only_throughput(loader):
    n = 0
    t = time.perf_counter()
    for x, _ in loader:
        n += x.size(0)
    return n / (time.perf_counter() - t)


def compute_only_throughput(cfg, device, loader, n_batches=60, repeats=3):
    """Train on cached batches -> upper bound with zero data-loading cost."""
    set_seed(cfg["seed"])
    model = build_model(cfg).to(device)
    opt = build_optimizer(cfg, model.parameters())
    crit = nn.CrossEntropyLoss()
    batches = []
    for i, (x, y) in enumerate(loader):
        batches.append((x.to(device), y.to(device)))
        if i + 1 == n_batches:
            break
    model.train()
    for x, y in batches[:10]:  # warm-up
        opt.zero_grad(); crit(model(x), y).backward(); opt.step()
    sync(device)
    n, t = 0, time.perf_counter()
    for _ in range(repeats):
        for x, y in batches:
            opt.zero_grad(set_to_none=True)
            crit(model(x), y).backward()
            opt.step()
            n += x.size(0)
    sync(device)
    return n / (time.perf_counter() - t)


def main():
    base = load_config(overrides=["run_name=workers_study"])
    device = get_device(base)
    print(f"device={device}, os.cpu_count()={os.cpu_count()}")

    loader0, _, _ = build_loaders(load_config(overrides=["data.num_workers=0"]))
    compute_tput = compute_only_throughput(base, device, loader0)
    print(f"compute-only throughput: {compute_tput:.0f} samples/s")

    rows = []
    for nw in WORKERS:
        cfg = load_config(overrides=[f"data.num_workers={nw}"])
        set_seed(cfg["seed"])
        train_loader, _, _ = build_loaders(cfg)
        load_tput = loader_only_throughput(train_loader)

        model = build_model(cfg).to(device)
        opt = build_optimizer(cfg, model.parameters())
        t = time.perf_counter()
        tr = train_one_epoch(model, train_loader, opt, nn.CrossEntropyLoss(), device)
        sync(device)
        epoch_s = time.perf_counter() - t
        train_tput = tr["samples"] / epoch_s
        bottleneck = "data loading" if load_tput < compute_tput else "compute (model)"
        rows.append({"num_workers": nw, "loader_only": load_tput, "train": train_tput,
                     "compute_only": compute_tput, "epoch_s": epoch_s,
                     "data_wait_share": 100 * tr["data_time"] / epoch_s,
                     "bottleneck": bottleneck})
        print(f"workers={nw}: loader {load_tput:.0f}/s, train {train_tput:.0f}/s, "
              f"epoch {epoch_s:.1f}s, waiting for data {rows[-1]['data_wait_share']:.0f}% -> {bottleneck}")

    cols = [("num_workers", None), ("loader_only", "{:.0f}"), ("train", "{:.0f}"),
            ("compute_only", "{:.0f}"), ("epoch_s", "{:.1f}"), ("data_wait_share", "{:.0f}%"),
            ("bottleneck", None)]
    best = max(rows, key=lambda r: r["train"])
    header = (f"Device: {device}, CPU cores: {os.cpu_count()}, batch {base['data']['batch_size']}. "
              f"Throughput in samples/s.\n\n")
    table = md_table(rows, cols, ["num_workers", "Loader-only", "Train epoch", "Compute-only",
                                  "Epoch time (s)", "Time waiting for data", "Bottleneck"])
    footer = (f"\nFastest training: num_workers={best['num_workers']} "
              f"({best['train']:.0f} samples/s, {best['train'] / rows[0]['train']:.2f}x vs 0 workers).\n")
    write_text(RESULTS / "workers_study.md", header + table + footer)
    write_csv(rows, [c for c, _ in cols], RESULTS / "workers_study.csv")

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(WORKERS, [r["loader_only"] for r in rows], "o-", label="DataLoader only")
    ax.plot(WORKERS, [r["train"] for r in rows], "s-", label="Training epoch")
    ax.axhline(compute_tput, ls="--", c="gray", label="Compute-only ceiling")
    ax.set_xticks(WORKERS)
    ax.set_xlabel("num_workers")
    ax.set_ylabel("Throughput (samples/s)")
    ax.set_title(f"num_workers study ({device}, batch {base['data']['batch_size']})")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(RESULTS / "workers_study.png", dpi=150)

    setup_mlflow(base)
    with mlflow.start_run(run_name="workers_study"):
        mlflow.log_param("workers", str(WORKERS))
        for r in rows:
            mlflow.log_metrics({"loader_only_tput": r["loader_only"], "train_tput": r["train"]},
                               step=r["num_workers"])
        mlflow.log_metric("compute_only_tput", compute_tput)
        mlflow.log_artifact(str(RESULTS / "workers_study.md"))
        mlflow.log_artifact(str(RESULTS / "workers_study.png"))


if __name__ == "__main__":
    main()
