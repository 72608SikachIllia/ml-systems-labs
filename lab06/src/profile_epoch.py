"""Task 2 - profile one training epoch with torch.profiler.

Reports the share of epoch time spent in: data loading, forward pass, backward pass,
optimizer step. Two measurements are taken in the same epoch:
  * wall-clock timers around each phase (with cuda.synchronize on GPU) -> main numbers
  * torch.profiler record_function ranges -> cross-check + per-operator table + trace

Usage: python lab06/src/profile_epoch.py [--set data.num_workers=0 ...]
"""
import argparse
import time

from common import RESULTS, md_table, write_csv, write_text

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import torch
import torch.nn as nn
from torch.profiler import ProfilerActivity, profile, record_function

from data import build_loaders
from model import build_model
from train import build_optimizer
from utils import DEFAULT_CONFIG, get_device, load_config, set_seed, setup_mlflow, sync

PHASES = ["data_loading", "forward", "backward", "optimizer_step"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--no-trace", action="store_true", help="skip chrome trace export (large file)")
    args = ap.parse_args()
    cfg = load_config(args.config, ["run_name=profile_epoch", *args.set])

    set_seed(cfg["seed"])
    device = get_device(cfg)
    train_loader, _, _ = build_loaders(cfg)
    model = build_model(cfg).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = build_optimizer(cfg, model.parameters())
    model.train()

    activities = [ProfilerActivity.CPU]
    if device.type == "cuda":
        activities.append(ProfilerActivity.CUDA)

    wall = dict.fromkeys(PHASES, 0.0)
    n_steps = len(train_loader)
    optimizer.zero_grad(set_to_none=True)

    with profile(activities=activities, record_shapes=False) as prof:
        t_epoch = time.perf_counter()
        it = iter(train_loader)  # worker start-up is counted as data loading below
        for _ in range(n_steps):
            t0 = time.perf_counter()
            with record_function("data_loading"):
                x, y = next(it)
                x, y = x.to(device), y.to(device)
            sync(device)
            t1 = time.perf_counter()
            with record_function("forward"):
                loss = criterion(model(x), y)
            sync(device)
            t2 = time.perf_counter()
            with record_function("backward"):
                loss.backward()
            sync(device)
            t3 = time.perf_counter()
            with record_function("optimizer_step"):
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            sync(device)
            t4 = time.perf_counter()
            wall["data_loading"] += t1 - t0
            wall["forward"] += t2 - t1
            wall["backward"] += t3 - t2
            wall["optimizer_step"] += t4 - t3
        epoch_time = time.perf_counter() - t_epoch

    # profiler totals for our annotated ranges (CPU-side time, microseconds)
    prof_us = {e.key: e.cpu_time_total for e in prof.key_averages() if e.key in PHASES}
    prof_total = sum(prof_us.values()) or 1.0
    wall_total = sum(wall.values())

    rows = []
    for ph in PHASES:
        rows.append({
            "phase": ph,
            "wall_s": wall[ph],
            "share_wall": 100 * wall[ph] / wall_total,
            "profiler_s": prof_us.get(ph, 0.0) / 1e6,
            "share_profiler": 100 * prof_us.get(ph, 0.0) / prof_total,
        })
    rows.append({"phase": "TOTAL", "wall_s": wall_total, "share_wall": 100.0,
                 "profiler_s": prof_total / 1e6, "share_profiler": 100.0})

    cols = [("phase", None), ("wall_s", "{:.2f}"), ("share_wall", "{:.1f}%"),
            ("profiler_s", "{:.2f}"), ("share_profiler", "{:.1f}%")]
    header = (f"Device: {device}, batch {cfg['data']['batch_size']}, num_workers "
              f"{cfg['data']['num_workers']}, {n_steps} steps, epoch wall time {epoch_time:.2f} s "
              f"(includes profiler overhead)\n\n")
    table = md_table(rows, cols, ["Phase", "Wall time (s)", "Share (wall)",
                                  "Profiler time (s)", "Share (profiler)"])
    write_text(RESULTS / "profile_breakdown.md", header + table)
    write_csv(rows, [c for c, _ in cols], RESULTS / "profile_breakdown.csv")
    print(header + table)

    keys = (["self_device_time_total", "self_cuda_time_total"] if device.type == "cuda" else []) \
        + ["self_cpu_time_total"]
    for sort_key in keys:  # name differs between torch versions
        try:
            top_ops = prof.key_averages().table(sort_by=sort_key, row_limit=20)
            break
        except (KeyError, AttributeError, ValueError):
            continue
    write_text(RESULTS / "profile_top_ops.txt", top_ops)
    if not args.no_trace:
        prof.export_chrome_trace(str(RESULTS / "profile_trace.json"))
        print("chrome trace -> lab06/results/profile_trace.json (open in chrome://tracing or ui.perfetto.dev)")

    # plot
    fig, ax = plt.subplots(figsize=(7, 4))
    shares = [r["share_wall"] for r in rows[:-1]]
    bars = ax.barh(PHASES, shares, color=["#d1495b", "#00798c", "#edae49", "#30638e"])
    ax.bar_label(bars, fmt="%.1f%%")
    ax.set_xlabel("Share of epoch time (%)")
    ax.set_title(f"One-epoch time breakdown ({device}, bs={cfg['data']['batch_size']}, "
                 f"workers={cfg['data']['num_workers']})")
    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(RESULTS / "profile_breakdown.png", dpi=150)

    setup_mlflow(cfg)
    with mlflow.start_run(run_name="profile_epoch"):
        mlflow.log_params({"batch_size": cfg["data"]["batch_size"],
                           "num_workers": cfg["data"]["num_workers"], "device": str(device)})
        mlflow.log_metrics({f"share_{r['phase']}": r["share_wall"] for r in rows[:-1]})
        mlflow.log_metric("epoch_time_s", epoch_time)
        for f in ["profile_breakdown.md", "profile_breakdown.png", "profile_top_ops.txt"]:
            mlflow.log_artifact(str(RESULTS / f))


if __name__ == "__main__":
    main()
