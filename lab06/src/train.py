"""Lab 6 - YAML-driven, reproducible training pipeline with MLflow tracking.

Usage (from the repo root):
    python lab06/src/train.py
    python lab06/src/train.py --set data.batch_size=256 optimizer.name=sgd optimizer.lr=0.05
    python lab06/src/train.py --set checkpoint.resume_from=checkpoints/baseline/last.pt train.epochs=10
"""
import argparse
import json
import os
import time
from pathlib import Path

import mlflow
import torch
import torch.nn as nn
from torch.optim.lr_scheduler import CosineAnnealingLR, ReduceLROnPlateau, StepLR

from data import build_loaders
from model import build_model
from utils import (DEFAULT_CONFIG, current_rss_mb, flatten_dict, get_device, get_rng_state,
                   load_config, peak_memory_mb, reset_peak_memory, set_rng_state, set_seed,
                   setup_mlflow, sync)


# ---------------------------------------------------------------- factories
def build_optimizer(cfg, params):
    o = cfg["optimizer"]
    name = o["name"].lower()
    wd = o.get("weight_decay", 0.0)
    if name == "adam":
        return torch.optim.Adam(params, lr=o["lr"], weight_decay=wd)
    if name in ("sgd", "sgd_momentum"):
        return torch.optim.SGD(params, lr=o["lr"], momentum=o.get("momentum", 0.9), weight_decay=wd)
    raise ValueError(f"Unknown optimizer: {name}")


def build_scheduler(cfg, optimizer):
    s = cfg["scheduler"]
    name = (s.get("name") or "none").lower()
    if name in ("none", "constant"):
        return None
    if name == "step":
        return StepLR(optimizer, step_size=s["step_size"], gamma=s["gamma"])
    if name == "cosine":
        t_max = s.get("t_max") or cfg["train"]["epochs"]
        return CosineAnnealingLR(optimizer, T_max=t_max, eta_min=s.get("eta_min", 0.0))
    if name == "plateau":
        return ReduceLROnPlateau(optimizer, mode="max", factor=s["factor"], patience=s["patience"])
    raise ValueError(f"Unknown scheduler: {name}")


def scheduler_step(scheduler, val_acc):
    if scheduler is None:
        return
    if isinstance(scheduler, ReduceLROnPlateau):
        scheduler.step(val_acc)  # plateau needs the monitored metric
    else:
        scheduler.step()


# ---------------------------------------------------------------- train / eval
def train_one_epoch(model, loader, optimizer, criterion, device, accum_steps=1):
    """One epoch. With accum_steps > 1 gradients of `accum_steps` micro-batches are summed
    before one optimizer step. Each micro-batch loss is weighted by its share of the
    accumulated group, so the update equals one big batch exactly (also for the last,
    smaller group)."""
    model.train()
    n_total = len(loader.dataset)
    n_batches = len(loader)
    group_capacity = accum_steps * loader.batch_size
    total_loss, correct, seen = 0.0, 0, 0
    data_time = compute_time = 0.0
    group_size = group_capacity

    optimizer.zero_grad(set_to_none=True)
    t_prev = time.perf_counter()
    for i, (x, y) in enumerate(loader):
        t_data = time.perf_counter()
        data_time += t_data - t_prev

        if i % accum_steps == 0:  # first micro-batch of a new group
            group_size = min(group_capacity, n_total - seen)

        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        logits = model(x)
        loss = criterion(logits, y)  # mean over this micro-batch
        (loss * (x.size(0) / group_size)).backward()

        if (i + 1) % accum_steps == 0 or (i + 1) == n_batches:
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

        total_loss += loss.item() * x.size(0)
        correct += (logits.argmax(dim=1) == y).sum().item()
        seen += x.size(0)

        sync(device)
        t_prev = time.perf_counter()
        compute_time += t_prev - t_data

    return {"loss": total_loss / seen, "acc": correct / seen, "samples": seen,
            "data_time": data_time, "compute_time": compute_time}


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, correct, seen = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        total_loss += criterion(logits, y).item() * x.size(0)
        correct += (logits.argmax(dim=1) == y).sum().item()
        seen += x.size(0)
    return {"loss": total_loss / seen, "acc": correct / seen}


# ---------------------------------------------------------------- checkpoints
def save_checkpoint(path, *, model, optimizer, scheduler, train_loader, epoch,
                    best_val_acc, history, run_id, cfg):
    state = {
        "epoch": epoch,                      # number of completed epochs
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(), # momentum / Adam moments
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
        "best_val_acc": best_val_acc,
        "history": history,
        "mlflow_run_id": run_id,
        "config": cfg,
        "rng": get_rng_state(),
        "loader_rng": train_loader.generator.get_state(),  # shuffle order of next epochs
    }
    tmp = str(path) + ".tmp"
    torch.save(state, tmp)
    os.replace(tmp, path)  # atomic: an interruption never leaves a half-written checkpoint


def load_checkpoint(path, *, model, optimizer, scheduler, train_loader):
    # map_location="cpu": RNG states must stay CPU tensors; load_state_dict moves weights.
    state = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    if scheduler is not None and state["scheduler"] is not None:
        scheduler.load_state_dict(state["scheduler"])
    set_rng_state(state["rng"])
    train_loader.generator.set_state(state["loader_rng"])
    return state


# ---------------------------------------------------------------- main loop
def run(cfg):
    set_seed(cfg["seed"])
    device = get_device(cfg)
    train_loader, val_loader, test_loader = build_loaders(cfg)
    model = build_model(cfg).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = build_optimizer(cfg, model.parameters())
    scheduler = build_scheduler(cfg, optimizer)
    accum = int(cfg["train"].get("grad_accum_steps", 1))
    epochs = int(cfg["train"]["epochs"])
    stop_after = cfg["train"].get("stop_after_epoch")

    ckpt_dir = Path(cfg["checkpoint"]["dir"]) / cfg["run_name"]
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    last_path, best_path = ckpt_dir / "last.pt", ckpt_dir / "best.pt"

    start_epoch, best_val_acc, history, run_id = 0, 0.0, [], None
    resume = cfg["checkpoint"].get("resume_from")
    if resume:
        st = load_checkpoint(resume, model=model, optimizer=optimizer,
                             scheduler=scheduler, train_loader=train_loader)
        start_epoch, best_val_acc = st["epoch"], st["best_val_acc"]
        history, run_id = st["history"], st["mlflow_run_id"]
        print(f"Resumed from {resume} at epoch {start_epoch} (MLflow run {run_id})")

    setup_mlflow(cfg)

    reset_peak_memory(device)
    rss_start = current_rss_mb()
    train_time_total, samples_total = 0.0, 0
    steady_time, steady_samples = 0.0, 0
    interrupted = False

    with mlflow.start_run(run_id=run_id, run_name=None if run_id else cfg["run_name"]) as active:
        run_id = active.info.run_id
        if start_epoch == 0:
            mlflow.log_params(flatten_dict(cfg))
            mlflow.log_dict(cfg, "config.yaml")
            mlflow.set_tags({"device": str(device), "n_params": sum(p.numel() for p in model.parameters())})
        else:
            mlflow.set_tag("resumed_from_epoch", start_epoch)
            mlflow.log_dict(cfg, f"config_resume_epoch{start_epoch}.yaml")

        for epoch in range(start_epoch, epochs):
            t0 = time.perf_counter()
            tr = train_one_epoch(model, train_loader, optimizer, criterion, device, accum)
            sync(device)
            train_time = time.perf_counter() - t0
            va = evaluate(model, val_loader, criterion, device)
            lr = optimizer.param_groups[0]["lr"]  # lr that was used in this epoch
            scheduler_step(scheduler, va["acc"])

            train_time_total += train_time
            samples_total += tr["samples"]
            if epoch > start_epoch:  # skip first epoch of the process (worker start-up, warm-up)
                steady_time += train_time
                steady_samples += tr["samples"]

            rec = {"epoch": epoch + 1, "train_loss": tr["loss"], "train_acc": tr["acc"],
                   "val_loss": va["loss"], "val_acc": va["acc"], "lr": lr,
                   "epoch_time_s": train_time, "throughput": tr["samples"] / train_time,
                   "data_wait_s": tr["data_time"]}
            history.append(rec)
            mlflow.log_metrics({k: v for k, v in rec.items() if k != "epoch"}, step=epoch + 1)
            print(f"epoch {epoch + 1:2d}/{epochs} | train loss {tr['loss']:.4f} acc {tr['acc']:.4f} | "
                  f"val loss {va['loss']:.4f} acc {va['acc']:.4f} | lr {lr:.2e} | "
                  f"{rec['throughput']:.0f} samples/s")

            if va["acc"] > best_val_acc:
                best_val_acc = va["acc"]
                save_checkpoint(best_path, model=model, optimizer=optimizer, scheduler=scheduler,
                                train_loader=train_loader, epoch=epoch + 1, best_val_acc=best_val_acc,
                                history=history, run_id=run_id, cfg=cfg)
            save_checkpoint(last_path, model=model, optimizer=optimizer, scheduler=scheduler,
                            train_loader=train_loader, epoch=epoch + 1, best_val_acc=best_val_acc,
                            history=history, run_id=run_id, cfg=cfg)

            if stop_after is not None and epoch + 1 >= int(stop_after) and epoch + 1 < epochs:
                interrupted = True
                print(f"Simulated interruption after epoch {epoch + 1}. Resume with:\n"
                      f"  python lab06/src/train.py --set run_name={cfg['run_name']} "
                      f"checkpoint.resume_from={last_path.as_posix()}")
                mlflow.set_tag("interrupted_at_epoch", epoch + 1)
                break

        peak_mb = peak_memory_mb(device)
        summary = {
            "run_name": cfg["run_name"], "mlflow_run_id": run_id, "device": str(device),
            "epochs_completed": history[-1]["epoch"] if history else 0,
            "interrupted": interrupted,
            "best_val_acc": best_val_acc,
            "final_val_acc": history[-1]["val_acc"] if history else None,
            "throughput": samples_total / train_time_total if train_time_total else None,
            "throughput_steady": steady_samples / steady_time if steady_time else None,
            "train_time_s": train_time_total,
            "peak_mem_mb": peak_mb,
            "rss_delta_mb": (peak_mb - rss_start) if device.type == "cpu" else None,
            "history": history,
            "config": cfg,
        }
        metrics = {"peak_mem_mb": peak_mb, "best_val_acc": best_val_acc}
        if summary["throughput"]:
            metrics["avg_throughput"] = summary["throughput"]

        if not interrupted:
            te = evaluate(model, test_loader, criterion, device)
            summary["test_acc"], summary["test_loss"] = te["acc"], te["loss"]
            metrics.update({"test_acc": te["acc"], "test_loss": te["loss"]})
            final_weights = ckpt_dir / "model_final.pt"
            torch.save(model.state_dict(), final_weights)
            mlflow.log_artifact(str(final_weights), artifact_path="model")
            mlflow.log_artifact(str(best_path), artifact_path="checkpoints")
            mlflow.log_dict(history, "history.json")
            print(f"TEST acc {te['acc']:.4f} | best val acc {best_val_acc:.4f} | "
                  f"peak mem {peak_mb:.1f} MB")
        mlflow.log_metrics(metrics)

    if cfg.get("summary_path"):
        p = Path(cfg["summary_path"])
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    return summary


def main():
    ap = argparse.ArgumentParser(description="Lab 6 training pipeline")
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                    help="override config values, e.g. data.batch_size=256")
    args = ap.parse_args()
    run(load_config(args.config, args.set))


if __name__ == "__main__":
    main()
