"""Assemble report.md from results/ (tables, plots, and number-driven observations).

Run after the studies:  python lab06/src/make_report.py
Read the generated report and adjust the wording of the analysis if your numbers
tell a different story.
"""
import csv
import json

from common import RESULTS, ROOT, SUMMARIES, write_text


def read(name):
    p = RESULTS / name
    return p.read_text(encoding="utf-8") if p.exists() else f"_missing: run the study that writes results/{name}_\n"


def read_csv(name):
    p = RESULTS / name
    if not p.exists():
        return []
    with open(p, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def summary(name):
    p = SUMMARIES / f"{name}.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def f(x):
    return float(x)


def section_baseline():
    s = summary("baseline")
    if not s:
        return "_missing: run `python lab06/src/run_all.py`_\n"
    rows = "\n".join(f"| {r['epoch']} | {r['train_loss']:.4f} | {r['train_acc']:.4f} | "
                     f"{r['val_loss']:.4f} | {r['val_acc']:.4f} | {r['throughput']:.0f} |"
                     for r in s["history"])
    return ("| Epoch | Train loss | Train acc | Val loss | Val acc | Samples/s |\n"
            "|---|---|---|---|---|---|\n" + rows +
            f"\n\nTest accuracy after {s['epochs_completed']} epochs: **{100 * s['test_acc']:.2f}%** "
            f"(Lab 3: 90.22%). Device: {s['device']}. MLflow run id: `{s['mlflow_run_id']}`.\n")


def obs_profile():
    rows = [r for r in read_csv("profile_breakdown.csv") if r["phase"] != "TOTAL"]
    if not rows:
        return ""
    rows.sort(key=lambda r: -f(r["share_wall"]))
    top = rows[0]
    parts = ", ".join(f"{r['phase'].replace('_', ' ')} {f(r['share_wall']):.1f}%" for r in rows)
    fwd = next(r for r in rows if r["phase"] == "forward")
    bwd = next(r for r in rows if r["phase"] == "backward")
    ratio = f(bwd["wall_s"]) / max(f(fwd["wall_s"]), 1e-9)
    text = (f"- Time split: {parts}.\n"
            f"- The largest share is **{top['phase'].replace('_', ' ')}**.\n"
            f"- Backward takes {ratio:.1f}x the forward time. Backward computes gradients with respect to both "
            f"activations and weights, so it costs about twice the forward FLOPs.\n")
    if top["phase"] == "data_loading":
        text += ("- The model is tiny (20k parameters, about 2 MFLOPs per image), so per-sample Python work in the "
                 "Dataset (PIL image -> ToTensor -> Normalize) and batch collation cost more than "
                 "the math. The pipeline is **data-bound**, so the fix is more DataLoader workers "
                 "(task 3) or pre-converting the dataset to a tensor once.\n")
    else:
        text += ("- Compute dominates, so data loading is already hidden (or cheap enough). Speed-ups "
                 "must come from the model side: larger batch, GPU, or a cheaper model.\n")
    return text


def obs_workers():
    rows = read_csv("workers_study.csv")
    if not rows:
        return ""
    best = max(rows, key=lambda r: f(r["train"]))
    r0 = rows[0]
    comp = f(r0["compute_only"])
    text = (f"- With 0 workers the loader alone delivers {f(r0['loader_only']):.0f} samples/s, while the "
            f"model can consume {comp:.0f} samples/s, so the bottleneck at 0 workers is "
            f"**{r0['bottleneck']}**.\n"
            f"- Fastest training: **num_workers={best['num_workers']}**, "
            f"{f(best['train']):.0f} samples/s ({f(best['train']) / f(r0['train']):.2f}x vs 0 workers).\n")
    after = [r for r in rows if int(r["num_workers"]) > int(best["num_workers"])]
    if after:
        text += ("- Beyond that, more workers stop helping or make it slower: training becomes "
                 "compute-bound (it hits the compute-only ceiling), and extra worker processes compete with "
                 "the training process for the same CPU cores and add start-up and inter-process "
                 "communication overhead.\n")
    return text


def obs_batch():
    rows = read_csv("batch_size_study.csv")
    if not rows:
        return ""
    first, last = rows[0], rows[-1]
    best = max(rows, key=lambda r: f(r["test_acc"]))
    drop = f(best["test_acc"]) - f(last["test_acc"])
    if drop > 0.003:
        acc_text = (f"and drops for large batches at a fixed lr=1e-3 (batch {last['batch_size']}: "
                    f"{100 * f(last['test_acc']):.2f}%): with batch 512 there are only "
                    f"{last['steps_per_epoch']} updates per epoch instead of {first['steps_per_epoch']}. "
                    "To keep accuracy, large batches need a scaled LR (linear scaling rule + warm-up) "
                    "or more epochs.")
    else:
        acc_text = ("and stays almost the same across batch sizes: within 5 epochs even batch 512 "
                    f"({last['steps_per_epoch']} updates/epoch) gets enough Adam updates on this easy task.")
    return (f"- Throughput goes from {f(first['throughput']):.0f} (batch {first['batch_size']}) to "
            f"{f(last['throughput']):.0f} samples/s (batch {last['batch_size']}). Larger batches "
            "amortise the per-step overhead (Python loop, kernel launches, optimizer step) over "
            "more samples and give larger, more efficient matrix operations.\n"
            f"- Peak memory goes from {f(first['peak_mem_mb']):.1f} to {f(last['peak_mem_mb']):.1f} MB. "
            "Activation memory scales linearly with batch size, while weights and optimizer state "
            "(about 20k parameters x 3 for Adam) stay constant. On CPU the process RSS is dominated by "
            "PyTorch and the dataset, so the growth looks small.\n"
            f"- Test accuracy after 5 epochs is best at batch **{best['batch_size']}** "
            f"({100 * f(best['test_acc']):.2f}%) {acc_text}\n")


def obs_lr():
    rows = read_csv("lr_optim_study.csv")
    if not rows:
        return ""
    best = max(rows, key=lambda r: f(r["test_acc"]))
    out = [f"- Best overall: **{best['optimizer']} + {best['scheduler']}**, test acc "
           f"{100 * f(best['test_acc']):.2f}%."]
    for opt in ("SGD+momentum", "Adam"):
        sub = [r for r in rows if r["optimizer"] == opt]
        if sub:
            b = max(sub, key=lambda r: f(r["test_acc"]))
            c = next((r for r in sub if r["scheduler"] == "Constant"), None)
            gain = f" (+{100 * (f(b['test_acc']) - f(c['test_acc'])):.2f} pp vs constant LR)" if c else ""
            out.append(f"- {opt}: best schedule is {b['scheduler']}{gain}.")
    out.append("- Adam adapts per-parameter step sizes, so it converges fast in the first epochs even "
               "with a constant LR. SGD+momentum depends more on the schedule. Decaying the LR "
               "(StepLR drop, cosine tail) gives the late-epoch gain because smaller steps let the "
               "weights settle into the minimum instead of bouncing around it. ReduceLROnPlateau "
               "only reacts after the validation metric stalls, which on a 10-epoch budget may "
               "happen late or not at all.")
    return "\n".join(out) + "\n"


def build():
    report = f"""# Lab 6: Training Pipelines and Project Proposal

Student: Illia Sikach, ID 72608

Run everything from the repo root: `python lab06/src/run_all.py` (re-running regenerates this
report). Code: `lab06/src/`, outputs: `lab06/results/`, environment: `results/versions.txt`.

Model: best Lab 3 model, the **CNN** (Conv 1→16 → Pool → Conv 16→32 → Pool → Linear 1568→10,
20,490 parameters), Fashion-MNIST, 55k/5k/10k split.

## 1. Reproducible YAML-driven pipeline

- `config.yaml` is the single config object (seed, data, model, optimizer, scheduler,
  training, checkpoint and MLflow settings). Any field can be overridden:
  `python lab06/src/train.py --set data.batch_size=256 optimizer.name=sgd`.
- **Seed:** Python, NumPy and torch (CPU+CUDA) are seeded and cuDNN is deterministic. The 55k/5k split
  uses a seeded generator, the train DataLoader has its own seeded generator, and workers are
  seeded through `worker_init_fn`. Two runs with the same config produce identical curves on CPU.
- **Checkpoints:** `last.pt` after every epoch (written atomically) and `best.pt` on the best val
  accuracy. They contain model, optimizer, scheduler, epoch, best metric, history, RNG states,
  the DataLoader generator state and the MLflow run id.
- **MLflow:** each run logs all config params, per-epoch metrics (train/val loss and acc, lr,
  epoch time, throughput, data wait time), final test accuracy and peak memory, and the
  artifacts config.yaml, best checkpoint, final weights and history.json.
  View them with `mlflow ui --backend-store-uri sqlite:///lab06/mlflow.db` (from the repo root).

Baseline run (`python lab06/src/train.py`):

{section_baseline()}
## 2. One-epoch profile (torch.profiler)

{read("profile_breakdown.md")}
![profile](results/profile_breakdown.png)

{obs_profile()}
The per-operator table is in `results/profile_top_ops.txt`, and the full trace is in `results/profile_trace.json`.

## 3. num_workers study

{read("workers_study.md")}
![workers](results/workers_study.png)

{obs_workers()}
## 4. Batch-size study (5 epochs each)

{read("batch_size_study.md")}
![batch](results/batch_size_study.png)

{obs_batch()}
## 5. LR schedules and optimizers (10-epoch budget)

{read("lr_optim_study.md")}
![lr](results/lr_optim_study.png)

{obs_lr()}
## 6. Gradient accumulation (64 x 4 vs 256)

{read("grad_accum_study.md")}
![accum](results/grad_accum_study.png)

- Each micro-batch loss is multiplied by (micro-batch size / group size) before `backward()`, so
  the summed gradient is exactly the mean gradient over the 256 samples. The last, smaller
  group of the epoch is handled the same way.
- The shuffle order does not depend on batch size, and the CNN has no BatchNorm (whose statistics would
  differ between 64 and 256). Therefore batch 64 x 4 matches batch 256 up to floating-point
  rounding, while plain batch 64 (4x more updates) behaves differently.
- Accumulation keeps peak activation memory at the batch-64 level while training like batch 256.
  The cost is lower throughput (more, smaller kernels).

## 7. Interrupt and resume

{read("resume_study.md")}
![resume](results/resume_study.png)

- Run 1 stopped after epoch 3. Run 2 is a new process that loaded `last.pt` and continued at
  epoch 4 in the same MLflow run, so the curves in MLflow are one continuous line.
- The curves continue smoothly and match the uninterrupted run, because the
  checkpoint restores not only the weights but also the momentum buffers (optimizer state), the cosine
  schedule position (scheduler state) and the data order (RNG and DataLoader generator state).
  Without the optimizer and scheduler state the LR would restart at 0.05 and momentum at zero,
  which would produce a visible jump in the loss.

## 8. Individual project proposal

See `proposal.md`.
"""
    write_text(ROOT / "report.md", report)


if __name__ == "__main__":
    build()
