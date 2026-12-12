"""Lab 7 settings and torch-free helpers (paths, config, tables, json, energy model)."""
import json
import os
from pathlib import Path

# ---------------------------------------------------------------- paths & config
SRC = Path(__file__).resolve().parent
LAB_DIR = SRC.parent                      # ml-systems-labs/lab07
REPO = LAB_DIR.parent
DATA_DIR = REPO / "data"                  # shared, git-ignored (same as Lab 3 / Lab 6)

QUICK = os.environ.get("LAB07_QUICK") == "1"   # smoke test: tiny subset, 1 epoch
RESULTS = LAB_DIR / ("results_quick" if QUICK else "results")
CKPT = LAB_DIR / ("checkpoints_quick" if QUICK else "checkpoints")
RESULTS.mkdir(exist_ok=True)
CKPT.mkdir(exist_ok=True)

CFG = {
    "seed": 42,
    "batch_size": 128,
    "eval_batch_size": 1000,
    "lr": 1e-3,                       # Adam, teacher and students
    "teacher_epochs": 8,
    "student_epochs": 10,
    "finetune_epochs": 3,             # task 2: fine-tune with mask fixed
    "finetune_lr": 5e-4,
    "sparsities": [0.0, 0.25, 0.5, 0.75, 0.9, 0.95],
    "filter_fracs": [0.0, 0.10, 0.25, 0.50],   # 0.0 = reference (fine-tuned, nothing removed)
    "T": 4.0,
    "alpha": 0.5,
    "kl_direction": "teacher||student",  # Hinton et al.; see report for the manual's notation
    "latency_runs_b1": 100,
    "latency_runs_b128": 20,
}
if QUICK:
    CFG.update(teacher_epochs=1, student_epochs=1, finetune_epochs=1,
               latency_runs_b1=10, latency_runs_b128=3)


# Energy proxy (Horowitz, ISSCC 2014, 45 nm): fp32 mult 3.7 pJ + add 0.9 pJ, DRAM 32-bit read 640 pJ
E_MAC_PJ, E_DRAM_WORD_PJ = 4.6, 640.0


def energy_uj(macs, words_read):
    """Estimated energy per image (microjoules) = compute + reading weights from DRAM once."""
    return (macs * E_MAC_PJ + words_read * E_DRAM_WORD_PJ) / 1e6


# ---------------------------------------------------------------- io helpers
def write_json(name, obj):
    p = RESULTS / name
    p.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    print(f"wrote {p.relative_to(REPO).as_posix()}")


def read_json(name):
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def write_text(name, text):
    p = RESULTS / name if not str(name).endswith("report.md") else Path(name)
    p.write_text(text, encoding="utf-8")
    print(f"wrote {p.relative_to(REPO).as_posix()}")


def md_table(rows, columns, headers=None):
    headers = headers or [k for k, _ in columns]
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    for r in rows:
        cells = []
        for key, fmt in columns:
            v = r.get(key)
            cells.append("-" if v is None else (fmt.format(v) if fmt else str(v)))
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out) + "\n"


def fmt_bytes(n):
    return f"{n / 1024:.1f} KB" if n < 1024 ** 2 else f"{n / 1024 ** 2:.2f} MB"


