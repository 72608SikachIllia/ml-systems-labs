"""Lab 9 settings and torch-free helpers (paths, protocol constants, tables, json, statistics)."""
import json
import os
from pathlib import Path

import numpy as np

SRC = Path(__file__).resolve().parent
LAB_DIR = SRC.parent                      # ml-systems-labs/lab09
REPO = LAB_DIR.parent
DATA_DIR = REPO / "data"                  # shared, git-ignored

QUICK = os.environ.get("LAB09_QUICK") == "1"
RESULTS = LAB_DIR / ("results_quick" if QUICK else "results")
CKPT = LAB_DIR / ("checkpoints_quick" if QUICK else "checkpoints")
EXPORT = LAB_DIR / "export"
for d in (RESULTS, CKPT, EXPORT):
    d.mkdir(exist_ok=True)

# ---------------------------------------------------------------- benchmark protocol (task 1)
CFG = {
    "seed": 42,
    "warmup": 10,                         # untimed iterations before every measurement
    "reps": 100,                          # timed iterations per measurement
    "trials": 5,                          # independent repetitions of a measurement (run-to-run variation)
    "cold_processes": 5,                  # fresh Python processes for the cold-start test
    "batch_sizes": [1, 2, 4, 8, 16, 32, 64, 128],
    "thread_counts": [1, 2, 4, 8, "max"],
    "thread_batch": 64,                   # batch used for the thread-scaling throughput
    "matmul_sizes": [128, 256, 512, 1024, 2048],
    "matmul_reps": {128: 100, 256: 100, 512: 50, 1024: 20, 2048: 10},
    "add_sizes": [2 ** 14, 2 ** 16, 2 ** 18, 2 ** 20, 2 ** 22, 2 ** 24, 2 ** 25],
    "add_reps": 50,
    "train_epochs": 5,                    # Lab 3 recipe: Adam lr 1e-3, batch 128, 5 epochs
    "lr": 1e-3,
    "batch_size": 128,
    "inference_energy_seconds": 60,       # run single-image inference at least this long for CodeCarbon
    "country_iso_code": "POL",            # grid carbon intensity used by CodeCarbon (offline mode)
    "max_idle_cpu_percent": 15,           # pre-run check: background CPU load must be below this
}
# Published peak of YOUR CPU (task 5). Fill these from the manufacturer's spec sheet
# (e.g. ark.intel.com / amd.com): FP32 GFLOP/s and memory bandwidth in GB/s.
# If left as None, an estimate is used and clearly labelled as such in the report.
PEAK = {"cpu_name": None, "fp32_gflops": None, "mem_bandwidth_gbs": None, "source": None}

if QUICK:
    CFG.update(reps=20, trials=2, cold_processes=2, train_epochs=1, inference_energy_seconds=10,
               matmul_reps={128: 10, 256: 10, 512: 5, 1024: 3, 2048: 2}, add_reps=10)


# ---------------------------------------------------------------- helpers
def summarize(ms):
    a = np.asarray(ms, dtype=float)
    return {"n": int(a.size), "mean": float(a.mean()), "std": float(a.std(ddof=1)) if a.size > 1 else 0.0,
            "min": float(a.min()), "p50": float(np.percentile(a, 50)), "p95": float(np.percentile(a, 95)),
            "p99": float(np.percentile(a, 99)), "max": float(a.max())}


def write_json(name, obj):
    p = RESULTS / name
    p.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")
    print(f"wrote {p.relative_to(REPO).as_posix()}")


def read_json(name):
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def write_text(path, text):
    p = Path(path) if str(path).endswith(".md") and Path(path).is_absolute() else RESULTS / path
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
