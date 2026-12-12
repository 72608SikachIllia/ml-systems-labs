"""Lab 8 settings and torch-free helpers (paths, config, tables, json)."""
import json
import os
from pathlib import Path

# ---------------------------------------------------------------- paths & config
SRC = Path(__file__).resolve().parent
LAB_DIR = SRC.parent                      # ml-systems-labs/lab08
REPO = LAB_DIR.parent
DATA_DIR = REPO / "data"                  # shared, git-ignored
LAB07_CKPT = REPO / "lab07" / "checkpoints"   # models trained in Lab 7

QUICK = os.environ.get("LAB08_QUICK") == "1"  # smoke test: fewer runs / samples
RESULTS = LAB_DIR / ("results_quick" if QUICK else "results")
EXPORT = LAB_DIR / "export"               # .onnx files (git-ignored, re-creatable)
RESULTS.mkdir(exist_ok=True)
EXPORT.mkdir(exist_ok=True)

CFG = {
    "seed": 42,
    "eval_batch_size": 1000,
    "calib_size": 500,                    # task 3: random training images for calibration
    "manual_tensor": "conv2.weight",      # task 1: tensor of the Lab 7 baseline quantized by hand
    "manual_bits": [8, 4, 2],
    "onnx_opset": 17,
    "onnx_tol": 1e-4,
    "latency_runs_b1": 100,
    "latency_runs_b128": 20,
    # Lab 7 checkpoints used as "your model" and its compressed versions
    "models": {
        "baseline": "teacher",           # oversized CNN, 997k params
        "pruned": "structured_50",       # 50% of filters removed (real, dense, smaller network)
        "distilled": "student_kd",       # 106k-param student trained with KD
    },
    # deployment constraints used for the recommendation in task 5
    "targets": {
        "edge_max_bytes": 1 * 1024 ** 2,      # e.g. Raspberry Pi class CPU, small storage budget
        "mobile_acc_window": 0.015,           # within 1.5 pp of the best accuracy
        "tinyml_max_bytes": 256 * 1024,       # MCU flash budget for weights
    },
}
if QUICK:
    CFG.update(latency_runs_b1=10, latency_runs_b128=3, calib_size=100)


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


