"""Shared helpers for the Lab 6 study scripts (tasks 2-7)."""
import json
import subprocess
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent
LAB_DIR = SRC.parent                 # ml-systems-labs/lab06
ROOT = LAB_DIR                       # report.md and results/ live here
RESULTS = LAB_DIR / "results"
SUMMARIES = RESULTS / "summaries"

sys.path.insert(0, str(SRC))
RESULTS.mkdir(exist_ok=True)
SUMMARIES.mkdir(exist_ok=True)


def run_train(run_name, overrides=(), reuse=False):
    """Run train.py in a fresh subprocess (clean peak-memory numbers, no state leaks)
    and return its JSON summary. With reuse=True an existing summary is loaded instead."""
    summary_path = SUMMARIES / f"{run_name}.json"
    if reuse and summary_path.exists():
        print(f"[reuse] {run_name}")
        return json.loads(summary_path.read_text(encoding="utf-8"))
    rel = summary_path.relative_to(LAB_DIR).as_posix()  # resolved against lab06/ by load_config
    cmd = [sys.executable, str(SRC / "train.py"),
           "--set", f"run_name={run_name}", f"summary_path={rel}", *overrides]
    print("\n$ python lab06/src/train.py " + " ".join(cmd[3:]))
    subprocess.run(cmd, check=True)
    return json.loads(summary_path.read_text(encoding="utf-8"))


def reuse_flag():
    return "--reuse" in sys.argv


def md_table(rows, columns, headers=None):
    """rows: list of dicts; columns: list of (key, format) tuples."""
    headers = headers or [k for k, _ in columns]
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    for r in rows:
        cells = []
        for key, fmt in columns:
            v = r.get(key)
            cells.append("-" if v is None else (fmt.format(v) if fmt else str(v)))
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out) + "\n"


def write_csv(rows, columns, path):
    import csv
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(columns)
        for r in rows:
            w.writerow([r.get(c) for c in columns])


def write_text(path, text):
    Path(path).write_text(text, encoding="utf-8")
    print(f"wrote {Path(path).relative_to(LAB_DIR.parent).as_posix()}")
