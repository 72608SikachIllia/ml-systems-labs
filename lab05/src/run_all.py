"""Run all of Lab 5 with one command:  python lab05/src/run_all.py"""
import subprocess
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent
STEPS = [
    ("versions", "print_versions.py"),
    ("tasks 1-4: engine + gradient check", "check_grads.py"),
    ("task 5: make_moons engine vs PyTorch", "train_moons.py"),
    ("task 6: graph + eager vs compiled", "graph_compile.py"),
    ("task 6: contiguity", "contiguity.py"),
    ("report", "make_report.py"),
]

for title, script in STEPS:
    print(f"\n=== {title} ({script}) ===", flush=True)
    subprocess.run([sys.executable, str(SRC / script)], cwd=SRC, check=True)
print("\nDone. See lab05/report.md and lab05/results/")
