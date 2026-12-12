
import os
import subprocess
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent
STEPS = ["ingest.py", "validate.py", "preprocess.py", "audit.py", "finalize.py", "train_baseline.py"]


def main():
    env = dict(os.environ)
    if "--quick" in sys.argv:
        env["PROJECT_QUICK"] = "1"
    steps = STEPS[STEPS.index(sys.argv[sys.argv.index("--from") + 1]):] if "--from" in sys.argv else STEPS
    for script in steps:
        print(f"\n=== {script} ===", flush=True)
        subprocess.run([sys.executable, str(SRC / script)], env=env, check=True)


if __name__ == "__main__":
    main()
