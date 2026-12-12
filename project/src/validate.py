"""Step 2 - schema and content validation. Exits with code 1 if a blocking check fails.

Checks the manifest (columns, splits, labels, counts, hashes) and the raw tensors
(shape 28x28, dtype uint8, value range, no constant / empty images).

Usage (from the repo root): python project/src/validate.py
"""
import csv
import re
import sys
from collections import Counter

import torch
from torchvision import datasets

from settings import CFG, CLASSES, DATA_DIR, MANIFEST, RESULTS, write_json

REQUIRED = ["split", "index", "label", "class_name", "sha256"]


def main():
    with open(MANIFEST, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        header, rows = reader.fieldnames, list(reader)
    checks = []

    def check(name, ok, detail="", severity="error"):
        checks.append({"check": name, "passed": bool(ok), "detail": str(detail), "severity": severity})

    check("columns present", set(REQUIRED) <= set(header), header)
    check("no missing values", all(r[c] != "" for r in rows for c in REQUIRED))
    check("split in {train_pool, test}", all(r["split"] in ("train_pool", "test") for r in rows))
    counts = Counter(r["split"] for r in rows)
    for split, n in CFG["expected"].items():
        if split in counts:
            check(f"{split} has {n} rows", counts[split] == n, counts[split])
    bad = [r for r in rows if not r["label"].isdigit() or not 0 <= int(r["label"]) < CFG["num_classes"]]
    check(f"label is int in [0, {CFG['num_classes'] - 1}]", not bad, f"{len(bad)} bad")
    check("class_name matches label", all(CLASSES[int(r["label"])] == r["class_name"] for r in rows if not bad))
    for split in ("train_pool", "test"):
        c = Counter(int(r["label"]) for r in rows if r["split"] == split)
        check(f"all 10 classes present in {split}", len(c) == CFG["num_classes"], dict(sorted(c.items())))
        check(f"{split} classes balanced (max/min <= 1.05)", max(c.values()) / min(c.values()) <= 1.05,
              f"ratio {max(c.values()) / min(c.values()):.3f}", severity="warning")
    check("sha256 is 64 hex chars", all(re.fullmatch(r"[0-9a-f]{64}", r["sha256"]) for r in rows))

    stats = {}
    for split, train in (("train_pool", True), ("test", False)):
        x = datasets.FashionMNIST(root=str(DATA_DIR), train=train, download=False).data
        check(f"{split} tensor shape (N, 28, 28)", tuple(x.shape[1:]) == tuple(CFG["expected"]["shape"]), tuple(x.shape))
        check(f"{split} dtype uint8", x.dtype == torch.uint8, x.dtype)
        flat = x.flatten(1).float()
        empty = int((flat.std(dim=1) == 0).sum())
        check(f"{split} no constant (blank) images", empty == 0, f"{empty} blank", severity="warning")
        stats[split] = {"min": int(x.min()), "max": int(x.max()), "mean": float(flat.mean() / 255),
                        "blank_images": empty}

    h = Counter(r["sha256"] for r in rows)
    dup_rows = sum(c for c in h.values() if c > 1)
    train_h = {r["sha256"] for r in rows if r["split"] == "train_pool"}
    cross = sum(1 for r in rows if r["split"] == "test" and r["sha256"] in train_h)
    check("no test image identical to a training image", cross == 0, f"{cross} test images",
          severity="warning")  # reported here, dropped in preprocess.py
    stats["exact_duplicate_rows"] = dup_rows
    stats["test_identical_to_train"] = cross

    passed = all(c["passed"] for c in checks if c["severity"] == "error")
    write_json(RESULTS / "validation.json", {"passed": passed, "checks": checks, "stats": stats})
    for c in checks:
        tag = "PASS" if c["passed"] else ("FAIL" if c["severity"] == "error" else "WARN")
        print(f"[{tag}] {c['check']}  {c['detail'] if not c['passed'] else ''}")
    if not passed:
        sys.exit(1)


if __name__ == "__main__":
    main()
