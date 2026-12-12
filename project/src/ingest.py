"""Step 1 - ingest Fashion-MNIST (downloads into data/ if missing) and build a manifest.

One row per image: split (train_pool / test), index inside the official file, label,
class name, SHA256 of the raw 28x28 uint8 pixels (used for duplicate / leakage checks).

Usage (from the repo root): python project/src/ingest.py
"""
import csv
import hashlib
import time

from torchvision import datasets

from settings import CLASSES, DATA_DIR, MANIFEST, REPO, RESULTS, write_json

FIELDS = ["split", "index", "label", "class_name", "sha256"]


def main():
    t0 = time.time()
    rows = []
    for split, train in (("train_pool", True), ("test", False)):
        ds = datasets.FashionMNIST(root=str(DATA_DIR), train=train, download=True)
        x = ds.data.numpy()          # (N, 28, 28) uint8
        y = ds.targets.numpy()
        for i in range(len(y)):
            rows.append({"split": split, "index": i, "label": int(y[i]), "class_name": CLASSES[int(y[i])],
                         "sha256": hashlib.sha256(x[i].tobytes()).hexdigest()})
    with open(MANIFEST, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    summary = {"source": "torchvision.datasets.FashionMNIST (Zalando Research, MIT licence)",
               "rows": len(rows), "train_pool": sum(r["split"] == "train_pool" for r in rows),
               "test": sum(r["split"] == "test" for r in rows),
               "manifest": MANIFEST.relative_to(REPO).as_posix(), "seconds": round(time.time() - t0, 1)}
    write_json(RESULTS / "ingest.json", summary)
    print(summary)


if __name__ == "__main__":
    main()
