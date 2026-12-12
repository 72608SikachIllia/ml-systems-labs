"""Step 3 - split first, then clean and process (nothing from val/test leaks into training).

1. Split the 60k official training images into 55k train / 5k val with randperm(seed 42),
   the same split used in Labs 3, 6 and 7, so project numbers are comparable.
2. Leak guard: drop val/test images whose pixels are byte-identical to a train image,
   and remove exact duplicates inside train.
3. Store uint8 tensors (N, 1, 28, 28) + labels; compute mean/std on TRAIN only.

Usage (from the repo root): python project/src/preprocess.py
"""
import csv

import torch
from torchvision import datasets

from settings import CFG, DATA_DIR, MANIFEST, RESULTS, TENSORS, write_json


def main():
    with open(MANIFEST, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    sha = {"train_pool": {}, "test": {}}
    for r in rows:
        sha[r["split"]][int(r["index"])] = r["sha256"]

    tr_ds = datasets.FashionMNIST(root=str(DATA_DIR), train=True, download=False)
    te_ds = datasets.FashionMNIST(root=str(DATA_DIR), train=False, download=False)

    perm = torch.randperm(len(tr_ds.targets), generator=torch.Generator().manual_seed(CFG["seed"]))
    n_train = len(perm) - CFG["val_size"]
    idx = {"train": perm[:n_train].tolist(), "val": perm[n_train:].tolist(), "test": list(range(len(te_ds.targets)))}

    # 2. leak guard / duplicate cleaning (decided with train hashes only)
    seen, train_keep, dup_in_train = set(), [], 0
    for i in idx["train"]:
        h = sha["train_pool"][i]
        if h in seen:
            dup_in_train += 1
            continue
        seen.add(h)
        train_keep.append(i)
    val_keep = [i for i in idx["val"] if sha["train_pool"][i] not in seen]
    test_keep = [i for i in idx["test"] if sha["test"][i] not in seen]
    dropped = {"train_internal_duplicates": dup_in_train, "val_identical_to_train": len(idx["val"]) - len(val_keep),
               "test_identical_to_train": len(idx["test"]) - len(test_keep)}

    data = {}
    for name, ds, keep in (("train", tr_ds, train_keep), ("val", tr_ds, val_keep), ("test", te_ds, test_keep)):
        k = torch.tensor(keep, dtype=torch.long)
        data[f"x_{name}"] = ds.data[k].unsqueeze(1).contiguous()     # uint8 (N, 1, 28, 28)
        data[f"y_{name}"] = ds.targets[k].clone()
        data[f"idx_{name}"] = k                                     # index in the official file

    xf = data["x_train"].float() / 255
    mean, std = float(xf.mean()), float(xf.std())
    data.update(mean=mean, std=std, cfg=CFG)
    torch.save(data, TENSORS)

    summary = {"train": len(train_keep), "val": len(val_keep), "test": len(test_keep), "dropped": dropped,
               "mean": mean, "std": std, "stats_computed_on": "train only",
               "split": "randperm(60000, seed 42): first 55000 train, last 5000 val (same as Labs 3/6/7)"}
    write_json(RESULTS / "preprocess.json", summary)
    print(summary)


if __name__ == "__main__":
    main()
