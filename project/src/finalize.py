"""Step 5 - fingerprint the processed data and write the data card (data_card.md + .json).

Usage (from the repo root): python project/src/finalize.py
"""
import hashlib

from settings import CFG, CLASSES, MANIFEST, PROJ, QUICK, REPO, RESULTS, TENSORS, read_json, write_json


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    pre = read_json(RESULTS / "preprocess.json")
    val = read_json(RESULTS / "validation.json")
    aud = read_json(RESULTS / "audit.json")
    fp = {MANIFEST.relative_to(REPO).as_posix(): sha256(MANIFEST),
          TENSORS.relative_to(REPO).as_posix(): sha256(TENSORS)}
    card = {"dataset": "Fashion-MNIST", "source": "torchvision.datasets.FashionMNIST; Zalando Research "
            "(Xiao, Rasul & Vollgraf, 2017, arXiv:1708.07747)", "licence": "MIT",
            "pipeline": ["ingest.py", "validate.py", "preprocess.py", "audit.py", "finalize.py"],
            "counts": {k: pre[k] for k in ("train", "val", "test")}, "dropped": pre["dropped"],
            "mean": pre["mean"], "std": pre["std"], "validation_passed": val["passed"],
            "audit_passed": aud["passed"], "knn_label_suspects": aud["knn_label_suspects"]["n"],
            "seed": CFG["seed"], "fingerprints_sha256": fp}
    write_json(RESULTS / "data_card.json", card)

    per_class = aud["class_counts"]
    class_rows = "\n".join(f"| {i} | {c} | {per_class['train'].get(c, 0):,} | {per_class['val'].get(c, 0):,} | "
                           f"{per_class['test'].get(c, 0):,} |" for i, c in enumerate(CLASSES))
    sus = aud["knn_label_suspects"]
    top_sus = ", ".join(f"{k} ({v})" for k, v in list(sus["per_class"].items())[:4]) or "none"
    md = f"""# Data card: Fashion-MNIST (project dataset)
{"> QUICK smoke-test numbers." if QUICK else ""}
## Overview
| Field | Value |
|---|---|
| Name | Fashion-MNIST |
| Source | Zalando Research: Xiao, Rasul & Vollgraf (2017), *Fashion-MNIST: a Novel Image Dataset for Benchmarking Machine Learning Algorithms*, arXiv:1708.07747. Loaded with `torchvision.datasets.FashionMNIST` |
| Licence | MIT |
| Size | 70,000 images (60,000 official train + 10,000 official test), about 30 MB, 28×28 grey-scale uint8 |
| Classes | 10, balanced (6,000 train + 1,000 test per class) |
| Task | single-label image classification |

## Splits used (after cleaning)
- Train {pre['train']:,} / validation {pre['val']:,} / test {pre['test']:,}.
- Split: `randperm(60000, seed 42)`, with the first 55,000 for train and the last 5,000 for validation, the same split as Labs 3, 6 and 7.
  The official test set is used only for the final evaluation.
- Cleaning (decided with train data only): {pre['dropped']['train_internal_duplicates']} exact duplicates removed inside train,
  {pre['dropped']['val_identical_to_train']} val and {pre['dropped']['test_identical_to_train']} test images dropped because their
  pixels are identical to a train image (leak guard).
- Normalisation: mean {pre['mean']:.4f}, std {pre['std']:.4f}, computed on the train split only.

| id | class | train | val | test |
|---|---|---|---|---|
{class_rows}

## Quality checks
- Schema and content validation: **{"passed" if val["passed"] else "FAILED"}** (`results/validation.json`).
- Audit: cross-split identical images after cleaning: {aud['identical_images_across_splits_after_cleaning']};
  identical pixels with conflicting labels: {aud['identical_pixels_with_conflicting_labels']}.
- Possible label noise: {sus['n']} train images ({100 * sus['share_of_train']:.2f}%) have a label that disagrees with all 5 nearest
  neighbours (raw pixels). Most frequent: {top_sus}. These are kept and listed for manual review (`results/label_suspects.png`).

## Known biases and limitations
- **Catalogue images, not real photos:** products from Zalando's catalogue, centred on a clean background at a fixed
  scale, converted to 28×28 grey-scale. Real kiosk or phone photos differ in lighting, background, pose, scale and colour,
  so a large **domain shift** is expected. The Lab 11 corruption tests estimate this sensitivity.
- **Fashion coverage:** a single European online retailer, so mostly Western fashion. Garment types, cultural clothing and
  styles from other markets are missing or under-represented.
- **Ambiguous classes:** T-shirt/top, Pullover, Coat and Shirt look alike at 28×28. Some images are ambiguous even to humans,
  which caps achievable accuracy and makes **Shirt** the hardest class.
- **Balanced by construction:** the class balance does not reflect real return or sales frequencies. Deployed priors will differ.
- No people or personal data are included, so there are no privacy concerns about individuals.

## Reproducibility
Re-create with `python project/src/run_all.py` (downloads the data if missing). Fingerprints (SHA256):

| File | SHA256 |
|---|---|
""" + "\n".join(f"| `{k}` | `{v}` |" for k, v in fp.items()) + "\n"
    (PROJ / "data_card.md").write_text(md, encoding="utf-8")
    print("wrote project/data_card.md")


if __name__ == "__main__":
    main()
