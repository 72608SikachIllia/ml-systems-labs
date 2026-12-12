# Data card: Fashion-MNIST (project dataset)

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
- Train 55,000 / validation 5,000 / test 10,000.
- Split: `randperm(60000, seed 42)`, with the first 55,000 for train and the last 5,000 for validation, the same split as Labs 3, 6 and 7.
  The official test set is used only for the final evaluation.
- Cleaning (decided with train data only): 0 exact duplicates removed inside train,
  0 val and 0 test images dropped because their
  pixels are identical to a train image (leak guard).
- Normalisation: mean 0.2856, std 0.3527, computed on the train split only.

| id | class | train | val | test |
|---|---|---|---|---|
| 0 | T-shirt/top | 5,452 | 548 | 1,000 |
| 1 | Trouser | 5,490 | 510 | 1,000 |
| 2 | Pullover | 5,473 | 527 | 1,000 |
| 3 | Dress | 5,524 | 476 | 1,000 |
| 4 | Coat | 5,490 | 510 | 1,000 |
| 5 | Sandal | 5,491 | 509 | 1,000 |
| 6 | Shirt | 5,510 | 490 | 1,000 |
| 7 | Sneaker | 5,555 | 445 | 1,000 |
| 8 | Bag | 5,508 | 492 | 1,000 |
| 9 | Ankle boot | 5,507 | 493 | 1,000 |

## Quality checks
- Schema and content validation: **passed** (`results/validation.json`).
- Audit: cross-split identical images after cleaning: {'val_in_train': 0, 'test_in_train': 0};
  identical pixels with conflicting labels: 0.
- Possible label noise: 2364 train images (4.30%) have a label that disagrees with all 5 nearest
  neighbours (raw pixels). Most frequent: Shirt (607), Coat (366), Pullover (354), Sandal (320). These are kept and listed for manual review (`results/label_suspects.png`).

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
| `data/project/manifest.csv` | `e52a8507e811702bc1d603f18a5a2d6c4072ba8559fee907035bbdddc7968788` |
| `data/project/fmnist_processed.pt` | `c32949d46853b1438b96efc4f109ee96ad6de41e3165fd2230b72b270a938d49` |
