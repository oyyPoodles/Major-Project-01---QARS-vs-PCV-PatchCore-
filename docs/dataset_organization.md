# Verified dataset organization

Verified on 2026-12-23 by direct inspection of `Dataset/` (all 8,608 PNG files
fully decoded, 0 unreadable) and against the official MVTec AD 2 description
(mvtec.com; arXiv:2503.21622). Numbers below are file counts, not experimental results.
Regenerate with `python scripts/inspect_dataset.py`.

Both benchmarks share one physical root folder. Each has its own adapter and protocol:

| | MVTec AD 1 (`src/data/mvtec_ad1.py`) | MVTec AD 2 (`src/data/mvtec_ad2.py`) |
|---|---|---|
| Categories present | 15 / 15 | 2 / 8 (`can`, `sheet_metal`) |
| Detected by | `train/` + `test/` | `train/` + `test_public/` |
| Splits | train, test | train, validation, test_public, test_private, test_private_mixed |
| Filenames | `NNN.png` | `NNN_<condition>.png` |
| Masks | `ground_truth/<defect>/NNN_mask.png` | `test_public/ground_truth/bad/NNN_<condition>_mask.png` |
| Defect labels | per-defect-type folders | only `good` / `bad` |
| Acquisition conditions | none | lighting: regular, overexposed, underexposed, shift_1..3, mixed |
| Readme/license | root + per category | **none locally** (license CC BY-NC-SA 4.0 per MVTec website) |

## MVTec AD 1
- 5,354 images: train 3,629 (all normal), test 1,725 (467 normal, 1,258 anomalous).
- 1,258 masks, one per anomalous image; 0 missing, all binary {0,255}, all match image size.
- Normal test images have no mask file (all-zero ground truth by protocol).
- Grayscale (mode `L`): grid, screw, zipper. All other categories RGB.
- Resolutions 700² to 1024², constant within a category.

## MVTec AD 2 (`can`, `sheet_metal`)
- `can`: 2232×1024 RGB. train 412, validation 46, test_public 162 (72 good / 90 bad),
  test_private 321, test_private_mixed 321. Matches the paper's Table IV.
- `sheet_metal`: 4224×1056 grayscale. train 137, validation 19, test_public 114
  (24 good / 90 bad), test_private 142, test_private_mixed 142.
- Train/validation contain `regular` lighting only. test_public has each scene under six
  lighting conditions (15 anomalous scenes × 6 = 90 per category).
- **test_private / test_private_mixed have no local labels or masks**: the official
  ground truth is held on MVTec's evaluation server. The adapter marks these samples
  `label=None`, `mask_status=withheld`; they are never treated as normal and no
  local metric can be computed on them.
- Defects are very small: median mask covers ~0.015% of the image (MVTec AD 1: ~1.5%).
  This matters for input resizing in PatchCore.
- Official AD 2 primary metric (paper): segmentation AU-PRO with FPR limit 0.05.

## Implications for the experimental design (to be decided, not results)
- AD 2 test_public lighting conditions give a *real* unseen-operating-condition split
  (train on regular, test on the other five). The same scenes repeat across conditions
  (can: 12 normal + 15 anomalous scenes; sheet_metal: 4 normal + 15 anomalous), so each
  condition has few independent scenes, which limits statistical power.
- The 6 other official AD 2 categories are not available locally.
