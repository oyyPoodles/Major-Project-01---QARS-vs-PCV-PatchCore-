# PatchCore baseline: implementation notes

Status: implemented and unit-tested. Pilot runs are listed in the README.
**No full-benchmark results exist yet.**

## 1. Method (established, published)
Roth et al., *Towards Total Recall in Industrial Anomaly Detection*, CVPR 2022.
The model core is Anomalib 2.9.1 `PatchcoreModel` (`src/models/patchcore.py` wraps it):

| Component | Setting |
|---|---|
| Backbone | Wide-ResNet-50-2 with the original torchvision ImageNet weights (`timm: wide_resnet50_2.tv_in1k`), frozen. A bare `wide_resnet50_2` in timm would load different, re-trained `racm_in1k` weights, so the tag is pinned. |
| Features | layer2 + layer3, 3×3 local average pooling, layer3 upsampled to the layer2 grid, concatenated: 1536-d per patch, stride 8 |
| Memory bank | greedy k-center coreset on sparse-random-projected features (Anomalib `KCenterGreedy`), ratio 0.1 |
| Patch score | Euclidean distance to the nearest memory-bank entry |
| Image score | paper's re-weighted max patch score, b = 9 neighbours |
| Anomaly map | patch scores upsampled to the input size, Gaussian blur σ = 4 |
| Normalisation | ImageNet mean/std; grayscale replicated to 3 channels |

Differences from the paper's reference code, inherited from Anomalib:
- No channel-wise adaptive average pooling of the 1536-d features to 1024-d.
- Nearest-neighbour (not bilinear) upsampling of patch scores before the blur.
- Input 256×256 **without** the 224 centre crop that the paper and Anomalib's default use
  (project decision: the crop can cut off defects near the border).

### Project deviation: candidate cap (documented, configurable)
Anomalib holds every training patch in RAM before coreset selection. That is infeasible at
high resolution (tiled `can`: about 30 M patches × 1536 × 4 B ≈ 186 GB). `PatchCore.fit`
therefore streams features. When `model.max_candidate_patches` is set, it keeps a seeded,
uniformly random, per-unit-stratified subset as coreset candidates. A *unit* is a resized
image or a tile. The 10% k-center-greedy coreset is then selected from those candidates.

- MVTec AD 1: `max_candidate_patches: null`, which is the exact paper procedure.
- MVTec AD 2: `200000` for **all three** resolution configurations, so the memory-bank
  budget (≤ 20k entries) is equal and the comparison isolates input resolution.
- `metadata.json → fit` records the total patches, candidates, per-unit quota, bank size and
  the effective ratio (bank / total patches).

## 2. Benchmark protocols (`src/experiments/patchcore_runner.py`)
| | MVTec AD 1 | MVTec AD 2 |
|---|---|---|
| Train | `train/good` | `train/good` (regular lighting only, asserted) |
| Validation | none | `validation/good`, used only for thresholds |
| Test | `test` | `test_public` only. `test_private*` are never loaded; unlabeled test samples make the run abort |
| AUPRO FPR limit | 0.30 | 0.05 |
| Breakdown | image AUROC per defect type (good + that type) | all, each lighting condition, seen (regular) vs unseen (other conditions) |

Pixel metrics are computed at the **original image resolution**. Maps from resized inputs
are bilinearly upsampled; tiled maps are stitched natively. Literature numbers (paper,
Anomalib) are usually computed at 224/256 px, so small deviations are expected.

A category with any dataset-indexing issue is refused (run `scripts/inspect_dataset.py`).

## 3. High-resolution tiling (`src/models/tiling.py`, `TileView`)
- Tile 512×512 at native resolution, overlap 25%, stride 384.
- **No padding.** Starts are `0, 384, 768, …`. If the last regular tile does not reach the
  border, one extra tile is placed flush with it. `can` (2232×1024) gives 6×3 = 18 tiles;
  `sheet_metal` (4224×1056) gives 11×3 = 33 tiles. Images smaller than a tile get one shrunken tile.
- The tile grid of every image size is written to `tiles.csv`; per-image tile count and
  inference time go to `per_image.csv`.
- Training uses exactly the same tile generator (`TileView` serves both fit and predict).
- Image score = max over tile PatchCore scores, consistent with PatchCore's max-based image score.
- Stitching modes, all computed from the same tile maps in one inference pass:
  - `max` (primary): per-pixel maximum over covering tiles; never dilutes a strong response.
    Known bias: normal pixels in overlap bands take the max of 2–4 estimates.
  - `center`: each pixel comes from the covering tile in which it lies farthest from an
    interior tile edge (image borders don't count). No averaging and no max-bias.
  - `mean`: average. Kept for comparison only; it can halve a single-tile response
    (shown in `tests/test_tiling.py`).

## 4. Resolution comparison (MVTec AD 2)
`configs/experiments/ad2_patchcore_{resize256,resize512,tile512}.yaml` share the model,
seed, candidate budget, test data and evaluation protocol. Only the input view differs.
Direct resizes do **not** preserve aspect ratio (can 2.18:1, sheet_metal 4:1).
`scripts/compare_resolutions.py` collects the measured metrics, including AUPRO@0.05
per GT-region size stratum (small < 32², medium < 128², large; pixels at original
resolution), timing and memory.

## 5. Metrics (`src/evaluation/metrics.py`)
- Image AUROC: scikit-learn.
- Pixel AUROC and AUPRO are streamed with 32768 equal-width score bins between the global
  map min and max, because full-resolution AD 2 maps are too large to sort in RAM. AUPRO
  follows the MVTec definition: 8-connected GT regions, FPR over all GT-normal pixels,
  trapezoid up to the limit with linear interpolation, divided by the limit. Tests check the
  binned values against scikit-learn and against a brute-force exact AUPRO.
- Confusion matrices, always named:
  - `val_mean_plus_3std`: mean + 3σ of **normal validation** scores (image scores, and for
    pixels all validation pixels). Deployable. AD 2 only.
  - `oracle_f1_test`: F1-optimal on **test labels**. Optimistic and not deployable;
    reported for reference only. This is the only threshold available for AD 1, which has no validation split.

## 6. Outputs
`results/patchcore/<experiment>/<benchmark>/<category>/`
- `metrics.json`: image/pixel metrics per group and map mode, thresholds, confusion matrices
- `metadata.json`: resolved config, protocol, seed, device, environment (package versions,
  CUDA, CPU), fit report, timings, peak RSS, CUDA peak memory
- `config_resolved.yaml`, `per_image.csv`, `validation_scores.csv` (AD 2), `tiles.csv` (tiled)
- `figures/`: score histogram; example grids (image + GT contour, anomaly map, overlay,
  TP/FP/FN at the named pixel threshold)

`results/patchcore/<experiment>/summary.csv` is rebuilt after each run.
Memory banks go to `checkpoints/patchcore/<experiment>/<benchmark>/<category>.pt`.

## 7. Known limitations
- AD 1 has no normal validation split, so there is no deployable threshold yet; only the
  oracle threshold is reported. A held-out part of `train/good` would need a decision.
- AD 2 per-condition groups are small (can: 12 normal + 15 anomalous; sheet_metal:
  4 normal + 15 anomalous), so per-condition image AUROC has high variance.
- The AD 2 candidate cap is a computational deviation. Its effect versus the uncapped
  method has not been measured.
- Peak RSS is the process-lifetime peak (Windows `peak_wset`, Linux `ru_maxrss`). It
  includes the Python and library baseline and is not isolated per phase.

## Phase 7 changes (Colab GPU execution)

These change execution only. The method, protocol and metrics are unchanged. Details are in
`docs/colab_guide.md`.

- **Coreset on the GPU.** `PatchCore._coreset` runs anomalib's KCenterGreedy on the model device,
  and falls back to the CPU on GPU out-of-memory. The device used is recorded as
  `fit.extra.coreset_device`.
  - GPU and CPU runs are not bitwise identical: the random start index comes from the device RNG,
    and reductions differ.
  - Therefore one experiment must not mix devices. Checkpoints store `device_type`, and reuse
    across device types is refused.
- **Precision.** TF32 is disabled by default (`runtime.allow_tf32: false`). The setting is
  recorded and is part of the config hash.
- **Config hash.** A hash covers every result-affecting setting: benchmark, seed, model, input,
  evaluation (except figures and the map cache), debug, and TF32. It is stored in
  `metadata.json`, the checkpoints and `COMPLETE.json`. Completed categories with a different
  hash block a run, so any configuration change needs a new experiment name.
- **No overwrite.**
  - `COMPLETE.json` is written last. Completed categories are skipped.
  - Partial folders are archived, never deleted.
  - Checkpoints are written atomically.
- **Debug isolation.** `--max-images` runs go to `<results>/smoke/` and `<checkpoints>/smoke/`.
- **Roots.** `QARS_RESULTS_ROOT`, `QARS_CHECKPOINT_ROOT` and `QARS_SCRATCH_ROOT` (the
  full-resolution map cache, kept off Drive) are read in addition to `QARS_DATASET_ROOT`.
- **Monitoring.** `run_status.jsonl` and `failures.jsonl` are kept per experiment, and CUDA
  memory snapshots are stored in `metadata.json`.
- **AD 2 candidate cap.** It remains `max_candidate_patches: 200000` for A/B/C. This is a
  documented deviation from the original procedure.
- **Phase 6 pilot outputs.** They lack `COMPLETE.json` and are never aggregated as benchmark
  results.
