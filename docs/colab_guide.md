# Running the PatchCore baseline on Google Colab (GPU)

Phase 7. The Windows CPU environment (`.venv`, `requirements.txt`) is unchanged and remains the
development and testing machine; Colab is used only for GPU execution. Notebook:
`notebooks/colab_patchcore.ipynb`.

## 1. What runs where

| Step | Machine | Script |
|---|---|---|
| Pack dataset into per-category archives (read-only) | Windows | `scripts/pack_dataset.py` |
| Upload archives to Drive | Windows (Drive for desktop / browser) | none |
| Pack code if it is not pushed | Windows | `scripts/pack_code.py` |
| Install, validate CUDA | Colab | `requirements-colab.txt`, `scripts/check_environment.py` |
| Stage dataset Drive to VM disk | Colab | `scripts/stage_dataset.py` |
| Verify staged dataset | Colab | `scripts/inspect_dataset.py` |
| Unit tests incl. CUDA test, GPU smoke test | Colab | `pytest`, `scripts/gpu_smoke_test.py` |
| Benchmark, one category per run | Colab | `scripts/run_patchcore.py` |
| Aggregate | Colab or Windows | `scripts/aggregate_results.py`, `scripts/compare_resolutions.py` |

## 2. Putting the dataset on Google Drive (once)

Colab cannot see the Windows `F:` drive, so the dataset must be uploaded once. It is *not*
re-downloaded from the MVTec website, and the local `Dataset/` folder is only read.

1. On Windows, from the project root:
   ```
   .venv\Scripts\python scripts\pack_dataset.py
   ```
   This writes `dataset_archives/` (git-ignored, outside `Dataset/`) containing:
   - one uncompressed `.tar` per category, e.g. `mvtec_ad1__bottle.tar` or `mvtec_ad2__can.tar`;
   - `root___root_docs.tar` with `license.txt` and `readme.txt`;
   - `manifest.json` with the file count, size and SHA-256 of every archive.

   The whole set is about 9.2 GB. Re-running repacks only the categories that changed. To pack in
   stages, use `--select mvtec_ad2` and then `--select mvtec_ad1`. Both runs merge into the same manifest.
2. Upload the folder to `My Drive/QARS/dataset_archives/`. Drive for desktop is recommended:
   copy the folder into the synced `My Drive`. Its uploads are resumable, which matters on a slow
   connection; at ~135 KB/s, 9.2 GB takes more than 18 hours. Upload in priority order if
   needed: `manifest.json` plus the AD 2 archives (~4.3 GB) first, then AD 1. The notebook can
   stage just a subset (`--select`).
3. Why archives and not the raw folders: Colab reads Drive through a network mount. Reading
   8,600 PNGs one by one is slow and can time out. One sequential read per category, followed by
   local extraction, is fast. The SHA-256 check also proves that the Drive copy is bit-identical
   to the local dataset.

The staged copy lives at `/content/Dataset` on the VM disk and disappears when the runtime is
recycled. Re-staging takes minutes, and categories already staged in the same VM are skipped.

**Drive space (free tier is 15 GB).**
- Archives: 9.2 GB.
- Memory-bank checkpoints: one ~1536 × 4 B row per bank entry. AD 1 at 256 px is roughly
  20k entries, about 120 MB per category, so about 2 GB for 15 categories. AD 2 is about 0.1 GB
  per bank.
- Results: small (metrics, CSVs, figures).

Check free space before the full run. Checkpoints are needed only for resuming and for reuse in
later phases.

## 3. Getting the code onto Colab

- `CODE_SOURCE = "git"` (default): clones the GitHub repository at `GIT_REF`. Commit and push
  the Phase 7 code first; the project lead does this. A private repository needs a read-only token.
- `CODE_SOURCE = "drive_zip"`: run `.venv\Scripts\python scripts\pack_code.py` on Windows. It
  zips the files git would track (no dataset, venv, results or checkpoints) and adds
  `CODE_VERSION.txt` (HEAD commit and an uncommitted-changes flag). Upload the zip to
  `My Drive/QARS/code/qars_code.zip`.

Every `metadata.json` records `git_commit`, `git_dirty` and `code_version_file`, so you can
always tell which code produced a result.

## 4. Environment (`requirements-colab.txt`)

- **torch:** Colab's preinstalled CUDA build of torch/torchvision is kept and frozen as a pip
  constraint, so no dependency can replace it with a CPU wheel. Only if it is older than 2.10
  (anomalib 2.9.1's minimum) does the notebook install `torch==2.16.0` / `torchvision==0.29.2`
  CUDA wheels (`TORCH_CUDA_INDEX`).
- **Everything else** is pinned to exactly the versions tested on the CPU machine.
- **FAISS is not used.** kNN search stays anomalib's exact torch search on the GPU.
  Approximate or reduced FAISS indices would change the scores relative to the pilot, and the
  memory banks fit in GPU memory. See the header of `requirements-colab.txt`.
- **Precision:** TF32 is disabled (`runtime.allow_tf32: false`), so Ampere-class GPUs (A100, L4)
  compute in full FP32 like a T4 or the CPU. The setting is recorded in `metadata.json` and is
  part of the config hash.
- **Validation:** `scripts/check_environment.py --require-cuda` never assumes CUDA works. It
  checks versions, executes a CUDA matmul and compares it with the CPU result, and runs a cuDNN
  conv. It writes a JSON record to `results/env/`.

## 5. Validation before any benchmark run (notebook cells 5–9)

1. `check_environment.py --require-cuda` must print `OK`.
2. `inspect_dataset.py` on the staged copy must report 0 issues and the known counts: AD 1 5,354
   images and 1,258 masks; AD 2 can + sheet_metal 1,816 images.
3. `pytest`: all tests pass, and `tests/test_patchcore.py::test_cuda_execution` must PASS rather
   than be skipped. It also checks that coreset selection ran on the GPU.
4. `gpu_smoke_test.py` runs on real images and checks:
   - CUDA availability, and the GPU model and memory;
   - PatchCore initialization on the GPU;
   - WRN-50-2 `tv_in1k` weights;
   - feature extraction (1536-d);
   - a small memory bank;
   - inference for AD 1 bottle (resize 256) and AD 2 sheet_metal (512 tiles, 25% overlap, all
     three stitch modes);
   - maps at the original image size, with finite values;
   - CPU-vs-GPU consistency on the same memory bank;
   - GPU memory and timings.

   The record goes to `results/smoke/gpu_smoke/` and is never a benchmark result. A CPU-only dry
   run of the same code path (`--allow-cpu`) passed on the development machine. The real GPU run
   has not been executed yet.

## 6. Running experiments one category at a time

Run one category per call. All AD 2 configs use `max_candidate_patches: 200000`, a documented
deviation that is equal across A/B/C. AD 1 uses none (paper-exact).

```
# AD 1: 15 categories, 256 x 256
python scripts/run_patchcore.py --experiment configs/experiments/ad1_patchcore_256.yaml --categories bottle --device cuda --reuse-checkpoint --no-progress

# AD 2: can and sheet_metal, configs A/B/C
python scripts/run_patchcore.py --experiment configs/experiments/ad2_patchcore_resize256.yaml --categories can --device cuda --reuse-checkpoint --no-progress
python scripts/run_patchcore.py --experiment configs/experiments/ad2_patchcore_resize512.yaml --categories can --device cuda --reuse-checkpoint --no-progress
python scripts/run_patchcore.py --experiment configs/experiments/ad2_patchcore_tile512.yaml   --categories can --device cuda --reuse-checkpoint --no-progress
```

The roots come from the environment, which the notebook sets: `QARS_DATASET_ROOT`,
`QARS_RESULTS_ROOT`, `QARS_CHECKPOINT_ROOT` and `QARS_SCRATCH_ROOT`. `--results-root` and
`--checkpoint-root` override them.

Suggested order:
1. AD 1 `bottle`, which is the one with a CPU pilot to compare against (see the note below).
2. The remaining AD 1 categories.
3. AD 2 A (resize256), then B (resize512), then C (tile512), each for `sheet_metal` and then
   `can`. `can` is the largest, at 2.7 GB.

**What happens on re-run, crash or disconnect.**

| Situation | Behaviour |
|---|---|
| Category has `COMPLETE.json` (written last, after all outputs) | Skipped; nothing is rewritten |
| Completed category used a different config hash | The script refuses to run. Use a new experiment name for any config change |
| Category folder exists without `COMPLETE.json` (crashed run) | Archived as `<cat>__incomplete_<timestamp>`, never deleted; the category reruns |
| `--reuse-checkpoint` and a saved memory bank exists | Fit is skipped. The config hash must match and the device type must be the same (`cuda`), so CPU and GPU banks are never mixed within one experiment |

Checkpoints are written atomically (`.partial`, then rename), so a disconnect cannot leave a
half-written memory bank.

Per experiment (`results/patchcore/<experiment>/`):
- `run_status.jsonl`: start, complete, skipped and failed events, each with GPU free/used memory.
- `failures.jsonl`: the full traceback for each failure. The run continues with the next category
  and exits non-zero.
- `summary.csv`: rebuilt after every category, from completed categories only.
- `run.log`.

Per category: `metrics.json`, `metadata.json` (with config hash, environment, GPU name, CUDA
memory snapshots, timings and precision), `per_image.csv`, `validation_scores.csv` (AD 2),
`tiles.csv` (tiled), `config_resolved.yaml`, `figures/`, `COMPLETE.json`.

`--max-images N` runs are debug runs. They are written to
`results/smoke/patchcore/<experiment>_DEBUG<N>/` and `checkpoints/smoke/`, and the aggregation
scripts never read them.

**Aggregation:**
- `scripts/aggregate_results.py` writes `results/patchcore/aggregate/`:
  - per-category AD 1 and AD 2 tables;
  - `consistency.json` (completed and missing categories, config hashes, devices and GPUs per
    experiment);
  - `aggregate.md`.

  A mean over fewer than all categories is labelled `PARTIAL`.
- `scripts/compare_resolutions.py` builds the AD 2 A/B/C comparison, from completed runs only.

**Notes on comparability.**
- The Phase 6 CPU pilots (bottle, sheet_metal resize256) are not part of the GPU benchmark.
  - Coreset selection now runs on the GPU. Its random start index comes from the device RNG, and
    cuBLAS reductions differ from the CPU, so GPU and CPU runs are not bitwise identical.
  - The bank size and metrics should be close to the pilot, but this is to be verified.
  - The coreset device is recorded in `metadata.json` (`fit.extra.coreset_device`).
- Colab may assign different GPU types across sessions. The GPU name is recorded for every
  category and listed per experiment in `consistency.json`. Timing comparisons are valid only
  within one GPU type.
