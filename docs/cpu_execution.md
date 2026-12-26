# Local CPU execution (Windows laptop)

Execution target: Intel Core i7-1255U (2 P-cores + 8 E-cores = 10 cores / 12 threads),
16 GB RAM, NVMe SSD, Intel Iris Xe (not used: no CUDA). The Colab path
(`docs/colab_guide.md`) stays available but is not used.

## Configuration: original vs optimised kept separate

| | Original (unchanged) | Local CPU overlay |
|---|---|---|
| Method config | `configs/patchcore.yaml` + `configs/experiments/*.yaml` | **the same files** (not modified) |
| Runtime | `runtime.device: auto`, torch default threads, `coreset_impl: anomalib` | `configs/runtime/cpu_local.yaml` |
| Command | `run_patchcore.py --experiment X` | `run_patchcore.py --experiment X --runtime configs/runtime/cpu_local.yaml` |

`--runtime` overlays may only contain `runtime.*` and `evaluation.{map_cache, figures}`.
The loader refuses any `model`, `input`, `seed` or metric key, so an overlay cannot change
the coreset ratio, memory-bank size, resolution or metrics. `runtime.coreset_impl` is part of
the config hash even though both back-ends give identical results. Original and optimised
runs therefore never share an experiment folder.

## What the CPU overlay changes, and why results stay identical

1. **CPU only, no CUDA initialisation.** `device: cpu`. `run_patchcore.py` sets
   `CUDA_VISIBLE_DEVICES=""` before torch is imported. `metadata.json` records
   `runtime.cuda_initialized`, which must be `false`.
2. **Threads.** `num_threads` sets torch intra-op threads, plus `OMP_NUM_THREADS` and
   `MKL_NUM_THREADS` before import. The value comes from the profiling below. Thread count
   does not change the algorithm. Floating-point reduction order can change with the thread
   count, but on CPU the selected coreset and the metrics were identical (see the bottle
   comparison).
3. **Coreset back-end `chunked_exact`** (`src/models/coreset.py`).
   - Anomalib's k-center-greedy recomputes `features - center` for all N candidates in every
     iteration. That creates a fresh N×d temporary each time: about 260 MB for bottle, over
     21,400 iterations, so the step is memory-bandwidth bound.
   - The chunked version computes the same values blockwise, into a preallocated buffer.
   - It is the same algorithm, with the same projection and random numbers, and it selects
     **bitwise-identical indices**. Evidence: `tests/test_coreset.py`, including the
     ties/duplicates case and an RNG-stream check; the profiler's identity check on real
     features; and the full bottle run.
   - **Rejected:** the matrix-vector form ‖x‖² − 2x·c + ‖c‖². It is about 6× faster, but it
     loses precision near zero distance (cancellation), so it would select different patches.
     That would be an algorithm change and is not used.
4. **Full-resolution map cache on disk** (`evaluation.map_cache: disk`). Maps are written as
   float32 `.npy` files on the NVMe drive and deleted after the metrics are computed, instead of
   being held in RAM (up to about 0.7 GB for 1024² AD 1 categories). The values are the same.
5. **Nearest-neighbour search: unchanged, and measured.** Inference spends most of its time
   in the kNN search: on bottle at 10 threads it takes 0.64 of 0.97 s per image (profile below).
   - Anomalib already uses the exact matmul form with 1024-query chunks.
   - A micro-benchmark shows the matrix multiply itself dominates. It is 33.6 GFLOP per 1024
     queries against 21,401 bank entries, about 0.42–0.50 s at roughly 70 GFLOPS on this CPU.
   - The rest is small: bank norms take 18 ms, the elementwise passes about 20 ms, and the min
     5 ms.
   - Faster alternatives would change the computation: an approximate index (FAISS IVF/HNSW),
     bf16/fp16, or a smaller bank. None is used. The search time is recorded in
     `timing_s.test_knn_search_*`.

The coreset ratio (0.1), memory-bank size, input sizes and the AD 2 candidate cap (200,000,
the documented deviation) are **not changed**.

## Seeds and reproducibility

`set_seed` seeds Python, NumPy and torch before fitting.

Finding: anomalib's `SparseRandomProjection` draws from **NumPy's global RNG** (scikit-learn,
`random_state=None`), not only from torch. Seeding torch alone does not reproduce a coreset;
seeding both does. This was verified in `tests/test_coreset.py`. The runner already seeds both.

## Monitoring (every run)

`metadata.json` gains:
- `resources`: a psutil sampler. Per phase (fit / validation / test_inference / evaluation) it
  records wall time, peak and mean process RSS, mean and max process CPU %, mean system CPU %,
  and minimum available system RAM. It also records the OS peak working set.
- `runtime`: threads, the overlay file, environment variables, and `cuda_initialized`.
- `timing_s.test_knn_*`: nearest-neighbour search time.

`scripts/profile_cpu.py` is a stand-alone profiler. It reports CPU and RAM utilisation, peak
RAM, feature-extraction time, coreset time for both back-ends, memory-bank size, inference time
and kNN time for several thread counts. It writes to `results/profiling/`, never to benchmark
folders.

## Safety

These rules are unchanged from Phase 7:
- `COMPLETE.json` is written last, and a completed category is never overwritten.
- A folder without the marker (a crashed run, or a pre-marker pilot) is moved to
  `<cat>__archived_<timestamp>`, never deleted.
- Checkpoints are written atomically.
- Debug runs (`--max-images`) go to `results/smoke/`.
- Run one category per command, and never two large runs at once: there is 16 GB RAM, and the
  machine often has only 2–5 GB free.

## Measured results (2026-12-25)

### Profiling: AD 1 bottle

Source: `results/profiling/ad1_patchcore_256__bottle__20261225-105859/profile.{json,md}`.

| threads | embed s/unit | coreset anomalib ms/it | coreset chunked_exact ms/it | identical | inference s/img | kNN s/img |
|---|---|---|---|---|---|---|
| 4 | 0.488 | 92.6 | 56.7 | True | 1.503 | 0.826 |
| 6 | 0.364 | 71.8 | 45.1 | True | 1.253 | 0.770 |
| 8 | 0.313 | 60.5 | 36.1 | True | 1.118 | 0.721 |
| 10 | 0.244 | 58.0 | 34.5 | True | 0.973 | 0.636 |
| 12 | 0.252 | 56.5 | 33.6 | True | 0.922 | 0.575 |

- **Candidates:** 214,016 × 1536 (1,254 MB). **Memory bank:** 21,401 entries (125 MB).
- **Peak RAM:** 2,439 MB, out of 16 GB total. Minimum available system RAM during the profile
  was 2.5 GB.
- **Threads chosen: 10.** This equals the number of physical cores. 12 threads was at most 5%
  faster, which is within run-to-run noise, and 10 leaves headroom on a laptop that is in use.

### Full AD 1 bottle baseline: `cpu_local` vs the Phase 6 pilot

- New run: `results/patchcore/ad1_patchcore_256/mvtec_ad1/bottle`, config hash `5d01bfb512e41dcf`.
- Pilot, preserved: `.../bottle__archived_20261225-110807`, with its checkpoint at
  `checkpoints/.../bottle__archived_20261225-112102.pt`.
- Comparison: `results/profiling/compare_bottle_pilot_vs_cpu_local.json` (`scripts/compare_runs.py`).

| | Pilot (Phase 6, anomalib coreset) | cpu_local (chunked_exact) |
|---|---|---|
| Image AUROC | 1.000000 | 1.000000 |
| Pixel AUROC | 0.987140 | 0.987140 |
| AUPRO@0.30 | 0.947139 | 0.947139 |
| AUPRO small / medium / large | 0.750952 / 0.948250 / 0.957993 | identical |
| Memory bank | 21,401 | 21,401; tensor **bitwise equal** |
| Per-image scores (83) | | **bitwise equal** |
| Fit total | 1505 s | **767 s** |
| Feature extraction | 145 s | 63 s (*) |
| Coreset | 1359 s | **704 s** |
| Test inference | 1.068 s/img | 0.805 s/img, of which kNN 0.483 |
| Peak RSS | 2,253 MB | 2,175 MB |

Process CPU averaged 80% of all logical CPUs during fit and 81% during inference.
`cuda_initialized` was false.

(*) The feature-extraction code is unchanged and both runs used 10 threads. The 145 → 63 s
difference is therefore attributed to machine load during the pilot (the laptop was in use, with
~2 GB of RAM free at the time), not to an optimisation. The same applies to the inference-time
difference. Only the coreset speed-up (×1.93) comes from a code change.

### Projected AD 1 cost (estimate, not measured)

The coreset takes about 704 s × (n_train / 209)². Predicted fit times:

| Category | Fit |
|---|---|
| bottle | 13 min |
| cable | 15 min |
| capsule | 14 min |
| carpet | 23 min |
| grid | 20 min |
| **hazelnut** | **43 min** |
| leather | 17 min |
| metal_nut | 14 min |
| pill | 21 min |
| screw | 29 min |
| tile | 15 min |
| toothbrush | 1 min |
| transistor | 13 min |
| wood | 18 min |
| zipper | 17 min |

The total is about 4.5 h of fit plus about 23 min of inference. hazelnut is the largest
case: 2.3 GB of candidates, with an estimated ~3.5 GB peak.

## RAM watchdog (`scripts/ram_watchdog.py`)

Every local AD1 run from cable onwards was launched through this wrapper (bottle ran before it existed).
It was written during the cable run and lived in the session scratchpad. On 2026-12-26 it was copied
into `scripts/` **byte for byte** (SHA-256 `6f92f70a89e7015e71fb028a61d2b217d5e34bc022ed66e07828177d2df0f554`,
identical to the copy that monitored cable–metal_nut). Its behaviour is unchanged:

- It starts the command as a child process and samples every 2 s: available RAM, swap used,
  system CPU %, and the RSS of the child plus all its descendants. Each sample is written to the CSV.
- If available RAM stays below the floor (800 MB in all runs) for 3 consecutive samples, it terminates
  the child and exits with code 3 (`WATCHDOG_STOPPED`). The runner then archives the partial category
  folder on the next start, so a stopped run never leaves a fake result.
- Otherwise it exits with the child's exit code and prints peak RSS and elapsed time.

It only observes and stops the process it started. It never changes model, data or metric settings.

Usage (from the project root):

    .venv/Scripts/python.exe scripts/ram_watchdog.py results/logs/ad1_<cat>_resources.csv 800 -- \
        .venv/Scripts/python.exe scripts/run_patchcore.py --experiment configs/experiments/ad1_patchcore_256.yaml \
        --runtime configs/runtime/cpu_local.yaml --categories <cat> --no-progress > results/logs/ad1_<cat>.log

Pre-launch rule: at least 5 GB available RAM, no other `run_patchcore.py` process, mains power on.
