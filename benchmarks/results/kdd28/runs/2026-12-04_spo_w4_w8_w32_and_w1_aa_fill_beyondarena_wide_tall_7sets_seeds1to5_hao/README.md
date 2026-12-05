# runs/2026-12-04_spo_w4_w8_w32_and_w1_aa_fill_beyondarena_wide_tall_7sets_seeds1to5_hao

Measurement, stored once. Fills the empty cells of tab:accuracy-where-spo-outperforms-aa. Index and rules: `benchmarks/results/kdd28/README.md`.

- **What (user request 2026-12-04, "Launch it"):** the 7 BeyondArena / wide-and-tall rows of the table (covertype, kick, prostate,
  top_tagging, mercedes_benz_greener_manufacturing, rossmann_store_sales, loan_default) lacked SPO W = 4, 8, 32 on all 7, and SPO W = 1
  and distributed AA on covertype and rossmann. Arms, seeds 1-5:
  - `spo_w4832`: SPO W = 4, 8, 32, `kdd28_hao.distacc_spo` (classification `distacc_stamped`, regression `reg_dist`).
  - `spo_w1` (`kdd28_hao.distacc_spo`, W = 1) and `aa_w4` (`kdd28_ydf.distacc_aa`, W = 4, AA is W-invariant) on covertype, rossmann.
  - `ident_w16`: seed 1 W = 16 SPO on covertype, kick, rossmann, mercedes, loan_default, compared to the recorded r = 0 cells of
    `runs/2026-12-01_colrep_w16_r0_to_25pct_trunk34_and_new_picks_seeds1to5_hao` (binary and arm identity check).
- **Files:** `<group>/<arm>/seed<s>/<table>/results.csv`, groups `ba_cls`, `ba_reg`, `wt_prostate`, `wt_toptag`, `wt_reg`.
- **Code:** git clone at `origin/main` on the box, `bazel build -c opt` (icx) there (bazel output root in /dev/shm: root disk 99 % full).
  Launchers in `launch/` (copied from `ariel_notes/results/<this run>/`).
- **Machine:** EC2 ariel-ydf-4 (m8i.metal-96xl, $20.32/h on demand), SMT + turbo on, in-process MULTI_THREAD workers, 2 threads per
  worker. Shared-box timing, reference only.
- **Data:** kick, mercedes, prostate, top_tagging, loan_default: symlinks to the 2026-12-03 run's folds (sha256-checked there).
  covertype, rossmann: `prep_beyondarena_candidate_folds.py` on the box.
- **Pre-launch efficiency review (Opus, 2026-12-04 ~22:50Z):** prostate is the critical path. Raised its per-seed slots 48 -> 96
  (RAM budget 110 GB/seed caps it at ~8 cells). Estimate (untested): ~2.7 h, ~$55 vs ~4.5 h, ~$91. Other options (split box,
  c8i.metal: not enough RAM) save < $10 or do not fit.
- **Launch:** smoke (kick W = 4/8/32, rossmann + mercedes W = 16) rc = 0, W = 16 RMSE equal the recorded 2026-12-01 cells
  (1457.39, 9.57117). Build: `train_distributed_gbt` sha256 f171a9eec46b (same as the W = 16 cells), git 100a41f3. Full queue
  launched 2026-12-04 22:55Z. A first smoke failed (rc = 1, symlinks to `data/ba/<ds>` instead of `data/ba/folds/<ds>`), kept in
  `smoke_failed_1/` on the box.
- **20 min efficiency review (Opus, 23:10Z):** CPU 100 % busy, load ~1140 on 384 vCPU, sys ~0 %. Prostate RSS 18-23 GB per cell
  (13.5 budgeted), but CPU slots cap prostate at 7 cells per seed: worst case ~1.33 TB of 1.5 TB. Second box for prostate seeds
  4-5: +$15-27 for 0-0.6 h, skipped (gain may be zero, handoff risk). Decision: no change. Estimate (untested): done 01:25-01:55Z,
  ~$51-61. 1 h check: CPU-s/s per cell vs tree progress (do waiting workers spin?).
- **1 h efficiency review (Opus, 00:00Z Dec 5):** no prostate or top_tagging cell done yet. CPU-s/s per cell W4 3.3, W8 5.5, W32
  13.3 (box saturated, fair share by runnable threads starves W4). ~4.7M CPU-s left. Projection (fluid simulation, untested):
  done 03:55-04:20Z, $102-110 (the earlier $51-61 was too low). Critical path: prostate W4 folds 3-4. Acted on: W = 32 cells reniced
  to +5 per thread every 2 min (`launch/renice_w32.sh`, from 00:05Z), est. 10-20 min and $4-7 saved. Scheduling only: waiting
  threads sleep on a condition variable (`concurrency_channel.h`, `multi_thread.cc`), thread counts and seeds unchanged. Second box
  for prostate folds 3-4: needs killing 35 running cells, skipped.
- **3 h efficiency review (Opus, 01:55Z Dec 5):** 13 of 75 prostate, 1 of 15 top_tagging cells done. CPU per tree measured
  higher than the 1 h sim assumed (prostate 262-296 CPU-s, top_tagging 377-493). Projection (untested): done 05:30-06:20Z,
  $135-151 total. Box not underused (running cells ~390 CPU/s, RAM 544 GB free). Second box for seed 2's remainder (kill its
  driver, 14 cells from tree 0): 25-40 min sooner for +$50-55, inside the projection's uncertainty, overnight kill/setup risk.
  Decision: no change, renice kept.
- **Status: DONE 2026-12-05 05:09Z** (launched 2026-12-04 22:55Z, 6.2 h, ~$127 on demand). 50 drivers rc = 0, 254 rows, all
  rc = 0, no duplicate keys, bin_sha f171a9eec46b and git 100a41f3 on every row, profiles `kdd28_hao.distacc_spo` / `kdd28_ydf.distacc_aa`.
  Identity: 9 of 9 seed-1 W = 16 cells (covertype, kick, rossmann, mercedes, loan_default x 5 folds) equal the recorded 2026-12-01 r = 0
  cells (test AUC / RMSE). The efficiency projections were low: CPU per tree under contention was 1.3-2x the sims' inputs. Box stopped.
  Logs: `ariel_notes/results/<this run>/box/logs_and_cell_logs.tgz`.
- **Result (seeds 1-5, mean), SPO W = 4 / 8 / 32:** covertype .7587 / .7538 / .7254 (W = 1 .7665, AA .7259), kick .7702 / .7597 / .7536,
  prostate .9832 / .9813 / .9770, top_tagging .9311 / .9226 / .8984, mercedes 9.722 / 9.636 / 9.749, rossmann 1413 / 1432 / 1457
  (W = 1 1393, AA 1459), loan_default 4.338 / 4.337 / 4.325. Used by tab:naive-dist-spo-accuracy-diminishes (Overleaf 8950671).
