# runs/2026-12-03_colrep_w16_baselines_spo_w1_aa_w4_9sets_seeds1to5_hao

Measurement, stored once. Read by the W = 1 lines of the sec:column-replication-w16-r0-to-50pct floats (via `select_colrep_w16_r0_to_25pct_hao.py`). Index and rules: `benchmarks/results/kdd28/README.md`.

- **What (user request 2026-12-03):** the W = 16 column-replication floats (`where_spo_beats_aa_{cls,reg}_w16@1`, 23 cls + 3 reg
  sets) should draw SPO and AA baselines at W = 1 instead of single machine. 9 of those sets had no W = 1 SPO or distributed AA
  cells: fabert, jasmine, madeline, robert (`kdd28_wide_real_candidates`), kick, mercedes_benz_greener_manufacturing
  (`kdd28_beyondarena_candidates`), prostate, top_tagging, loan_default (`kdd28_wide_tall_candidates`). This run fills them:
  SPO W = 1 (`kdd28_hao.distacc_spo`) and AA W = 4 (`kdd28_ydf.distacc_aa`), seeds 1-5, as the 2026-12-02 trunk run.
- **Why AA at W = 4:** distributed AA does not depend on W. Classification: 550 of 550 keys identical at W = 1-32 (2026-12-02
  trunk run README). Regression (checked 2026-12-03): 150 of 150 `reg_dist` kdd28_ydf keys of
  `runs/2026-11-21_where_spo_beats_aa_cc18_reg_distributed` identical at W = 1, 4, 8, 16, 32.
- **Files:** `<group>/<arm>/seed<s>/<table>/results.csv`, group `wr_cls`, `ba_cls`, `ba_reg`, `wt_prostate`, `wt_toptag`, `wt_reg`,
  arm `spo_w1` (1:SPO, 2 threads) or `aa_w4` (4:AA, 2 threads per worker), table `distacc_stamped` (cls) or `reg_dist` (reg).
  `wr_cls/ident_w16/seed1/` = binary identity check (below).
- **Code:** git clone at `origin/main` 97699933 (clean), `bazel build -c opt` (icx) on the box: `train_distributed_gbt` sha256
  3eb13e5d7d98..., `train_oblique_forest` 472bd32b936d... (`bin/SHA256`). Launcher `launch/run.sh`, build `launch/setup_and_build.sh`.
- **Binary identity check:** the build differs from the earlier W = 16 runs' f171a9eec46b (core changes since, e.g. ceb72b34).
  Seed 1 W = 16 SPO on the 4 wide-real sets x 5 folds with the new binary: 20 of 20 test AUC equal the recorded f171a9eec46b cells.
- **Machine:** EC2 ariel-ydf-4 (m8i.metal-96xl), SMT + turbo on, in-process MULTI_THREAD workers. Shared-box timing, ballpark only.
- **Data:** wide-real folds of `runs/2026-11-22_wide_real_dataset_candidates_spo_vs_aa_screen_hao` (on ydf-4), prostate folds of the
  2026-12-01 colrep run (on ydf-4). kick, mercedes, loan_default, top_tagging folds copied from ariel-ydf-8 (the 2026-12-01 colrep
  run's builds) through a tar stream: 24 of 24 files sha256-equal at both ends. The driver's eval-suite pre-flight passed on every group.
- **Checks:** all drivers rc = 0. `params.py check-eval --suite <suite>` stops only on suite datasets this run does not cover
  (subset by design).
- **Status: DONE 2026-12-03 22:40Z** (launched 17:07-17:10Z). 330 cells (9 sets: 25 cells per arm on 5-fold sets, 5 on
  shipped-fold sets) + 20 identity cells, all rc = 0, no duplicate keys, bin_sha 3eb13e5d7d98 and git 97699933 on every row.
  Groups done: wr_cls, ba_cls, ba_reg, wt_reg 17:30Z, wt_prostate 21:08Z, wt_toptag 22:40Z. Box stopped after the copy.
  Logs: `ariel_notes/results/<this run>/box/logs_and_cell_logs.tgz`.
- **Result (mean over seeds and folds, test AUC, regression test RMSE), SPO W = 1 / single SPO / AA W = 4:** fabert .9571 / .9583 /
  .9446, jasmine .8779 / .8762 / .8671, kick .7721 / .7682 / .7536, madeline .9198 / .9223 / .9034, prostate .9835 / .9836 / .9713,
  robert .8356 / .8362 / .8246, top_tagging .9214 / .9212 / .8674, loan_default 3.983 / 3.973 / 4.345, mercedes 9.628 / 9.732 / 10.013.
- **1 h efficiency review (Opus, 18:05Z):** box 34 % idle (all 60 cells running, nothing queued), 722 GB RAM free. Projected from
  `num-trees` progress: top_tagging AA ~19:40Z, prostate AA ~21:25Z, prostate SPO ~23:10Z, top_tagging SPO ~01:20Z Dec 4. SPO W = 1
  runs 2.5-3.5x slower per tree than the 4-thread single-machine reference. Moving top_tagging SPO to an r8i.8xlarge would save
  ~$26 of ~$147 for ~1 h later finish and a mid-run setup. Decision: leave as is, stop the box at `ALL_EXIT`.
- **3 h efficiency review (Opus, 20:07Z):** all AA cells done (rc = 0). SPO W = 1 sped up as the AA cells finished: prostate
  ~64 -> ~31 s/tree, top_tagging ~89 -> ~53 s/tree (cause untested). Projected prostate ~21:00Z, top_tagging ~22:45Z. Moving
  top_tagging to a small box saves at most ~$21 for 2.5-6 h delay (restart from tree 0). Decision: leave as is.
