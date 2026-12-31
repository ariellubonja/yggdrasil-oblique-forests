# Replicability notes — SPO vs XGBoost/LightGBM/CatBoost study + speedup map (Sept 2026)

Purpose: let anyone (the user, a reviewer, a future session) re-run **any single recorded
row** of the study and get **identical accuracy** and **timing within noise**, without
re-running the whole chain (~40 h). Section 6 is the spot-check recipe; the rest is what
the check depends on.

Companion files: `PROTOCOL.md` / `SPEC.md` (why each arm/setting was chosen; in
`/home/ubuntu/spo_vs_gbt/`), `replicate_check.py` (the spot-check driver),
`make_manifest.sh` (input hashes), `run_all.sh` (the full chain).

---

## 1. What a recorded row contains

Every row in the three result CSVs is self-describing:

| CSV (`/home/ubuntu/spo_vs_gbt/results/`, copied to `benchmarks/results/runtime/speedup_map_by_dataset/`) | Key columns | Reproduction handle |
|---|---|---|
| `suite_results.csv` (2295 rows = 33 datasets × folds × 15 arms) | `dataset, fold, rep, method, seed` | `cmd` column = exact harness argv (YDF arms) or the sklearn estimator `repr` (python arms); `engine_version` = git sha of the binary or library version |
| `large_results.csv` (HIGGS/SUSY/EPSILON; rep 0 = headline, rep 2 = timing repeat) | `dataset, rep, method, seed` | same |
| `speedup_map.csv` (B1/B2/B4/B5 cells) | `dataset, arm, max_depth, min_examples` | `cmd` column = exact harness argv, re-runnable verbatim |

Per-run logs (full harness stdout/stderr, or the python arm's fit log) are in
`/home/ubuntu/spo_vs_gbt/logs/runs/<dataset>_<fold>_<method>[_rep2][_seed2].log`
(2425 files). `suite_results.csv.provenance.txt` / `large_results.csv.provenance.txt`
record the CLI, host, python and library versions at the time each CSV was created.

## 2. Source state and binaries

- Repo `/home/ubuntu/yggdrasil-oblique-forests`, branch `main`, HEAD
  `576cc1dd` ("Update comment", on top of cherry-picked `bd85e57e` "v1 speedup GBT
  high-dimensional datasets"). Plus **one uncommitted patch** to
  `examples/train_oblique_forest.cc`: new flags `--min_examples` (default −1 = harness
  default: 1 for Bagging, 5 for Boosting) and `--num_candidate_attributes` (0 = ⌈√F⌉,
  −1 = all). The patch is captured in `MANIFEST/git_state.txt` (see §3) and must be
  applied before rebuilding. *Commit it before anything else drifts.*
- Three binaries in `/home/ubuntu/spo_vs_gbt/bin/`, built by `build_bins.sh`
  (icx 2025.2, `-c opt -O3 -march=native --config=skip_dead_axis_jobs`, plus per-binary
  config; since 2026-09-07 the skip is unconditional and that config is gone, so omit it
  when rebuilding from a newer tree): `default` (Highway VQSort exact + vectorized histograms), `exact_std_sort`
  (`--config=exact_std_sort`), `scalar` (`--config=disable_std_upper_bound_vectorization`).
  sha256 of each is in `MANIFEST/inputs.sha256`; `bin/<name>.gitsha` holds the source sha.
- **Two binary generations appear in `engine_version`:** `3752acb9` (pre-cherry-pick build;
  1008 suite rows, all RF-family) and `576cc1dd` (post-cherry-pick; every YDF GBT row was
  dropped and re-run with it, plus all large/speedup-map rows). The cherry-pick only
  removes dead axis-aligned jobs in GBT split search; RF accuracy is bit-identical between
  the two builds (the re-run GBT rows also reproduced their pre-fix accuracies exactly).
  To replicate everything from one build, rebuild from `576cc1dd` + the patch.
- Python arms: venv `/home/ubuntu/gbt_venv` — Python 3.12.3, xgboost 3.4.1, lightgbm
  4.7.0, catboost 1.2.10, scikit-learn 1.9.0, numpy 2.5.2, pandas 3.0.5
  (`MANIFEST/pip_freeze.txt`).

## 3. Input manifest (hashes)

`bash benchmarks/src/spaa27_experiments/make_manifest.sh [--large]` writes
`/home/ubuntu/spo_vs_gbt/MANIFEST/`:

- `inputs.sha256` — sha256 of the 3 binaries, every TabArena/TabReD source CSV +
  `meta.json` + `train_nan.csv`, every cached fold CSV + `folds.json` under
  `/home/ubuntu/spo_vs_gbt/folds/`, and the driver scripts/cells files (438 files).
- `large_inputs.sha256` — HIGGS/SUSY/EPSILON train/test CSVs (`--large`, ~28 GB,
  run only when the box is idle).
- `git_state.txt` (HEAD, status, the uncommitted diff), `pip_freeze.txt`, `machine.txt`.

Before a replication run, `sha256sum -c MANIFEST/inputs.sha256 --quiet` must pass. A
changed fold CSV means the folds were regenerated with different code and *nothing
downstream is comparable*.

## 4. Data and folds — how they were made (deterministic)

- TabArena (30 binary datasets): `benchmarks/data/tabarena_binary_csv/<name>/train.csv`,
  encoded by `benchmarks/data/tabular_suite_prep.py` (numeric as-is, bool→0/1,
  datetime→epoch s, categorical→ordinal codes over sorted uniques, label→0/1 with
  majority=0). `train_nan.csv` beside it keeps the NaNs so imputation can be per-fold.
  Multi-class labels are not trained directly (the methods are binary-only): they are
  reduced to **majority-vs-rest** — `1` iff the row's class is the most frequent class,
  else `0` (`encode_binary_label`, rule set 2026-09-21; none of the 33 study datasets
  needed it, all are two-class). YouTube-8M (multi-label) applies the same rule at
  download time: `class=1` iff entity 0, the most frequent label, is present.
- TabReD (ecom-offers, homecredit-default, homesite-insurance): 40k-row HF mirror (cut by the mirror, not by us),
  which is a **chronological prefix** ⇒ one chronological 80/20 holdout
  (`--chrono-holdout`), first 80 % of rows in file order = train.
- Folds: `StratifiedKFold(n_splits=5, shuffle=True, random_state=0)` on the file
  row order; each fold's NaNs imputed with the **train-fold** column mean from
  `train_nan.csv` (`run_suite.make_folds`). The exact row indices per fold are stored in
  `folds/<dataset>/folds.json`; the materialized `fold{k}_{train,test}.csv` files are
  what every arm actually read (same bytes for YDF and python arms) and are hashed.
- Huge: HIGGS 10.5M/500k (`benchmarks/data/HIGGS_{train_10500k,test_500k}.csv`), SUSY
  4.5M/500k, EPSILON 400k train (`epsilon_normalized_train.csv`) / official 100k test
  (`/home/ubuntu/spo_vs_gbt/data/epsilon_test_100k.csv`, HF `jxie/epsilon-normalized`).
  HIGGS is only ever used at full size (CLAUDE.md rule).
- Speedup map trunk cells: `--input_mode trunk --rows=1000000 --cols=C`, generated
  in-process by the harness from the seed (no file).

## 5. What "identical" and "close" mean

Measured on the rep-0 vs rep-2 pairs of the huge tier (22 pairs, all 11 headline arms):

- **Accuracy: bit-identical** (test_acc, test_auc, test_logloss) for every pair, YDF
  *and* xgboost/lightgbm/catboost. YDF is deterministic at a fixed `--seed` and
  `--num_threads` (RF trees are seeded per tree; GBT split search is deterministic at a
  fixed thread count). The python libraries are deterministic at a fixed
  `random_state`/`random_seed` and `n_jobs`/`thread_count` = 48 on identical versions.
  ⇒ the spot check uses `--acc-tol 0`.
- **Timing:** YDF arms ≤ 2.4 % relative (median 0.2 %); xgboost/catboost ≤ 3.6 %;
  lightgbm up to 13 % on a 20 s run (its 48-thread scaling on HIGGS is noisy).
  ⇒ default `--time-tol 0.15`; runs under 2 s are not time-checked.
- Preconditions for the timing bound: the box is otherwise idle (no `run_all.sh` lock,
  no other training binary; `replicate_check.py` refuses to start if the lock is held),
  48 threads, SMT off, **turbo on** (`intel_pstate/no_turbo` = 0: the study's `logs/turbostat.log`
  shows a 3200 MHz median busy clock vs 2400 MHz base. Rechecked 2026-12-10: turbo on reproduces
  `train_s` within 0-3.6 % on 7/7 cells, turbo off is 1.43x slower), same instance type
  (m7i.metal-24xl, Xeon 8488C, 48 cores, 377 GB). A
  different core count changes YDF RF times roughly ∝ cores and changes nothing in
  accuracy for RF; for GBT and python arms a different thread count may change
  accuracy in the last digits.

**Validation performed 2026-09-05** (`results/replication/replication_20260905T153531Z.csv`,
run with `--allow-concurrent` while the chain was still training): 6 diabetes rows
(spo_rf_dyn_vec, spo_rf_exact_stdsort, xgboost, lightgbm, catboost, lightgbm_rf) all
reproduced test_acc / test_auc / test_logloss **exactly**. Timings were meaningless in that
run (xgboost 0.14 s → 72 s, lightgbm_rf 2 s → 728 s: OpenMP oversubscription against the
chain's 48 threads) — which is exactly why the lock guard exists; `--allow-concurrent`
proves accuracy only, never time.

**Incident, same day:** that concurrent validation run contaminated three EPSILON rep-2
timings in the chain that was still running (spo_rf_dyn_vec 50 → 91 s, aa_rf_exact 52 → 97 s,
spo_rf_exact_hwy 59.0 → 59.8 s). Those rows were dropped (backup in
`results/_tests/large_results.before_epsilon_rep2_redo.csv`) and re-run alone
(`logs/rep2_epsilon_redo.log`). Lesson, again: never run anything with `--allow-concurrent`
while a timing stage is active; even sub-second python arms spin 48 OpenMP threads.

## 6. Spot-check recipe (what the user will ask for)

```bash
cd /home/ubuntu/yggdrasil-oblique-forests/benchmarks/src/spaa27_experiments
sha256sum -c /home/ubuntu/spo_vs_gbt/MANIFEST/inputs.sha256 --quiet && echo inputs-OK

# random sample: N rows from each of suite / large / speedup, seeded
/home/ubuntu/gbt_venv/bin/python replicate_check.py --n 5 --sample-seed 0 --dry-run   # list only
/home/ubuntu/gbt_venv/bin/python replicate_check.py --n 5 --sample-seed 0             # run

# cheap sample only (skip the multi-hour library RF-mode rows)
/home/ubuntu/gbt_venv/bin/python replicate_check.py --n 8 --exclude-slow --max-train-s 600

# explicit rows: dataset,fold,method[,rep[,seed]]  (large tier: fold 0)
/home/ubuntu/gbt_venv/bin/python replicate_check.py \
    --rows "credit-g,3,spo_rf_dyn_vec" --rows "HIGGS,0,xgboost" --rows "EPSILON,0,spo_gbt_dyn_vec"
```

The script re-runs each row through the **same functions** the study used
(`run_suite.run_ydf`, `run_suite.run_python` in a spawned child with the untimed warm-up,
`run_speedup_map.run_cell`), asserts the rebuilt argv equals the recorded `cmd`, and writes
`/home/ubuntu/spo_vs_gbt/results/replication/replication_<utc>.csv` with recorded vs new
values and `PASS`/`FAIL:<fields>` per row (exit 1 on any failure). Logs go to
`logs/replication/`.

Manual equivalent for a YDF row: copy the `cmd` cell and run it; parse
`Training block took: X s` (= `train_s`) and the `test-accuracy:… test-auc:… test-logloss:…` line.
For a python row: `python -c` with the recorded estimator `repr`, fit on
`folds/<dataset>/fold<k>_train.csv`, evaluate on `fold<k>_test.csv` (label column from
`folds.json`); time only `.fit()`.

Cost guide for sampling: suite rows are seconds to minutes (largest: NATICUSdroid /
Diabetes130US ~1–3 min for YDF arms, lightgbm_rf up to ~10 min); huge rows: SPO-RF ~1.5–6
min, SPO-GBT ~1–27 min, XGBoost/LightGBM/CatBoost ≤1 min, **xgboost_rf/lightgbm_rf 40–50
min** (HIGGS/SUSY) — use `--exclude-slow` unless those are wanted.

## 7. Things that are *not* replicable as-is, and why

- `xgboost_rf` and `lightgbm_rf` on EPSILON: `OOM` rows (status recorded), not accuracy.
- Timing across boxes: only the same instance type reproduces the absolute numbers; the
  *ratios* between arms are what the paper reports.
- Suite RF rows built at `3752acb9` vs a fresh `576cc1dd` build: accuracy identical,
  timing within noise (the diff does not touch the RF path).
- The Overleaf tables/figures are regenerated by `analyze.py` from the three CSVs; a
  changed CSV changes them — never hand-edit `table_*.tex`.
- The HIGGS row prefixes under `/home/ubuntu/spo_vs_gbt/data/higgs_train_*.csv` are
  unused (user directive: full HIGGS only) and are not part of any recorded row.

## 8. Re-running a whole stage instead of a row

`rm /home/ubuntu/spo_vs_gbt/<stage>_DONE` then `tmux new-session -d -s spo_run 'bash
run_all.sh'` (or `STAGES=<stage> bash run_all.sh`). Skip-existing is keyed on
`(dataset, fold, rep, method, seed)`; delete the rows you want recomputed from the CSV
first (keep a copy under `results/_tests/`), or the stage will skip them.

## 9. Speedup-map stages added after the panel (B6, 256-bin arms, B7 depth table)

All three append to `/home/ubuntu/spo_vs_gbt/results/speedup_map.csv` (copied to
`benchmarks/results/runtime/speedup_map_by_dataset/speedup_map.csv` at the end of each stage/depth) via
`run_speedup_map.py`, keyed `(dataset, max_depth, min_examples, arm)`, status OK ⇒ skipped
on re-run. Same binaries (`bin/{default,scalar,exact_std_sort}`, sha in `bin/*.gitsha`),
48 threads, seed 1, 240 trees, `--compute_oob_performances=false`; the recorded `train_s`
is the harness "Training block took" timer, `cmd` is the exact argv. Every stage takes the
study lock (`flock` on `run_all.lock`) so no two trainings overlap.

- **B6 trunk row-column map (2026-09-07):** `run_b6.sh` → `cells_b6.json` (12 shapes ×
  {exact_stdsort, exact_hwy, dyn_vec}, depth −1, min_examples 1). Trunk cells are generated
  in-process from the seed (`--input_mode trunk --rows R --cols C`), no file. 36/36 OK, 6 h 21 m.
- **256-bin arms (2026-09-07):** `run_256.sh` → suite + large for `spo_rf_rand256_vec`,
  `spo_rf_dyn256_vec`, `spo_gbt_dyn256_vec` (`arms.py`; the `default` binary picks the
  AVX-512 256-threshold kernel). Smoke test first: `compare_models.sh` on `--model_out_dir`
  trees from the `default` vs `scalar` binaries, bit-identical (`/home/ubuntu/spo_vs_gbt/smoke256/`).
- **B7 overall depth table (started 2026-09-08 20:58 UTC):** `run_b7.sh [REP]` →
  `cells_b7_{d6,d10,d16,d24,full}.json`, depth-major. 19 entries (HIGGS 10.5M, SUSY, EPSILON,
  GiveMeSomeCredit full `train.csv`, trunk 1M×{32,512,2048}, the 12 B6 shapes) × 6 SPO-RF
  arms (exact_stdsort, exact_hwy, rand_scalar, rand_vec, dyn_scalar, dyn_vec) × depths
  {6,10,16,24,−1}, min_examples 1. Natural datasets are explicit-`csv` cells (paths/label
  cols in the cells files; HIGGS via the default rows→CSV map). REP=1 appends to
  `speedup_map.csv` reusing existing purity cells; REP>1 writes
  `results/speedup_map_rep<REP>.csv` with `--no-skip-existing`. Per-depth logs
  `logs/b7_<tag>[_rep<k>].log`, markers `b7_<tag>[_rep<k>]_DONE`. Wall ≫ train_s because
  trunk generation / CSV parse is redone per cell (depth 6: 5.3 h wall for 1.9 h training).
  Table: `make_overall_depth_table.py` → `overleaf-spaa27/table_train_time_by_depth.tex`, 17 rows
  (D8-rev2 drops trunk 15k×4096 and 15k×40k), median ± sample std over the rep files present.
- **Headline-speed rule D8-rev2 (2026-09-08):** `analyze.py` counts a dataset for runtime
  only if rows > 100,000 OR features > 100,000 (`MIN_ROWS/MIN_COLS_FOR_HEADLINE_SPEED`).

To replicate one B7 cell: take its `cmd` from `speedup_map.csv` and run it under the lock
on an idle box; expect train_s within a few % (timing repeats on this box are <1 % at
300 s, larger for sub-second cells such as GiveMeSomeCredit at depth 6).
- **B7 amendment (2026-09-09):** `spo_rf_dyn_scalar` removed from `cells_b7_{d16,d24,full}.json`
  mid-run (threshold mis-tuned for the scalar binner, see PROTOCOL.md); the depth-16 run was
  restarted with `run_b7.sh 1` (depths 6/10 and finished depth-16 cells skip via skip-existing).
- **D15 dyn_scalar re-run (2026-09-09):** `spo_rf_dyn_scalar` threshold corrected 250 → 4600
  (`arms.py _DYN64_SCALAR`; harness default now build-resolved). Old rows are in
  `results/_tests/dyn_scalar_thr250_{speedup_map,large_results,suite_results}.csv`
  (`strip_dyn_scalar_thr250.py`); `run_b7_dynscalar.sh` re-ran large, `cells_b7_dynscalar.json`
  (19 entries × 5 depths) and suite under the lock. Row `cmd` shows the threshold used.

## 10. Rebuilding the whole environment on a fresh box (done 2026-09-18)

OS/toolchain/build steps for a brand-new box are in `benchmarks/SETUP_FRESH_BOX.md`; this
section covers only the study inputs.

The box was replaced (ip-172-31-35-89 → ip-172-31-19-4, same m7i.metal-24xl type):
`/home/ubuntu/spo_vs_gbt`, `/home/ubuntu/gbt_venv`, `benchmarks/data/{tabarena,tabred}_binary_csv`,
the fold CSVs and the HIGGS/SUSY splits were gone. Everything below was regenerated and
checked against `MANIFEST/inputs.sha256` / `MANIFEST/large_inputs.sha256` (copied into the
repo under `benchmarks/results/runtime/speedup_map_by_dataset/MANIFEST/`, and back to
`/home/ubuntu/spo_vs_gbt/MANIFEST/`):

| Input | Recipe | Hash vs manifest |
|---|---|---|
| venv | `uv venv --python 3.12 /home/ubuntu/gbt_venv`; `uv pip install -r` the `pkg==ver` lines of `MANIFEST/pip_freeze.txt` (drop its header line) → pandas 3.0.5, sklearn 1.9.0, numpy 2.5.2, xgboost 3.4.1, lightgbm 4.7.0, catboost 1.2.10 | n/a |
| `bin/default` | `bazel build -c opt //examples:train_oblique_forest` (`.bazelrc`: icx, `-O3 -march=native`) at the current HEAD; `bin/default.gitsha` = `git rev-parse --short=8 HEAD` | new build (different sha by design) |
| TabArena CSVs | `python3 benchmarks/data/download_tabarena_datasets.py` (OpenML → `benchmarks/data/tabarena/<name>/data.parquet`), then for each `status: ok` entry of `benchmarks/data/tabarena_binary_manifest.json`: `tabular_suite_prep.write_dataset(out, name, df.drop(columns=[target]), df[target])` (both files restored from branch `origin/pr356-replication`) | 30/30 `train.csv` OK; `meta.json` differ (the original one-off driver added extra keys that were never committed; `run_suite` reads only `label_col` from it, and `discover_datasets` tolerates the difference) |
| TabReD 40k mirror | HF `danil-e/harbor-datasets-tabred`, file `datasets/tabred-real/<name>/environment/data/train_full.csv` → `benchmarks/data/tabred_raw_mirror/<name>_train_full.csv`; drop `id,timestamp,target`, `write_dataset(out, name, X, raw["target"])` | 3/3 `train.csv` OK; `meta.json` differ (as above) |
| `train_nan.csv` | `gbt_venv/bin/python benchmarks/src/spaa27_experiments/make_train_nan.py` | 13/13 OK |
| folds | `run_suite.make_folds(name, train_csv, label_col, 5, 0, "/home/ubuntu/spo_vs_gbt/folds", chrono=name in {ecom-offers, homecredit-default, homesite-insurance}, holdout_frac=0.2)` for every dataset of both suite dirs | 306/306 OK |
| HIGGS / SUSY train | `head -n 10500001 HIGGS_with_header.csv`, `head -n 4500001 SUSY_with_header.csv` | OK |
| HIGGS / SUSY test | header + `tail -n 500000` of `*_with_header.csv`, label column rewritten to integer tokens: `sed -E 's/^1\.0+e\+00,/1,/; s/^0\.0+e\+00,/0,/'` (the label-token bug in `benchmarks/results/accuracy/README.md`) | OK |
| EPSILON train | `benchmarks/data/epsilon_normalized_train.csv` (already present) | OK |
| EPSILON test | HF `jxie/epsilon-normalized`, parquet `refs/convert/parquet/default/test/000{0..4}.parquet`, flattened exactly like `download_epsilon.py` (`f0..f1999,label`, 100 000 rows, labels 0/1) → `/home/ubuntu/spo_vs_gbt/data/epsilon_test_100k.csv` | **differs** — the original file's recipe was never recorded; accuracy identity of the EPSILON rows is the arbiter |

Disk: the root volume is 77 GB with ~10 GB free after the above, so
`run_256_replication.sh` materialises `HIGGS_train_10500k.csv` (8 GB) and
`SUSY_train_4500k.csv` only for their rows and deletes them afterwards.

**Outcome (2026-09-18, `run_256_replication.sh`, binary `d4afd245`, box ip-172-31-19-4):** all
**468/468** recorded rows of `spo_rf_rand256_vec`, `spo_rf_dyn256_vec`, `spo_gbt_dyn256_vec`
(459 suite + 9 large) re-ran with the rebuilt argv equal to the recorded `cmd` and
**test_acc / test_auc / test_logloss bit-identical** (`--acc-tol 0`), including the three
EPSILON rows on the regenerated test CSV. Timing on this instance vs the study's: median
+0.8 %, range −5.9 … +7.0 % over the 52 rows with train_s ≥ 2 s (cross-instance offset, not
comparable — REPLICABILITY.md §7). Result CSV:
`benchmarks/results/runtime/speedup_map_by_dataset/replication/replication_avx512_256.csv`
(+ `run.log`); per-run harness logs in `/home/ubuntu/spo_vs_gbt/logs/replication/`.

## 11. Changes since the study that affect replication (audited 2026-12-10, main @ 025a72b3)

Running log of every later code change and its effect: `CHANGES_SINCE_SPAA_EVAL.md` (this directory).

Smoke A/B on the SPAA box (ip-172-31-19-4, inputs hash-checked): 98 recorded rows (Table 9 RF and GBT on
diabetes f0, credit-g f3, ecom-offers f0, HR_Analytics f0, Bioresponse f0; Table 6 HIGGS d6, trunk 1M x 512
d10, Epsilon d16; Table 7 GiveMeSomeCredit, trunk 1M x 32). The SPAA binaries (`bin/`, 6885c576) reproduce
every recorded accuracy exactly. Driver `spaa_head_check.py`, results
`/home/ubuntu/spo_vs_gbt/runs/2026-12-10_spaa_head_vs_spaa_binaries/`.

1. **5e42cd20 (2026-10-31) "Oblique conditions: explicit fma" changes models.** It switches
   `EvalCondition*` (example partition after a split, and serving) to `std::fma` but not the training
   kernel `ProjectionEvaluator::Evaluate`. On icx the two can disagree at the threshold: unmodified main
   logs "effective split of examples does not match" and trains different models (7 of the first 36
   smoke cells, test AUC moved by up to 0.004). main with only 5e42cd20 reverted is byte-identical to
   the SPAA binaries on all 98 cells, train times within ~1 %. To replicate, build main + the revert
   (`git revert --no-commit 5e42cd20`), as in `ariel_notes/results/2026-12-10_spaa_equal_width_baseline/`.
   Mac builds are unaffected (per the commit message).
2. **Harness defaults changed (9dc54c93, 2026-11-03).** `--num_projections_exponent` 0.5 -> 2,
   `--max_num_projections` 1000 -> 6000, `--projection_density_factor` 1.5 -> 2. The recorded `cmd`
   strings rely on the old defaults, so verbatim re-runs on main train different models. Pin
   `--num_projections_exponent 0.5 --max_num_projections 1000 --projection_density_factor 1.5` (the
   *_fullproj GBT rows: add only the density). Axis-aligned rows with the default
   `--num_candidate_attributes 0` take their candidate count from the exponent and cap too, so pin those
   two for `aa_rf_exact`. `spaa_head_check.pin_spaa_flags` does this.
3. **Categorical NaN handling (85a50988, 2026-12-05).** The study folds of Diabetes130US and
   HR_Analytics filled categorical NaN with the training-fold mean code. Current fold code uses the
   training-fold mode and `make_folds` refuses the old behaviour, so regenerated folds differ for those
   two datasets. Replication uses the hash-checked study folds.
4. **`arms.py` vs recorded rows.** `spo_rf_dyn256_vec` suite rows (Table 9) used
   `--dynamic_split_threshold 250`; `arms.py` now says 1000 (the Table 6 value). Python-arm rows used the
   library-default bins; `PY_HIST_BINS` defaults to 64 since 2026-09-25, so replicate them with
   `PY_HIST_BINS=default` (12/12 re-run rows matched).
5. **Harness strictness (e3279f20, 48dafb42).** Flags with no effect now abort, and NaN feature cells
   abort unless `--allow_nan_features`. The recorded `cmd`s still run (the folds are imputed).
6. **Paths.** Scripts moved `benchmarks/evaluation/spo_vs_gbt/` -> `benchmarks/src/spaa27_experiments/`
   (fd1f0727), so the script entries in `MANIFEST/inputs.sha256` fail; data and fold entries pass.

## 12. Equal Width histogram baseline (2026-12-10/11)

**tab:train-time-by-depth shows vectorized Equal Width since 2026-12-29** (Overleaf 9132730): arms `spo_rf_ew64_highway` and
`spo_rf_ew256_highway`, 252 rows appended to `speedup_map.csv`. Code, patch, boxes and checks: branch `vectorized-equal-width` @ 14f85bb65,
`benchmarks/results/runtime/equal_width_vectorization/2026-12-28_spaa_train_time_by_depth_252_cells_highway_vs_inlined_vs_vec_random/README.md`.
That build also has a split (blocked) histogram loop, which the Vec. Random and Vec. Dynamic columns do not have.
Plain Equal Width (arms `spo_rf_ew64`, `spo_rf_ew256`), no longer in the table: 2026-12-28 rerun (inlined EW lookup, `bf07d481`), 252 rows replaced in `speedup_map.csv`,
1.10x to 1.69x faster than the 2026-12-10 rows, same flags. Commit, boxes, calibration and the old rows:
`speedup_map_by_dataset/equal_width_rerun_2026-12-28/README.md`. The 612 suite rows (AUC table) still carry 2026-12-10 train times.
The text below describes the 2026-12-10 run.

Arms `spo_rf_ew64`, `spo_rf_ew256`, `spo_gbt_ew64_fullproj`, `spo_gbt_ew256_fullproj` (`arms.py` ARMS_EQUAL_WIDTH,
`--numerical_split_type 'Equal Width'`, `default` binary). Cells are derived by `run_equal_width.py` from the recorded
Random Hist. rows (same dataset, fold, depth, trees, seed, 48 threads) with the SPAA projection flags pinned (§11.2).
Binary: main 025a72b3 + revert of 5e42cd20 (§11.1), icx 2025.2.1, built on each box.
- Table 9 (tab:auc-vs-libraries-per-dataset-auc): 612 suite rows on the SPAA box (study folds), appended to
  `suite_results.csv`. GBT rows ran at 48 threads, as the recorded GBT rows.
- Table 6 (tab:train-time-by-depth): 252 rows, rep 1, appended to `speedup_map.csv`. Natural datasets on the SPAA box
  (HIGGS, SUSY, Epsilon, GiveMeSomeCredit, YouTube-8M, Jane Street) and `ariel-spaa-ew-3` (ClimSim, Shifts weather),
  trunks on `ariel-spaa-ew-{2,4..10}`, all m7i.metal-24xl, SMT off, turbo on. Each box first re-timed one recorded cell
  (`equal_width/calibration/`): -5.0 % .. +0.4 % vs recorded. Jane Street was rebuilt from the first 5 GCS shards
  (`gs://ariel_ydf_bucket/big/JANE_STREET/train/`, first 10,213,190 rows), ClimSim and Shifts from their download scripts.
  The recorded Jane Street/ClimSim/Shifts Exact d6 cells re-timed within 0.6 % on the rebuilt files (no hash exists).
- Table 7 (tab:train-time-gbt-depth6), Equal Width columns: vectorized (Highway) Equal Width with the split loop, run 2026-12-30 (Overleaf 1b8684b).
  42 rows `spo_gbt_ew{64,256}_highway_fullproj` in `speedup_map.csv`, 48 threads, 300 trees, code `0b540b48b` + revert of `5e42cd20` + the
  patches in `speedup_map_by_dataset/gbt_equal_width_2026-12-30/`. Vec. Random has the same loop since
  2026-12-31 (Overleaf 94ee52c): 42 rows replaced, `speedup_map_by_dataset/gbt_vec_random_split_loop_2026-12-30/README.md`. SPO-RF, the scaling runs and
  the threshold sweep keep the old loop (user decision).
  Before that: not run. `equal_width/probe_ew2_incl_gbt_48threads.csv`
  holds 2 GBT probe cells at 48 threads, not merged.
- Copies: `benchmarks/results/runtime/speedup_map_by_dataset/equal_width/`. Smoke A/B CSVs stay on the SPAA box under
  `/home/ubuntu/spo_vs_gbt/runs/2026-12-10_spaa_head_vs_spaa_binaries/`.

## 13. SPO-GBT projection count: the cap of 1000 was removed (audited 2026-12-18)

SPO-GBT draws P = F projections per node with **no cap**. The paper said "capped at 1000" until 2026-12-18, when the
method section and the Learners paragraph were corrected (Overleaf `ydf-vectorized-adaptive` commit `d7b585e`). The cap
of 1000 is SPO-RF only (P = ceil(sqrt(F))). It binds there on one dataset, `trunk_15000_x_1600000` (sqrt(F) = 1265, P = 1000).

For GBT a cap of 1000 would bind wherever F > 1000: Epsilon (2000), YouTube-8M (1152), Bioresponse (1776) and the
trunks with F >= 2048. What each float actually ran:

| Float | Source of the flags | P per node |
|---|---|---|
| `tab:train-time-gbt-depth6`, `tab:train-time-natural`, `tab:auc-vs-libraries-per-dataset-auc` (GBT cells) | `arms.py` ARMS_GBT_FULLPROJ: exponent 1, max 2147483647 | F, no cap. All 1539 live and 820 superseded `*_fullproj` rows record this in `cmd`, the 2026-12-16 rerun included. |
| `tab:hist-vs-exact-summary`, GBT half | `benchmarks/src/run_hve_gbt_pf.sh`: exponent 1, max 2147483647 | F, no cap |
| `fig:roofline-versions-gbt` (YouTube-8M) | `benchmarks/src/profiling/roofline/run_spaa_versions.sh` SPO_GBT: exponent 1, **max 1000** | **1000 of 1152. Cap still applied, open.** Logs: `spo_exponent=1 spo_max=1000` in `benchmarks/results/roofline/youtube8m_spo_gbt_pf_framepointer/`. The Epsilon GBT roofline (commented out in the paper) ran 1000 of 2000. |
| `fig:strong-scaling-rf-gbt`, GBT panel | `benchmarks/results/runtime/spo_gbt_strong_scaling_threads_spaa_settings_m8i_metal/sweep.sh`: exponent 0.5, max 1000 | ceil(sqrt(F)): HIGGS 6, SUSY 5, YouTube-8M 34. Rerun at P = F started 2026-12-18. Update this row when it lands. |

Why INT_MAX and not -1: `GetNumProjections` (oblique.cc) has no "unlimited" sentinel, see the comment above `_FULL_PROJ`
in `arms.py`. Replication flags for these rows: §11.2.
