# runs/2026-12-01_higgs_susy_youtube8m_spo_vs_aa_hao

Measurement, stored once. Screening study (user request 2026-12-01): does single SPO-GBT beat AA-GBT by rule F on the three
tall sets of the runtime study (HIGGS, SUSY, YouTube-8M)? Before this run the only SPO-vs-AA numbers on them were the 10-tree
Vertex runtime cells (`runs/vertex_p_F/pfgridfix20261101_*`, one seed). Follows the fold/queue code of
`runs/2026-11-30_beyondarena_candidates_spo_vs_aa_hao`. Index and rules: `benchmarks/results/kdd28/README.md`.

- **Data:** `benchmarks/data/prep_higgs_susy_youtube8m_folds.py` (manifest `kdd28_higgs_susy_youtube8m_manifest.json`, raw and
  fold sha256 in `.sha256`). Runs the `prep_wide_tall_candidate_folds.py` wrapper unchanged. Raw files as SETUP_FRESH_BOX.md
  makes them: UCI zips 280/279 → `<NAME>_with_header.csv`, `download_youtube8m.py` → `youtube8m/`. One shipped holdout fold
  each: HIGGS 10.5M/500k, SUSY 4.5M/500k (UCI, last 500k rows = test), YouTube-8M train/validate partitions (3,888,919/1,112,356).
  All numeric, NaN-free. Labels: majority = 0 (HIGGS signal is the majority, so label 1 = background). YouTube-8M class =
  entity 0 among the labels.
- **Profile:** SPO `kdd28_hao.distacc_single_spo`, AA `kdd28_ydf.distacc_single_aa`. Seeds 1-5 on every set
- **Settings:** trees=300, max_depth=6, split=EXACT, validation_set_ratio=0, early_stopping=NONE, threads 4. SPO: exponent 1,
  max 1000, density 1.5, BINARY. Test AUC
- **Eval suite:** `kdd28_higgs_susy_youtube8m` (new 2026-12-01). Rule F: `select_higgs_susy_youtube8m.py` (copy of the
  wide-tall selector: floor 0.005 AUC, BH q = 0.05 on the one-sided paired t, positive in every seed; one fold, so the noise
  term is seeds only). BH (a) over the 3 new rows, (b) pooled with the existing kdd28_hao rows
- **Machine:** EC2 ariel-ydf-7 (c8i.metal-96xl, i-04668dc60810fb749, SMT + turbo on). r8i.48xlarge had no capacity
- **Code:** fresh clone of origin/main 0ebe391e + the uncommitted files (manifest, prep script, eval_suites.json entry, this dir).
  `train_oblique_forest` built on the box (sha256 2cd6aad5a290, the same bytes as the BeyondArena run's binary)
- **Date:** 2026-12-01 12:22Z (HIGGS) to 21:03Z (last YouTube-8M AA). The box auto-stopped idle at 21:51Z and was restarted
  2026-12-02 only to mirror and was stopped after
- **Checks:** pipeline check before new data: BeyondArena kick, seed 1, SPO and AA, 2/2 cells equal the recorded AUC to every
  printed digit. `params.py check-eval --suite kdd28_higgs_susy_youtube8m` on all 15 + 15 rows: OK. Output gate: 0 problems for
  this run. 30/30 jobs rc = 0
- **Result (rule F, (a) and (b) agree): no set selected.** SPO > AA in 5/5 seeds on all three and BH accepts all three, but every
  effect is under the 0.005 AUC floor: HIGGS +0.0021 (AA .8197, SPO .8218), YouTube-8M +0.0009 (.9882, .9891), SUSY +0.0004
  (.8774, .8778). Full table: `derived/candidates_report.txt`
- **Notes:** AA AUC is identical across seeds on all three sets (to the 6th digit: GBT AA here draws no randomness), so the
  seed noise term is SPO's alone. Mean train_s per job (4 threads, shared box, not clean timing): HIGGS SPO 2783 / AA 1819,
  SUSY 1133 / 539, YouTube-8M 22144 / 26418. SUSY folds were built twice: the first build's meta step (`num.T.duplicated()`)
  ran 6.8 h on 5M x 18 and was killed. `prep_wide_real_candidate_folds.duplicate_columns` now gives the same count in linear time
  (0 mismatches vs pandas on 400 random frames, numpy/pandas on the Mac and the box's pinned pandas 3.0.5). The rebuild's fold
  files are byte-identical to the killed build's
- **Raw cells:** gitignored `ariel_notes/results/2026-12-01_higgs_susy_youtube8m_spo_vs_aa_hao/box/` (CSVs, logs, fold
  meta.json, `models_and_cells.tar.zst` sha256 d0e72ca6d771516f). Box copy: `~/results/2026-12-01_higgs_susy_youtube8m_spo_vs_aa_hao/`
  on ariel-ydf-7 (fold files under `data/build/`)
