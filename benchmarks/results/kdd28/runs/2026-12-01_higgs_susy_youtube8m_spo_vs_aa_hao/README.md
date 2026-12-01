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
  `train_oblique_forest` built on the box
- **Status:** running
