# runs/2026-12-04_youtube8m_morf_patch5_vs_spo_aa_hao

Measurement, stored once. Does MORF-style patch sampling beat SPO and AA on YouTube-8M (user request 2026-12-04)? MORF =
Manifold Oblique Random Forests (Li et al., arXiv 1909.11799): projections are sums over contiguous feature patches, weights 1.
User spec: "5 features - 2 on each side of the picked column". Index and rules: `benchmarks/results/kdd28/README.md`.

- **Code:** branch `worktree-morf-patch-projections` (not merged), commits 2550b2e2 (sampler, harness flag `--patch_radius`,
  profile arm, driver axis `--single_axes MORF`) + 827244f4 (this dir). `sparse_oblique_split.patch_radius = r > 0`: one
  uniform centre c per projection, numerical features c-r..c+r in column order (clipped at the edges, so 3-5 features), weights 1.
  Projection count unchanged (P = min(F, 1000)). Model identity check vs d9c36ff1: PASS (8 arms). Fable-high verifier: no bug.
  Binary built on the box from 827244f4 (sha256 31575a24bfc2).
- **Profile:** MORF `kdd28_hao.distacc_single_morf` (= distacc_single_spo with `--patch_radius 2`, no density flag).
  Reference arms reused from `runs/2026-12-01_higgs_susy_youtube8m_spo_vs_aa_hao` (same folds, data_sha checked): SPO
  `kdd28_hao.distacc_single_spo`, AA `kdd28_ydf.distacc_single_aa`. Seeds 1-5, 300 trees, depth 6, EXACT, 4 threads, no
  validation split, no early stopping. Test AUC on the shipped validate partition.
- **Data:** YouTube-8M video-level, train 3,888,919 / test 1,112,356, F = 1152 (rgb_0..1023, then audio_0..127, label last), the
  2026-12-01 fold files (symlinked on the box). Column order checked on the box header.
- **Machine:** EC2 ariel-ydf-7 (i-04668dc60810fb749) switched from c8i.metal-96xl to r8i.16xlarge for this run (pre-launch review),
  left as r8i.16xlarge and stopped. 5 jobs in parallel, 20:35 to 06:42 UTC.
- **Checks:** pipeline check on the new binary: kick seed 1, SPO 0.764535 and AA 0.754462 = recorded cells to every digit.
  MORF kick smoke rc 0 (AUC 0.685755, not a result). Eval-suite identity on the 5 rows: OK (coverage off: HIGGS/SUSY are not
  in this run; the same STOP appears for the 2026-12-01 SPO rows checked alone). Output gate: no problem in this run's files.
  5/5 rc = 0.
- **Result (rule F, `derived/morf_rule_f.txt`): MORF loses to both.** Test AUC MORF 0.9837 (0.983628-0.983723), SPO 0.9891,
  AA 0.9882. MORF - AA -0.0045, MORF - SPO -0.0054, negative in 5/5 seeds. Training loss trailed from early on (tree 77:
  MORF 0.364, SPO 0.285, AA 0.288).
- **Notes:** mean train_s 35,788 per job (r8i.16xlarge, 5 jobs sharing it), vs SPO 22,144 on the shared c8i.metal (not clean
  timing, different box). RSS 18 GB per job. Hypothesis, untested: video-level YouTube-8M features are PCA components with no
  spatial or temporal neighbourhood, so a 5-column patch sum mixes unrelated components, and no projection can use a single
  feature. MORF on kick (mixed-scale tabular) was also far below SPO.
- **Raw cells:** gitignored `ariel_notes/results/2026-12-04_youtube8m_morf_patch5_vs_spo_aa_hao/box/` (`models_and_cells.tar.zst`
  sha256 cd95a899b39e19aa: cells, models, logs, kick check). Box copy: `~/results/2026-12-04_youtube8m_morf_patch5_vs_spo_aa_hao/`.
