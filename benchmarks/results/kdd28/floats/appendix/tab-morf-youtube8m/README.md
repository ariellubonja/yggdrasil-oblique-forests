# tab:morf-youtube8m

Results behind the KDD28 float below. Rebuild the body with the generator command. Index and rules:
`benchmarks/results/kdd28/README.md`.

- **Labels:** `tab:morf-youtube8m`
  - `tab:morf-youtube8m`: "Test AUC of MORF-GBT on YouTube-8M vs.\ our SPO-GBT and AA-GBT."
- **Status:** current (appendix, section "Testing MORF on Youtube-8m"). Added 2026-12-05
- **Runs:** MORF `runs/2026-12-04_youtube8m_morf_patch5_vs_spo_aa_hao/`, SPO and AA `runs/2026-12-01_higgs_susy_youtube8m_spo_vs_aa_hao/`
  (same fold files, data_sha checked). Run facts: their READMEs
- **Profile:** MORF `kdd28_hao.distacc_single_morf`, SPO `kdd28_hao.distacc_single_spo`, AA `kdd28_ydf.distacc_single_aa`
- **Settings:** single machine, 300 trees, depth 6, EXACT, no validation, early stopping off, 4 threads, seeds 1-5. SPO and MORF:
  P = min(F, 1000) = 1000 projections per node. MORF: each projection = the column picked plus 2 neighbours on each side (5
  consecutive columns, fewer at the edges), all weights 1. Cell = mean test AUC over seeds, subscript = sample std over seeds
- **Eval suite:** `kdd28_higgs_susy_youtube8m` (YouTube-8M only, coverage off)
- **Machine:** EC2 ariel-ydf-7: MORF on r8i.16xlarge, SPO and AA on c8i.metal-96xl
- **Date:** MORF 2026-12-04/05, SPO and AA 2026-12-01
- **Code:** MORF needs `--patch_radius`, only on branch `worktree-morf-patch-projections` (2550b2e2, not merged into main).
  SPO and AA binaries: the 2026-12-01 run README
- **Generator:** run from the repo root, writes into the paper dir (no `--out` flag)

```
python3 benchmarks/src/distributed_spo_gbt/paper/tables/make_morf_youtube8m_table.py
```
- **Inputs:** `inputs.txt`
- **Raw cells:** MORF `ariel_notes/results/2026-12-04_youtube8m_morf_patch5_vs_spo_aa_hao/box/` (gitignored), SPO and AA: the
  2026-12-01 run README
