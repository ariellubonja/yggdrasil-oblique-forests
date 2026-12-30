# YouTube-8M rooflines with the split loop and Equal Width, 2026-12-30 (ariel-ydf-2)

fig:roofline-versions / fig:roofline-versions-gbt (Overleaf e6168a4). Five new arms: SPO-RF depth 20 and SPO-GBT depth 6 (30 trees, exponent 1, max 1000)
with AVX-512 256-bin Vec. Random, vectorized Equal Width, and Dynamic (RF only, threshold 1000). Same Advisor settings as the December runs.
Code: `commit.txt` + the two patches (split loop, Highway Equal Width), frame-pointer build (`run.sh`). Exact and scalar Random are the December
profiles (`../youtube8m_rf_d20_framepointer`, `../youtube8m_spo_gbt_pf_framepointer`), built from older commits. Figures: `make_figures.sh`.

| CPU s (share of training) | split search | ApplyProjection | same arm in December (old loop) |
|---|---|---|---|
| GBT Vec. Random | 3,329 (46.6 %) | 3,703 (51.9 %) | 3,757 |
| GBT Equal Width | 2,908 (42.4 %) | 3,842 (56.0 %) | not run |
| RF Vec. Random | 1,593 (48.1 %) | 1,508 (45.6 %) | 1,713 |
| RF Equal Width | 1,326 (42.8 %) | 1,562 (50.4 %) | not run |
| RF Dynamic | 871 + 228 (37.9 %) | 1,604 (55.2 %) | 1,003 + 229 |

Training block in the survey pass (s): GBT 176.6 / 170.2, RF 73.5 / 68.6 / 63.0 (Random / Equal Width / Dynamic).
