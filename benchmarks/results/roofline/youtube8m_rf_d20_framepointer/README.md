# SPO-RF roofline on YouTube-8M, depth 20 (2026-12-16, ariel-ydf-2 + ariel-ydf-3)

YouTube-8M video-level train CSV (3,888,919 rows x 1152 features, label `class`, 56.3 GB, md5 `2508532e...` on both boxes),
48 trees, depth 20, 48 threads, P = ceil(sqrt F), frame-pointer builds (`FRAMEPTR=1 STACKGROWER=1`), Advisor roofline with
call stacks. Arms: May-2025 `a76bb316`, + Highway `41250e0a`, + our PRs `3b0289e3` (all Exact), fork `197f664a`:
`fork_scalar_rand256` (`--config=disable_std_upper_bound_vectorization`), `fork_rand256` (AVX-512), `fork_dyn256`
(AVX-512, threshold 1000). Survey training block (s): 236.8 / 112.8 / 92.4 / 135.1 / 75.7 / 65.0.

May-based cells: `TC_RESUME_AUTO=1 TC_ROWS=3888919` (survey, 4-min paused probe on a project copy to time this box's
paused CSV load, then `--resume-after` ~80 % into load pass 2: 4813 / 4771 / 4717 s). Resume verified before training
in every log. The probe's `timeout` left the instrumented app orphaned; a guard killed orphans, and a stray from an
earlier no-stacks probe ran on one core during the may2025 and may2025_hwy surveys (~2 % survey-time inflation,
hypothesis). Figure `roofline_rf_youtube8m_d20_advisor_functions.pdf` is `fig:roofline-versions-youtube` in the SPAA
paper (Overleaf a18b3cd); 93.5-97.4 % of training shown per panel.
