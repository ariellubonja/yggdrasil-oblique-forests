# SPO-GBT roofline on YouTube-8M, depth 6, P = F (2026-12-17, ariel-ydf-2 + ariel-ydf-3)

YouTube-8M video-level train CSV (3,888,919 rows x 1152, label `class`), 30 trees, depth 6, 48 threads, P = F (exponent 1,
max 1000), frame-pointer builds, Advisor roofline with call stacks, plain `--collect=roofline` (no pausing). The May-based
binaries use the fork's single-pass CSV loader (`BRANCH_SUFFIX=-fastcsv`): May-2025 `c7811e5a`, + Highway `414be234`,
+ our PRs with parallel UpdatePredictions and the lifted job cap `7e85b90a` (all Exact); fork `3db9a005`:
`fork_scalar_rand256` (`--config=disable_std_upper_bound_vectorization`) and `fork_rand256` (AVX-512).
The fast loader leaves trees byte-identical (Epsilon RF on all 3 May branches + GBT on May-2025); data_spec stats differ
in the last digits (mean ~1e-16, stddev ~1e-10 relative) and some default proto fields are written explicitly.
Load in the Advisor FLOP pass: ~2 h 7 min before (two-pass loader, paused) -> 152 s (measured).
Survey training block (s): 1183 / 398.9 / 389.6 / 510.8 / 218.7. Figure `roofline_spo_gbt_youtube8m_advisor_functions.pdf`
shows 98.6-99.8 % of training per panel. ~8.5 box-h, ~$41 (incl. ~30 min idle on ydf-2 from a stuck waiter).
