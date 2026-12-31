# HPDC paper todo

As of 2026-12-30. Vectorized adaptive paper (Overleaf `ba449e4`). Sources: `spaa_reviews.txt`, `kdd_26_reviews.txt`,
`rb_resubmission_comments.txt` (16-Nov) and the 14-Dec entry of `../distributed_spo_gbt_kdd27/meet_transcripts.txt`.

## Low priority

- [ ] Jump-free (branchless) scalar lookup arm in a lookup microbenchmark

    Asked by SPAA reviewer D. A Mac direction check exists (M1 Pro, 64 thresholds): `std::upper_bound` 6.1–6.8 ns per
    lookup, hand-written jump-free 3.0 ns. Xeon, 2026-12-31: the same source is not jump-free under icx (1.2–2.6 branch misses per
    lookup, as slow as `std::upper_bound`), so there is still no valid Xeon number. It needs a search icx keeps branch-free.
    `ariel_notes/results/2026-12-30_jump_based_vs_jump_free_upper_bound_64_thresholds_mac_m1_direction_check/`

- [ ] SPO-GBT Equal Width timing

    SPO-RF is done (252 cells). Recorded estimates: about $530 for all 42 GBT cells, about $36 for the 11 small
    datasets. Not worth it above $200.

## In progress

- [ ] XGBoost Exact on more datasets than SUSY

    Asked by Randal on 14-Dec, to show what pre-binning buys XGBoost. SUSY so far: exact 181 s, binned 6.6 s, YDF
    axis-aligned 195–261 s. Run started 2026-12-30.

## Not yet prioritized

- [ ] Vec. Random and Vec. Dynamic against Exact on regression

    Asked by SPAA reviewer C. Tables 1 and 2 hold native regression with the Exact arm only. September data: Dynamic
    1.11–1.13× over Exact on 2 datasets, 1 tree.

## Done

- [x] Timed lookup-kernel microbenchmark: SIMD against `std::upper_bound`, Equal Width as the bound (2026-12-31)

    Asked by Randal on 16-Nov and by SPAA reviewer D. Lookup alone, ns per value on HIGGS and SUSY streams: `std::upper_bound` 15.6–18.3
    (64 bins) and 23.9–27.4 (256), two-pass SIMD 1.8–2.2 at both, Equal Width 0.67–0.68. SIMD is 7–10× (64) and 12–15× (256) over
    `std::upper_bound`. Internal table `tab:internal-lookup-microbench`, not in the paper body.
    `benchmarks/results/runtime/bin_lookup_microbench_upper_bound_vs_simd_vs_equal_width_higgs_susy_m7i/`

- [x] Threshold sweep at depth 16, 20 and 24 (2026-12-31)

    Raised by Randal on 14-Dec. No sharper peak at limited depth: depth 16 is the flattest on HIGGS, SUSY and YouTube-8M. τ = 250 and
    1000 stay within 1 % of the best τ at all three depths.
    `benchmarks/results/runtime/dynamic_histogram_breakeven/spo_rf_depth_16_20_24/`
