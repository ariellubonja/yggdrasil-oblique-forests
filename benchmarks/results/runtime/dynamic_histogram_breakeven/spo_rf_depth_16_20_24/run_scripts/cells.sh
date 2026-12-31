# Shared by setup_box.sh and queue.sh. Grid = the 2026-09-22 sweep (full files), plus tau = 1 (every node takes the histogram).
declare -A CSV=([higgs]=benchmarks/data/HIGGS_with_header.csv [susy]=benchmarks/data/SUSY_with_header.csv
  [epsilon]=benchmarks/data/epsilon_normalized_train.csv [youtube8m]=benchmarks/data/youtube8m/youtube8m_video_train.csv)
declare -A LABEL=([higgs]=class [susy]=class [epsilon]=label [youtube8m]=class)
# sha256: kdd28_higgs_susy_youtube8m_manifest.sha256, epsilon from earlier run logs.
declare -A SHA=([higgs]=79e4ca8aff217050595f81f4b3b6c2511d46d088d18972221d82396a5454ca74 [susy]=94efb617d6002009cea95aadc17ffe20ac0a55233c4f88f7d25047963959a2ea
  [epsilon]=18ac2827019db487384dc022f47567d64e72097227d77069cbc3be33421aaf2b [youtube8m]=b0d691d2c36249ab368642ea5de66d9771ed122f63a6a21dbd0811c912e3378f)
TAUS="1 100 200 300 400 500 600 700 800 900 1000 1200 1400 1600 1800 2000 2500 3000 3500 4000 4500 5000 6000 7000 8000 9000 10000"
DEPTHS="16 20 24"; BIN=bazel-bin/examples/train_oblique_forest
SPAA="--feature_split_type Oblique --num_projections_exponent 0.5 --max_num_projections 1000 --projection_density_factor 1.5 --min_examples 1 --seed 1"
# check_params: effective config of every arm at every depth, before any training.
check_params() {
  local d a out k rc=0
  for d in $DEPTHS; do for a in "Exact" "Dynamic Random Histogram --histogram_num_bins 64 --dynamic_split_threshold 100" "Dynamic Random Histogram --histogram_num_bins 256 --dynamic_split_threshold 100"; do
    local split="${a%% --*}" rest=""; [ "$split" = "$a" ] || rest="--${a#* --}"
    out=$($BIN --input_mode csv --train_csv x --label_col y --num_trees=240 --tree_depth $d $SPAA --numerical_split_type "$split" $rest --print_params_only 2>&1)
    for k in num_trees=240 max_depth=$d min_examples=1 spo_exponent=0.5 spo_max=1000 spo_density=1.5 spo_min=1 spo_weights=BINARY seed=1; do
      grep -q "effective-params:.* $k\( \|$\)" <<<"$out" || { echo "DRIFT depth $d [$a]: want $k"; grep effective-params <<<"$out" | head -1; tail -2 <<<"$out"; rc=1; }
    done; done; done; return $rc; }
