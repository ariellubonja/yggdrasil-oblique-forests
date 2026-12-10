#include <iostream>
#include <string>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#ifdef __linux__
#include <malloc.h>
#endif
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <set>
#include <thread>
#include <utility>
#include <vector>

// Block-parallel CSV parser (see namespace fast_csv): mmap + POSIX file I/O.
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/flags/flag.h"
#include "absl/flags/parse.h"
#include "absl/flags/reflection.h"
#include "absl/flags/commandlineflag.h"
#include "absl/flags/internal/parse.h"
#include "absl/log/check.h"
#include "absl/strings/ascii.h"
#include "absl/strings/numbers.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/match.h"
#include "absl/strings/str_join.h"
#include "absl/strings/str_split.h"
#include "absl/strings/string_view.h"

#include "yggdrasil_decision_forests/dataset/data_spec_inference.h"
#include "yggdrasil_decision_forests/dataset/data_spec.h"
#include "yggdrasil_decision_forests/dataset/data_spec.pb.h"
#include "yggdrasil_decision_forests/dataset/row_major_feature_matrix.h"
#include "yggdrasil_decision_forests/dataset/vertical_dataset.h"
#include "yggdrasil_decision_forests/dataset/vertical_dataset_io.h"
#include "yggdrasil_decision_forests/learner/abstract_learner.h"
#include "yggdrasil_decision_forests/learner/abstract_learner.pb.h"
#include "yggdrasil_decision_forests/learner/distributed_decision_tree/dataset_cache/dataset_cache.pb.h"
#include "yggdrasil_decision_forests/learner/distributed_decision_tree/load_balancer/load_balancer.h"
#include "yggdrasil_decision_forests/learner/distributed_decision_tree/load_balancer/load_balancer.pb.h"
#include "yggdrasil_decision_forests/learner/distributed_gradient_boosted_trees/column_placement.h"
#include "yggdrasil_decision_forests/learner/learner_library.h"
#include "yggdrasil_decision_forests/learner/random_forest/random_forest.pb.h"
#include "yggdrasil_decision_forests/learner/gradient_boosted_trees/gradient_boosted_trees.h"
#include "yggdrasil_decision_forests/learner/gradient_boosted_trees/gradient_boosted_trees.pb.h"
#include "yggdrasil_decision_forests/learner/decision_tree/training.h"
#include "yggdrasil_decision_forests/metric/metric.h"
#include "yggdrasil_decision_forests/metric/metric.pb.h"
#include "yggdrasil_decision_forests/metric/report.h"
#include "yggdrasil_decision_forests/model/decision_tree/decision_forest_interface.h"
#include "yggdrasil_decision_forests/model/model_library.h"
// #include "yggdrasil_decision_forests/utils/status_macros.h"
#include "yggdrasil_decision_forests/utils/filesystem.h"
#include "yggdrasil_decision_forests/utils/random.h"
#include "yggdrasil_decision_forests/learner/decision_tree/oblique.h"

#include <random>

// WARNING: Abseil does not do input seeding! Multiple runs have non-deterministic outputs
// #include "absl/random/random.h"          // BitGen (xoshiro)
// #include "absl/random/distributions.h"   // Gaussian()


/* #region ABSL Flags */
// Input mode flag: "csv", "synthetic", or "tfrecord"
ABSL_FLAG(std::string, input_mode, "",
          "Data input mode: csv, Trunk Synthetic, or tfrecord.");
// CSV mode flags
ABSL_FLAG(std::string, train_csv, "./benchmarks/data/HIGGS_with_header.csv",
          "Path to training CSV file (for csv mode). Must include --label_col.");
ABSL_FLAG(std::string, test_csv, "",
          "Optional held-out test CSV (csv mode only). If set, the trained model "
          "is evaluated on it and a parseable 'test-accuracy:' line is logged. "
          "Loaded with the trained model's dataspec so the label vocabulary and "
          "feature columns match training.");
// TFRecord mode flags
ABSL_FLAG(std::string, ds_path, "",
          "Path (without extension) to TF-Record file (for tfrecord mode).");
// Common flags
ABSL_FLAG(std::string, task, "classification",
          "classification (default; label -> binary CATEGORICAL) or regression "
          "(label stays NUMERICAL, Task::REGRESSION, RMSE on --test_csv). Both "
          "tasks share the oblique split finders (histogram / VQSort exact / "
          "dynamic); only the label accumulator differs (2026-09-24).");
ABSL_FLAG(std::string, label_col, "class",
          "Name of label column (used in all modes).");
ABSL_FLAG(std::string, model_out_dir, "",
          "Path to output trained model directory (optional)."
          " If empty, model is not saved.");
ABSL_FLAG(int, num_threads, -1, "Number of threads to use.");
ABSL_FLAG(int, num_trees, -1,
          "Number of trees. -1 keeps the harness default: 240 for Bagging, "
          "30 for Boosting.");
ABSL_FLAG(int, tree_depth, -1,
          "Maximum depth of trees (-1 for unlimited).");
ABSL_FLAG(int, min_examples, -1,
          "Minimum number of training examples in a node for it to be split "
          "(YDF decision_tree.min_examples). -1 keeps the harness default: 1 "
          "for Bagging (train to purity), 5 for Boosting.");
ABSL_FLAG(int, num_candidate_attributes, 0,
          "Axis-aligned splits only: number of candidate attributes tested "
          "per node. 0 keeps the harness default (the same ceil(F^exponent) "
          "count as the oblique projection budget, i.e. RF-style sqrt(F)); "
          "-1 tests every attribute (standard GBT behaviour, e.g. XGBoost); "
          "any positive value is used as-is.");

ABSL_FLAG(std::string, feature_split_type, "Oblique",
          "Type of feature splits in decision trees: 'Axis Aligned' or 'Oblique'.");

// Only consulted when --feature_split_type='Axis Aligned'. Oblique mode is
// already forced to IN_NODE by SetInternalDefaultHyperParameters
// (training.cc:4587), so this flag has no effect there.
ABSL_FLAG(std::string, aa_sorting_strategy, "in_node",
          "Sorting strategy for AA splits: 'in_node' (default — no presort), "
          "'presorted', 'force_presorted', or 'auto'. Presorting allocates a "
          "second N*sizeof(ExampleIdx) buffer per feature (~49 GB on a "
          "3M-row, 4096-feature dataset) and is only useful for EXACT splits, "
          "so keep 'in_node' for AA + Random/Histogram.");

// Oblique split parameters (only used when feature_split_type = "Oblique")
ABSL_FLAG(int, max_num_projections, 6000,
          "Cap on the per-node projection count (default 6000 = YDF SPO "
          "default). Oblique, or Axis Aligned with --num_candidate_attributes=0 "
          "(caps the candidate count); an error otherwise.");
ABSL_FLAG(float, projection_density_factor, 2.f,
          "Expected non-zero weights per projection (default 2 = YDF SPO "
          "default). Oblique only; an error otherwise.");
ABSL_FLAG(float, num_projections_exponent, 2.f,
          "Exponent e of the per-node projection budget ceil(F^e) (default 2 = "
          "YDF SPO default), also the axis-aligned candidate count when "
          "--num_candidate_attributes=0; an error otherwise. -1 = 0.5 for "
          "Bagging, 1 for Boosting.");
ABSL_FLAG(bool, oblique_also_axis_aligned, false,
          "Oblique only: also scan every candidate numerical attribute for an "
          "axis-aligned split next to the projections "
          "(sparse_oblique_split.include_axis_aligned_splits); the best of both wins.");
ABSL_FLAG(bool, ydf_defaults, false,
          "Drop every harness hyperparameter choice: the ensemble config is "
          "reset to the YDF learner/proto defaults (e.g. GBT: 300 trees, "
          "10% validation + early stopping, EXACT, SPO exponent 2, max 6000 "
          "projections, density 2). Kept: --ensemble_method, "
          "--feature_split_type, --oblique_also_axis_aligned, seed, threads.");
ABSL_FLAG(int, dynamic_split_threshold, -2,
          "When using dynamic histogram splits, switch to exact splitting if "
          "the number of examples at a node is below this threshold. "
          "Set to -1 to disable. Default -2 = pick the build's tuned value "
          "(2026-09-09): 250 with the vectorized (AVX2/AVX-512) binner; with "
          "the scalar binner (-DDISABLE_STD_UPPER_BOUND_VECTORIZATION) 4600 "
          "when the exact finder uses Highway VQSort and 1350 with "
          "-DEXACT_STD_SORT. The scalar binner is slower, so the histogram "
          "only pays off at larger nodes.");

// Build-dependent default for --dynamic_split_threshold (see the flag doc).
static int ResolveDynamicSplitThreshold() {
  const int flag = absl::GetFlag(FLAGS_dynamic_split_threshold);
  if (flag != -2) return flag;
#if defined(DISABLE_STD_UPPER_BOUND_VECTORIZATION)
#if defined(EXACT_STD_SORT)
  return 1350;  // scalar binner + std::sort exact
#else
  return 4600;  // scalar binner + Highway VQSort exact
#endif
#else
  return 250;  // vectorized binner (AVX2 64-bin / AVX-512 256-bin)
#endif
}

ABSL_FLAG(std::string, ensemble_method, "Bagging",
          "Ensemble method: 'Bagging' (Random Forest) or 'Boosting' (Gradient Boosted Trees/MART).");
ABSL_FLAG(float, shrinkage, 0.1f,
          "Learning rate for boosting (only used when ensemble_method = 'Boosting').");

// Hao uses GlobalBestFirst
ABSL_FLAG(std::string, growing_strategy, "Local",
          "Type of Tree Growing Strategy: 'Local' - depth-first using NodeTrain or 'GlobalBestFirst' - PriorityQueue the nodes based on Score() Gain.");

ABSL_FLAG(bool, bootstrap_training_dataset, true,
          "Whether to use bootstrap sampling of the training dataset (Bagging only). NOTE: NO BOOTSTRAP USES ~50% MORE MEMORY. POSSIBLE BUG");
ABSL_FLAG(bool, compute_oob_performances, false,
          "Whether to compute out-of-bag performances (only for csv mode).");

// Synthetic mode flags
ABSL_FLAG(int64_t, rows, 4096, "Number of examples (for synthetic mode).");
ABSL_FLAG(int, cols, 4096, "Number of numerical features (for synthetic mode).");
ABSL_FLAG(int, label_mod, 2,
          "Not implemented: synthetic labels are always binary. Passing it is "
          "an error.");
ABSL_FLAG(float, validation_set_ratio, -1.f,
          "Boosting only, applied after --ydf_defaults: GBT validation_set_ratio "
          "in [0, 1). The default -1 means \"leave\" the mode's value (harness "
          "0, --ydf_defaults 0.1) and must not be passed.");
ABSL_FLAG(std::string, early_stopping, "",
          "Boosting only, applied after --ydf_defaults: NONE, MIN_LOSS_FINAL, "
          "VALIDATION_LOSS_INCREASE or a proto enum name. \"\" = leave the "
          "mode's value (harness NONE, --ydf_defaults VALIDATION_LOSS_INCREASE).");
ABSL_FLAG(bool, print_params_only, false,
          "Log the effective-params line, then exit 0 before any dataset load "
          "or training (run-script pre-flight).");
ABSL_FLAG(uint32_t, seed, 1,
          "PRNG seed (for deterministic synthetic mode and model training).");
ABSL_FLAG(std::string, dataset_layout, "column",
          "Hidden dataset-layout experiment: 'column' (default vertical "
          "store) or 'row' (fp32 row-major store feeding the projection "
          "loop). 'row' requires --config=row_major_dataset_layout.");

// When true (default), CSV mode reads the file ONCE (build the dataspec from
// the in-memory columns) instead of YDF's default two full reads
// (CreateDataSpec's statistics pass + LoadVerticalDataset). Automatically falls
// back to the two-read path when the fast path does not apply (string labels,
// categorical feature columns, degenerate labels). Set to false to force the
// original two-read behaviour (useful for A/B correctness checks).
ABSL_FLAG(bool, csv_single_pass_load, true,
          "Load CSV in a single file scan instead of YDF's default two reads.");
ABSL_FLAG(std::string, categorical_columns, "",
          "Comma-separated CSV feature columns to load as CATEGORICAL (YDF "
          "native categorical splits, YDF dictionary defaults). Every other "
          "feature stays NUMERICAL. Needs --feature_split_type 'Axis Aligned', "
          "or Oblique with --oblique_categorical_axis_aligned.");
ABSL_FLAG(bool, oblique_categorical_axis_aligned, false,
          "Opt-in mixed model: sparse oblique projections on the NUMERICAL "
          "features, axis-aligned splits on the --categorical_columns.");
ABSL_FLAG(bool, allow_nan_features, false,
          "Train although numerical feature cells are NaN. Default: exit 1, "
          "since the oblique kernel has no NaN check (impute before training).");

// Virtual workers: single-machine SPO sampling of distributed SPO-GBT random
// column replication (sparse_oblique_split.virtual_workers).
ABSL_FLAG(int, virtual_workers, 0,
          "W > 0: emulate W distributed workers. Each node's projections are "
          "split over W column lists (owned columns + random replicas), as "
          "train_distributed_gbt --num_workers W does. 0 = off. Oblique only, "
          "NUMERICAL features only.");
ABSL_FLAG(float, virtual_column_replication, 0.f,
          "Random column replication r in [0, 1] of the --virtual_workers "
          "lists, as train_distributed_gbt --column_replication. Needs "
          "--virtual_workers.");
ABSL_FLAG(std::string, dump_virtual_worker_placement, "",
          "Write the virtual-worker column placement (# column_placement v1, "
          "same bytes as train_distributed_gbt --dump_column_placement) to "
          "this path. Needs --virtual_workers.");

// Histogram-based splits - Updated to match Yggdrasil implementation
ABSL_FLAG(std::string, numerical_split_type, "Dynamic Random Histogram",
          "Type of histogram splitting: 'Exact (no histogramming)', 'Random', 'Equal Width', 'Dynamic Random Histogram' or 'Dynamic Equal Width Histogram.");
ABSL_FLAG(int, histogram_num_bins, 64,
          "Number of bins for histogram splitting.");
// Commented out until hybrid CPU-GPU offloading is added. For now, GPU vs CPU
// is chosen purely at compile time via --config=oblique_gpu.
// ABSL_FLAG(bool, use_gpu, false,
//           "Use GPU for oblique projection computation.");

using namespace yggdrasil_decision_forests;

/* #endregion */


/* #region Synthetic Dataset Generation */

// Build a DataSpecification for synthetic data
dataset::proto::DataSpecification MakeSyntheticSpec(
    int cols, int64_t rows, int label_mod, const std::string &label_col) {
  dataset::proto::DataSpecification spec;
  for (int c = 0; c < cols; ++c) {
    auto* f = spec.add_columns();
    f->set_name("x" + std::to_string(c));
    f->set_type(dataset::proto::NUMERICAL);
  }
  auto* lbl = spec.add_columns();
  lbl->set_name(label_col);
  lbl->set_type(dataset::proto::CATEGORICAL);
  lbl->mutable_categorical()->set_number_of_unique_values(3); // OOD, 1, 2
  lbl->mutable_categorical()->set_is_already_integerized(true);
  spec.set_created_num_rows(rows);
  return spec;
}

// ---------------------------------------------------- dataset verification hash
// 64-bit FNV-1a over a VerticalDataset. TRUNK_DATA_HASH=1 = raw column values
// (the old trunk hash); DATASET_HASH=1 adds types, dataspec stats, label vocab.
namespace {

inline uint64_t FnvUpdate(uint64_t h, const void* data, size_t n_bytes) {
  const unsigned char* p = static_cast<const unsigned char*>(data);
  for (size_t k = 0; k < n_bytes; ++k) {
    h ^= static_cast<uint64_t>(p[k]);
    h *= 0x100000001b3ULL;
  }
  return h;
}

template <typename T>
inline uint64_t FnvScalar(uint64_t h, T value) {
  return FnvUpdate(h, &value, sizeof(value));
}

inline uint64_t FnvString(uint64_t h, absl::string_view s) {
  h = FnvScalar(h, static_cast<uint64_t>(s.size()));
  return FnvUpdate(h, s.data(), s.size());
}

constexpr uint64_t kFnvOffsetBasis = 0xcbf29ce484222325ULL;

// Raw column contents, in dataspec order.
uint64_t HashDatasetValues(const dataset::VerticalDataset& ds, bool with_types) {
  uint64_t h = kFnvOffsetBasis;
  const auto& spec = ds.data_spec();
  for (int col_idx = 0; col_idx < spec.columns_size(); ++col_idx) {
    const auto type = spec.columns(col_idx).type();
    if (with_types) h = FnvScalar(h, static_cast<int32_t>(type));
    if (type == dataset::proto::ColumnType::NUMERICAL) {
      const auto& v =
          ds.ColumnWithCastWithStatus<
                dataset::VerticalDataset::NumericalColumn>(col_idx)
              .value()
              ->values();
      h = FnvUpdate(h, v.data(), v.size() * sizeof(float));
    } else if (type == dataset::proto::ColumnType::CATEGORICAL) {
      const auto& v =
          ds.ColumnWithCastWithStatus<
                dataset::VerticalDataset::CategoricalColumn>(col_idx)
              .value()
              ->values();
      h = FnvUpdate(h, v.data(), v.size() * sizeof(int32_t));
    } else if (with_types) {
      // Out of scope for this project (§1: numeric features + categorical
      // label); hash a marker so an unexpected column type is still visible.
      h = FnvScalar(h, static_cast<int32_t>(-1));
    }
  }
  return h;
}

// Dataspec statistics + label vocabulary, in dataspec order. Map iteration is
// avoided: vocabulary items are sorted by key first.
uint64_t HashDataspecStats(uint64_t h, const dataset::proto::DataSpecification& spec) {
  for (int col_idx = 0; col_idx < spec.columns_size(); ++col_idx) {
    const auto& col = spec.columns(col_idx);
    if (col.type() == dataset::proto::ColumnType::NUMERICAL) {
      const auto& n = col.numerical();
      h = FnvScalar(h, static_cast<double>(n.mean()));
      h = FnvScalar(h, static_cast<double>(n.standard_deviation()));
      h = FnvScalar(h, static_cast<float>(n.min_value()));
      h = FnvScalar(h, static_cast<float>(n.max_value()));
      h = FnvScalar(h, static_cast<int64_t>(col.count_nas()));
    } else if (col.type() == dataset::proto::ColumnType::CATEGORICAL) {
      const auto& c = col.categorical();
      h = FnvScalar(h, static_cast<int64_t>(c.number_of_unique_values()));
      h = FnvScalar(h, static_cast<int64_t>(c.most_frequent_value()));
      std::vector<std::string> keys;
      keys.reserve(c.items().size());
      for (const auto& kv : c.items()) keys.push_back(kv.first);
      std::sort(keys.begin(), keys.end());
      for (const auto& key : keys) {
        const auto& item = c.items().at(key);
        h = FnvString(h, key);
        h = FnvScalar(h, static_cast<int64_t>(item.index()));
        h = FnvScalar(h, static_cast<int64_t>(item.count()));
      }
    }
  }
  return h;
}

void MaybeLogTrunkDataHash(const dataset::VerticalDataset& ds, int64_t rows,
                           int cols) {
  if (std::getenv("TRUNK_DATA_HASH") == nullptr) return;
  const auto t0 = std::chrono::high_resolution_clock::now();
  const uint64_t h = HashDatasetValues(ds, /*with_types=*/false);
  const std::chrono::duration<double> dur =
      std::chrono::high_resolution_clock::now() - t0;
  LOG(INFO) << "trunk data hash: " << std::hex << h << std::dec
            << " (rows=" << rows << " cols=" << cols
            << " hash_s=" << dur.count() << ")";
}

// Full loaded-dataset fingerprint: values + types + stats + label vocabulary.
void MaybeLogDatasetHash(const dataset::VerticalDataset* ds) {
  if (std::getenv("DATASET_HASH") == nullptr) return;
  if (ds == nullptr) {
    LOG(WARNING) << "DATASET_HASH=1 but the dataset is not materialized in "
                    "this process yet; no hash logged.";
    return;
  }
  const auto t0 = std::chrono::high_resolution_clock::now();
  uint64_t h = HashDatasetValues(*ds, /*with_types=*/true);
  h = HashDataspecStats(h, ds->data_spec());
  const std::chrono::duration<double> dur =
      std::chrono::high_resolution_clock::now() - t0;
  LOG(INFO) << "dataset hash: " << std::hex << h << std::dec
            << " (rows=" << ds->nrow()
            << " cols=" << ds->data_spec().columns_size()
            << " hash_s=" << dur.count() << ")";
}

}  // namespace

// -------------------------------------------------------------------- trunk
dataset::VerticalDataset MakeTrunkDataset(const dataset::proto::DataSpecification& spec,
                                          int64_t rows, int cols, uint32_t seed) {
  dataset::VerticalDataset ds;
  ds.set_data_spec(spec);
  CHECK_OK(ds.CreateColumnsFromDataspec());
  // No ds.Resize(rows): it would zero-fill every column serially on this thread.
  // Each worker resizes its own columns, so allocation, first touch and
  // generation are all parallel; the label column is resized below.
  ds.set_nrow(rows);
  using RNG = std::minstd_rand;

  constexpr int kNInformative = 256;
  const int ninform = std::min(kNInformative, cols);

  // Pre–compute the two means for the informative coordinates.
  std::vector<float> mu0(cols, 0.f), mu1(cols, 0.f);
  for (int j = 0; j < ninform; ++j) {
    const float f = 1.f / std::sqrt(float(j + 1));
    mu0[j] = -f;
    mu1[j] =  f;
  }

  // Fill the feature columns -------------------------------------------------
  // Columns are independent: each is seeded from seed_seq{seed, j} and gets a
  // fresh normal_distribution, so splitting them across threads reproduces the
  // serial values bit-for-bit. The per-column body below is unchanged.
  auto fill_columns = [&](int j_begin, int j_end) {
    for (int j = j_begin; j < j_end; ++j) {
      // Deterministic per-column seed
      std::seed_seq seq{seed, static_cast<uint32_t>(j)};
      RNG rng(seq);
      std::normal_distribution<float> normal(0.0f, 1.0f);

      auto* col = ds.MutableColumnWithCast<
          dataset::VerticalDataset::NumericalColumn>(j)->mutable_values();
      col->resize(rows);

      for (int64_t i = 0; i < rows; ++i) {
        const bool cls1 = (i >= rows / 2);
        const float mean = cls1 ? mu1[j] : mu0[j];
        (*col)[i] = mean + normal(rng);
      }
    }
  };

  const int n_threads = std::min<int>(
      std::max(1u, std::thread::hardware_concurrency()), std::max(cols, 1));

  // Serve column allocations from per-thread arenas, not one anonymous mmap per
  // column: 48 threads faulting into fresh mmaps serialize on mmap_lock (~4.9 us
  // vs ~1.65 us per fault; 1.5M x 4096 gen 2.07 -> 1.35 s). 32 MB = glibc's max.
  constexpr int kGenMmapThreshold = 32 * 1024 * 1024;
#ifdef __linux__
  mallopt(M_MMAP_THRESHOLD, kGenMmapThreshold);
#endif

  std::vector<std::thread> workers;
  workers.reserve(n_threads);
  const int chunk = (cols + n_threads - 1) / n_threads;
  for (int t = 0; t < n_threads; ++t) {
    const int j_begin = t * chunk;
    const int j_end = std::min(cols, j_begin + chunk);
    if (j_begin >= j_end) break;
    workers.emplace_back(fill_columns, j_begin, j_end);
  }
  for (auto& worker : workers) worker.join();

  // Restore, but NOT to 128 KB: any mallopt pins glibc's dynamic threshold, and
  // that made the training block 21 % slower. Set the state the dynamic policy
  // converges to instead (threshold 32 MB, trim 2x); training is then in noise.
#ifdef __linux__
  mallopt(M_TRIM_THRESHOLD, 2 * kGenMmapThreshold);
#endif

  // Fill the label column ----------------------------------------------------
  auto* y_col = ds.MutableColumnWithCast<
      dataset::VerticalDataset::CategoricalColumn>(cols);
  y_col->mutable_values()->resize(rows);
  auto* y = y_col->mutable_values();
  for (int64_t i = 0; i < rows; ++i)
    (*y)[i] = (i >= rows / 2) ? 2 : 1;                  // 1-based labels

  MaybeLogTrunkDataHash(ds, rows, cols);
  return ds;
}

dataset::VerticalDataset BuildSyntheticDataset(
        const std::string& mode,
        const dataset::proto::DataSpecification& spec,
        int64_t rows, int cols, uint32_t seed) {
  if (mode == "trunk")   return MakeTrunkDataset(spec, rows, cols, seed);
  LOG(FATAL) << "Unknown synthetic mode: " << mode;
  return {};  // never reached
}

struct RowMajorTrunkDataset {
  std::unique_ptr<dataset::VerticalDataset> vd;
  std::unique_ptr<dataset::RowMajorFeatureMatrix> matrix;
};

template <typename Matrix>
void FillTrunkMatrix(Matrix* matrix, int64_t rows, int cols, uint32_t seed) {
  using RNG = std::minstd_rand;
  constexpr int kNInformative = 256;
  const int ninform = std::min(kNInformative, cols);

  std::vector<float> mu0(cols, 0.f), mu1(cols, 0.f);
  for (int j = 0; j < ninform; ++j) {
    const float f = 1.f / std::sqrt(float(j + 1));
    mu0[j] = -f;
    mu1[j] = f;
  }

  const int n_threads = std::max(1u, std::thread::hardware_concurrency());
  auto fill_range = [&](int j_begin, int j_end) {
    for (int j = j_begin; j < j_end; ++j) {
      std::seed_seq seq{seed, static_cast<uint32_t>(j)};
      RNG rng(seq);
      std::normal_distribution<float> normal(0.0f, 1.0f);
      const float m0 = mu0[j];
      const float m1 = mu1[j];
      for (int64_t i = 0; i < rows; ++i) {
        const bool cls1 = (i >= rows / 2);
        matrix->Set(i, j, (cls1 ? m1 : m0) + normal(rng));
      }
    }
  };

  std::vector<std::thread> workers;
  workers.reserve(n_threads);
  const int chunk = (cols + n_threads - 1) / n_threads;
  for (int t = 0; t < n_threads; ++t) {
    const int j_begin = t * chunk;
    const int j_end = std::min(cols, j_begin + chunk);
    if (j_begin >= j_end) break;
    workers.emplace_back(fill_range, j_begin, j_end);
  }
  for (auto& worker : workers) worker.join();
}

std::unique_ptr<dataset::VerticalDataset> MakeLabelOnlyTrunkDataset(
    const dataset::proto::DataSpecification& spec, int64_t rows, int cols) {
  auto vd = std::make_unique<dataset::VerticalDataset>();
  vd->set_data_spec(spec);
  CHECK_OK(vd->CreateColumnsFromDataspec());
  vd->set_nrow(rows);

  auto* y_col =
      vd->MutableColumnWithCast<dataset::VerticalDataset::CategoricalColumn>(
          cols);
  y_col->mutable_values()->resize(rows);
  auto* y = y_col->mutable_values();
  for (int64_t i = 0; i < rows; ++i) {
    (*y)[i] = (i >= rows / 2) ? 2 : 1;
  }
  return vd;
}

RowMajorTrunkDataset MakeTrunkDatasetRowMajor(
    const dataset::proto::DataSpecification& spec, int64_t rows, int cols,
    uint32_t seed) {
  auto matrix = std::make_unique<dataset::RowMajorFeatureMatrix>(rows, cols);
  FillTrunkMatrix(matrix.get(), rows, cols, seed);
  return {MakeLabelOnlyTrunkDataset(spec, rows, cols), std::move(matrix)};
}

// Mirrors the numerical columns of a loaded VerticalDataset into a feature
// matrix indexed by raw dataspec column index (non-numerical slots stay
// zero). NaN is replaced by the column mean at copy time — the same
// substitution stock Evaluate applies per lookup — so kernels never see NaN.
// Returns the number of mirrored columns.
template <typename Matrix>
int FillMatrixFromDataset(Matrix* matrix,
                          const dataset::VerticalDataset& ds) {
  const auto& spec = ds.data_spec();
  std::vector<int> numerical_cols;
  for (int col = 0; col < spec.columns_size(); ++col) {
    if (spec.columns(col).type() != dataset::proto::ColumnType::NUMERICAL) {
      continue;
    }
    if (!ds.ColumnWithCastWithStatus<dataset::VerticalDataset::NumericalColumn>(
              col)
             .ok()) {
      continue;
    }
    numerical_cols.push_back(col);
  }

  const int64_t nrow = ds.nrow();
  const int n_threads = std::max(1u, std::thread::hardware_concurrency());
  auto fill_range = [&](size_t begin, size_t end) {
    for (size_t k = begin; k < end; ++k) {
      const int col = numerical_cols[k];
      const auto& values =
          ds.ColumnWithCastWithStatus<dataset::VerticalDataset::NumericalColumn>(
                col)
              .value()
              ->values();
      const float na = spec.columns(col).numerical().mean();
      for (int64_t row = 0; row < nrow; ++row) {
        const float v = values[row];
        matrix->Set(row, col, std::isnan(v) ? na : v);
      }
    }
  };

  std::vector<std::thread> workers;
  const size_t chunk = (numerical_cols.size() + n_threads - 1) / n_threads;
  for (int t = 0; t < n_threads; ++t) {
    const size_t begin = t * chunk;
    const size_t end = std::min(numerical_cols.size(), begin + chunk);
    if (begin >= end) break;
    workers.emplace_back(fill_range, begin, end);
  }
  for (auto& worker : workers) worker.join();
  return static_cast<int>(numerical_cols.size());
}

/* #endregion */

/* #region Block-parallel CSV parser */
// Replaces dataset::LoadVerticalDataset for the all-NUMERICAL dataspec: mmap,
// chunk at line boundaries, absl::SimpleAtof each cell into column[j][row]. Same
// token -> same float bits; NA rule as CsvRowToExample; else -> generic reader.
namespace fast_csv {

// Parser threads: hardware_concurrency, independent of --num_threads (as the
// trunk generator). CSV_PARSE_THREADS=1 runs the same parser inline.
int NumParseThreads() {
  if (const char* s = std::getenv("CSV_PARSE_THREADS")) {
    const int v = std::atoi(s);
    if (v > 0) return v;
  }
  return std::max(1u, std::thread::hardware_concurrency());
}

// Dynamic (atomic-counter) parallel for. Chunks are much more numerous than
// threads, so a long line block cannot leave one worker behind.
template <typename Fn>
void ParallelFor(size_t n_items, int n_threads, Fn&& fn) {
  if (n_items == 0) return;
  const int nt =
      std::max(1, std::min<int>(n_threads, static_cast<int>(n_items)));
  std::atomic<size_t> next{0};
  auto worker = [&]() {
    for (;;) {
      const size_t i = next.fetch_add(1, std::memory_order_relaxed);
      if (i >= n_items) return;
      fn(i);
    }
  };
  if (nt == 1) {  // No thread at all: the 1-thread attribution arm.
    worker();
    return;
  }
  std::vector<std::thread> workers;
  workers.reserve(nt);
  for (int t = 0; t < nt; ++t) workers.emplace_back(worker);
  for (auto& w : workers) w.join();
}

// Read-only mapping of the whole file.
class Mapping {
 public:
  ~Mapping() {
    if (data_ != nullptr) munmap(const_cast<char*>(data_), size_);
    if (fd_ >= 0) close(fd_);
  }
  absl::Status Open(const std::string& path) {
    fd_ = ::open(path.c_str(), O_RDONLY);
    if (fd_ < 0) {
      return absl::NotFoundError(absl::StrCat("Cannot open ", path, ": ",
                                              std::strerror(errno)));
    }
    struct stat st;
    if (::fstat(fd_, &st) != 0) {
      return absl::InternalError(absl::StrCat("fstat failed: ",
                                              std::strerror(errno)));
    }
    if (!S_ISREG(st.st_mode)) {
      return absl::InvalidArgumentError("Not a regular file (no mmap)");
    }
    size_ = static_cast<size_t>(st.st_size);
    if (size_ == 0) return absl::InvalidArgumentError("Empty CSV");
    void* p = ::mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd_, 0);
    if (p == MAP_FAILED) {
      data_ = nullptr;
      return absl::ResourceExhaustedError(
          absl::StrCat("mmap failed: ", std::strerror(errno)));
    }
    data_ = static_cast<const char*>(p);
    // Sequential + willneed: the kernel reads ahead aggressively and drops
    // pages behind us, which keeps a 16 GB file from evicting everything else.
    ::madvise(p, size_, MADV_SEQUENTIAL);
    ::madvise(p, size_, MADV_WILLNEED);
    return absl::OkStatus();
  }
  const char* data() const { return data_; }
  size_t size() const { return size_; }

 private:
  int fd_ = -1;
  const char* data_ = nullptr;
  size_t size_ = 0;
};

// Numerical cell -> float, reproducing CsvRowToExample's NUMERICAL branch.
// Quotes are rejected earlier (whole-chunk scan), so the token is raw bytes.
inline bool ParseCell(const char* b, size_t n, float* out) {
  // As CsvRowToExample: lowercase "na"/"nan" or empty -> unset -> kNaValue.
  // Length-gated compare instead of the old path's per-cell std::string.
  if (n == 0) {
    *out = dataset::VerticalDataset::NumericalColumn::kNaValue;
    return true;
  }
  if (n <= 3 && (b[0] == 'n' || b[0] == 'N')) {
    const bool a = (n >= 2) && (b[1] == 'a' || b[1] == 'A');
    if (n == 2 && a) {
      *out = dataset::VerticalDataset::NumericalColumn::kNaValue;
      return true;
    }
    if (n == 3 && a && (b[2] == 'n' || b[2] == 'N')) {
      *out = dataset::VerticalDataset::NumericalColumn::kNaValue;
      return true;
    }
  }
  return absl::SimpleAtof(absl::string_view(b, n), out);
}

absl::Status ParseNumericCsv(const std::string& path,
                             const std::vector<std::string>& header,
                             const dataset::proto::DataSpecification& spec,
                             dataset::VerticalDataset* ds) {
  Mapping map;
  {
    const absl::Status s = map.Open(path);
    if (!s.ok()) return s;
  }
  const char* const base = map.data();
  const size_t size = map.size();
  const size_t ncol = header.size();

  // ---- header -------------------------------------------------------------
  const char* nl = static_cast<const char*>(std::memchr(base, '\n', size));
  const size_t body_off = (nl == nullptr) ? size : (nl - base) + 1;
  size_t header_len = body_off ? body_off - 1 : 0;
  if (header_len > 0 && base[header_len - 1] == '\r') --header_len;
  {
    const std::vector<absl::string_view> raw =
        absl::StrSplit(absl::string_view(base, header_len), ',');
    if (raw.size() != ncol) {
      return absl::InvalidArgumentError("Header field count mismatch");
    }
    for (size_t i = 0; i < ncol; ++i) {
      if (raw[i] != header[i]) {
        return absl::InvalidArgumentError(absl::StrCat(
            "Header field ", i,
            " is padded or quoted; the generic reader matches unstripped names"));
      }
    }
    const std::set<absl::string_view> uniq(raw.begin(), raw.end());
    if (uniq.size() != ncol) {
      return absl::InvalidArgumentError("Duplicate CSV header names");
    }
  }

  // ---- chunk decomposition + pass 1 (count rows, validate bytes) ----------
  const int n_threads = NumParseThreads();
  const size_t body_size = size - body_off;
  size_t chunk_bytes = 1;
  if (body_size > 0) {
    const size_t target_chunks = static_cast<size_t>(n_threads) * 8;
    chunk_bytes = (body_size + target_chunks - 1) / target_chunks;
    if (chunk_bytes < (4u << 20)) chunk_bytes = 4u << 20;  // >= 4 MB
  }
  const size_t n_chunks =
      (body_size == 0) ? 0 : (body_size + chunk_bytes - 1) / chunk_bytes;

  // Chunk boundaries snapped FORWARD to just past the next '\n', so every
  // chunk starts on a line boundary and no line is split.
  std::vector<size_t> chunk_begin(n_chunks + 1);
  if (n_chunks > 0) {
    chunk_begin[0] = body_off;
    chunk_begin[n_chunks] = size;
    for (size_t i = 1; i < n_chunks; ++i) {
      const size_t b = body_off + i * chunk_bytes;
      if (b >= size) {
        chunk_begin[i] = size;
        continue;
      }
      const char* p =
          static_cast<const char*>(std::memchr(base + b, '\n', size - b));
      chunk_begin[i] = (p == nullptr) ? size : (p - base) + 1;
    }
    for (size_t i = 1; i <= n_chunks; ++i) {
      chunk_begin[i] = std::max(chunk_begin[i], chunk_begin[i - 1]);
    }
  }

  std::vector<size_t> chunk_rows(n_chunks, 0);
  std::mutex err_mu;
  absl::Status first_error = absl::OkStatus();
  std::atomic<bool> failed{false};
  const auto record_error = [&](absl::Status s) {
    std::lock_guard<std::mutex> lock(err_mu);
    if (first_error.ok()) first_error = std::move(s);
    failed.store(true, std::memory_order_relaxed);
  };

  ParallelFor(n_chunks, n_threads, [&](size_t ci) {
    if (failed.load(std::memory_order_relaxed)) return;
    const char* const begin = base + chunk_begin[ci];
    const char* const end = base + chunk_begin[ci + 1];
    const size_t len = static_cast<size_t>(end - begin);
    // A quote anywhere means the generic reader's unquoting could differ.
    if (std::memchr(begin, '"', len) != nullptr) {
      record_error(absl::InvalidArgumentError(
          "Quoted CSV field: not handled by the block-parallel parser"));
      return;
    }
    // The generic reader ends a row on a bare '\r' too; only "\r\n" is safe.
    for (const char* p = begin;;) {
      const char* r = static_cast<const char*>(
          std::memchr(p, '\r', static_cast<size_t>(end - p)));
      if (r == nullptr) break;
      if (r + 1 >= end || r[1] != '\n') {
        record_error(absl::InvalidArgumentError("Bare CR in CSV"));
        return;
      }
      p = r + 2;
      if (p >= end) break;
    }
    // Count non-empty lines. An empty line would make the generic reader emit
    // a single-field row and read out of bounds, so no real dataset has one;
    // skipping is the robust reading of "the row does not exist".
    size_t rows = 0;
    for (const char* p = begin; p < end;) {
      const char* q = static_cast<const char*>(
          std::memchr(p, '\n', static_cast<size_t>(end - p)));
      const char* line_end = (q == nullptr) ? end : q;
      const char* le = line_end;
      if (le > p && le[-1] == '\r') --le;
      if (le != p) ++rows;
      p = (q == nullptr) ? end : q + 1;
    }
    chunk_rows[ci] = rows;
  });
  if (!first_error.ok()) return first_error;

  // Prefix sum -> first row index of each chunk.
  std::vector<size_t> chunk_row0(n_chunks + 1, 0);
  for (size_t i = 0; i < n_chunks; ++i) {
    chunk_row0[i + 1] = chunk_row0[i] + chunk_rows[i];
  }
  const size_t nrow = chunk_row0[n_chunks];
  if (nrow == 0) return absl::InvalidArgumentError("CSV has no data rows");

  // ---- allocate columns ---------------------------------------------------
  ds->set_data_spec(spec);
  {
    const absl::Status s = ds->CreateColumnsFromDataspec();
    if (!s.ok()) return s;
  }
  ds->set_nrow(static_cast<dataset::VerticalDataset::row_t>(nrow));

  std::vector<float*> col_data(ncol, nullptr);
  ParallelFor(ncol, n_threads, [&](size_t j) {
    auto* col = ds->MutableColumnWithCast<
        dataset::VerticalDataset::NumericalColumn>(static_cast<int>(j));
    col->mutable_values()->resize(nrow);
    col_data[j] = col->mutable_values()->data();
  });

  // ---- pass 2 (parse + scatter into the columns) --------------------------
  float* const* const cols = col_data.data();
  ParallelFor(n_chunks, n_threads, [&](size_t ci) {
    if (failed.load(std::memory_order_relaxed)) return;
    const char* p = base + chunk_begin[ci];
    const char* const end = base + chunk_begin[ci + 1];
    size_t row = chunk_row0[ci];
    while (p < end) {
      const char* q = static_cast<const char*>(
          std::memchr(p, '\n', static_cast<size_t>(end - p)));
      const char* const next = (q == nullptr) ? end : q + 1;
      const char* le = (q == nullptr) ? end : q;
      if (le > p && le[-1] == '\r') --le;
      if (le == p) {  // empty line, skipped in pass 1 as well
        p = next;
        continue;
      }
      const char* t = p;
      size_t col_idx = 0;
      for (;;) {
        const char* c = static_cast<const char*>(
            std::memchr(t, ',', static_cast<size_t>(le - t)));
        const char* const tok_end = (c == nullptr) ? le : c;
        if (col_idx >= ncol) {
          record_error(absl::InvalidArgumentError(absl::StrCat(
              "CSV row ", row, " has more fields than the header (", ncol, ")")));
          return;
        }
        float value;
        if (!ParseCell(t, static_cast<size_t>(tok_end - t), &value)) {
          record_error(absl::InvalidArgumentError(absl::StrCat(
              "Cannot parse value ", std::string(t, tok_end), " as a float")));
          return;
        }
        cols[col_idx][row] = value;
        ++col_idx;
        if (c == nullptr) break;
        t = c + 1;
      }
      if (col_idx != ncol) {
        record_error(absl::InvalidArgumentError(absl::StrCat(
            "CSV row ", row, " has ", col_idx, " fields, header has ", ncol)));
        return;
      }
      ++row;
      p = next;
    }
  });
  if (!first_error.ok()) return first_error;
  return absl::OkStatus();
}

}  // namespace fast_csv
/* #endregion */

/* #region Single-pass CSV load */
// Loads a CSV into a VerticalDataset with a SINGLE file scan, avoiding YDF's
// default two full reads (CreateDataSpec's statistics pass, then
// LoadVerticalDataset). Strategy:
//   1. Read only the header line to learn the column names.
//   2. Load every column as NUMERICAL in one pass. YDF's numerical CSV parser
//      returns an error on a non-numeric cell, so a string label or categorical
//      feature safely aborts this fast path (caller falls back to two reads).
//   3. Recompute exact numerical statistics from the in-RAM columns.
//   4. Convert the label column NUMERICAL -> binary CATEGORICAL from the *full*
//      in-memory label values. Doing this after the full load (rather than from
//      a truncated inference scan) makes it robust to label-sorted files.
namespace single_pass_csv {

std::string FormatLabelKey(float v) {
  if (std::isfinite(v) && std::floor(v) == v && std::fabs(v) < 1e15f) {
    return absl::StrCat(static_cast<int64_t>(v));
  }
  return absl::StrCat(v);
}

absl::StatusOr<std::vector<std::string>> ReadHeader(const std::string& path) {
  std::ifstream in(path);
  if (!in.is_open()) {
    return absl::NotFoundError(absl::StrCat("Cannot open CSV: ", path));
  }
  std::string line;
  if (!std::getline(in, line)) {
    return absl::InvalidArgumentError(absl::StrCat("Empty CSV: ", path));
  }
  if (!line.empty() && line.back() == '\r') line.pop_back();
  std::vector<std::string> names = absl::StrSplit(line, ',');
  for (auto& n : names) n = std::string(absl::StripAsciiWhitespace(n));
  if (names.empty()) {
    return absl::InvalidArgumentError("CSV header has no columns");
  }
  return names;
}

absl::StatusOr<std::unique_ptr<dataset::VerticalDataset>> Load(
    const std::string& csv_path, const std::string& label_col,
    const bool regression_label = false) {
  auto header_or = ReadHeader(csv_path);
  if (!header_or.ok()) return header_or.status();
  const std::vector<std::string>& header = header_or.value();

  int label_idx = -1;
  for (int i = 0; i < static_cast<int>(header.size()); ++i) {
    if (header[i] == label_col) {
      label_idx = i;
      break;
    }
  }
  if (label_idx < 0) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Label column '", label_col, "' not found in CSV header"));
  }

  // (2) Load every column as NUMERICAL in a single scan.
  dataset::proto::DataSpecification numeric_spec;
  for (const auto& name : header) {
    auto* col = numeric_spec.add_columns();
    col->set_name(name);
    col->set_type(dataset::proto::ColumnType::NUMERICAL);
  }
  auto ds = std::make_unique<dataset::VerticalDataset>();
  // Kept minimal on purpose (2026-09-09): direct parser + 48-thread parse only.
  // Dropped after measuring: mallopt, column-parallel stats, fast labels, madvise.
  const absl::Status parsed =
      fast_csv::ParseNumericCsv(csv_path, header, numeric_spec, ds.get());
  if (!parsed.ok()) {
    LOG(WARNING) << "Block-parallel CSV parse not applicable ("
                 << parsed.message() << "); using YDF's generic reader.";
    ds = std::make_unique<dataset::VerticalDataset>();  // drop partial state
    const absl::Status load_status =
        dataset::LoadVerticalDataset("csv:" + csv_path, numeric_spec, ds.get());
    if (!load_status.ok()) return load_status;  // e.g. a non-numeric column.
  }

  const int64_t nrow = ds->nrow();
  if (nrow <= 0) return absl::InvalidArgumentError("CSV has no data rows");

  // (4) Convert the label column NUMERICAL -> CATEGORICAL from full data.
  //     (--task=regression keeps it NUMERICAL and only recomputes its stats.)
  if (!regression_label) {
  auto label_num_or = ds->numerical_column(label_idx);
  if (!label_num_or.ok()) return label_num_or.status();
  // Copy the values: ReplaceColumn destroys the underlying numerical column.
  const std::vector<float> label_vals = label_num_or.value()->values();

  std::map<float, int64_t> counts;  // value-ordered for determinism.
  int64_t label_nas = 0;
  for (float v : label_vals) {
    if (std::isnan(v)) {
      ++label_nas;
      continue;
    }
    ++counts[v];
  }
  if (counts.size() < 2) {
    return absl::FailedPreconditionError(
        "Label has fewer than 2 distinct values; not a classification label");
  }

  // Vocabulary in frequency-descending order (matches YDF), value-ascending on
  // ties (stable over the value-ordered map).
  std::vector<std::pair<float, int64_t>> vocab(counts.begin(), counts.end());
  std::stable_sort(
      vocab.begin(), vocab.end(),
      [](const std::pair<float, int64_t>& a,
         const std::pair<float, int64_t>& b) { return a.second > b.second; });

  dataset::proto::Column cat_spec;
  cat_spec.set_name(header[label_idx]);
  cat_spec.set_type(dataset::proto::ColumnType::CATEGORICAL);
  auto* cat = cat_spec.mutable_categorical();
  cat->set_is_already_integerized(false);
  cat->set_number_of_unique_values(static_cast<int64_t>(vocab.size()) + 1);
  auto& items = *cat->mutable_items();
  {
    auto& ood = items[dataset::kOutOfDictionaryItemKey];
    ood.set_index(dataset::kOutOfDictionaryItemIndex);
    ood.set_count(label_nas);
  }
  std::map<float, int32_t> value_to_index;
  int64_t most_freq_idx = dataset::kOutOfDictionaryItemIndex;
  int64_t most_freq_count = -1;
  for (size_t i = 0; i < vocab.size(); ++i) {
    const int32_t idx = static_cast<int32_t>(i) + 1;
    auto& item = items[FormatLabelKey(vocab[i].first)];
    item.set_index(idx);
    item.set_count(vocab[i].second);
    value_to_index[vocab[i].first] = idx;
    if (vocab[i].second > most_freq_count) {
      most_freq_count = vocab[i].second;
      most_freq_idx = idx;
    }
  }
  cat->set_most_frequent_value(most_freq_idx);

  auto replaced = ds->ReplaceColumn(label_idx, cat_spec);
  if (!replaced.ok()) return replaced.status();
  auto cat_col_or = ds->mutable_categorical_column(label_idx);
  if (!cat_col_or.ok()) return cat_col_or.status();
  auto* cat_col = cat_col_or.value();
  for (int64_t r = 0; r < nrow; ++r) {
    const float v = label_vals[r];
    if (std::isnan(v)) {
      cat_col->Set(r, dataset::VerticalDataset::CategoricalColumn::kNaValue);
    } else {
      cat_col->Set(r, value_to_index[v]);
    }
  }
  }  // !regression_label

  // (3) Recompute exact numerical statistics for feature columns from RAM.
  for (int col_idx = 0; col_idx < ds->data_spec().columns_size(); ++col_idx) {
    if (col_idx == label_idx && !regression_label) continue;
    auto* col_spec = ds->mutable_data_spec()->mutable_columns(col_idx);
    if (col_spec->type() != dataset::proto::ColumnType::NUMERICAL) continue;
    auto num_or = ds->numerical_column(col_idx);
    if (!num_or.ok()) continue;
    const std::vector<float>& vals = num_or.value()->values();
    double sum = 0.0, sum_sq = 0.0;
    int64_t count = 0, nas = 0;
    float min_v = std::numeric_limits<float>::infinity();
    float max_v = -std::numeric_limits<float>::infinity();
    for (float v : vals) {
      if (std::isnan(v)) {
        ++nas;
        continue;
      }
      sum += v;
      sum_sq += static_cast<double>(v) * v;
      ++count;
      min_v = std::min(min_v, v);
      max_v = std::max(max_v, v);
    }
    auto* num = col_spec->mutable_numerical();
    if (count > 0) {
      const double mean = sum / count;
      double var = sum_sq / count - mean * mean;
      if (var < 0) var = 0;
      num->set_mean(mean);
      num->set_standard_deviation(std::sqrt(var));
      num->set_min_value(min_v);
      num->set_max_value(max_v);
    }
    col_spec->set_count_nas(nas);
  }

  ds->mutable_data_spec()->set_created_num_rows(nrow);
  return ds;
}

}  // namespace single_pass_csv

// --categorical_columns: dataspec guide typing those columns CATEGORICAL, every
// other column NUMERICAL and the label as the task needs. Names are matched
// whole (std::regex_match), so regex metacharacters are escaped.
absl::StatusOr<dataset::proto::DataSpecificationGuide> CategoricalGuide(
    const std::string& csv_path, const std::string& label_col,
    const bool regression_label, const std::string& categorical_flag) {
  auto header_or = single_pass_csv::ReadHeader(csv_path);
  if (!header_or.ok()) return header_or.status();
  const std::vector<std::string>& header = header_or.value();
  std::set<std::string> cats;
  for (absl::string_view c : absl::StrSplit(categorical_flag, ',', absl::SkipEmpty())) {
    const std::string name(absl::StripAsciiWhitespace(c));
    if (name == label_col) {
      return absl::InvalidArgumentError("--categorical_columns names the label " + name);
    }
    if (std::find(header.begin(), header.end(), name) == header.end()) {
      return absl::InvalidArgumentError(absl::StrCat(
          "--categorical_columns: column '", name, "' not in ", csv_path));
    }
    cats.insert(name);
  }
  if (cats.empty()) return absl::InvalidArgumentError("--categorical_columns is empty");
  dataset::proto::DataSpecificationGuide guide;
  for (const auto& name : header) {
    std::string pattern;
    for (char ch : name) {
      if (std::strchr("\\^$.|?*+()[]{}", ch) != nullptr) pattern += '\\';
      pattern += ch;
    }
    auto* g = guide.add_column_guides();
    g->set_column_name_pattern(pattern);
    const bool cat = name == label_col ? !regression_label : cats.count(name) > 0;
    g->set_type(cat ? dataset::proto::ColumnType::CATEGORICAL
                    : dataset::proto::ColumnType::NUMERICAL);
  }
  LOG(INFO) << "--categorical_columns: " << cats.size() << " CATEGORICAL features: "
            << absl::StrJoin(cats, ",");
  return guide;
}

// Dataset policy: features are NaN-free. ProjectionEvaluator::Evaluate has no
// NaN check, so NaN cells stop the run unless --allow_nan_features.
absl::Status CheckNoNanFeatures(const dataset::proto::DataSpecification& spec,
                                const std::string& label_col) {
  if (absl::GetFlag(FLAGS_allow_nan_features)) return absl::OkStatus();
  int64_t total = 0;
  std::vector<std::string> cols;
  for (const auto& col : spec.columns()) {
    if (col.name() == label_col ||
        (col.type() != dataset::proto::ColumnType::NUMERICAL &&
         col.type() != dataset::proto::ColumnType::CATEGORICAL) ||
        col.count_nas() == 0) {
      continue;
    }
    total += col.count_nas();
    if (cols.size() < 10) cols.push_back(absl::StrCat(col.name(), "=", col.count_nas()));
  }
  if (total == 0) return absl::OkStatus();
  return absl::FailedPreconditionError(absl::StrCat(
      total, " NaN feature cells (", absl::StrJoin(cols, ", "),
      cols.size() < 10 ? "" : ", ...",
      "): impute before training, or pass --allow_nan_features"));
}

// Same policy for a dataset loaded with a model's dataspec (the test CSV),
// whose NaN counts describe the training data: scan the cells.
absl::Status CheckNoNanFeatureCells(const dataset::VerticalDataset& ds,
                                    const std::string& label_col) {
  if (absl::GetFlag(FLAGS_allow_nan_features)) return absl::OkStatus();
  int64_t total = 0;
  std::vector<std::string> cols;
  for (int i = 0; i < ds.data_spec().columns_size(); i++) {
    const auto& col = ds.data_spec().columns(i);
    if (col.name() == label_col) continue;
    int64_t n = 0;
    if (col.type() == dataset::proto::ColumnType::NUMERICAL) {
      const auto col_or = ds.ColumnWithCastWithStatus<
          dataset::VerticalDataset::NumericalColumn>(i);
      if (!col_or.ok()) return col_or.status();
      const auto& v = col_or.value()->values();
      n = std::count_if(v.begin(), v.end(), [](float x) { return std::isnan(x); });
    } else if (col.type() == dataset::proto::ColumnType::CATEGORICAL) {
      const auto col_or = ds.ColumnWithCastWithStatus<
          dataset::VerticalDataset::CategoricalColumn>(i);
      if (!col_or.ok()) return col_or.status();
      const auto& v = col_or.value()->values();
      n = std::count(v.begin(), v.end(),
                     dataset::VerticalDataset::CategoricalColumn::kNaValue);
    } else {
      continue;
    }
    if (n == 0) continue;
    total += n;
    if (cols.size() < 10) cols.push_back(absl::StrCat(col.name(), "=", n));
  }
  if (total == 0) return absl::OkStatus();
  return absl::FailedPreconditionError(absl::StrCat(
      total, " NaN feature cells (", absl::StrJoin(cols, ", "),
      cols.size() < 10 ? "" : ", ...",
      "): impute with the training-fold mean, or pass --allow_nan_features"));
}

/* #endregion */

// --early_stopping value -> proto enum (MIN_LOSS_FINAL = the ydf.GradientBoostedTreesLearner alias).
static bool ParseEarlyStopping(
    std::string name, model::gradient_boosted_trees::proto::
                          GradientBoostedTreesTrainingConfig::EarlyStopping* out) {
  using Gbt = model::gradient_boosted_trees::proto::GradientBoostedTreesTrainingConfig;
  if (name == "MIN_LOSS_FINAL") name = "MIN_VALIDATION_LOSS_ON_FULL_MODEL";
  return Gbt::EarlyStopping_Parse(name, out);
}

// --virtual_workers: the distributed manager's ownership deal and random replica
// rankings (LoadBalancer + column_placement), filled into the proto lists in
// config_link.numerical_features() order. Optional dump in its file format.
static absl::Status SetVirtualWorkers(
    const model::proto::TrainingConfig& train_config,
    const dataset::proto::DataSpecification& data_spec,
    model::decision_tree::proto::DecisionTreeTrainingConfig* dt_config) {
  namespace dgbt = model::distributed_gradient_boosted_trees::internal;
  namespace ddt = model::distributed_decision_tree;
  const int num_workers = absl::GetFlag(FLAGS_virtual_workers);
  const float replication = absl::GetFlag(FLAGS_virtual_column_replication);
  model::proto::TrainingConfigLinking link;
  absl::Status s =
      model::AbstractLearner::LinkTrainingConfig(train_config, data_spec, &link);
  if (!s.ok()) return s;
  const std::vector<int> features(link.features().begin(), link.features().end());
  if (features.empty()) {
    return absl::InvalidArgumentError("--virtual_workers: no input features");
  }
  // Cache metadata as the distributed SPO cache writes it: max_unique_values_
  // for_discretized_numerical = 0 bins only constant columns (cost 1 + 1e-6).
  ddt::dataset_cache::proto::CacheMetadata cache_metadata;
  for (int col = 0; col < data_spec.columns_size(); col++) cache_metadata.add_columns();
  for (const int feature : features) {
    const auto& column = data_spec.columns(feature);
    if (column.type() != dataset::proto::NUMERICAL) {
      return absl::InvalidArgumentError(absl::StrCat(
          "--virtual_workers: input feature \"", column.name(), "\" is ",
          dataset::proto::ColumnType_Name(column.type()),
          ". Only NUMERICAL features are supported: the distributed ownership "
          "cost of non-numerical columns is unverified"));
    }
    auto* numerical = cache_metadata.mutable_columns(feature)->mutable_numerical();
    const bool constant = column.numerical().has_min_value() &&
                          column.numerical().has_max_value() &&
                          column.numerical().min_value() ==
                              column.numerical().max_value();
    numerical->set_discretized(constant);
    if (constant) numerical->set_num_discretized_values(1);
  }
  // The DGBT manager turns dynamic balancing off for SPO (ownership is fixed).
  ddt::proto::LoadBalancerOptions balancer_options;
  balancer_options.set_dynamic_balancing_frequency_iteration(-1);
  balancer_options.set_dynamic_balancing_frequency_seconds(-1);
  auto balancer_or = ddt::LoadBalancer::Create(features, num_workers,
                                               cache_metadata, balancer_options);
  if (!balancer_or.ok()) return balancer_or.status();
  auto& balancer = balancer_or.value();
  const int64_t seed = train_config.random_seed();
  auto rankings_or =
      dgbt::RandomReplicaRankings(seed, data_spec, features, balancer);
  if (!rankings_or.ok()) return rankings_or.status();
  const auto& rankings = rankings_or.value();
  if (replication > 0) {
    s = dgbt::SetReplicasFromRankings(replication, rankings, data_spec,
                                      features, &balancer);
    if (!s.ok()) return s;
  }
  // List w = held columns (owned + replicas), in numerical_features() order.
  auto* sos = dt_config->mutable_sparse_oblique_split();
  sos->clear_virtual_workers();
  std::vector<char> held(data_spec.columns_size());
  for (int w = 0; w < num_workers; w++) {
    std::fill(held.begin(), held.end(), 0);
    for (const int col : balancer.HeldFeaturesPerWorker(w)) held[col] = 1;
    auto* list = sos->add_virtual_workers();
    for (const int col : link.numerical_features()) {
      if (held[col]) list->add_columns(col);
    }
    LOG(INFO) << "virtual worker " << w << ": " << list->columns_size()
              << " columns (" << balancer.FeaturesPerWorker(w).size()
              << " owned)";
  }
  const std::string dump_path = absl::GetFlag(FLAGS_dump_virtual_worker_placement);
  if (!dump_path.empty()) {
    auto text_or = dgbt::FormatColumnPlacement(
        rankings, data_spec, balancer, absl::StrCat("source: random seed=", seed));
    if (!text_or.ok()) return text_or.status();
    s = file::SetContent(dump_path, text_or.value());
    if (!s.ok()) return s;
    LOG(INFO) << "Virtual-worker column placement written to " << dump_path;
  }
  return absl::OkStatus();
}

// Never silently ignore a flag (2026-11-03): an explicit flag that has no
// effect under the chosen configuration fails the run.
static void CheckNoIgnoredFlags() {
  const bool oblique = absl::GetFlag(FLAGS_feature_split_type) == "Oblique";
  const bool boosting = absl::GetFlag(FLAGS_ensemble_method) == "Boosting";
  const bool ydf = absl::GetFlag(FLAGS_ydf_defaults);
  const bool aa_budget =
      !oblique && absl::GetFlag(FLAGS_num_candidate_attributes) == 0;
  const std::string nst = absl::GetFlag(FLAGS_numerical_split_type);
  const std::string mode = absl::GetFlag(FLAGS_input_mode);
  std::vector<std::string> errors;
  auto need = [&](const absl::CommandLineFlag& flag, bool used,
                  absl::string_view when) {
    // CommandLineFlag::IsSpecifiedOnCommandLine is private in this absl.
    if (absl::flags_internal::WasPresentOnCommandLine(flag.Name()) && !used) {
      errors.push_back(absl::StrCat("--", flag.Name(), " ", when));
    }
  };
#define NEED(x, used, when) need(absl::GetFlagReflectionHandle(FLAGS_##x), used, when)
  constexpr absl::string_view kYdf = "is reset by --ydf_defaults";
  NEED(max_num_projections, !ydf && (oblique || aa_budget),
       ydf ? kYdf : "needs --feature_split_type Oblique (or Axis Aligned with "
                    "--num_candidate_attributes 0)");
  NEED(num_projections_exponent, !ydf && (oblique || aa_budget),
       ydf ? kYdf : "needs --feature_split_type Oblique (or Axis Aligned with "
                    "--num_candidate_attributes 0)");
  NEED(projection_density_factor, !ydf && oblique,
       ydf ? kYdf : "needs --feature_split_type Oblique");
  NEED(oblique_also_axis_aligned, oblique, "needs --feature_split_type Oblique");
  NEED(aa_sorting_strategy, !ydf && !oblique,
       ydf ? kYdf : "needs --feature_split_type 'Axis Aligned'");
  NEED(num_candidate_attributes, !ydf && !oblique,
       ydf ? kYdf : "needs --feature_split_type 'Axis Aligned'");
  NEED(dynamic_split_threshold, !ydf && absl::StartsWith(nst, "Dynamic"),
       ydf ? kYdf : "needs a Dynamic --numerical_split_type");
  NEED(histogram_num_bins, !ydf && nst != "Exact",
       ydf ? kYdf : "has no effect with --numerical_split_type Exact");
  NEED(shrinkage, !ydf && boosting, ydf ? kYdf : "needs --ensemble_method Boosting");
  NEED(bootstrap_training_dataset, !ydf && !boosting,
       ydf ? kYdf : "needs --ensemble_method Bagging");
  // =false is allowed anywhere: GBT computes no OOB either (table8 argv).
  NEED(compute_oob_performances,
       !absl::GetFlag(FLAGS_compute_oob_performances) || (!ydf && !boosting),
       ydf ? kYdf : "needs --ensemble_method Bagging");
  // RF has no validation split or early stopping.
  NEED(validation_set_ratio,
       boosting && absl::GetFlag(FLAGS_validation_set_ratio) >= 0,
       boosting ? "is -1 (leave)" : "needs --ensemble_method Boosting");
  NEED(early_stopping, boosting && !absl::GetFlag(FLAGS_early_stopping).empty(),
       boosting ? "is empty (leave)" : "needs --ensemble_method Boosting");
  NEED(num_trees, !ydf, kYdf);
  NEED(tree_depth, !ydf, kYdf);
  NEED(min_examples, !ydf, kYdf);
  NEED(numerical_split_type, !ydf, kYdf);
  NEED(growing_strategy, !ydf, kYdf);
  NEED(rows, mode == "trunk", "needs --input_mode trunk");
  NEED(cols, mode == "trunk", "needs --input_mode trunk");
  NEED(label_mod, false, "is not implemented (synthetic labels are binary)");
  NEED(train_csv, mode == "csv", "needs --input_mode csv");
  NEED(test_csv, mode == "csv", "needs --input_mode csv");
  NEED(csv_single_pass_load, mode == "csv", "needs --input_mode csv");
  NEED(ds_path, mode == "tfrecord", "needs --input_mode tfrecord");
  NEED(allow_nan_features, mode == "csv" || mode == "tfrecord",
       "needs --input_mode csv or tfrecord");
  NEED(categorical_columns, mode == "csv", "needs --input_mode csv");
  const bool has_cats = !absl::GetFlag(FLAGS_categorical_columns).empty();
  NEED(oblique_categorical_axis_aligned, oblique && has_cats,
       "needs --feature_split_type Oblique and --categorical_columns");
  const int vw = absl::GetFlag(FLAGS_virtual_workers);
  NEED(virtual_workers, oblique || vw == 0, "needs --feature_split_type Oblique");
  NEED(virtual_column_replication, vw > 0, "needs --virtual_workers");
  NEED(dump_virtual_worker_placement, vw > 0, "needs --virtual_workers");
#undef NEED
  QCHECK_GE(vw, 0) << "--virtual_workers must be >= 0";
  const float vcr = absl::GetFlag(FLAGS_virtual_column_replication);
  QCHECK(vcr >= 0.f && vcr <= 1.f)
      << "--virtual_column_replication must be in [0, 1], got " << vcr;
  // Distributed SPO refuses include_axis_aligned_splits, and so do lists of size 1.
  QCHECK(vw == 0 || !absl::GetFlag(FLAGS_oblique_also_axis_aligned))
      << "--virtual_workers cannot be combined with --oblique_also_axis_aligned "
         "(distributed sparse oblique splits refuse it too)";
  QCHECK(vw == 0 || !has_cats)
      << "--virtual_workers needs NUMERICAL features only: the distributed "
         "ownership cost of categorical columns is unverified";
  // Sparse oblique projects NUMERICAL columns only: mixed models are opt-in.
  QCHECK(!has_cats || !oblique || absl::GetFlag(FLAGS_oblique_categorical_axis_aligned))
      << "--categorical_columns with --feature_split_type Oblique: sparse oblique "
         "cannot project categorical columns. Use 'Axis Aligned', or opt in to "
         "axis-aligned categorical splits with --oblique_categorical_axis_aligned";
  const float vsr = absl::GetFlag(FLAGS_validation_set_ratio);
  QCHECK(vsr == -1.f || (vsr >= 0.f && vsr < 1.f))
      << "--validation_set_ratio must be -1 or in [0, 1), got " << vsr;
  model::gradient_boosted_trees::proto::GradientBoostedTreesTrainingConfig::
      EarlyStopping es;
  QCHECK(absl::GetFlag(FLAGS_early_stopping).empty() ||
         ParseEarlyStopping(absl::GetFlag(FLAGS_early_stopping), &es))
      << "--early_stopping: unknown value '" << absl::GetFlag(FLAGS_early_stopping)
      << "' (NONE, MIN_LOSS_FINAL, VALIDATION_LOSS_INCREASE or a proto enum name)";
  QCHECK(errors.empty()) << "Flags given on the command line have no effect "
                            "in this configuration: "
                         << absl::StrJoin(errors, "; ");
}

int main(int argc, char** argv) {
  const auto t_main_start = std::chrono::high_resolution_clock::now();
  absl::ParseCommandLine(argc, argv);
  CheckNoIgnoredFlags();
  if (std::getenv("RM_MAX_ROWS") == nullptr) {
    setenv("RM_MAX_ROWS", "5000", /*overwrite=*/0);
  }
  // The RF learner has a benchmark shortcut that exit(0)s right after the
  // training block (skipping model finalization + return) to speed up
  // pure-runtime experiments. Any post-training use of the returned model needs
  // it disabled: held-out test evaluation (--test_csv) or model saving
  // (--model_out_dir). GBT has no such shortcut, so this only affects RF.
  if (!absl::GetFlag(FLAGS_test_csv).empty() ||
      !absl::GetFlag(FLAGS_model_out_dir).empty()) {
    setenv("NO_EARLY_EXIT", "1", /*overwrite=*/1);
  }
  dataset::RowMajorFeatureMatrix::SetActive(nullptr);
  const auto mode = absl::GetFlag(FLAGS_input_mode);

  // Validate required input_mode flag
  if (mode.empty()) {
    std::cerr << "Error: --input_mode is required. Use csv, synthetic, or tfrecord.\n";
    return 1;
  }

  dataset::proto::DataSpecification data_spec;
  std::unique_ptr<dataset::VerticalDataset> tf_ds;
  dataset::VerticalDataset* ds_ptr = nullptr;
  std::string csv_path;
  std::string label_col;

  // 1) Prepare data source based on mode
  const bool print_params_only = absl::GetFlag(FLAGS_print_params_only);
  if (print_params_only) {
    LOG(INFO) << "--print_params_only: no dataset load";
  } else if (mode == "csv") {
    csv_path = absl::GetFlag(FLAGS_train_csv);
    label_col = absl::GetFlag(FLAGS_label_col);

    // Validate required CSV parameters
    if (csv_path.empty()) {
      std::cerr << "Error: --train_csv is required in csv mode.\n";
      return 1;
    }
    if (label_col.empty()) {
      std::cerr << "Error: --label_col is required in csv mode.\n";
      return 1;
    }

    bool single_pass_ok = false;
    const std::string categorical_flag = absl::GetFlag(FLAGS_categorical_columns);
    if (!categorical_flag.empty()) {
      // Two reads with an explicit per-column guide (the fast path is numeric only).
      auto guide_or = CategoricalGuide(csv_path, label_col,
                                       absl::GetFlag(FLAGS_task) == "regression",
                                       categorical_flag);
      if (!guide_or.ok()) {
        std::cerr << "Error: " << guide_or.status().message() << "\n";
        return 1;
      }
      LOG(INFO) << "Inferring DataSpec from CSV with categorical guide: " << csv_path;
      dataset::CreateDataSpec("csv:" + csv_path,
                              /*require_same_dataset_fields=*/false,
                              guide_or.value(), &data_spec);
    } else if (absl::GetFlag(FLAGS_csv_single_pass_load)) {
      LOG(INFO) << "Loading CSV in a single pass: " << csv_path;
      auto ds_or = single_pass_csv::Load(
          csv_path, label_col, absl::GetFlag(FLAGS_task) == "regression");
      if (ds_or.ok()) {
        tf_ds = std::move(ds_or.value());
        ds_ptr = tf_ds.get();
        data_spec = tf_ds->data_spec();
        single_pass_ok = true;
        LOG(INFO) << "Single-pass CSV load complete: " << tf_ds->nrow()
                  << " rows, " << data_spec.columns_size() << " columns.";
      } else {
        LOG(WARNING) << "Single-pass CSV load not applicable ("
                     << ds_or.status().message()
                     << "); falling back to two-pass inference + load.";
      }
    }

    if (!single_pass_ok && categorical_flag.empty()) {
      LOG(INFO) << "Inferring DataSpec from CSV: " << csv_path;
      dataset::proto::DataSpecificationGuide guide;
      auto* col_guide = guide.add_column_guides();
      col_guide->set_column_name_pattern(label_col);
      col_guide->set_type(absl::GetFlag(FLAGS_task) == "regression"
                              ? dataset::proto::ColumnType::NUMERICAL
                              : dataset::proto::ColumnType::CATEGORICAL);

      dataset::CreateDataSpec(
          "csv:" + csv_path,
          /*require_same_dataset_fields=*/false,
          guide,
          &data_spec);
    }
    const absl::Status nan_status = CheckNoNanFeatures(data_spec, label_col);
    if (!nan_status.ok()) {
      std::cerr << "Error: " << csv_path << ": " << nan_status.message() << "\n";
      return 1;
    }
  }
  else if (mode == "trunk") {
    std::string layout = absl::GetFlag(FLAGS_dataset_layout);
    LOG(INFO) << "Generating " << mode << " synthetic dataset: rows="
              << absl::GetFlag(FLAGS_rows)
              << ", cols=" << absl::GetFlag(FLAGS_cols)
              << ", layout=" << layout;

    label_col = "y";
    data_spec = MakeSyntheticSpec(absl::GetFlag(FLAGS_cols),
                                  absl::GetFlag(FLAGS_rows),
                                  2, label_col);

    static std::unique_ptr<dataset::RowMajorFeatureMatrix> row_major_matrix;
    dataset::RowMajorFeatureMatrix::SetActive(nullptr);

    if (layout == "column") {
      auto ds = BuildSyntheticDataset(mode, data_spec,
                                      absl::GetFlag(FLAGS_rows),
                                      absl::GetFlag(FLAGS_cols),
                                      absl::GetFlag(FLAGS_seed));
      tf_ds = std::make_unique<dataset::VerticalDataset>(std::move(ds));
      ds_ptr = tf_ds.get();
    } else if (layout == "row") {
#if defined(ROW_MAJOR_DATASET_LAYOUT)
      if (mode != "trunk") {
        std::cerr << "--dataset_layout=row only supports trunk synthetic.\n";
        return 1;
      }
      auto rm = MakeTrunkDatasetRowMajor(data_spec,
                                         absl::GetFlag(FLAGS_rows),
                                         absl::GetFlag(FLAGS_cols),
                                         absl::GetFlag(FLAGS_seed));
      tf_ds = std::move(rm.vd);
      row_major_matrix = std::move(rm.matrix);
      dataset::RowMajorFeatureMatrix::SetActive(row_major_matrix.get());
      LOG(INFO) << "Row-major matrix allocated: "
                << (row_major_matrix->bytes() / (1024.0 * 1024.0 * 1024.0))
                << " GiB";
      ds_ptr = tf_ds.get();
#else
      std::cerr << "--dataset_layout=row requires "
                   "--config=row_major_dataset_layout.\n";
      return 1;
#endif
    } else {
      std::cerr << "Unknown --dataset_layout: " << layout
                << ". Use 'column' or 'row'.\n";
      return 1;
    }
  }
  else if (mode == "tfrecord") {
    LOG(INFO) << "Reading TFRECORD";

    const std::string path = absl::GetFlag(FLAGS_ds_path);
    if (path.empty()) {
      std::cerr << "--ds_path required in tfrecord mode\n";
      return 1;
    }
    LOG(INFO) << "Loading TFRecord dataset from: " << path;
    CHECK_OK(file::GetBinaryProto(path + ".data_spec.pb", &data_spec,
                                  file::Defaults()));
    tf_ds = std::make_unique<dataset::VerticalDataset>();
    CHECK_OK(dataset::LoadVerticalDataset("tfrecord:" + path,
                                          data_spec,
                                          tf_ds.get()));
    ds_ptr = tf_ds.get();
    const absl::Status nan_status = CheckNoNanFeatures(data_spec, label_col);
    if (!nan_status.ok()) {
      std::cerr << "Error: " << path << ": " << nan_status.message() << "\n";
      return 1;
    }
  } else {
  std::cerr << "Unknown input_mode: " << mode
            << ". Use csv, trunk, or tfrecord.\n";
  return 1;
}

  // DATASET_HASH=1: fingerprint of values, types, dataspec stats and label
  // vocab, to prove a loader change is bit-identical. Slow; never in timing runs.
  MaybeLogDatasetHash(ds_ptr);

  // 2) Configure learner
  model::proto::TrainingConfig train_config;
  const bool regression_task = absl::GetFlag(FLAGS_task) == "regression";
  train_config.set_task(regression_task ? model::proto::Task::REGRESSION
                                        : model::proto::Task::CLASSIFICATION);
  train_config.set_label(label_col);

  model::proto::DeploymentConfig deploy_config;
  // GPU vs CPU is chosen at compile time via --config=oblique_gpu; the runtime
  // toggle is commented out until hybrid CPU-GPU offloading is added.
  // deploy_config.set_use_gpu(absl::GetFlag(FLAGS_use_gpu));

  /* #region Handle num_threads */
  int num_threads_flag = absl::GetFlag(FLAGS_num_threads);
  if (num_threads_flag > 0) {
    LOG(INFO) << "Running with " << num_threads_flag << " threads, as requested.";
    deploy_config.set_num_threads(num_threads_flag);

  } else if (num_threads_flag == -1) {
    // Automatically detect number of CPUs
    unsigned int cpu_count = std::thread::hardware_concurrency();
    if (cpu_count == 0) {
      cpu_count = 1;  // fallback if detection fails
    }
    LOG(INFO) << "-1 (automatic) threads requested. "
              << cpu_count << " threads set.";
    deploy_config.set_num_threads(cpu_count);

  } else {
    std::cerr << "Invalid value for --num_threads: "
              << num_threads_flag
              << ". Must be >0 for fixed threads or -1 for automatic.\n";
    return 1;
  }
  /* #endregion */

  // Configure ensemble method: Bagging (RF) or Boosting (GBT/MART)
  const std::string ensemble_method = absl::GetFlag(FLAGS_ensemble_method);
  model::decision_tree::proto::DecisionTreeTrainingConfig* dt_config;
  int num_trees = absl::GetFlag(FLAGS_num_trees);
  if (num_trees == -1) num_trees = (ensemble_method == "Boosting") ? 30 : 240;

  if (ensemble_method == "Bagging") {
    train_config.set_learner("RANDOM_FOREST");
    auto& rf = *train_config.MutableExtension(
        model::random_forest::proto::random_forest_config);
    rf.set_num_trees(num_trees);
    rf.set_bootstrap_training_dataset(absl::GetFlag(FLAGS_bootstrap_training_dataset));
    rf.set_bootstrap_size_ratio(1.0);
    rf.set_winner_take_all_inference(false);
    rf.set_compute_oob_performances(
        absl::GetFlag(FLAGS_compute_oob_performances));
    dt_config = rf.mutable_decision_tree();
  } else if (ensemble_method == "Boosting") {
    train_config.set_learner("GRADIENT_BOOSTED_TREES");
    auto& gbt = *train_config.MutableExtension(
        model::gradient_boosted_trees::proto::gradient_boosted_trees_config);
    gbt.set_num_trees(num_trees);
    gbt.set_shrinkage(absl::GetFlag(FLAGS_shrinkage));
    // Disable the validation split + early stopping so a clean AP A/B isn't
    // diluted by a withheld 10% of training data and per-tree validation
    // inference (num_trees becomes the actual tree count, not a ceiling).
    gbt.set_validation_set_ratio(0);
    gbt.set_early_stopping(
        model::gradient_boosted_trees::proto::
            GradientBoostedTreesTrainingConfig::NONE);
    dt_config = gbt.mutable_decision_tree();
  } else {
    std::cerr << "Unknown ensemble_method: " << ensemble_method
              << ". Use 'Bagging' or 'Boosting'.\n";
    return 1;
  }

  train_config.set_random_seed(absl::GetFlag(FLAGS_seed));

  // Shared decision tree config
  int tree_depth = absl::GetFlag(FLAGS_tree_depth);
  if (ensemble_method == "Boosting" && tree_depth == -1) {
    tree_depth = 6;
  }
  dt_config->set_max_depth(tree_depth);
  {
    const int min_examples_flag = absl::GetFlag(FLAGS_min_examples);
    dt_config->set_min_examples(
        min_examples_flag >= 1 ? min_examples_flag
                               : (ensemble_method == "Boosting" ? 5 : 1));
  }

  // Projection budget (also the AA candidate count). Default 2 = YDF SPO
  // default (2026-11-03). -1 = 0.5 for RF, 1 for GBT.
  const float exponent_flag = absl::GetFlag(FLAGS_num_projections_exponent);
  const float num_projections_exponent =
      exponent_flag >= 0 ? exponent_flag
                         : (ensemble_method == "Boosting" ? 1.f : .5f);
  LOG(INFO) << "num_projections_exponent = " << num_projections_exponent
            << (exponent_flag >= 0 ? " (from flag)" : " (harness default)");

  const auto growing_strategy = absl::GetFlag(FLAGS_growing_strategy);
  if (growing_strategy == "GlobalBestFirst") {
    dt_config->mutable_growing_strategy_best_first_global()->set_max_num_nodes(-1);
  } else if (growing_strategy != "Local") {
    std::cerr << "Unknown growing_strategy: " << growing_strategy
              << ". Use Local or GlobalBestFirst.\n";
    return 1;
  }

  /* #region Conditional Feature Split Type Configuration */
  const std::string feature_split_type = absl::GetFlag(FLAGS_feature_split_type);

  if (feature_split_type == "Oblique") {
    LOG(INFO) << "Configuring oblique splits";
    auto* sos = dt_config->mutable_sparse_oblique_split();
    // Flag defaults are the YDF proto defaults (2026-11-03).
    sos->set_max_num_projections(
        absl::GetFlag(FLAGS_max_num_projections));
    sos->set_projection_density_factor(
        absl::GetFlag(FLAGS_projection_density_factor));
    sos->set_num_projections_exponent(num_projections_exponent);
    const int dyn_thr = ResolveDynamicSplitThreshold();
    LOG(INFO) << "dynamic_split_threshold = " << dyn_thr
              << (absl::GetFlag(FLAGS_dynamic_split_threshold) == -2
                      ? " (build default)" : " (from flag)");
    sos->set_dynamic_split_threshold(dyn_thr);
    sos->set_include_axis_aligned_splits(absl::GetFlag(FLAGS_oblique_also_axis_aligned));
  } else if (feature_split_type == "Axis Aligned") {
    LOG(INFO) << "Using axis-aligned splits";

    // Configure sparse_oblique_split parameters to reuse GetNumProjections formula
    // This does NOT enable oblique splits - it just sets params for the calculation
    auto* sos = dt_config->mutable_sparse_oblique_split();
    sos->set_max_num_projections(absl::GetFlag(FLAGS_max_num_projections));
    sos->set_num_projections_exponent(num_projections_exponent);

    int num_numerical_features = 0;
    for (int i = 0; i < data_spec.columns_size(); ++i) {
      if (data_spec.columns(i).type() == dataset::proto::NUMERICAL) {
        num_numerical_features++;
      }
    }

    int num_candidates = model::decision_tree::GetNumProjections(
        *dt_config, num_numerical_features);
    const int nca_flag = absl::GetFlag(FLAGS_num_candidate_attributes);
    if (nca_flag == -1) {
      num_candidates = -1;  // YDF: -1 = all attributes.
    } else if (nca_flag > 0) {
      num_candidates = nca_flag;
    }
    dt_config->set_num_candidate_attributes(num_candidates);

    // Clear sparse_oblique_split so axis-aligned splits are used, not oblique
    dt_config->clear_sparse_oblique_split();

    // AA sorting strategy — see flag description for the why.
    using DTI = model::decision_tree::proto::DecisionTreeTrainingConfig_Internal;
    const std::string aa_sort = absl::GetFlag(FLAGS_aa_sorting_strategy);
    DTI::SortingStrategy strategy;
    if (aa_sort == "in_node") {
      strategy = DTI::IN_NODE;
    } else if (aa_sort == "presorted") {
      strategy = DTI::PRESORTED;
    } else if (aa_sort == "force_presorted") {
      strategy = DTI::FORCE_PRESORTED;
    } else if (aa_sort == "auto") {
      strategy = DTI::AUTO;
    } else {
      std::cerr << "Unknown aa_sorting_strategy: " << aa_sort
                << ". Use 'in_node', 'presorted', 'force_presorted', or 'auto'.\n";
      return 1;
    }
    dt_config->mutable_internal()->set_sorting_strategy(strategy);
    LOG(INFO) << "AA sorting strategy: " << aa_sort;

    LOG(INFO) << "Num Candidate Attributes: " << num_candidates;
  } else {
    std::cerr << "Unknown feature_split_type: " << feature_split_type
              << ". Use 'Axis Aligned' or 'Oblique'.\n";
    return 1;
  }
  /* #endregion */

  // Configure histogram splitting - Updated to match Yggdrasil implementation
  auto* numerical_split = dt_config->mutable_numerical_split();
  
  const std::string hist_type = absl::GetFlag(FLAGS_numerical_split_type);
  if (hist_type == "Exact") {
    numerical_split->set_type(
        model::decision_tree::proto::NumericalSplit::EXACT);
    LOG(INFO) << "Using exact splitting";
  } else if (hist_type == "Random") {
    numerical_split->set_type(
        model::decision_tree::proto::NumericalSplit::HISTOGRAM_RANDOM);
    numerical_split->set_num_candidates(absl::GetFlag(FLAGS_histogram_num_bins));
    LOG(INFO) << "Using histogram splitting: Random with "
              << absl::GetFlag(FLAGS_histogram_num_bins) << " bins";
  } else if (hist_type == "Equal Width") {
    numerical_split->set_type(
        model::decision_tree::proto::NumericalSplit::HISTOGRAM_EQUAL_WIDTH);
    numerical_split->set_num_candidates(absl::GetFlag(FLAGS_histogram_num_bins));
    LOG(INFO) << "Using histogram splitting: Equal Width with "
              << absl::GetFlag(FLAGS_histogram_num_bins) << " bins";
  } else if (hist_type == "Dynamic Random Histogram") {
    numerical_split->set_type(
    model::decision_tree::proto::NumericalSplit::DYNAMIC_RANDOM_HISTOGRAM);
    numerical_split->set_num_candidates(absl::GetFlag(FLAGS_histogram_num_bins));
    numerical_split->set_dynamic_split_threshold(ResolveDynamicSplitThreshold());
    LOG(INFO) << "numerical_split.dynamic_split_threshold = "
              << numerical_split->dynamic_split_threshold()
              << " (axis-aligned per-node EXACT fallback)";
    LOG(INFO) << "Using " << hist_type << " with "
              << absl::GetFlag(FLAGS_histogram_num_bins) << " samples";
  } else if (hist_type == "Dynamic Equal Width Histogram") {
    numerical_split->set_type(
        model::decision_tree::proto::NumericalSplit::DYNAMIC_EQUAL_WIDTH_HISTOGRAM);
    numerical_split->set_num_candidates(absl::GetFlag(FLAGS_histogram_num_bins));
    numerical_split->set_dynamic_split_threshold(ResolveDynamicSplitThreshold());
    LOG(INFO) << "numerical_split.dynamic_split_threshold = "
              << numerical_split->dynamic_split_threshold()
              << " (axis-aligned per-node EXACT fallback)";
    LOG(INFO) << "Using " << hist_type << " with "
              << absl::GetFlag(FLAGS_histogram_num_bins) << " samples";
  }
   else {
    std::cerr << "Unknown histogram type: " << hist_type 
              << ". Use 'Exact', 'Random', 'Equal Width', 'Dynamic Equal Width Histogram' or 'Dynamic Random Histogram'.\n";
    return 1;
  }




  if (absl::GetFlag(FLAGS_ydf_defaults)) {
    // Learner SetDefaultHyperParameters + proto defaults fill everything in.
    if (ensemble_method == "Boosting") {
      auto& gbt = *train_config.MutableExtension(
          model::gradient_boosted_trees::proto::gradient_boosted_trees_config);
      gbt.Clear();
      dt_config = gbt.mutable_decision_tree();
    } else {
      auto& rf = *train_config.MutableExtension(
          model::random_forest::proto::random_forest_config);
      rf.Clear();
      dt_config = rf.mutable_decision_tree();
    }
    if (feature_split_type == "Oblique") {
      dt_config->mutable_sparse_oblique_split()->set_include_axis_aligned_splits(
          absl::GetFlag(FLAGS_oblique_also_axis_aligned));
    }
    LOG(INFO) << "--ydf_defaults: hyperparameters reset to YDF defaults";
  }
  // After the --ydf_defaults clear, so they hold in both modes (Boosting only, see CheckNoIgnoredFlags).
  if (ensemble_method == "Boosting") {
    auto& gbt = *train_config.MutableExtension(
        model::gradient_boosted_trees::proto::gradient_boosted_trees_config);
    if (absl::GetFlag(FLAGS_validation_set_ratio) >= 0) {
      gbt.set_validation_set_ratio(absl::GetFlag(FLAGS_validation_set_ratio));
      LOG(INFO) << "--validation_set_ratio=" << gbt.validation_set_ratio();
    }
    if (!absl::GetFlag(FLAGS_early_stopping).empty()) {
      model::gradient_boosted_trees::proto::GradientBoostedTreesTrainingConfig::
          EarlyStopping es;
      QCHECK(ParseEarlyStopping(absl::GetFlag(FLAGS_early_stopping), &es));
      gbt.set_early_stopping(es);
      LOG(INFO) << "--early_stopping="
                << model::gradient_boosted_trees::proto::
                       GradientBoostedTreesTrainingConfig::EarlyStopping_Name(es);
    }
  }
  LOG(INFO) << "Final training config: " << train_config.ShortDebugString();
  {
    // CSV stamp: the config as trained (proto + learner defaults), not the flags.
    model::decision_tree::proto::DecisionTreeTrainingConfig dt;
    int64_t trees = 0;
    std::string vsr = "-", es = "-";  // RF: no validation split, no early stopping
    if (ensemble_method == "Boosting") {
      auto gbt = train_config.GetExtension(
          model::gradient_boosted_trees::proto::gradient_boosted_trees_config);
      CHECK_OK(model::gradient_boosted_trees::internal::SetDefaultHyperParameters(&gbt));
      dt = gbt.decision_tree();
      trees = gbt.num_trees();
      vsr = absl::StrCat(gbt.validation_set_ratio());
      es = model::gradient_boosted_trees::proto::
          GradientBoostedTreesTrainingConfig::EarlyStopping_Name(gbt.early_stopping());
    } else {
      auto rf = train_config.GetExtension(
          model::random_forest::proto::random_forest_config);
      model::decision_tree::SetDefaultHyperParameters(rf.mutable_decision_tree());
      dt = rf.decision_tree();
      trees = rf.num_trees();
    }
    const bool spo = dt.has_sparse_oblique_split();
    const auto& so = dt.sparse_oblique_split();
    auto spo_val = [spo](auto v) { return spo ? absl::StrCat(v) : std::string("-"); };
    LOG(INFO) << "effective-params: num_trees=" << trees
              << " max_depth=" << dt.max_depth()
              << " min_examples=" << dt.min_examples()
              << " num_candidate_attributes=" << dt.num_candidate_attributes()
              << " split="
              << model::decision_tree::proto::NumericalSplit::Type_Name(
                     dt.numerical_split().type())
              << " spo_exponent=" << spo_val(so.num_projections_exponent())
              << " spo_max=" << spo_val(so.max_num_projections())
              << " spo_density=" << spo_val(so.projection_density_factor())
              << " spo_min=" << spo_val(so.min_num_projections())
              << " validation_set_ratio=" << vsr << " early_stopping=" << es
              << " seed=" << train_config.random_seed()
              << " oblique_also_axis_aligned="
              << (spo ? (so.include_axis_aligned_splits() ? "true" : "false") : "-")
              << " spo_weights="
              << (!spo ? "-" : so.has_binary() ? "BINARY"
                     : so.has_continuous() ? "CONTINUOUS" : "OTHER")
              << (absl::GetFlag(FLAGS_virtual_workers) > 0
                      ? absl::StrCat(
                            " virtual_workers=",
                            absl::GetFlag(FLAGS_virtual_workers),
                            " virtual_column_replication=",
                            absl::GetFlag(FLAGS_virtual_column_replication))
                      : std::string());
  }
  if (print_params_only) return 0;

  if (absl::GetFlag(FLAGS_virtual_workers) > 0) {
    const absl::Status vw_status =
        SetVirtualWorkers(train_config, data_spec, dt_config);
    if (!vw_status.ok()) {
      std::cerr << "Error: " << vw_status.message() << "\n";
      return 1;
    }
  }

  // -----------Done Configuring Model. Start Training-----------

  std::unique_ptr<model::AbstractLearner> learner;
  CHECK_OK(model::GetLearner(train_config, &learner, deploy_config));

  // 3) Train with timing
  // Everything before this point (flag parsing, dataspec inference, synthetic
  // generation, tfrecord load). The csv/column dataset load happens inside
  // TrainWithStatus and is logged separately by abstract_learner.cc.
  {
    const std::chrono::duration<double> init_dur =
        std::chrono::high_resolution_clock::now() - t_main_start;
    LOG(INFO) << "train_oblique_forest wall-time - Loading/Init (pre-train): "
              << init_dur.count() << "s";
  }
  auto start = std::chrono::high_resolution_clock::now();
  absl::StatusOr<std::unique_ptr<model::AbstractModel>> model_or;

  if (mode == "csv") {
#if defined(ROW_MAJOR_DATASET_LAYOUT)
    std::string csv_layout = absl::GetFlag(FLAGS_dataset_layout);
    if (csv_layout == "row") {
      // Row-major from CSV: same scheme as Dynamic_Row_Col_Major but only
      // the row-major store. The VerticalDataset stays the fp32 source for
      // split application and OOB. Reuse the single-pass dataset if present.
      const auto t_load_start = std::chrono::high_resolution_clock::now();
      static std::unique_ptr<dataset::VerticalDataset> csv_ds;
      dataset::VerticalDataset* base_ds = ds_ptr;
      if (base_ds == nullptr) {
        csv_ds = std::make_unique<dataset::VerticalDataset>();
        CHECK_OK(dataset::LoadVerticalDataset("csv:" + csv_path, data_spec,
                                              csv_ds.get()));
        base_ds = csv_ds.get();
      }
      const int64_t nrow = base_ds->nrow();
      const int total_cols = base_ds->data_spec().columns_size();
      static std::unique_ptr<dataset::RowMajorFeatureMatrix> csv_rows;
      csv_rows =
          std::make_unique<dataset::RowMajorFeatureMatrix>(nrow, total_cols);
      const int mirrored = FillMatrixFromDataset(csv_rows.get(), *base_ds);
      dataset::RowMajorFeatureMatrix::SetActive(csv_rows.get());
      const std::chrono::duration<double> load_dur =
          std::chrono::high_resolution_clock::now() - t_load_start;
      LOG(INFO) << "train_oblique_forest Dataset load took: "
                << load_dur.count() << " s";
      LOG(INFO) << "Row-major CSV matrix: " << mirrored
                << " numerical columns, "
                << (csv_rows->bytes() / (1024.0 * 1024.0 * 1024.0)) << " GiB";
      model_or = learner->TrainWithStatus(*base_ds);
    } else if (csv_layout == "column") {
      if (ds_ptr != nullptr) {
        model_or = learner->TrainWithStatus(*ds_ptr);
      } else {
        model_or = learner->TrainWithStatus("csv:" + csv_path, data_spec);
      }
    } else {
      std::cerr << "Unsupported --dataset_layout for csv mode: " << csv_layout
                << ". Use 'column' or 'row'.\n";
      return 1;
    }
#else
    if (absl::GetFlag(FLAGS_dataset_layout) != "column") {
      std::cerr << "--dataset_layout=" << absl::GetFlag(FLAGS_dataset_layout)
                << " in csv mode requires "
                   "--config=row_major_dataset_layout.\n";
      return 1;
    }
    if (ds_ptr != nullptr) {
      model_or = learner->TrainWithStatus(*ds_ptr);
    } else {
      model_or = learner->TrainWithStatus("csv:" + csv_path, data_spec);
    }
#endif
  } else {
    model_or = learner->TrainWithStatus(*ds_ptr);
  }

  if (!model_or.ok()) {
    std::cerr << "Training failed: " << model_or.status().message() << std::endl;
    return 1;
  }
  auto model_ptr = std::move(model_or.value());

  auto end = std::chrono::high_resolution_clock::now();
  std::chrono::duration<double> dur = end - start;
  LOG(INFO) << "train_oblique_forest wall-time - Training + Post-Processing: " << dur.count() << "s";
  // Always logged (GBT's "Final model num-trees" needs a validation set).
  if (const auto* df = dynamic_cast<const model::DecisionForestInterface*>(model_ptr.get())) {
    LOG(INFO) << "model-num-trees:" << df->num_trees();
  }

  // 4) Save model if requested
  const std::string out_dir = absl::GetFlag(FLAGS_model_out_dir);
  if (!out_dir.empty()) {
    auto save_status = model::SaveModel(out_dir, *model_ptr);
    if (!save_status.ok()) {
      std::cerr << "Could not save model: " << save_status.message() << std::endl;
      return 1;
    }
    LOG(INFO) << "Model saved to: " << out_dir;
  }

  // 5) Optional held-out test-set evaluation (csv mode only).
  // Failure here is non-fatal: training already succeeded, so we log an error
  // and still exit 0 rather than marking the whole run as failed.
  const std::string test_csv = absl::GetFlag(FLAGS_test_csv);
  if (!test_csv.empty()) {
    if (mode != "csv") {
      LOG(ERROR) << "--test_csv is only supported in csv mode; skipping.";
    } else {
      // The row-major training mirror (if any) must not shadow inference.
      dataset::RowMajorFeatureMatrix::SetActive(nullptr);
      dataset::VerticalDataset test_ds;
      const absl::Status load_status = dataset::LoadVerticalDataset(
          "csv:" + test_csv, model_ptr->data_spec(), &test_ds);
      if (!load_status.ok()) {
        LOG(ERROR) << "Could not load test CSV '" << test_csv
                   << "': " << load_status.message();
      } else {
        // NaN test cells stop the run too (exit 1), unlike a failed load.
        const absl::Status test_nan_status =
            CheckNoNanFeatureCells(test_ds, absl::GetFlag(FLAGS_label_col));
        if (!test_nan_status.ok()) {
          std::cerr << "Error: " << test_csv << ": "
                    << test_nan_status.message() << "\n";
          return 1;
        }
        metric::proto::EvaluationOptions eval_options;
        eval_options.set_task(regression_task ? model::proto::Task::REGRESSION
                                              : model::proto::Task::CLASSIFICATION);
        utils::RandomEngine rnd(absl::GetFlag(FLAGS_seed));
        auto eval_or =
            model_ptr->EvaluateWithStatus(test_ds, eval_options, &rnd);
        if (!eval_or.ok()) {
          LOG(ERROR) << "Test-set evaluation failed: "
                     << eval_or.status().message();
        } else if (regression_task) {
          LOG(INFO) << "Test-set evaluation on " << test_csv << " ("
                    << test_ds.nrow() << " rows): test-rmse:"
                    << metric::RMSE(eval_or.value());
          auto report_or = metric::TextReport(eval_or.value());
          if (report_or.ok()) {
            LOG(INFO) << "Test-set report:\n" << report_or.value();
          }
        } else {
          const float test_acc = metric::Accuracy(eval_or.value());
          // Binary classification: both one-vs-rest ROCs carry the same
          // discrimination, so log the positive class' (last ROC's) AUC.
          // LogLoss comes from the same evaluation pass. Keep everything on
          // the one line parse_log_to_csv.py anchors on ('test-accuracy:').
          const float test_logloss = metric::LogLoss(eval_or.value());
          double test_auc = -1.0;
          const auto& eval_cls = eval_or.value().classification();
          if (eval_cls.rocs_size() > 0) {
            test_auc = eval_cls.rocs(eval_cls.rocs_size() - 1).auc();
          }
          LOG(INFO) << "Test-set evaluation on " << test_csv << " ("
                    << test_ds.nrow() << " rows): test-accuracy:" << test_acc
                    << " test-auc:" << test_auc
                    << " test-logloss:" << test_logloss;
          auto report_or = metric::TextReport(eval_or.value());
          if (report_or.ok()) {
            LOG(INFO) << "Test-set report:\n" << report_or.value();
          }
        }
      }
    }
  }

  return 0;
}
