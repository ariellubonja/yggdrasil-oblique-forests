// Per-node split-finder cost (Exact VQSort vs vectorized random histogram) by node size.
// Calls the real YDF entry points on real node row sets. Design and model:
// ariel_notes/results/2026-12-16_dynamic_histogram_microbench_design/DESIGN.md
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <random>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

#if defined(__x86_64__)
#include <x86intrin.h>
#endif
#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#endif
#include <unistd.h>

#include "absl/flags/flag.h"
#include "absl/flags/internal/parse.h"
#include "absl/flags/parse.h"
#include "absl/flags/reflection.h"
#include "absl/log/check.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_join.h"
#include "absl/strings/str_split.h"
#include "hwy/contrib/sort/vqsort.h"
#include "yggdrasil_decision_forests/dataset/data_spec.pb.h"
#include "yggdrasil_decision_forests/dataset/data_spec_inference.h"
#include "yggdrasil_decision_forests/dataset/vertical_dataset.h"
#include "yggdrasil_decision_forests/dataset/vertical_dataset_io.h"
#include "yggdrasil_decision_forests/learner/abstract_learner.h"
#include "yggdrasil_decision_forests/learner/abstract_learner.pb.h"
#include "yggdrasil_decision_forests/learner/decision_tree/decision_tree.pb.h"
#include "yggdrasil_decision_forests/learner/decision_tree/label.h"
#include "yggdrasil_decision_forests/learner/decision_tree/oblique.h"
#include "yggdrasil_decision_forests/learner/decision_tree/training.h"
#include "yggdrasil_decision_forests/learner/decision_tree/utils.h"
#include "yggdrasil_decision_forests/learner/learner_library.h"
#include "yggdrasil_decision_forests/learner/random_forest/random_forest.pb.h"
#include "yggdrasil_decision_forests/model/decision_tree/decision_tree.h"
#include "yggdrasil_decision_forests/model/random_forest/random_forest.h"
#include "yggdrasil_decision_forests/utils/random.h"

ABSL_FLAG(std::string, dataset, "synthetic", "csv | synthetic.");
ABSL_FLAG(std::string, train_csv, "", "csv: training CSV with header.");
ABSL_FLAG(std::string, label_col, "", "csv: binary label column name.");
ABSL_FLAG(int64_t, rows, 2000000, "synthetic: rows.");
ABSL_FLAG(int, cols, 32, "synthetic: numerical features.");
ABSL_FLAG(std::string, nodes, "tree", "tree (nodes of an in-process tree) | subsample.");
ABSL_FLAG(int, tree_bins, 64, "tree: histogram bins of the bank tree.");
ABSL_FLAG(int, tree_threshold, 250, "tree: dynamic_split_threshold of the bank tree.");
ABSL_FLAG(int, nodes_per_bin, 256, "Max nodes per size bin (ratio 2^(1/4)).");
ABSL_FLAG(int64_t, max_rows_per_bin, 4000000, "Max row ids per size bin (at least 1 node).");
ABSL_FLAG(int, min_node_rows, 8, "Smallest node size in the bank.");
ABSL_FLAG(int, max_node_rows, 65536, "Largest node size in the bank.");
ABSL_FLAG(int, seed, 1, "Seed for bag, tree, bank and projections.");
ABSL_FLAG(float, num_projections_exponent, 0.5f, "SPAA RF profile default.");
ABSL_FLAG(int, max_num_projections, 1000, "SPAA RF profile default.");
ABSL_FLAG(float, projection_density_factor, 1.5f, "SPAA RF profile default.");
ABSL_FLAG(std::string, level, "EvaluateProjection",
          "Comma list of EvaluateProjection (finder call per projection) and FindBestConditionOblique "
          "(whole oblique split search per node).");
ABSL_FLAG(std::string, arms, "exact,hist64,hist256",
          "Comma list of exact, hist64, hist256, ew64, ew256 (Equal Width). Builds with FINDER_HOOKS also take "
          "scalar64, scalar256 (std::upper_bound) and <histogram arm>_lookup (time inside the bin lookup only). "
          "All but exact, hist64 and hist256 run at the EvaluateProjection level only.");
ABSL_FLAG(std::string, ap, "real", "EvaluateProjection level, comma list: real (Evaluate before each call) | none (precomputed slab).");
ABSL_FLAG(std::string, arm_order, "alternate", "alternate (new arm order per node) | blocked (one arm per bin).");
ABSL_FLAG(std::string, threads, "1", "Comma list of replica counts; 'nproc' = all hardware threads.");
ABSL_FLAG(int, passes, 5, "Passes over the bank; median per node.");
ABSL_FLAG(int, warmup_nodes, 8, "Untimed nodes at the start of each bin.");
ABSL_FLAG(std::string, out_dir, "", "Output directory (required, never /tmp for real runs).");
ABSL_FLAG(bool, tune, false, "Print parity per histogram arm for every cell.");

namespace ydf = yggdrasil_decision_forests;
namespace dt = ydf::model::decision_tree;

#ifdef FINDER_HOOKS  // defined in training.cc by finder_hooks.patch
namespace yggdrasil_decision_forests::model::decision_tree {
extern bool g_hook_force_scalar_binner;
extern bool g_hook_time_lookup;
extern uint64_t g_hook_lookup_ticks;
extern uint64_t g_hook_lookup_blocks;
}  // namespace yggdrasil_decision_forests::model::decision_tree
#endif

using ydf::dataset::UnsignedExampleIdx;
using ydf::dataset::VerticalDataset;

namespace {

/* #region Timer */
#if defined(__x86_64__)
inline uint64_t Tick() {
  _mm_lfence();
  const uint64_t t = __rdtsc();
  _mm_lfence();
  return t;
}
#else
inline uint64_t Tick() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}
#endif

double CalibrateTicksPerNs() {
#if defined(__x86_64__)
  const auto c0 = std::chrono::steady_clock::now();
  const uint64_t t0 = Tick();
  while (std::chrono::steady_clock::now() - c0 < std::chrono::milliseconds(300)) {
  }
  const uint64_t t1 = Tick();
  const double ns = std::chrono::duration<double, std::nano>(
                        std::chrono::steady_clock::now() - c0)
                        .count();
  return (t1 - t0) / ns;
#else
  return 1.0;
#endif
}

double EmptyRegionTicks() {
  std::vector<uint64_t> d(200001);
  for (auto& x : d) {
    const uint64_t a = Tick();
    x = Tick() - a;
  }
  std::nth_element(d.begin(), d.begin() + d.size() / 2, d.end());
  return static_cast<double>(d[d.size() / 2]);
}
/* #endregion */

uint64_t Mix(uint64_t x) {  // splitmix64
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}
uint64_t Seed(uint64_t a, uint64_t b, uint64_t c, uint64_t d = 0) {
  return Mix(Mix(Mix(Mix(a) ^ b) ^ c) ^ d);
}

std::vector<std::string> SplitList(const std::string& s) {
  std::vector<std::string> out = absl::StrSplit(s, ',', absl::SkipEmpty());
  return out;
}

bool Specified(const char* name) {  // IsSpecifiedOnCommandLine is private in this absl
  return absl::flags_internal::WasPresentOnCommandLine(name);
}

[[noreturn]] void Fail(const std::string& msg) {
  fprintf(stderr, "finder_microbench: %s\n", msg.c_str());
  exit(2);
}

/* #region Dataset */
struct Data {
  VerticalDataset ds;  // the materialized bag when nodes=tree, else the raw dataset
  int label_idx = -1;
  std::string name;
};

VerticalDataset LoadCsv(const std::string& path, const std::string& label) {
  ydf::dataset::proto::DataSpecificationGuide guide;
  guide.mutable_default_column_guide()->set_type(ydf::dataset::proto::NUMERICAL);
  auto* g = guide.add_column_guides();
  g->set_column_name_pattern(absl::StrCat("^", label, "$"));
  g->set_type(ydf::dataset::proto::CATEGORICAL);
  const std::string typed = absl::StrCat("csv:", path);
  auto spec = ydf::dataset::CreateDataSpec(typed, guide);
  CHECK_OK(spec.status());
  VerticalDataset ds;
  CHECK_OK(ydf::dataset::LoadVerticalDataset(typed, *spec, &ds));
  return ds;
}

// Trunk-like Gaussians, label from a sparse linear signal plus noise.
VerticalDataset MakeSynthetic(int64_t rows, int cols, uint64_t seed) {
  VerticalDataset ds;
  for (int c = 0; c < cols; ++c) {
    auto col = ds.AddColumn(absl::StrCat("f", c), ydf::dataset::proto::NUMERICAL);
    CHECK_OK(col.status());
    (*col)->mutable_numerical()->set_mean(0.0);
  }
  auto lbl = ds.AddColumn("label", ydf::dataset::proto::CATEGORICAL);
  CHECK_OK(lbl.status());
  (*lbl)->mutable_categorical()->set_is_already_integerized(true);
  (*lbl)->mutable_categorical()->set_number_of_unique_values(3);
  CHECK_OK(ds.CreateColumnsFromDataspec());
  std::mt19937_64 rng(seed);
  std::normal_distribution<float> nd(0.f, 1.f);
  std::vector<float> signal(rows, 0.f);
  for (int c = 0; c < cols; ++c) {
    auto* v = ds.MutableColumnWithCastWithStatus<VerticalDataset::NumericalColumn>(c)
                  .value()
                  ->mutable_values();
    v->resize(rows);
    const float w = c < 8 ? 1.f / (1 + c) : 0.f;
    for (int64_t r = 0; r < rows; ++r) {
      (*v)[r] = nd(rng);
      signal[r] += w * (*v)[r];
    }
  }
  auto* l = ds.MutableColumnWithCastWithStatus<VerticalDataset::CategoricalColumn>(cols)
                .value()
                ->mutable_values();
  l->resize(rows);
  for (int64_t r = 0; r < rows; ++r) (*l)[r] = (signal[r] + nd(rng) > 0.f) ? 2 : 1;
  ds.set_nrow(rows);
  return ds;
}
/* #endregion */

/* #region Configs */
struct Configs {
  ydf::model::proto::TrainingConfig train;
  ydf::model::proto::TrainingConfigLinking link;
  dt::proto::DecisionTreeTrainingConfig base;  // defaulted, SPAA RF profile
  int num_projections = 0;
};

void FillDtConfig(dt::proto::DecisionTreeTrainingConfig* d) {
  d->set_max_depth(-1);
  d->set_min_examples(1);
  auto* sos = d->mutable_sparse_oblique_split();
  sos->set_num_projections_exponent(absl::GetFlag(FLAGS_num_projections_exponent));
  sos->set_max_num_projections(absl::GetFlag(FLAGS_max_num_projections));
  sos->set_projection_density_factor(absl::GetFlag(FLAGS_projection_density_factor));
  sos->set_include_axis_aligned_splits(false);
}

Configs MakeConfigs(const VerticalDataset& ds, int label_idx) {
  Configs c;
  c.train.set_learner("RANDOM_FOREST");
  c.train.set_task(ydf::model::proto::CLASSIFICATION);
  c.train.set_label(ds.data_spec().columns(label_idx).name());
  c.link.set_label(label_idx);
  for (int i = 0; i < ds.data_spec().columns_size(); ++i) {
    if (i == label_idx) continue;
    if (ds.data_spec().columns(i).type() != ydf::dataset::proto::NUMERICAL) {
      Fail(absl::StrCat("column ", ds.data_spec().columns(i).name(), " is not NUMERICAL"));
    }
    c.link.add_numerical_features(i);
    c.link.add_features(i);
  }
  FillDtConfig(&c.base);
  dt::SetDefaultHyperParameters(&c.base);
  dt::SetInternalDefaultHyperParameters(c.train, c.link, ds.data_spec(), &c.base);
  c.num_projections = dt::GetNumProjections(c.base, c.link.numerical_features_size());
  return c;
}

enum Arm { kExact = 0, kHist64 = 1, kHist256 = 2, kEw64 = 3, kEw256 = 4, kScalar64 = 5, kScalar256 = 6,
           kLookup = 7,  // kLookup + a = lookup-only time of arm a (a >= kHist64)
           kNumArms = kLookup + 7 };
const char* kArmName[] = {"exact", "hist64", "hist256", "ew64", "ew256", "scalar64", "scalar256", "-", "hist64_lookup",
                          "hist256_lookup", "ew64_lookup", "ew256_lookup", "scalar64_lookup", "scalar256_lookup"};
static_assert(sizeof(kArmName) / sizeof(kArmName[0]) == kNumArms);
bool IsLookup(Arm a) { return a >= kLookup; }
Arm BaseArm(Arm a) { return IsLookup(a) ? static_cast<Arm>(a - kLookup) : a; }
bool IsEqualWidth(Arm a) { return BaseArm(a) == kEw64 || BaseArm(a) == kEw256; }
bool IsScalar(Arm a) { return BaseArm(a) == kScalar64 || BaseArm(a) == kScalar256; }
int ArmBins(Arm a) {
  const Arm b = BaseArm(a);
  return b == kHist64 || b == kEw64 || b == kScalar64 ? 64 : 256;
}
using ArmTicks = std::array<double, kNumArms>;

// EvaluateProjection level: what the driver passes to EvaluateProjection after its downgrade.
dt::proto::DecisionTreeTrainingConfig ArmConfigEval(const Configs& c, Arm a) {
  auto d = c.base;
  auto* ns = d.mutable_numerical_split();
  if (a == kExact) {
    ns->set_type(dt::proto::NumericalSplit::EXACT);
  } else if (IsEqualWidth(a)) {  // the harness's 'Equal Width' type
    ns->set_type(dt::proto::NumericalSplit::HISTOGRAM_EQUAL_WIDTH);
    ns->set_num_candidates(ArmBins(a));
  } else {
    ns->set_type(dt::proto::NumericalSplit::DYNAMIC_RANDOM_HISTOGRAM);
    ns->set_num_candidates(ArmBins(a));
  }
  return d;
}

// FindBestConditionOblique level: Dynamic type, threshold forced so the driver's own downgrade picks the arm.
dt::proto::DecisionTreeTrainingConfig ArmConfigNode(const Configs& c, Arm a) {
  auto d = c.base;
  auto* ns = d.mutable_numerical_split();
  ns->set_type(dt::proto::NumericalSplit::DYNAMIC_RANDOM_HISTOGRAM);
  ns->set_num_candidates(a == kHist256 ? 256 : 64);
  const int thr = a == kExact ? INT_MAX : 0;
  ns->set_dynamic_split_threshold(thr);
  d.mutable_sparse_oblique_split()->set_dynamic_split_threshold(thr);
  return d;
}

std::string BinnerName(Arm a) {
  if (a == kExact) return "-";
  // The Equal Width kernel is a build choice of training.cc: see the run log.
  if (IsEqualWidth(a)) return ArmBins(a) == 64 ? "equal_width_64" : "equal_width_256";
  if (IsScalar(a)) return ArmBins(a) == 64 ? "scalar_64" : "scalar_256";
#if defined(__x86_64__) && !defined(DISABLE_STD_UPPER_BOUND_VECTORIZATION)
  if (ArmBins(a) == 64 && __builtin_cpu_supports("avx2")) return "avx2_64";
  if (ArmBins(a) == 256 && __builtin_cpu_supports("avx512f")) return "avx512_256";
#endif
  return ArmBins(a) == 64 ? "scalar_64" : "scalar_256";
}

std::string SortName(Arm a) {
  if (a != kExact) return "-";
#ifdef EXACT_STD_SORT
  return "std_sort";
#else
  return "vqsort";
#endif
}
/* #endregion */

/* #region Node bank */
struct Node {
  std::vector<UnsignedExampleIdx> rows;  // sorted, duplicates adjacent
  int depth = -1;
  int bin = 0;
  int64_t distinct = 0;
  double frac_label2 = 0;
};

struct Bins {
  int min_rows, max_rows, count;
  int Of(int64_t n) const {
    if (n < min_rows || n > max_rows) return -1;
    return static_cast<int>(std::floor(4.0 * std::log2(double(n) / min_rows) + 1e-9));
  }
  double Lo(int b) const { return min_rows * std::pow(2.0, b / 4.0); }
  double Hi(int b) const { return min_rows * std::pow(2.0, (b + 1) / 4.0); }
  int Capacity(int b) const {
    const int64_t by_rows = absl::GetFlag(FLAGS_max_rows_per_bin) / std::max<int64_t>(1, Lo(b));
    return static_cast<int>(std::max<int64_t>(
        1, std::min<int64_t>(absl::GetFlag(FLAGS_nodes_per_bin), by_rows)));
  }
};

void FinishNode(Node* nd, const std::vector<int32_t>& labels) {
  int64_t two = 0, distinct = 0;
  for (size_t i = 0; i < nd->rows.size(); ++i) {
    two += labels[nd->rows[i]] == 2;
    distinct += i == 0 || nd->rows[i] != nd->rows[i - 1];
  }
  nd->distinct = distinct;
  nd->frac_label2 = nd->rows.empty() ? 0 : double(two) / nd->rows.size();
}

// Trains one full-depth Dynamic tree (bootstrap off) on the materialized bag.
std::unique_ptr<ydf::model::AbstractModel> TrainBankTree(const VerticalDataset& bag,
                                                         const Configs& c) {
  auto tc = c.train;
  tc.set_random_seed(absl::GetFlag(FLAGS_seed));
  auto& rf = *tc.MutableExtension(ydf::model::random_forest::proto::random_forest_config);
  rf.set_num_trees(1);
  rf.set_bootstrap_training_dataset(false);
  rf.set_winner_take_all_inference(false);
  rf.set_compute_oob_performances(false);
  auto* d = rf.mutable_decision_tree();
  FillDtConfig(d);
  const int thr = absl::GetFlag(FLAGS_tree_threshold);
  d->mutable_sparse_oblique_split()->set_dynamic_split_threshold(thr);
  d->mutable_numerical_split()->set_type(dt::proto::NumericalSplit::DYNAMIC_RANDOM_HISTOGRAM);
  d->mutable_numerical_split()->set_num_candidates(absl::GetFlag(FLAGS_tree_bins));
  d->mutable_numerical_split()->set_dynamic_split_threshold(thr);
  setenv("NO_EARLY_EXIT", "1", 1);  // else random_forest.cc exit(0)s after training
  std::unique_ptr<ydf::model::AbstractLearner> learner;
  CHECK_OK(ydf::model::GetLearner(tc, &learner));
  learner->mutable_deployment()->set_num_threads(1);
  auto model = learner->TrainWithStatus(bag);
  CHECK_OK(model.status());
  return std::move(model).value();
}

// Routes all bag rows down the tree; reservoir-samples nodes per size bin; dumps the node histogram.
std::vector<Node> BankFromTree(const VerticalDataset& bag, const dt::DecisionTree& tree,
                               const std::vector<int32_t>& labels, const Bins& bins,
                               const std::string& hist_path) {
  std::vector<UnsignedExampleIdx> buf(bag.nrow()), tmp;
  std::iota(buf.begin(), buf.end(), 0);
  std::vector<std::vector<Node>> per_bin(bins.count);
  std::vector<int64_t> seen(bins.count, 0);
  std::mt19937_64 rng(Seed(absl::GetFlag(FLAGS_seed), 11, 0));
  std::map<std::pair<int, int64_t>, int64_t> hist;  // (is_leaf, size) -> count
  int64_t mismatches = 0;
  struct Item { const dt::NodeWithChildren* n; size_t off, len; int depth; };
  std::vector<Item> stack = {{&tree.root(), 0, buf.size(), 0}};
  while (!stack.empty()) {
    const Item it = stack.back();
    stack.pop_back();
    const auto& node = it.n->node();
    const int64_t expect = it.n->IsLeaf()
        ? node.num_pos_training_examples_without_weight()
        : node.condition().num_training_examples_without_weight();
    mismatches += expect != static_cast<int64_t>(it.len);
    hist[{it.n->IsLeaf() ? 1 : 0, static_cast<int64_t>(it.len)}]++;
    const int b = bins.Of(it.len);
    if (b >= 0) {
      const int cap = bins.Capacity(b);
      const int64_t k = seen[b]++;
      int slot = -1;
      if (k < cap) {
        per_bin[b].emplace_back();
        slot = per_bin[b].size() - 1;
      } else {
        const int64_t j = std::uniform_int_distribution<int64_t>(0, k)(rng);
        if (j < cap) slot = j;
      }
      if (slot >= 0) {
        Node& nd = per_bin[b][slot];
        nd.rows.assign(buf.begin() + it.off, buf.begin() + it.off + it.len);
        nd.depth = it.depth;
        nd.bin = b;
        FinishNode(&nd, labels);
      }
    }
    if (it.n->IsLeaf()) continue;
    // Stable partition: neg rows first, pos rows after; both stay sorted.
    tmp.clear();
    size_t w = it.off;
    for (size_t i = it.off; i < it.off + it.len; ++i) {
      auto pos = dt::EvalCondition(node.condition(), bag, buf[i]);
      CHECK_OK(pos.status());
      if (*pos) tmp.push_back(buf[i]); else buf[w++] = buf[i];
    }
    std::copy(tmp.begin(), tmp.end(), buf.begin() + w);
    const size_t nneg = w - it.off;
    stack.push_back({it.n->neg_child(), it.off, nneg, it.depth + 1});
    stack.push_back({it.n->pos_child(), w, it.len - nneg, it.depth + 1});
  }
  if (mismatches > 0) {
    Fail(absl::StrCat("routing self-check failed: ", mismatches,
                      " nodes whose routed size differs from the stored training size"));
  }
  std::ofstream h(hist_path);
  h << "tree,is_leaf,num_examples,count\n";
  for (const auto& [k, v] : hist) h << 0 << "," << k.first << "," << k.second << "," << v << "\n";
  std::vector<Node> bank;
  for (auto& v : per_bin) for (auto& nd : v) bank.push_back(std::move(nd));
  return bank;
}

// m distinct rows, each repeated k ~ zero-truncated Poisson(1) times (bootstrap multiplicity).
std::vector<Node> BankFromSubsample(int64_t nrow, const std::vector<int32_t>& labels,
                                    const Bins& bins) {
  std::mt19937_64 rng(Seed(absl::GetFlag(FLAGS_seed), 13, 0));
  std::poisson_distribution<int> pois(1.0);
  std::vector<Node> bank;
  for (int b = 0; b < bins.count; ++b) {
    for (int k = 0; k < bins.Capacity(b); ++k) {
      const double target = std::exp(std::uniform_real_distribution<double>(
          std::log(bins.Lo(b)), std::log(bins.Hi(b)))(rng));
      const int64_t m = std::max<int64_t>(1, std::llround(target / 1.582));
      std::vector<UnsignedExampleIdx> pick;
      std::unordered_set<int64_t> used;
      std::uniform_int_distribution<int64_t> u(0, nrow - 1);
      while (static_cast<int64_t>(pick.size()) < std::min(m, nrow)) {
        const int64_t r = u(rng);
        if (used.insert(r).second) pick.push_back(r);
      }
      hwy::VQSort(pick.data(), pick.size(), hwy::SortAscending());
      Node nd;
      for (auto r : pick) {
        int rep;
        do rep = pois(rng); while (rep == 0);
        nd.rows.insert(nd.rows.end(), rep, r);
      }
      const int nb = bins.Of(nd.rows.size());
      if (nb < 0) continue;
      nd.bin = nb;
      FinishNode(&nd, labels);
      bank.push_back(std::move(nd));
    }
  }
  return bank;
}
/* #endregion */

/* #region Measurement */
struct Cell {
  bool node;  // false: EvaluateProjection level, true: FindBestConditionOblique level
  int threads;
  std::string ap;  // EvaluateProjection level only
};

constexpr char kLevelEval[] = "EvaluateProjection";
constexpr char kLevelNode[] = "FindBestConditionOblique";
const char* LevelName(const Cell& c) { return c.node ? kLevelNode : kLevelEval; }

struct Shared {
  const VerticalDataset* ds;
  const std::vector<int32_t>* labels;
  const Configs* cfg;
  const std::vector<Node>* bank;
  std::vector<std::vector<int>> nodes_of_bin;
  std::vector<Arm> arms;
  std::vector<dt::proto::DecisionTreeTrainingConfig> arm_cfg;  // indexed by Arm
  bool blocked = false;
  int passes = 5, warmup = 8;
  double empty_ticks = 0;
};

// ticks[pass][node][arm] (EvaluateProjection level: summed over the P calls), invalid[node].
struct ThreadResult {
  std::vector<std::vector<ArmTicks>> ticks;
  std::vector<int> invalid;
};

class Worker {
 public:
  Worker(const Shared& s, const Cell& c, int tid)
      : s_(s), c_(c), tid_(tid),
        evaluator_(*s.ds, s.cfg->link.numerical_features()),
        density_(std::clamp(s.cfg->base.sparse_oblique_split().projection_density_factor() /
                                s.cfg->link.numerical_features_size(), 0.f, 1.f)) {}

  void Run(std::atomic<int>* barrier, int total, ThreadResult* out) {
    const auto& bank = *s_.bank;
    out->ticks.assign(s_.passes, std::vector<ArmTicks>(bank.size(), ArmTicks{}));
    out->invalid.assign(bank.size(), 0);
    const int nb = s_.nodes_of_bin.size();
    const int start = (static_cast<int64_t>(tid_) * nb) / std::max(1, total);
    barrier->fetch_add(1);
    while (barrier->load() < total) {
    }
    for (int pass = 0; pass < s_.passes; ++pass) {
      std::mt19937_64 order_rng(Seed(absl::GetFlag(FLAGS_seed), 17, tid_, pass));
      for (int bi = 0; bi < nb; ++bi) {
        std::vector<int> ids = s_.nodes_of_bin[(start + bi) % nb];
        if (ids.empty()) continue;
        std::shuffle(ids.begin(), ids.end(), order_rng);
        const int w = std::min<int>(s_.warmup, ids.size());
        if (s_.blocked) {
          for (Arm a : s_.arms) {
            for (int i = 0; i < w; ++i) Measure(ids[i], a, pass, false, out);
            for (int id : ids) out->ticks[pass][id][a] = Measure(id, a, pass, true, out);
          }
        } else {
          std::vector<Arm> arms = s_.arms;
          for (int i = 0; i < w; ++i)
            for (Arm a : arms) Measure(ids[i], a, pass, false, out);
          for (int id : ids) {
            std::shuffle(arms.begin(), arms.end(), order_rng);
            for (Arm a : arms) out->ticks[pass][id][a] = Measure(id, a, pass, true, out);
          }
        }
      }
    }
  }

 private:
  void PrepareNode(int id) {
    if (id == prepared_) return;
    const Node& nd = (*s_.bank)[id];
    labels_ = dt::ExtractLabels(LabelStats(), nd.rows);
    dense_.resize(nd.rows.size());
    std::iota(dense_.begin(), dense_.end(), 0);
    prepared_ = id;
  }

  dt::ClassificationLabelStats LabelStats() const {
    dt::ClassificationLabelStats ls(*s_.labels);
    ls.num_label_classes = 3;
    return ls;
  }

  double Measure(int id, Arm a, int pass, bool timed, ThreadResult* out) {
    const Node& nd = (*s_.bank)[id];
    PrepareNode(id);
    dt::ClassificationLabelStats ls = LabelStats();
    ls.label_distribution.SetNumClasses(3);
    for (int32_t l : labels_) ls.label_distribution.Add(l, 1.0);
    condition_.Clear();
    proj_rng_.seed(Seed(absl::GetFlag(FLAGS_seed), 23, id, pass));
    bin_rng_.seed(Seed(absl::GetFlag(FLAGS_seed), 29, id, pass));
    const auto& d = s_.arm_cfg[a];
#ifdef FINDER_HOOKS
    dt::g_hook_force_scalar_binner = IsScalar(a);
    dt::g_hook_time_lookup = IsLookup(a);
    dt::g_hook_lookup_ticks = dt::g_hook_lookup_blocks = 0;
#endif
    if (c_.node) {
      const uint64_t t0 = Tick();
      auto r = dt::FindBestConditionOblique(*s_.ds, nd.rows, empty_w_, s_.cfg->train,
                                            s_.cfg->link, d, parent_, internal_, ls,
                                            std::nullopt, &condition_, &proj_rng_, &cache_);
      const uint64_t t1 = Tick();
      CHECK_OK(r.status());
      return timed ? double(t1 - t0) : 0;
    }
    const int P = s_.cfg->num_projections;
    const size_t n = nd.rows.size();
    const bool count_invalid = timed && pass == 0 && tid_ == 0;
    if (c_.ap == "none") {  // precompute all P slices, then call back to back
      slab_.resize(P * n);
      projs_.resize(P);
      mono_.resize(P);
      for (int p = 0; p < P; ++p) {
        dt::internal::SampleProjection(s_.cfg->link.numerical_features(), d,
                                       s_.ds->data_spec(), s_.cfg->link, density_,
                                       &projs_[p], &mono_[p], &proj_rng_);
        CHECK_OK(evaluator_.Evaluate(projs_[p], nd.rows, &values_));
        std::copy(values_.begin(), values_.end(), slab_.begin() + p * n);
        if (count_invalid) out->invalid[id] += IsConstant(values_);
      }
    }
    double total = 0;
    for (int p = 0; p < P; ++p) {
      absl::Span<const float> vals;
      int8_t mono;
      int first_attr;
      if (c_.ap == "none") {
        vals = absl::MakeConstSpan(slab_.data() + p * n, n);
        mono = mono_[p];
        first_attr = projs_[p].front().attribute_idx;
      } else {
        dt::internal::SampleProjection(s_.cfg->link.numerical_features(), d,
                                       s_.ds->data_spec(), s_.cfg->link, density_,
                                       &proj_, &mono, &proj_rng_);
        CHECK_OK(evaluator_.Evaluate(proj_, nd.rows, &values_));
        if (count_invalid) out->invalid[id] += IsConstant(values_);
        vals = absl::MakeConstSpan(values_);
        first_attr = proj_.front().attribute_idx;
      }
      const uint64_t t0 = Tick();
      auto r = dt::EvaluateProjection(d, ls, dense_, empty_w_, labels_, vals, internal_,
                                      first_attr, constraints_, mono, &condition_, &cache_,
                                      &bin_rng_);
      const uint64_t t1 = Tick();
      CHECK_OK(r.status());
      total += double(t1 - t0);
    }
#ifdef FINDER_HOOKS
    if (IsLookup(a)) {  // one timed region per block of 512 values, minus the cost of an empty region
      total = std::max(0.0, double(dt::g_hook_lookup_ticks) - s_.empty_ticks * dt::g_hook_lookup_blocks);
    }
#endif
    return timed ? total : 0;
  }

  static int IsConstant(const std::vector<float>& v) {
    if (v.empty()) return 1;
    const auto [mn, mx] = std::minmax_element(v.begin(), v.end());
    return *mn == *mx;
  }

  const Shared& s_;
  const Cell& c_;
  const int tid_;
  dt::internal::ProjectionEvaluator evaluator_;
  const float density_;
  dt::SplitterPerThreadCache cache_;
  dt::InternalTrainConfig internal_;
  dt::NodeConstraints constraints_;
  ydf::model::decision_tree::proto::Node parent_;
  dt::proto::NodeCondition condition_;
  ydf::utils::RandomEngine proj_rng_, bin_rng_;
  std::vector<float> empty_w_, values_, slab_;
  std::vector<int32_t> labels_;
  std::vector<UnsignedExampleIdx> dense_;
  dt::internal::Projection proj_;
  std::vector<dt::internal::Projection> projs_;
  std::vector<int8_t> mono_;
  int prepared_ = -1;
};

void Pin(std::thread& t, int core) {
#if defined(__linux__)
  cpu_set_t set;
  CPU_ZERO(&set);
  CPU_SET(core % std::thread::hardware_concurrency(), &set);
  CHECK_EQ(pthread_setaffinity_np(t.native_handle(), sizeof(set), &set), 0);
#else
  (void)t;
  (void)core;
#endif
}

double Median(std::vector<double> v) {
  hwy::VQSort(v.data(), v.size(), hwy::SortAscending());
  const size_t m = v.size() / 2;
  return v.size() % 2 ? v[m] : 0.5 * (v[m - 1] + v[m]);
}
/* #endregion */

}  // namespace

int main(int argc, char** argv) {
  absl::ParseCommandLine(argc, argv);
  const std::string out_dir = absl::GetFlag(FLAGS_out_dir);
  if (out_dir.empty()) Fail("--out_dir is required");
  const std::string dataset = absl::GetFlag(FLAGS_dataset);
  const std::string node_src = absl::GetFlag(FLAGS_nodes);
  const bool csv = dataset == "csv";
  if (!csv && dataset != "synthetic") Fail("--dataset must be csv or synthetic");
  if (node_src != "tree" && node_src != "subsample") Fail("--nodes must be tree or subsample");
  for (const char* f : {"train_csv", "label_col"})
    if (!csv && Specified(f)) Fail(absl::StrCat("--", f, " needs --dataset=csv"));
  for (const char* f : {"rows", "cols"})
    if (csv && Specified(f)) Fail(absl::StrCat("--", f, " needs --dataset=synthetic"));
  for (const char* f : {"tree_bins", "tree_threshold"})
    if (node_src != "tree" && Specified(f)) Fail(absl::StrCat("--", f, " needs --nodes=tree"));
  if (csv && (absl::GetFlag(FLAGS_train_csv).empty() || absl::GetFlag(FLAGS_label_col).empty()))
    Fail("--dataset=csv needs --train_csv and --label_col");
  const std::string order = absl::GetFlag(FLAGS_arm_order);
  if (order != "alternate" && order != "blocked") Fail("--arm_order must be alternate or blocked");

  std::vector<bool> levels;  // true = FindBestConditionOblique
  for (const auto& l : SplitList(absl::GetFlag(FLAGS_level))) {
    if (l != kLevelEval && l != kLevelNode)
      Fail(absl::StrCat("--level entries must be ", kLevelEval, " or ", kLevelNode));
    levels.push_back(l == kLevelNode);
  }
  std::vector<std::string> aps = SplitList(absl::GetFlag(FLAGS_ap));
  for (const auto& a : aps)
    if (a != "real" && a != "none") Fail("--ap entries must be real or none");
  if (Specified("ap") && std::find(levels.begin(), levels.end(), false) == levels.end())
    Fail(absl::StrCat("--ap applies to the ", kLevelEval, " level only"));
  std::vector<int> thread_counts;
  for (const auto& t : SplitList(absl::GetFlag(FLAGS_threads))) {
    const int v = t == "nproc" ? static_cast<int>(std::thread::hardware_concurrency()) : std::stoi(t);
    if (v < 1) Fail("--threads entries must be >= 1 or nproc");
    thread_counts.push_back(v);
  }
  std::vector<Arm> arms;
  for (const auto& a : SplitList(absl::GetFlag(FLAGS_arms))) {
    const char* const* end = kArmName + kNumArms;
    const char* const* it = std::find(static_cast<const char* const*>(kArmName), end, a);
    if (it == end || a == "-") Fail(absl::StrCat("unknown --arms entry ", a));
    arms.push_back(static_cast<Arm>(it - kArmName));
  }
  for (Arm a : arms) {
    if (a <= kHist256) continue;
    if (std::find(levels.begin(), levels.end(), true) != levels.end())
      Fail(absl::StrCat(kArmName[a], " runs at --level=EvaluateProjection only"));
    if (!IsScalar(a) && !IsLookup(a)) continue;
#ifndef FINDER_HOOKS
    Fail(absl::StrCat(kArmName[a], " needs a build with finder_hooks.patch and -DFINDER_HOOKS"));
#endif
    if (thread_counts != std::vector<int>{1}) Fail(absl::StrCat(kArmName[a], " needs --threads=1 (global hooks)"));
  }
  if (arms.empty() || levels.empty() || aps.empty() || thread_counts.empty())
    Fail("empty --arms, --level, --ap or --threads");

  // Data and node bank.
  Data data;
  if (csv) {
    const std::string path = absl::GetFlag(FLAGS_train_csv);
    data.ds = LoadCsv(path, absl::GetFlag(FLAGS_label_col));
    data.label_idx = data.ds.ColumnNameToColumnIdx(absl::GetFlag(FLAGS_label_col));
    data.name = path.substr(path.find_last_of('/') + 1);
    data.name = data.name.substr(0, data.name.find_last_of('.'));
  } else {
    data.ds = MakeSynthetic(absl::GetFlag(FLAGS_rows), absl::GetFlag(FLAGS_cols),
                            Seed(absl::GetFlag(FLAGS_seed), 3, 0));
    data.label_idx = absl::GetFlag(FLAGS_cols);
    data.name = absl::StrCat("synthetic_", absl::GetFlag(FLAGS_rows), "x", absl::GetFlag(FLAGS_cols));
  }
  CHECK_GE(data.label_idx, 0);
  if (data.ds.data_spec().columns(data.label_idx).categorical().number_of_unique_values() != 3)
    Fail("label is not binary (needs 2 classes + OOV)");
  fprintf(stderr, "dataset %s: %lld rows, %d columns\n", data.name.c_str(),
          (long long)data.ds.nrow(), data.ds.ncol());

  const Bins bins{absl::GetFlag(FLAGS_min_node_rows), absl::GetFlag(FLAGS_max_node_rows), 0};
  Bins b = bins;
  b.count = b.Of(b.max_rows) + 1;

  // nodes=tree: bootstrap bag (sorted, duplicates), materialized, so all rows are selected.
  if (node_src == "tree") {
    std::mt19937_64 rng(Seed(absl::GetFlag(FLAGS_seed), 5, 0));
    std::vector<UnsignedExampleIdx> bag(data.ds.nrow());
    std::uniform_int_distribution<int64_t> u(0, data.ds.nrow() - 1);
    for (auto& r : bag) r = u(rng);
    hwy::VQSort(bag.data(), bag.size(), hwy::SortAscending());
    auto bagged = data.ds.Extract(bag);
    CHECK_OK(bagged.status());
    data.ds = std::move(bagged).value();
  }
  const Configs cfg = MakeConfigs(data.ds, data.label_idx);
  const auto& labels = data.ds
      .ColumnWithCastWithStatus<VerticalDataset::CategoricalColumn>(data.label_idx)
      .value()->values();

  std::vector<Node> bank;
  const std::string tag = absl::StrCat(data.name, "_", node_src);
  if (node_src == "tree") {
    const auto t0 = std::chrono::steady_clock::now();
    auto model = TrainBankTree(data.ds, cfg);
    const auto* rf = dynamic_cast<const ydf::model::random_forest::RandomForestModel*>(model.get());
    CHECK(rf != nullptr && rf->decision_trees().size() == 1);
    fprintf(stderr, "bank tree trained in %.1f s, %lld nodes\n",
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(),
            (long long)rf->decision_trees()[0]->NumNodes());
    bank = BankFromTree(data.ds, *rf->decision_trees()[0], labels, b,
                        absl::StrCat(out_dir, "/bank_tree_node_hist_", tag, ".csv"));
  } else {
    bank = BankFromSubsample(data.ds.nrow(), labels, b);
  }
  if (bank.empty()) Fail("empty node bank");

  Shared s;
  s.ds = &data.ds;
  s.labels = &labels;
  s.cfg = &cfg;
  s.bank = &bank;
  s.nodes_of_bin.resize(b.count);
  for (size_t i = 0; i < bank.size(); ++i) s.nodes_of_bin[bank[i].bin].push_back(i);
  s.arms = arms;
  s.blocked = order == "blocked";
  s.passes = absl::GetFlag(FLAGS_passes);
  s.warmup = absl::GetFlag(FLAGS_warmup_nodes);
  fprintf(stderr, "bank: %zu nodes in %d bins, P = %d\n", bank.size(), b.count, cfg.num_projections);

  const double tpn = CalibrateTicksPerNs();
  s.empty_ticks = EmptyRegionTicks();
  const double empty_ns = s.empty_ticks / tpn;

  // Meta sidecar: what the binary knows. The run script adds git, compiler, SMT/turbo.
  {
    std::ofstream m(absl::StrCat(out_dir, "/finder_microbench_", tag, ".binary_meta"));
    char host[256] = {0};
    gethostname(host, sizeof(host) - 1);
    std::vector<std::string> args(argv, argv + argc);
    m << "argv=" << absl::StrJoin(args, " ") << "\nhost=" << host
      << "\nticks_per_ns=" << tpn << "\nempty_region_ns=" << empty_ns
      << "\nhardware_threads=" << std::thread::hardware_concurrency()
      << "\nunsigned_example_idx_bytes=" << sizeof(UnsignedExampleIdx)
      << "\nbinner_hist64=" << BinnerName(kHist64) << "\nbinner_hist256=" << BinnerName(kHist256)
      << "\nbinner_ew64=" << BinnerName(kEw64) << "\nbinner_ew256=" << BinnerName(kEw256)
      << "\nsort_exact=" << SortName(kExact) << "\nnum_projections=" << cfg.num_projections
      << "\nnum_features=" << cfg.link.numerical_features_size()
      << "\nbank_nodes=" << bank.size() << "\neffective_dt_config=" << cfg.base.ShortDebugString()
      << "\n";
  }

  const std::string nodes_path = absl::StrCat(out_dir, "/finder_microbench_nodes_", tag, ".csv");
  const std::string bins_path = absl::StrCat(out_dir, "/finder_microbench_bins_", tag, ".csv");
  std::ofstream nodes_csv(nodes_path), bins_csv(bins_path);
  nodes_csv << "dataset,node_source,level,arm,binner,sort,threads,ap,arm_order,num_projections,"
               "node_idx,depth,n_rows,distinct_rows,frac_label2,calls,invalid_calls,ns_per_call,"
               "ns_per_call_sd_threads,ns_per_call_min_thread,ns_per_call_max_thread\n";
  bins_csv << "dataset,node_source,level,arm,binner,sort,threads,ap,arm_order,bin_lo,bin_hi,nodes,"
              "n_mean,ns_per_call,ci_lo,ci_hi,ns_per_row\n";

  std::vector<Cell> cells;
  for (bool lv : levels)
    for (int t : thread_counts)
      if (lv) cells.push_back({lv, t, "real"});
      else for (const auto& a : aps) cells.push_back({lv, t, a});

  for (const Cell& c : cells) {
    s.arm_cfg.assign(kNumArms, cfg.base);
    for (Arm a : arms) s.arm_cfg[a] = c.node ? ArmConfigNode(cfg, a) : ArmConfigEval(cfg, a);
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<ThreadResult> res(c.threads);
    std::vector<std::unique_ptr<Worker>> workers;
    for (int t = 0; t < c.threads; ++t) workers.push_back(std::make_unique<Worker>(s, c, t));
    std::atomic<int> barrier{0};
    std::vector<std::thread> pool;
    for (int t = 0; t < c.threads; ++t) {
      pool.emplace_back([&, t] { workers[t]->Run(&barrier, c.threads, &res[t]); });
      Pin(pool.back(), t);
    }
    for (auto& th : pool) th.join();
    const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    const int calls = c.node ? 1 : cfg.num_projections;

    // Per node and arm: median over passes per thread, then mean/sd/min/max over threads.
    std::vector<ArmTicks> node_ns(bank.size());
    for (size_t id = 0; id < bank.size(); ++id) {
      for (Arm a : arms) {
        std::vector<double> per_thread;
        for (int t = 0; t < c.threads; ++t) {
          std::vector<double> v;
          for (int p = 0; p < s.passes; ++p) v.push_back(res[t].ticks[p][id][a] / tpn / calls);
          per_thread.push_back(Median(v));
        }
        const double mean = std::accumulate(per_thread.begin(), per_thread.end(), 0.0) / c.threads;
        double var = 0;
        for (double x : per_thread) var += (x - mean) * (x - mean);
        const double sd = c.threads > 1 ? std::sqrt(var / (c.threads - 1)) : 0;
        node_ns[id][a] = mean;
        const Node& nd = bank[id];
        nodes_csv << data.name << "," << node_src << "," << LevelName(c) << "," << kArmName[a] << ","
                  << BinnerName(a) << "," << SortName(a) << "," << c.threads << ","
                  << (c.node ? "-" : c.ap) << "," << order << "," << cfg.num_projections
                  << "," << id << "," << nd.depth << "," << nd.rows.size() << "," << nd.distinct
                  << "," << nd.frac_label2 << "," << calls << ","
                  << (c.node ? -1 : res[0].invalid[id]) << "," << mean << "," << sd << ","
                  << *std::min_element(per_thread.begin(), per_thread.end()) << ","
                  << *std::max_element(per_thread.begin(), per_thread.end()) << "\n";
      }
    }
    // Per bin: mean over nodes, bootstrap CI over nodes.
    ArmTicks nan_arms;
    nan_arms.fill(NAN);
    std::vector<ArmTicks> bin_mean(b.count, nan_arms);
    std::vector<double> bin_n(b.count, NAN);
    std::mt19937_64 boot(Seed(absl::GetFlag(FLAGS_seed), 31, c.threads));
    for (int bi = 0; bi < b.count; ++bi) {
      const auto& ids = s.nodes_of_bin[bi];
      if (ids.empty()) continue;
      double nsum = 0;
      for (int id : ids) nsum += bank[id].rows.size();
      bin_n[bi] = nsum / ids.size();
      for (Arm a : arms) {
        double sum = 0;
        for (int id : ids) sum += node_ns[id][a];
        const double mean = sum / ids.size();
        bin_mean[bi][a] = mean;
        std::vector<double> bs(1000);
        std::uniform_int_distribution<size_t> u(0, ids.size() - 1);
        for (auto& x : bs) {
          double t = 0;
          for (size_t k = 0; k < ids.size(); ++k) t += node_ns[ids[u(boot)]][a];
          x = t / ids.size();
        }
        hwy::VQSort(bs.data(), bs.size(), hwy::SortAscending());
        bins_csv << data.name << "," << node_src << "," << LevelName(c) << "," << kArmName[a] << ","
                 << BinnerName(a) << "," << SortName(a) << "," << c.threads << ","
                 << (c.node ? "-" : c.ap) << "," << order << "," << b.Lo(bi) << ","
                 << b.Hi(bi) << "," << ids.size() << "," << bin_n[bi] << "," << mean << ","
                 << bs[25] << "," << bs[974] << "," << mean / bin_n[bi] << "\n";
      }
    }
    nodes_csv.flush();
    bins_csv.flush();
    fprintf(stderr, "cell level=%s threads=%d ap=%s done in %.1f s\n", LevelName(c), c.threads,
            c.node ? "-" : c.ap.c_str(), wall);
    if (absl::GetFlag(FLAGS_tune) &&
        std::find(arms.begin(), arms.end(), kExact) != arms.end()) {
      for (Arm a : arms) {
        if (a == kExact) continue;
        // First crossing from exact-cheaper to histogram-cheaper, interpolated in log n.
        double parity = NAN, prev_n = NAN, prev_d = NAN;
        for (int bi = 0; bi < b.count; ++bi) {
          if (std::isnan(bin_n[bi])) continue;
          const double dlt = bin_mean[bi][kExact] - bin_mean[bi][a];
          if (!std::isnan(prev_d) && prev_d < 0 && dlt >= 0) {
            const double f = -prev_d / (dlt - prev_d);
            parity = std::exp(std::log(prev_n) + f * (std::log(bin_n[bi]) - std::log(prev_n)));
            break;
          }
          prev_n = bin_n[bi];
          prev_d = dlt;
        }
        printf("parity %s level=%s threads=%d ap=%s: %.0f rows\n", kArmName[a], LevelName(c),
               c.threads, c.node ? "-" : c.ap.c_str(), parity);
      }
    }
  }
  fprintf(stderr, "wrote %s and %s\n", nodes_path.c_str(), bins_path.c_str());
  return 0;
}
