// ApplyProjection loop fusion inside a node: SPO-RF microbenchmark on real node row lists.
// Modes: probe, selftest, count, bank, time, counter, calibrate, node_hist. Design and rules:
// ariel_notes/results/2026-12-18_apply_projection_loop_fusion_microbench_design/DESIGN.md
#include <algorithm>
#include <atomic>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <random>
#include <set>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#if defined(__x86_64__)
#include <x86intrin.h>
#endif
#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#endif
#include <sys/mman.h>
#include <unistd.h>

#include "absl/flags/flag.h"
#include "absl/flags/internal/parse.h"
#include "absl/flags/parse.h"
#include "absl/log/check.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_join.h"
#include "absl/strings/str_split.h"
#include "benchmarks/src/microbenchmarks/apply_projection_loop_fusion/fused_kernels.h"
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
#include "yggdrasil_decision_forests/learner/learner_library.h"
#include "yggdrasil_decision_forests/learner/random_forest/random_forest.pb.h"
#include "yggdrasil_decision_forests/model/abstract_model.h"
#include "yggdrasil_decision_forests/model/decision_tree/decision_forest_interface.h"
#include "yggdrasil_decision_forests/model/decision_tree/decision_tree.h"
#include "yggdrasil_decision_forests/model/model_library.h"
#include "yggdrasil_decision_forests/utils/random.h"

ABSL_FLAG(std::string, mode, "", "probe|selftest|count|bank|time|counter|calibrate|node_hist.");
ABSL_FLAG(std::string, dataset, "csv", "csv | synthetic | trunk (harness MakeTrunkDataset) | cache (see --dataset_cache).");
ABSL_FLAG(std::string, dataset_cache, "", "cache: raw dataset file to read. bank + csv: file to write.");
ABSL_FLAG(std::string, train_csv, "", "csv: training CSV with header.");
ABSL_FLAG(std::string, label_col, "", "csv: binary label column name.");
ABSL_FLAG(int64_t, rows, 100000, "synthetic/trunk: rows.");
ABSL_FLAG(int, cols, 28, "synthetic/trunk: numerical features.");
ABSL_FLAG(float, num_projections_exponent, 0.5f, "SPAA RF profile: P = ceil(F^e).");
ABSL_FLAG(int, max_num_projections, 1000, "SPAA RF profile: cap on P.");
ABSL_FLAG(float, projection_density_factor, 1.5f, "SPAA RF profile: density = factor / F.");
ABSL_FLAG(int, rf_bins, 256, "Histogram bins (bank tree and Level B histogram nodes).");
ABSL_FLAG(int, rf_threshold, 1000, "dynamic_split_threshold (bank tree and Level B).");
ABSL_FLAG(std::string, bank, "", "Node bank file (written by bank, read by count/time/counter).");
ABSL_FLAG(int, nodes_per_bin, 64, "bank: max nodes per sqrt(2) size bin.");
ABSL_FLAG(int64_t, max_rows_per_bin, 262144, "bank: max row ids per bin (at least 1 node).");
ABSL_FLAG(double, bank_fraction, 1.0, "time: share of each bin's nodes used (at least 2).");
ABSL_FLAG(std::string, node_subset, "all", "time: all | root_all (every replica gets the tree root, depth 1).");
ABSL_FLAG(std::string, level, "B", "time: A (AP only) | B (AP + real finder) | bridge.");
ABSL_FLAG(std::string, arms, "", "time/counter: comma list (s_lib, s_lib_seq, local arms).");
ABSL_FLAG(std::string, threads, "1", "time/counter/calibrate: replicas, or nproc.");
ABSL_FLAG(int, passes, 3, "time: timed passes.");
ABSL_FLAG(std::string, arm_order, "rotate", "time: rotate | reverse_rotate (arm blocks per pass).");
ABSL_FLAG(int, warmup_nodes, 4, "time: untimed nodes at each bin start, per arm block.");
ABSL_FLAG(std::string, entry, "cold", "time: cold | self_warm (untimed S-copy on the node first).");
ABSL_FLAG(int64_t, slab_budget_mb, 4096, "Per-thread cap on fused outputs and the tile slab. Nodes over it fall back to S-copy.");
ABSL_FLAG(int64_t, l2_bytes, 2097152, "Per-core L2 bytes for T-tile(auto).");
ABSL_FLAG(int, count_nodes, 400, "count: sampled nodes.");
ABSL_FLAG(double, counter_block_s, 3.0, "counter: seconds per (bin, arm) block.");
ABSL_FLAG(std::string, counter_targets, "root,65536,4096,256", "counter: root (the depth-1 node) or node sizes to block on.");
ABSL_FLAG(int64_t, calibrate_mb, 512, "calibrate: buffer per thread.");
ABSL_FLAG(std::string, model_dir, "", "node_hist: YDF model directory.");
ABSL_FLAG(std::string, expect_assoc, "any", "Stop unless the probe finds this association.");
ABSL_FLAG(std::string, out_dir, "", "Output directory (required except probe/selftest; never /tmp).");
ABSL_FLAG(std::string, tag, "", "Extra label in output file names and rows.");
ABSL_FLAG(int, seed, 1, "Seed for bag, tree, bank and projections.");

namespace ydf = yggdrasil_decision_forests;
namespace dt = ydf::model::decision_tree;
using ydf::dataset::UnsignedExampleIdx;
using ydf::dataset::VerticalDataset;

static_assert(sizeof(UnsignedExampleIdx) == sizeof(uint32_t), "kernels take uint32 row ids");

namespace {

/* #region Utilities */
[[noreturn]] void Fail(const std::string& msg) {
  fprintf(stderr, "loop_fusion_microbench: %s\n", msg.c_str());
  exit(2);
}

#if defined(__x86_64__)
inline uint64_t TickStart() {
  _mm_lfence();
  const uint64_t t = __rdtsc();
  _mm_lfence();
  return t;
}
inline uint64_t TickEnd() {
  unsigned aux;
  const uint64_t t = __rdtscp(&aux);
  _mm_lfence();
  return t;
}
#else
inline uint64_t TickStart() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
             std::chrono::steady_clock::now().time_since_epoch()).count();
}
inline uint64_t TickEnd() { return TickStart(); }
#endif

double CalibrateTicksPerNs() {
#if defined(__x86_64__)
  const auto c0 = std::chrono::steady_clock::now();
  const uint64_t t0 = TickStart();
  while (std::chrono::steady_clock::now() - c0 < std::chrono::milliseconds(300)) {
  }
  const uint64_t t1 = TickEnd();
  const double ns =
      std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - c0).count();
  return (t1 - t0) / ns;
#else
  return 1.0;
#endif
}

double EmptyRegionTicks() {
  std::vector<uint64_t> d(200001);
  for (auto& x : d) {
    const uint64_t a = TickStart();
    x = TickEnd() - a;
  }
  std::nth_element(d.begin(), d.begin() + d.size() / 2, d.end());
  return static_cast<double>(d[d.size() / 2]);
}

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

bool Specified(const char* name) { return absl::flags_internal::WasPresentOnCommandLine(name); }

const auto kProcessStart = std::chrono::steady_clock::now();
double SinceStart() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - kProcessStart).count();
}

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

inline void CpuRelax() {
#if defined(__x86_64__)
  _mm_pause();
#endif
}

class SpinBarrier {
 public:
  explicit SpinBarrier(int n) : n_(n) {}
  void Wait() {
    const int g = gen_.load(std::memory_order_acquire);
    if (count_.fetch_add(1, std::memory_order_acq_rel) + 1 == n_) {
      count_.store(0, std::memory_order_relaxed);
      gen_.fetch_add(1, std::memory_order_release);
    } else {
      while (gen_.load(std::memory_order_acquire) == g) CpuRelax();
    }
  }

 private:
  const int n_;
  std::atomic<int> count_{0};
  std::atomic<int> gen_{0};
};

double Median(std::vector<double> v) {
  if (v.empty()) return NAN;
  hwy::VQSort(v.data(), v.size(), hwy::SortAscending());
  const size_t m = v.size() / 2;
  return v.size() % 2 ? v[m] : 0.5 * (v[m - 1] + v[m]);
}

int ThreadCount(const std::string& s) {
  const int v = s == "nproc" ? static_cast<int>(std::thread::hardware_concurrency()) : std::atoi(s.c_str());
  if (v < 1) Fail("--threads must be >= 1 or nproc");
  return v;
}

// Allocates and pre-faults a float buffer that is never freed or regrown in a timed pass.
float* AllocPrefaulted(size_t floats) {
  const size_t bytes = std::max<size_t>(floats, 1) * sizeof(float);
  void* p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (p == MAP_FAILED) Fail(absl::StrCat("mmap of ", bytes, " bytes failed"));
  memset(p, 0, bytes);
  return static_cast<float*>(p);
}
/* #endregion */

/* #region Flag guard: a flag is honoured by the mode or the binary fails */
void CheckFlags(const std::string& mode) {
  static const std::map<std::string, std::set<std::string>> kAllowed = {
      {"probe", {"expect_assoc", "out_dir"}},
      {"selftest", {}},
      {"count",
       {"dataset", "dataset_cache", "train_csv", "label_col", "rows", "cols", "num_projections_exponent",
        "max_num_projections", "projection_density_factor", "bank", "count_nodes", "out_dir",
        "tag", "seed", "expect_assoc"}},
      {"bank",
       {"dataset", "dataset_cache", "train_csv", "label_col", "rows", "cols", "num_projections_exponent",
        "max_num_projections", "projection_density_factor", "rf_bins", "rf_threshold", "bank",
        "nodes_per_bin", "max_rows_per_bin", "out_dir", "tag", "seed", "expect_assoc"}},
      {"time",
       {"dataset", "dataset_cache", "train_csv", "label_col", "rows", "cols", "num_projections_exponent",
        "max_num_projections", "projection_density_factor", "rf_bins", "rf_threshold", "bank",
        "bank_fraction", "node_subset", "level", "arms", "threads", "passes", "arm_order", "warmup_nodes",
        "entry", "slab_budget_mb", "l2_bytes", "expect_assoc", "out_dir", "tag", "seed"}},
      {"counter",
       {"dataset", "dataset_cache", "train_csv", "label_col", "rows", "cols", "num_projections_exponent",
        "max_num_projections", "projection_density_factor", "bank", "arms", "threads",
        "slab_budget_mb", "l2_bytes", "counter_block_s", "counter_targets", "expect_assoc",
        "out_dir", "tag", "seed"}},
      {"calibrate", {"threads", "calibrate_mb", "out_dir", "tag"}},
      {"node_hist", {"model_dir", "out_dir", "tag"}},
  };
  static const char* kAll[] = {
      "dataset", "dataset_cache", "train_csv", "label_col", "rows", "cols", "num_projections_exponent",
      "max_num_projections", "projection_density_factor", "rf_bins", "rf_threshold", "bank",
      "nodes_per_bin", "max_rows_per_bin", "bank_fraction", "node_subset", "level", "arms",
      "threads", "passes", "arm_order", "warmup_nodes", "entry", "slab_budget_mb", "l2_bytes", "count_nodes",
      "counter_block_s", "counter_targets", "calibrate_mb", "model_dir", "expect_assoc",
      "out_dir", "tag", "seed"};
  auto it = kAllowed.find(mode);
  if (it == kAllowed.end()) Fail("--mode must be probe|selftest|count|bank|time|counter|calibrate|node_hist");
  for (const char* f : kAll) {
    if (Specified(f) && !it->second.count(f)) {
      Fail(absl::StrCat("--", f, " has no effect in --mode=", mode));
    }
  }
  const std::string ds = absl::GetFlag(FLAGS_dataset);
  if (it->second.count("dataset")) {
    if (ds != "csv" && ds != "synthetic" && ds != "trunk" && ds != "cache")
      Fail("--dataset must be csv, synthetic, trunk or cache");
    if (ds == "cache" && absl::GetFlag(FLAGS_dataset_cache).empty()) Fail("--dataset=cache needs --dataset_cache");
    if ((ds == "synthetic" || ds == "trunk") && Specified("dataset_cache"))
      Fail("--dataset_cache has no effect with a generated dataset");
    if (ds == "csv" && Specified("dataset_cache") && mode != "bank")
      Fail("--dataset_cache with --dataset=csv (write the cache) is for --mode=bank only");
    for (const char* f : {"train_csv", "label_col"})
      if (ds != "csv" && Specified(f)) Fail(absl::StrCat("--", f, " needs --dataset=csv"));
    for (const char* f : {"rows", "cols"})
      if (ds != "synthetic" && ds != "trunk" && Specified(f))
        Fail(absl::StrCat("--", f, " needs --dataset=synthetic or trunk"));
    if (ds == "csv" && (absl::GetFlag(FLAGS_train_csv).empty() || absl::GetFlag(FLAGS_label_col).empty()))
      Fail("--dataset=csv needs --train_csv and --label_col");
  }
  if (mode == "time") {
    const std::string lv = absl::GetFlag(FLAGS_level);
    if (lv != "A" && lv != "B" && lv != "bridge") Fail("--level must be A, B or bridge");
    if (lv == "bridge" && Specified("arms")) Fail("--level=bridge times s_lib only: drop --arms");
    if (lv != "bridge" && absl::GetFlag(FLAGS_arms).empty()) Fail("--arms is required");
    const std::string e = absl::GetFlag(FLAGS_entry);
    if (e != "cold" && e != "self_warm") Fail("--entry must be cold or self_warm");
    const std::string ns = absl::GetFlag(FLAGS_node_subset);
    if (ns != "all" && ns != "root_all") Fail("--node_subset must be all or root_all");
    if (ns == "root_all" && Specified("bank_fraction")) Fail("--bank_fraction has no effect with root_all");
    const double f = absl::GetFlag(FLAGS_bank_fraction);
    if (!(f > 0 && f <= 1)) Fail("--bank_fraction must be in (0, 1]");
    if (absl::GetFlag(FLAGS_passes) < 1) Fail("--passes must be >= 1");
    const std::string ao = absl::GetFlag(FLAGS_arm_order);
    if (ao != "rotate" && ao != "reverse_rotate") Fail("--arm_order must be rotate or reverse_rotate");
    if (lv == "bridge" && Specified("arm_order")) Fail("--arm_order has no effect with --level=bridge");
  }
  if ((mode == "time" || mode == "counter") && absl::GetFlag(FLAGS_bank).empty())
    Fail("--bank is required");
  if (mode == "bank" && absl::GetFlag(FLAGS_bank).empty()) Fail("--bank (output path) is required");
  if (mode == "node_hist" && absl::GetFlag(FLAGS_model_dir).empty()) Fail("--model_dir is required");
  if (mode != "probe" && mode != "selftest" && absl::GetFlag(FLAGS_out_dir).empty())
    Fail("--out_dir is required");
  const std::string od = absl::GetFlag(FLAGS_out_dir);
  if (od.rfind("/tmp/", 0) == 0) Fail("--out_dir must not be under /tmp");
}
/* #endregion */

/* #region Dataset and configs */
VerticalDataset LoadCsv(const std::string& path, const std::string& label) {
  ydf::dataset::proto::DataSpecificationGuide guide;
  guide.mutable_default_column_guide()->set_type(ydf::dataset::proto::NUMERICAL);
  // Statistics from the first 200k rows: saves a full pass. AP and the finders never read them (no NaN).
  guide.set_max_num_scanned_rows_to_accumulate_statistics(200000);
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

// Numerical columns + a 3-value categorical label at index `cols`. gen(c, r) gives the value.
template <class Gen>
VerticalDataset MakeDataset(int64_t rows, int cols, Gen gen, std::vector<int32_t> labels) {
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
  for (int c = 0; c < cols; ++c) {
    auto* v = ds.MutableColumnWithCastWithStatus<VerticalDataset::NumericalColumn>(c).value()
                  ->mutable_values();
    v->resize(rows);
    for (int64_t r = 0; r < rows; ++r) (*v)[r] = gen(c, r);
  }
  *ds.MutableColumnWithCastWithStatus<VerticalDataset::CategoricalColumn>(cols).value()
       ->mutable_values() = std::move(labels);
  ds.set_nrow(rows);
  return ds;
}

// Trunk-like Gaussians, label from a sparse linear signal plus noise.
VerticalDataset MakeSynthetic(int64_t rows, int cols, uint64_t seed) {
  std::mt19937_64 rng(seed);
  std::normal_distribution<float> nd(0.f, 1.f);
  std::vector<std::vector<float>> v(cols, std::vector<float>(rows));
  std::vector<float> signal(rows, 0.f);
  for (int c = 0; c < cols; ++c) {
    const float w = c < 8 ? 1.f / (1 + c) : 0.f;
    for (int64_t r = 0; r < rows; ++r) {
      v[c][r] = nd(rng);
      signal[r] += w * v[c][r];
    }
  }
  std::vector<int32_t> labels(rows);
  for (int64_t r = 0; r < rows; ++r) labels[r] = (signal[r] + nd(rng) > 0.f) ? 2 : 1;
  return MakeDataset(rows, cols, [&](int c, int64_t r) { return v[c][r]; }, std::move(labels));
}

struct Data {
  VerticalDataset ds;
  int label_idx = -1;
  std::string name;
};

// Copy of examples/train_oblique_forest.cc MakeTrunkDataset (same values, label at index cols).
VerticalDataset MakeTrunk(int64_t rows, int cols, uint32_t seed) {
  std::vector<std::vector<float>> v(cols);
  const int ninform = std::min(256, cols);
  auto fill = [&](int j0, int j1) {
    for (int j = j0; j < j1; ++j) {
      const float f = j < ninform ? 1.f / std::sqrt(float(j + 1)) : 0.f;
      std::seed_seq seq{seed, static_cast<uint32_t>(j)};
      std::minstd_rand rng(seq);
      std::normal_distribution<float> normal(0.0f, 1.0f);
      v[j].resize(rows);
      for (int64_t i = 0; i < rows; ++i) v[j][i] = ((i >= rows / 2) ? f : -f) + normal(rng);
    }
  };
  const int nt = std::max(1, std::min<int>(std::thread::hardware_concurrency(), cols));
  std::vector<std::thread> th;
  const int chunk = (cols + nt - 1) / nt;
  for (int t = 0; t < nt; ++t)
    if (t * chunk < cols) th.emplace_back(fill, t * chunk, std::min(cols, (t + 1) * chunk));
  for (auto& x : th) x.join();
  std::vector<int32_t> labels(rows);
  for (int64_t i = 0; i < rows; ++i) labels[i] = (i >= rows / 2) ? 2 : 1;
  return MakeDataset(rows, cols, [&](int c, int64_t r) { return v[c][r]; }, std::move(labels));
}

// FNV-1a over raw column values in data-spec order: the harness's TRUNK_DATA_HASH value.
uint64_t ValueHash(const VerticalDataset& ds) {
  uint64_t h = 0xcbf29ce484222325ULL;
  auto upd = [&](const void* d, size_t n) {
    const unsigned char* p = static_cast<const unsigned char*>(d);
    for (size_t k = 0; k < n; ++k) {
      h ^= p[k];
      h *= 0x100000001b3ULL;
    }
  };
  for (int c = 0; c < ds.data_spec().columns_size(); ++c) {
    const auto t = ds.data_spec().columns(c).type();
    if (t == ydf::dataset::proto::NUMERICAL) {
      const auto& v = ds.ColumnWithCastWithStatus<VerticalDataset::NumericalColumn>(c).value()->values();
      upd(v.data(), v.size() * 4);
    } else if (t == ydf::dataset::proto::CATEGORICAL) {
      const auto& v = ds.ColumnWithCastWithStatus<VerticalDataset::CategoricalColumn>(c).value()->values();
      upd(v.data(), v.size() * 4);
    }
  }
  return h;
}

// Raw dataset cache: the parsed CSV (data spec, numerical floats, label ints), read back in seconds.
constexpr char kDsMagic[8] = {'L', 'F', 'D', 'S', 'E', 'T', '1', '\0'};

void WriteDatasetCache(const Data& d, const std::string& path) {
  std::ofstream o(path, std::ios::binary);
  o.write(kDsMagic, 8);
  const std::string name = d.name, spec = d.ds.data_spec().SerializeAsString();
  for (const std::string* s : {&name, &spec}) {
    const uint32_t n = s->size();
    o.write(reinterpret_cast<const char*>(&n), 4);
    o.write(s->data(), n);
  }
  const int32_t li = d.label_idx;
  const int64_t nrow = d.ds.nrow();
  o.write(reinterpret_cast<const char*>(&li), 4);
  o.write(reinterpret_cast<const char*>(&nrow), 8);
  for (int c = 0; c < d.ds.ncol(); ++c) {
    if (c == d.label_idx) {
      const auto& v = d.ds.ColumnWithCastWithStatus<VerticalDataset::CategoricalColumn>(c).value()->values();
      o.write(reinterpret_cast<const char*>(v.data()), v.size() * 4);
    } else {
      const auto& v = d.ds.ColumnWithCastWithStatus<VerticalDataset::NumericalColumn>(c).value()->values();
      o.write(reinterpret_cast<const char*>(v.data()), v.size() * 4);
    }
  }
  if (!o) Fail(absl::StrCat("cannot write dataset cache ", path));
  fprintf(stderr, "dataset cache written: %s\n", path.c_str());
}

Data ReadDatasetCache(const std::string& path) {
  std::ifstream i(path, std::ios::binary);
  if (!i) Fail(absl::StrCat("cannot open dataset cache ", path));
  char m[8];
  i.read(m, 8);
  if (memcmp(m, kDsMagic, 8) != 0) Fail("not a loop-fusion dataset cache");
  Data d;
  std::string strs[2];
  for (auto& s : strs) {
    uint32_t n = 0;
    i.read(reinterpret_cast<char*>(&n), 4);
    s.resize(n);
    i.read(s.data(), n);
  }
  d.name = strs[0];
  ydf::dataset::proto::DataSpecification spec;
  if (!spec.ParseFromString(strs[1])) Fail("corrupt data spec in dataset cache");
  int32_t li = -1;
  int64_t nrow = 0;
  i.read(reinterpret_cast<char*>(&li), 4);
  i.read(reinterpret_cast<char*>(&nrow), 8);
  d.label_idx = li;
  d.ds.set_data_spec(spec);
  CHECK_OK(d.ds.CreateColumnsFromDataspec());
  for (int c = 0; c < d.ds.ncol(); ++c) {
    if (c == li) {
      auto* v = d.ds.MutableColumnWithCastWithStatus<VerticalDataset::CategoricalColumn>(c).value()->mutable_values();
      v->resize(nrow);
      i.read(reinterpret_cast<char*>(v->data()), nrow * 4);
    } else {
      auto* v = d.ds.MutableColumnWithCastWithStatus<VerticalDataset::NumericalColumn>(c).value()->mutable_values();
      v->resize(nrow);
      i.read(reinterpret_cast<char*>(v->data()), nrow * 4);
    }
  }
  if (!i) Fail(absl::StrCat("truncated dataset cache ", path));
  d.ds.set_nrow(nrow);
  return d;
}

Data LoadData() {
  Data d;
  if (absl::GetFlag(FLAGS_dataset) == "cache") {
    d = ReadDatasetCache(absl::GetFlag(FLAGS_dataset_cache));
  } else if (absl::GetFlag(FLAGS_dataset) == "csv") {
    const std::string path = absl::GetFlag(FLAGS_train_csv);
    d.ds = LoadCsv(path, absl::GetFlag(FLAGS_label_col));
    d.label_idx = d.ds.ColumnNameToColumnIdx(absl::GetFlag(FLAGS_label_col));
    d.name = path.substr(path.find_last_of('/') + 1);
    d.name = d.name.substr(0, d.name.find_last_of('.'));
  } else if (absl::GetFlag(FLAGS_dataset) == "trunk") {
    d.ds = MakeTrunk(absl::GetFlag(FLAGS_rows), absl::GetFlag(FLAGS_cols), absl::GetFlag(FLAGS_seed));
    d.label_idx = absl::GetFlag(FLAGS_cols);
    d.name = absl::StrCat("trunk_", absl::GetFlag(FLAGS_rows), "_x_", absl::GetFlag(FLAGS_cols));
    fprintf(stderr, "trunk data hash: %llx (compare the harness's TRUNK_DATA_HASH=1 log line)\n",
            (unsigned long long)ValueHash(d.ds));
  } else {
    d.ds = MakeSynthetic(absl::GetFlag(FLAGS_rows), absl::GetFlag(FLAGS_cols),
                         Seed(absl::GetFlag(FLAGS_seed), 3, 0));
    d.label_idx = absl::GetFlag(FLAGS_cols);
    d.name = absl::StrCat("synthetic_", absl::GetFlag(FLAGS_rows), "x", absl::GetFlag(FLAGS_cols));
  }
  CHECK_GE(d.label_idx, 0);
  if (d.ds.data_spec().columns(d.label_idx).categorical().number_of_unique_values() != 3)
    Fail("label is not binary (needs 2 classes + OOV)");
  for (int c = 0; c < d.ds.ncol(); ++c) {
    if (c == d.label_idx) continue;
    if (d.ds.data_spec().columns(c).type() != ydf::dataset::proto::NUMERICAL)
      Fail(absl::StrCat("column ", d.ds.data_spec().columns(c).name(), " is not NUMERICAL"));
    const auto& v = d.ds.ColumnWithCastWithStatus<VerticalDataset::NumericalColumn>(c).value()->values();
    for (float x : v)
      if (std::isnan(x)) Fail(absl::StrCat("NaN in column ", d.ds.data_spec().columns(c).name()));
  }
  fprintf(stderr, "dataset %s: %lld rows, %d columns\n", d.name.c_str(), (long long)d.ds.nrow(),
          d.ds.ncol());
  return d;
}

struct Configs {
  ydf::model::proto::TrainingConfig train;
  ydf::model::proto::TrainingConfigLinking link;
  dt::proto::DecisionTreeTrainingConfig base;   // defaulted, the regime's Dynamic histogram config
  dt::proto::DecisionTreeTrainingConfig exact;  // what the driver's downgrade passes below tau
  int num_projections = 0;
  float density = 0;
  int max_attr = 0;
};

void FillDtConfig(dt::proto::DecisionTreeTrainingConfig* d) {
  d->set_max_depth(-1);
  d->set_min_examples(1);
  auto* sos = d->mutable_sparse_oblique_split();
  sos->set_num_projections_exponent(absl::GetFlag(FLAGS_num_projections_exponent));
  sos->set_max_num_projections(absl::GetFlag(FLAGS_max_num_projections));
  sos->set_projection_density_factor(absl::GetFlag(FLAGS_projection_density_factor));
  sos->set_include_axis_aligned_splits(false);
  const int thr = absl::GetFlag(FLAGS_rf_threshold);
  sos->set_dynamic_split_threshold(thr);
  auto* ns = d->mutable_numerical_split();
  ns->set_type(dt::proto::NumericalSplit::DYNAMIC_RANDOM_HISTOGRAM);
  ns->set_num_candidates(absl::GetFlag(FLAGS_rf_bins));
  ns->set_dynamic_split_threshold(thr);
}

// V6: the effective config is what the flags say, with BINARY weights.
Configs MakeConfigs(const VerticalDataset& ds, int label_idx) {
  Configs c;
  c.train.set_learner("RANDOM_FOREST");
  c.train.set_task(ydf::model::proto::CLASSIFICATION);
  c.train.set_label(ds.data_spec().columns(label_idx).name());
  c.link.set_label(label_idx);
  for (int i = 0; i < ds.data_spec().columns_size(); ++i) {
    if (i == label_idx) continue;
    c.link.add_numerical_features(i);
    c.link.add_features(i);
    c.max_attr = std::max(c.max_attr, i);
  }
  FillDtConfig(&c.base);
  dt::SetDefaultHyperParameters(&c.base);
  dt::SetInternalDefaultHyperParameters(c.train, c.link, ds.data_spec(), &c.base);
  const auto& sos = c.base.sparse_oblique_split();
  if (!sos.has_binary()) Fail("effective sparse_oblique_split weights are not BINARY");
  if (sos.num_projections_exponent() != absl::GetFlag(FLAGS_num_projections_exponent) ||
      sos.max_num_projections() != absl::GetFlag(FLAGS_max_num_projections) ||
      sos.projection_density_factor() != absl::GetFlag(FLAGS_projection_density_factor) ||
      sos.include_axis_aligned_splits() || sos.normalization() != dt::proto::DecisionTreeTrainingConfig::SparseObliqueSplit::NONE ||
      sos.max_num_features() != -1)
    Fail(absl::StrCat("effective config drifted: ", sos.ShortDebugString()));
  c.exact = c.base;
  c.exact.mutable_numerical_split()->set_type(dt::proto::NumericalSplit::EXACT);
  c.num_projections = dt::GetNumProjections(c.base, c.link.numerical_features_size());
  c.density = std::clamp(sos.projection_density_factor() / c.link.numerical_features_size(), 0.f, 1.f);
  if (c.num_projections >= 65536) Fail("P >= 65536 is not supported by the anchor sort keys");
  fprintf(stderr, "effective: F = %d, P = %d, density %.6g, %s\n", c.link.numerical_features_size(),
          c.num_projections, c.density, sos.ShortDebugString().c_str());
  return c;
}

const std::vector<int32_t>& Labels(const Data& d) {
  return d.ds.ColumnWithCastWithStatus<VerticalDataset::CategoricalColumn>(d.label_idx)
      .value()->values();
}

// The node's P projections from the real sampler, in index order.
void SampleNode(const Configs& c, const VerticalDataset& ds, uint64_t seed, lf::ProjSet* ps,
                std::vector<dt::internal::Projection>* projs, std::vector<int8_t>* mono) {
  ydf::utils::RandomEngine rng(static_cast<uint32_t>(seed));
  ps->Clear();
  projs->resize(c.num_projections);
  mono->resize(c.num_projections);
  std::vector<int32_t> a;
  std::vector<float> w;
  for (int p = 0; p < c.num_projections; ++p) {
    dt::internal::SampleProjection(c.link.numerical_features(), c.base, ds.data_spec(), c.link,
                                   c.density, &(*projs)[p], &(*mono)[p], &rng);
    a.clear();
    w.clear();
    for (const auto& it : (*projs)[p]) {
      if (!a.empty() && it.attribute_idx <= a.back()) Fail("sampler items not ascending");
      a.push_back(it.attribute_idx);
      w.push_back(it.weight);
      if (it.weight != 1.f && it.weight != -1.f) Fail("non-BINARY weight from the sampler");
    }
    ps->Add(a.data(), w.data(), static_cast<int>(a.size()));
  }
}
/* #endregion */

/* #region Node bank */
struct Node {
  int32_t node_id = 0;  // heap index, root = 1 (as nodewise chrono)
  int32_t depth = 0;    // root = 1 (as nodewise chrono)
  int32_t bin = 0;
  int64_t distinct = 0;
  int64_t lines = 0;  // distinct 64 B lines of one column touched by the rows
  std::vector<uint32_t> rows;  // original row ids, sorted, duplicates adjacent
  double BytesPerRow() const { return rows.empty() ? 0 : 64.0 * lines / rows.size(); }
};

struct Bank {
  std::string dataset;
  int64_t nrow = 0, bag_size = 0, tree_nodes = 0;
  int32_t F = 0, P = 0;
  std::vector<Node> nodes;
};

int BinOf(int64_t n) { return n < 1 ? -1 : static_cast<int>(std::floor(2.0 * std::log2(double(n)) + 1e-9)); }

void FinishNode(Node* nd) {
  int64_t distinct = 0, lines = 0;
  for (size_t i = 0; i < nd->rows.size(); ++i) {
    distinct += i == 0 || nd->rows[i] != nd->rows[i - 1];
    lines += i == 0 || (nd->rows[i] >> 4) != (nd->rows[i - 1] >> 4);
  }
  nd->distinct = distinct;
  nd->lines = lines;
  nd->bin = BinOf(nd->rows.size());
}

void WriteStr(std::ofstream& o, const std::string& s) {
  const uint32_t n = s.size();
  o.write(reinterpret_cast<const char*>(&n), 4);
  o.write(s.data(), n);
}
std::string ReadStr(std::ifstream& i) {
  uint32_t n = 0;
  i.read(reinterpret_cast<char*>(&n), 4);
  std::string s(n, '\0');
  i.read(s.data(), n);
  return s;
}
template <class T> void W(std::ofstream& o, T v) { o.write(reinterpret_cast<const char*>(&v), sizeof(T)); }
template <class T> T R(std::ifstream& i) { T v{}; i.read(reinterpret_cast<char*>(&v), sizeof(T)); return v; }

constexpr char kMagic[8] = {'L', 'F', 'B', 'A', 'N', 'K', '1', '\0'};

void SaveBank(const Bank& b, const std::string& path) {
  std::ofstream o(path, std::ios::binary);
  o.write(kMagic, 8);
  WriteStr(o, b.dataset);
  W(o, b.nrow); W(o, b.bag_size); W(o, b.tree_nodes); W(o, b.F); W(o, b.P);
  W<int64_t>(o, b.nodes.size());
  for (const auto& n : b.nodes) {
    W(o, n.node_id); W(o, n.depth); W<int64_t>(o, n.rows.size());
    o.write(reinterpret_cast<const char*>(n.rows.data()), n.rows.size() * 4);
  }
  if (!o) Fail(absl::StrCat("cannot write ", path));
}

Bank LoadBank(const std::string& path) {
  std::ifstream i(path, std::ios::binary);
  if (!i) Fail(absl::StrCat("cannot open bank ", path));
  char m[8];
  i.read(m, 8);
  if (memcmp(m, kMagic, 8) != 0) Fail("not a loop-fusion bank file");
  Bank b;
  b.dataset = ReadStr(i);
  b.nrow = R<int64_t>(i); b.bag_size = R<int64_t>(i); b.tree_nodes = R<int64_t>(i);
  b.F = R<int32_t>(i); b.P = R<int32_t>(i);
  const int64_t k = R<int64_t>(i);
  if (k <= 0 || k >= (int64_t{1} << 24)) Fail("bank node count out of range");
  b.nodes.resize(k);
  for (auto& n : b.nodes) {
    n.node_id = R<int32_t>(i); n.depth = R<int32_t>(i);
    n.rows.resize(R<int64_t>(i));
    i.read(reinterpret_cast<char*>(n.rows.data()), n.rows.size() * 4);
    FinishNode(&n);
  }
  if (!i) Fail(absl::StrCat("truncated bank ", path));
  return b;
}

// One full-depth tree on the materialized bag, rows routed, positions translated to original ids.
void BuildBank(const Data& data, const Configs& cfg) {
  const std::string out = absl::GetFlag(FLAGS_bank);
  std::mt19937_64 rng(Seed(absl::GetFlag(FLAGS_seed), 5, 0));
  std::vector<UnsignedExampleIdx> bag(data.ds.nrow());
  std::uniform_int_distribution<int64_t> u(0, data.ds.nrow() - 1);
  for (auto& r : bag) r = u(rng);
  hwy::VQSort(bag.data(), bag.size(), hwy::SortAscending());
  auto bagged_or = data.ds.Extract(bag);
  CHECK_OK(bagged_or.status());
  const VerticalDataset bagged = std::move(bagged_or).value();

  auto tc = cfg.train;
  tc.set_random_seed(absl::GetFlag(FLAGS_seed));
  auto& rf = *tc.MutableExtension(ydf::model::random_forest::proto::random_forest_config);
  rf.set_num_trees(1);
  rf.set_bootstrap_training_dataset(false);
  rf.set_winner_take_all_inference(false);
  rf.set_compute_oob_performances(false);
  FillDtConfig(rf.mutable_decision_tree());
  setenv("NO_EARLY_EXIT", "1", 1);  // else random_forest.cc exit(0)s after training
  std::unique_ptr<ydf::model::AbstractLearner> learner;
  CHECK_OK(ydf::model::GetLearner(tc, &learner));
  learner->mutable_deployment()->set_num_threads(1);
  const auto t0 = std::chrono::steady_clock::now();
  auto model_or = learner->TrainWithStatus(bagged);
  CHECK_OK(model_or.status());
  const auto model = std::move(model_or).value();
  const auto* forest = dynamic_cast<const ydf::model::DecisionForestInterface*>(model.get());
  CHECK(forest != nullptr && forest->decision_trees().size() == 1);
  const auto& tree = *forest->decision_trees()[0];
  fprintf(stderr, "bank tree trained in %.1f s, %lld nodes\n",
          std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(),
          (long long)tree.NumNodes());

  Bank b;
  b.dataset = data.name;
  b.nrow = data.ds.nrow();
  b.bag_size = bag.size();
  b.tree_nodes = tree.NumNodes();
  b.F = cfg.link.numerical_features_size();
  b.P = cfg.num_projections;
  const int64_t cap_rows = absl::GetFlag(FLAGS_max_rows_per_bin);
  const int cap_nodes = absl::GetFlag(FLAGS_nodes_per_bin);
  std::vector<std::vector<Node>> per_bin(80);
  std::vector<int64_t> seen(80, 0);
  std::mt19937_64 res_rng(Seed(absl::GetFlag(FLAGS_seed), 11, 0));
  std::map<std::pair<int, int64_t>, int64_t> hist;
  int64_t mismatches = 0;
  std::vector<UnsignedExampleIdx> buf(bagged.nrow()), tmp;
  Node root;
  bool root_kept = false;
  std::iota(buf.begin(), buf.end(), 0);
  struct Item { const dt::NodeWithChildren* n; size_t off, len; int depth; int64_t id; };
  std::vector<Item> stack = {{&tree.root(), 0, buf.size(), 1, 1}};
  while (!stack.empty()) {
    const Item it = stack.back();
    stack.pop_back();
    const auto& node = it.n->node();
    const int64_t expect = it.n->IsLeaf() ? node.num_pos_training_examples_without_weight()
                                          : node.condition().num_training_examples_without_weight();
    mismatches += expect != static_cast<int64_t>(it.len);
    hist[{it.n->IsLeaf() ? 1 : 0, static_cast<int64_t>(it.len)}]++;
    const int bin = BinOf(it.len);
    if (it.depth == 1) {  // the root is always kept, outside the reservoir (root_all, counter target root)
      root.rows.resize(it.len);
      for (size_t i = 0; i < it.len; ++i) root.rows[i] = bag[buf[it.off + i]];
      root.depth = 1;
      root.node_id = 1;
      root_kept = true;
    } else if (bin >= 0) {
      // Constant per bin (from its upper edge): a size-dependent cap let slots exceed the bin's vector.
      const int64_t hi = static_cast<int64_t>(std::ceil(std::pow(2.0, (bin + 1) / 2.0)));
      const int cap = static_cast<int>(std::max<int64_t>(1, std::min<int64_t>(cap_nodes, cap_rows / hi)));
      const int64_t k = seen[bin]++;
      int slot = -1;
      if (k < cap) {
        per_bin[bin].emplace_back();
        slot = per_bin[bin].size() - 1;
      } else {
        const int64_t j = std::uniform_int_distribution<int64_t>(0, k)(res_rng);
        if (j < cap) slot = j;
      }
      if (slot >= 0) {
        if (static_cast<size_t>(slot) >= per_bin[bin].size())
          Fail(absl::StrCat("bank reservoir slot ", slot, " out of range in bin ", bin));
        Node& nd = per_bin[bin][slot];
        nd.rows.resize(it.len);
        for (size_t i = 0; i < it.len; ++i) nd.rows[i] = bag[buf[it.off + i]];  // bag pos -> orig id
        nd.depth = it.depth;
        nd.node_id = it.id < INT32_MAX ? static_cast<int32_t>(it.id) : 0;
      }
    }
    if (it.n->IsLeaf()) continue;
    tmp.clear();
    size_t w = it.off;
    for (size_t i = it.off; i < it.off + it.len; ++i) {
      auto pos = dt::EvalCondition(node.condition(), bagged, buf[i]);
      CHECK_OK(pos.status());
      if (*pos) tmp.push_back(buf[i]); else buf[w++] = buf[i];
    }
    std::copy(tmp.begin(), tmp.end(), buf.begin() + w);
    const size_t nneg = w - it.off;
    const int64_t cid = it.id < (int64_t{1} << 62) ? 2 * it.id : 0;
    stack.push_back({it.n->neg_child(), it.off, nneg, it.depth + 1, cid});
    stack.push_back({it.n->pos_child(), w, it.len - nneg, it.depth + 1, cid ? cid + 1 : 0});
  }
  if (mismatches > 0) Fail(absl::StrCat("V4 routing self-check failed on ", mismatches, " nodes"));
  if (!root_kept) Fail("bank: the tree root was not reached");
  per_bin[BinOf(root.rows.size())].push_back(std::move(root));
  for (auto& v : per_bin)
    for (auto& nd : v) {
      FinishNode(&nd);
      if (!std::is_sorted(nd.rows.begin(), nd.rows.end())) Fail("bank node rows not sorted");
      b.nodes.push_back(std::move(nd));
    }
  SaveBank(b, out);
  std::ofstream h(out + ".node_hist.csv");
  h << "tree,is_leaf,num_examples,count\n";
  for (const auto& [k, v] : hist) h << 0 << "," << k.first << "," << k.second << "," << v << "\n";
  std::ofstream m(out + ".meta");
  m << "dataset=" << b.dataset << "\nnrow=" << b.nrow << "\nbag_size=" << b.bag_size
    << "\ntree_nodes=" << b.tree_nodes << "\nF=" << b.F << "\nP=" << b.P
    << "\nbank_nodes=" << b.nodes.size() << "\nroot_kept=1\nrouting_mismatches=0\neffective_dt_config="
    << cfg.base.ShortDebugString() << "\n";
  for (size_t bin = 0; bin < per_bin.size(); ++bin)  // tree nodes seen vs kept, per sqrt(2) bin
    if (seen[bin] > 0)
      m << "bin_" << bin << "=seen:" << seen[bin] << ",kept:" << per_bin[bin].size() << "\n";
  fprintf(stderr, "bank: %zu nodes written to %s (routing self-check passed)\n", b.nodes.size(), out.c_str());
}
/* #endregion */

/* #region Association probe and self-test */
struct ProbeData {
  VerticalDataset ds;
  std::vector<uint32_t> sel;
  lf::ProjSet ps;
  std::vector<dt::internal::Projection> projs;
  std::vector<int> nnz_of;
};

// Values over 6 decades with +0 and -0, BINARY weights (singletons too), nnz = 1..12.
ProbeData MakeProbe(uint64_t seed) {
  constexpr int kCols = 16, kRows = 2048, kPerNnz = 48;
  std::mt19937_64 rng(seed);
  std::uniform_real_distribution<double> ue(-3, 3), u01(0, 1);
  std::vector<std::vector<float>> v(kCols, std::vector<float>(kRows));
  for (auto& col : v)
    for (auto& x : col) {
      const double q = u01(rng);
      x = q < 0.05 ? 0.0f : q < 0.10 ? -0.0f
                     : static_cast<float>((u01(rng) < 0.5 ? -1 : 1) * std::pow(10.0, ue(rng)));
    }
  ProbeData pd;
  pd.ds = MakeDataset(kRows, kCols, [&](int c, int64_t r) { return v[c][r]; },
                      std::vector<int32_t>(kRows, 1));
  std::uniform_int_distribution<int> ur(0, kRows - 1);
  pd.sel.resize(kRows);
  for (auto& r : pd.sel) r = ur(rng);
  hwy::VQSort(pd.sel.data(), pd.sel.size(), hwy::SortAscending());
  for (int k = 1; k <= 12; ++k) {
    for (int j = 0; j < kPerNnz; ++j) {
      std::vector<int32_t> idx(kCols);
      std::iota(idx.begin(), idx.end(), 0);
      std::shuffle(idx.begin(), idx.end(), rng);
      idx.resize(k);
      hwy::VQSort(idx.data(), idx.size(), hwy::SortAscending());
      dt::internal::Projection pr;
      std::vector<int32_t> a;
      std::vector<float> w;
      for (int c : idx) {
        const float wt = u01(rng) < 0.5 ? -1.f : 1.f;
        pr.push_back({c, wt});
        a.push_back(c);
        w.push_back(wt);
      }
      pd.projs.push_back(pr);
      pd.ps.Add(a.data(), w.data(), k);
      pd.nnz_of.push_back(k);
    }
  }
  return pd;
}

std::vector<const float*> ColumnTable(const dt::internal::ProjectionEvaluator& ev, int max_attr,
                                      const VerticalDataset& ds) {
  std::vector<const float*> cols(max_attr + 1, nullptr);
  for (int a = 0; a <= max_attr; ++a)
    if (ds.data_spec().columns(a).type() == ydf::dataset::proto::NUMERICAL) cols[a] = ev.AttributeData(a);
  return cols;
}

uint32_t Bits(float f) {
  uint32_t u;
  memcpy(&u, &f, 4);
  return u;
}

// Calls S-lib on the probe and returns the unique association that matches it bit for bit.
lf::Assoc ProbeAssociation(const std::string& out_dir) {
  ProbeData pd = MakeProbe(Seed(77, 1, 0));
  google::protobuf::RepeatedField<int32_t> feats;
  for (int c = 0; c < 16; ++c) feats.Add(c);
  dt::internal::ProjectionEvaluator ev(pd.ds, feats);
  const auto cols = ColumnTable(ev, 15, pd.ds);
  const auto assocs = lf::AllAssocs();
  std::vector<std::vector<int64_t>> mism(assocs.size(), std::vector<int64_t>(13, 0));
  std::vector<float> vals, x(16), w(16);
  for (size_t p = 0; p < pd.projs.size(); ++p) {
    CHECK_OK(ev.Evaluate(pd.projs[p], pd.sel, &vals));
    const int k = pd.nnz_of[p];
    for (int t = 0; t < k; ++t) w[t] = pd.projs[p][t].weight;
    for (size_t i = 0; i < pd.sel.size(); ++i) {
      for (int t = 0; t < k; ++t) x[t] = cols[pd.projs[p][t].attribute_idx][pd.sel[i]];
      for (size_t a = 0; a < assocs.size(); ++a)
        mism[a][k] += Bits(lf::RefChain(assocs[a], x.data(), w.data(), k)) != Bits(vals[i]);
    }
  }
  std::string table = "nnz";
  for (const auto& a : assocs) table += "," + lf::AssocName(a);
  table += "\n";
  std::vector<int> matching;
  for (size_t a = 0; a < assocs.size(); ++a) {
    int64_t tot = 0;
    for (int k = 1; k <= 12; ++k) tot += mism[a][k];
    if (tot == 0) matching.push_back(a);
  }
  for (int k = 1; k <= 12; ++k) {
    table += std::to_string(k);
    for (size_t a = 0; a < assocs.size(); ++a) table += "," + std::to_string(mism[a][k]);
    table += "\n";
  }
  fprintf(stderr, "association probe (rows differing from S-lib, per nnz):\n%s", table.c_str());
  if (!out_dir.empty()) std::ofstream(out_dir + "/association_probe.csv") << table;
  if (matching.size() != 1) {
    Fail(absl::StrCat("association probe: ", matching.size(),
                      " candidate orders match S-lib on every nnz (need exactly 1)"));
  }
  const lf::Assoc chosen = assocs[matching[0]];
  const std::string expect = absl::GetFlag(FLAGS_expect_assoc);
  if (expect != "any" && expect != lf::AssocName(chosen))
    Fail(absl::StrCat("probe found ", lf::AssocName(chosen), ", --expect_assoc=", expect));
  fprintf(stderr, "association: %s\n", lf::AssocName(chosen).c_str());
  return chosen;
}

struct SelfTestCtx {
  const ProbeData* pd;
  const std::vector<const float*>* cols;
  lf::Assoc assoc;
  std::vector<int> seen;
  int64_t mismatches = 0;
  int64_t calls = 0;
};

void SelfTestSink(void* c, int p, const float* out, size_t n) {
  auto* s = static_cast<SelfTestCtx*>(c);
  ++s->calls;
  ++s->seen[p];
  const auto& ps = s->pd->ps;
  float x[64];
  const float* w = ps.w.data() + ps.off[p];
  const int k = ps.nnz(p);
  for (size_t i = 0; i < n; ++i) {
    for (int t = 0; t < k; ++t) x[t] = (*s->cols)[ps.attr[ps.off[p] + t]][s->pd->sel[i]];
    s->mismatches += Bits(lf::RefChain(s->assoc, x, w, k)) != Bits(out[i]);
  }
}

struct JobSplit {
  int jobs, per_job, last;
};
// training.cc:1755-1763, 1889-1895. Kept as a reference check of the pre-analysis only.
JobSplit SplitJobs(int T, int P) {
  int jobs = std::min(T, P);
  const int per = (P + jobs - 1) / jobs;
  jobs = (P + per - 1) / per;
  return {jobs, per, P - (jobs - 1) * per};
}

int SelfTest() {
  ProbeData pd = MakeProbe(Seed(78, 1, 0));
  google::protobuf::RepeatedField<int32_t> feats;
  for (int c = 0; c < 16; ++c) feats.Add(c);
  dt::internal::ProjectionEvaluator ev(pd.ds, feats);
  const auto cols = ColumnTable(ev, 15, pd.ds);
  const std::vector<std::string> arms = {
      "s_copy", "s_sorted", "c_4row", "c_spec", "f_anchor", "f_batch4", "f_batch16", "f_batch64",
      "f_batchP", "f_orderedbatch16", "t_tile16", "t_tile32", "t_tile128", "t_tileauto"};
  const size_t n = pd.sel.size();
  lf::Scratch s;
  int total_terms = 0;
  for (int p = 0; p < pd.ps.P; ++p) total_terms += pd.ps.nnz(p);
  s.Reserve(pd.ps.P, total_terms, 15);
  std::vector<float> arena(static_cast<size_t>(pd.ps.P) * n);
  int failures = 0;
  for (int pass = 0; pass < 2; ++pass) {  // pass 1: tiny arena, every fused arm falls back
    s.arena = arena.data();
    s.arena_floats = pass == 0 ? arena.size() : n;
    for (const lf::Assoc assoc : lf::AllAssocs()) {
      for (const auto& name : arms) {
        lf::ArmSpec spec;
        CHECK(lf::ParseLocalArm(name, &spec)) << name;
        SelfTestCtx ctx{&pd, &cols, assoc, std::vector<int>(pd.ps.P, 0)};
        const auto info = lf::RunArm(spec, assoc, cols.data(), pd.sel.data(), n, pd.ps, 8.0, 65536,
                                     &s, &SelfTestSink, &ctx);
        int bad_seen = 0;
        for (int v : ctx.seen) bad_seen += v != 1;
        const bool ok = ctx.mismatches == 0 && bad_seen == 0;
        failures += !ok;
        fprintf(stderr, "selftest %-16s %-16s arena=%s fallback=%d rows_x_proj=%lld mismatches=%lld %s\n",
                name.c_str(), lf::AssocName(assoc).c_str(), pass == 0 ? "full" : "tiny", info.fallback,
                (long long)(ctx.calls * n), (long long)ctx.mismatches, ok ? "PASS" : "FAIL");
      }
    }
  }
  // The two reference functions agree on every probe value (each written independently).
  for (const lf::Assoc assoc : lf::AllAssocs()) {
    int64_t diff = 0, vals = 0;
    float x[64];
    for (int p = 0; p < pd.ps.P; ++p) {
      const int k = pd.ps.nnz(p);
      const float* w = pd.ps.w.data() + pd.ps.off[p];
      for (size_t i = 0; i < n; ++i, ++vals) {
        for (int t = 0; t < k; ++t) x[t] = cols[pd.ps.attr[pd.ps.off[p] + t]][pd.sel[i]];
        diff += Bits(lf::RefChain(assoc, x, w, k)) != Bits(lf::RefChainOrdered(assoc, x, w, k));
      }
    }
    failures += diff != 0;
    fprintf(stderr, "selftest reference_crosscheck %-16s values=%lld mismatches=%lld %s\n",
            lf::AssocName(assoc).c_str(), (long long)vals, (long long)diff, diff ? "FAIL" : "PASS");
  }
  // Job-split arithmetic of training.cc (pre-analysis reference).
  struct Case { int T, P, jobs, per, last; };
  for (const Case c : {Case{48, 512, 47, 11, 6}, Case{48, 1000, 48, 21, 13}, Case{48, 28, 28, 1, 1},
                       Case{48, 34, 34, 1, 1}, Case{48, 6, 6, 1, 1}, Case{1, 45, 1, 45, 45}}) {
    const JobSplit j = SplitJobs(c.T, c.P);
    const bool ok = j.jobs == c.jobs && j.per_job == c.per && j.last == c.last;
    failures += !ok;
    fprintf(stderr, "selftest job_split T=%d P=%d -> jobs=%d per_job=%d last=%d %s\n", c.T, c.P,
            j.jobs, j.per_job, j.last, ok ? "PASS" : "FAIL");
  }
  fprintf(stderr, "selftest: %d failures\n", failures);
  return failures == 0 ? 0 : 1;
}
/* #endregion */

/* #region Count mode (machine-independent reuse counts with the real sampler) */
int LoadsBatched(const lf::ProjSet& ps, const std::vector<int32_t>& order, int B) {
  int loads = 0;
  std::unordered_map<int, int> seen;
  for (size_t k0 = 0; k0 < order.size(); k0 += B) {
    seen.clear();
    for (size_t k = k0; k < std::min(order.size(), k0 + B); ++k)
      for (int j = ps.off[order[k]]; j < ps.off[order[k] + 1]; ++j) seen[ps.attr[j]] = 1;
    loads += seen.size();
  }
  return loads;
}

void CountMode(const Data& data, const Configs& cfg, lf::Assoc assoc) {
  const std::string out = absl::GetFlag(FLAGS_out_dir);
  const std::string tag = absl::GetFlag(FLAGS_tag);
  const int nodes = absl::GetFlag(FLAGS_count_nodes);
  const int P = cfg.num_projections;
  const int F = cfg.link.numerical_features_size();
  std::map<std::string, double> sum;  // ratio of means: sum loads / sum reads
  lf::ProjSet ps;
  std::vector<dt::internal::Projection> projs;
  std::vector<int8_t> mono;
  std::vector<uint64_t> keys;
  std::vector<int32_t> sorted, ident;
  for (int k = 0; k < nodes; ++k) {
    SampleNode(cfg, data.ds, Seed(absl::GetFlag(FLAGS_seed), 51, k), &ps, &projs, &mono);
    lf::AnchorSortedOrder(ps, &keys, &sorted);
    ident.resize(P);
    std::iota(ident.begin(), ident.end(), 0);
    double reads = ps.attr.size();
    std::set<int> anchors;
    std::set<std::vector<int32_t>> distinct_proj;
    int singles = 0, dups = 0;
    for (int p = 0; p < P; ++p) {
      anchors.insert(ps.attr[ps.off[p]]);
      singles += ps.nnz(p) == 1;
      std::vector<int32_t> key(ps.attr.begin() + ps.off[p], ps.attr.begin() + ps.off[p + 1]);
      for (int j = ps.off[p]; j < ps.off[p + 1]; ++j) key.push_back(ps.w[j] > 0 ? 1 : -1);
      dups += !distinct_proj.insert(key).second;
    }
    sum["reads"] += reads;
    sum["loads_full"] += LoadsBatched(ps, ident, P);
    sum["loads_anchor"] += reads - (P - static_cast<double>(anchors.size()));
    sum["anchors"] += anchors.size();
    for (int B : {4, 16, 64}) sum[absl::StrCat("loads_ordered_b", B)] += LoadsBatched(ps, ident, B);
    for (int B : {16, 64}) sum[absl::StrCat("loads_sorted_b", B)] += LoadsBatched(ps, sorted, B);
    sum["singletons"] += singles;
    sum["dup_projections"] += dups;
  }
  // Per-node constant projections (min == max of S-lib's outputs) on the bank, if given.
  int64_t const_proj = 0, const_nodes = 0;
  if (!absl::GetFlag(FLAGS_bank).empty()) {
    const Bank bank = LoadBank(absl::GetFlag(FLAGS_bank));
    dt::internal::ProjectionEvaluator ev(data.ds, cfg.link.numerical_features());
    std::vector<float> vals;
    for (size_t i = 0; i < bank.nodes.size(); ++i) {
      SampleNode(cfg, data.ds, Seed(absl::GetFlag(FLAGS_seed), 23, i, 0), &ps, &projs, &mono);
      for (int p = 0; p < P; ++p) {
        CHECK_OK(ev.Evaluate(projs[p], bank.nodes[i].rows, &vals));
        const auto [mn, mx] = std::minmax_element(vals.begin(), vals.end());
        const_proj += *mn == *mx;
      }
      ++const_nodes;
    }
  }
  const std::string path = absl::StrCat(out, "/reuse_counts_", data.name, tag.empty() ? "" : "_" + tag, ".csv");
  std::ofstream o(path);
  o << "dataset,F,P,nodes,assoc,reads_per_proj,distinct_over_F,saved_full,saved_anchor,anchors_over_P,"
       "saved_ordered_b4,saved_ordered_b16,saved_ordered_b64,saved_sorted_b16,saved_sorted_b64,"
       "singleton_share,dup_projections_per_node,const_projections,const_nodes\n";
  const double R = sum["reads"];
  o << data.name << "," << F << "," << P << "," << nodes << "," << lf::AssocName(assoc) << ","
    << R / (double(nodes) * P) << "," << sum["loads_full"] / (double(nodes) * F) << ","
    << 1 - sum["loads_full"] / R << "," << 1 - sum["loads_anchor"] / R << ","
    << sum["anchors"] / (double(nodes) * P) << "," << 1 - sum["loads_ordered_b4"] / R << ","
    << 1 - sum["loads_ordered_b16"] / R << "," << 1 - sum["loads_ordered_b64"] / R << ","
    << 1 - sum["loads_sorted_b16"] / R << "," << 1 - sum["loads_sorted_b64"] / R << ","
    << sum["singletons"] / (double(nodes) * P) << "," << sum["dup_projections"] / nodes << ","
    << const_proj << "," << const_nodes << "\n";
  fprintf(stderr, "count: wrote %s (saved_full %.4f, saved_anchor %.4f)\n", path.c_str(),
          1 - sum["loads_full"] / R, 1 - sum["loads_anchor"] / R);
}
/* #endregion */

/* #region Timing (RF regime: one tree per thread, per-node kernels single-threaded) */
enum class ArmClass { kSLib, kSLibSeq, kLocal };
struct ArmDef {
  std::string name;
  ArmClass cls = ArmClass::kLocal;
  lf::ArmSpec spec;
  bool reorders = false;
};

std::vector<ArmDef> ParseArms(const std::string& list, char level) {
  std::vector<ArmDef> out;
  std::set<std::string> names;
  for (const auto& a : SplitList(list)) {
    if (!names.insert(a).second) Fail(absl::StrCat("arm listed twice: ", a));
    ArmDef d;
    d.name = a;
    if (a == "s_lib") d.cls = ArmClass::kSLib;
    else if (a == "s_lib_seq") {
      d.cls = ArmClass::kSLibSeq;
      if (level != 'B') Fail("s_lib_seq exists at Level B only (it differs from s_lib only in bin draws)");
    } else if (!lf::ParseLocalArm(a, &d.spec)) Fail(absl::StrCat("unknown arm ", a));
    d.reorders = d.cls == ArmClass::kLocal && lf::ReordersProjections(d.spec);
    out.push_back(d);
  }
  if (out.empty()) Fail("empty --arms");
  return out;
}

struct Prep {
  const Node* node = nullptr;
  int64_t bank_idx = 0;
  std::vector<uint32_t> private_rows;  // root_all: private copy of the root's rows
  const std::vector<uint32_t>* rows = nullptr;
  lf::ProjSet ps;
  std::vector<dt::internal::Projection> projs;
  std::vector<int8_t> mono;
  std::vector<int32_t> labels;
  ydf::utils::IntegerDistributionDouble dist;
  bool exact = false;
  int64_t ma = 0;
  uint64_t key = 0;  // seeds bin engines
};

struct Shared {
  const Data* data = nullptr;
  const Configs* cfg = nullptr;
  const Bank* bank = nullptr;
  lf::Assoc assoc;
  char level = 'B';
  std::vector<ArmDef> arms;  // timed arms incl. the two S-copy drift blocks at [0] and [end]
  int threads = 1, passes = 3, warmup = 4;
  bool self_warm = false;
  size_t arena_floats = 0;
  int arena_mult = 1;  // outputs of n floats the widest arm needs at once
  size_t l2_bytes = 0;
  std::vector<std::vector<int64_t>> nodes_of_replica;  // bank indices, bins in cyclic order
  std::vector<uint32_t> iota;
  SpinBarrier* barrier = nullptr;
  std::atomic<int>* done = nullptr;
};

struct Cellv {  // per (pass, local node, arm)
  double ticks = 0, rerun_ticks = 0, ap_ticks = 0;
  int reruns = 0, fallback = 0, tile_rows = 0, units = 0;
};

class Worker;
struct BCtx {
  Worker* w;
  Prep* pr;
  const dt::proto::DecisionTreeTrainingConfig* d;
  bool hist;
  bool reduce;
  ydf::utils::RandomEngine* seq_rng;  // s_lib_seq: one engine per node, drawn in order
};

class Worker {
 public:
  Worker(const Shared& s, int tid)
      : s_(s), tid_(tid), ev_(s.data->ds, s.cfg->link.numerical_features()) {
    cols_ = ColumnTable(ev_, s.cfg->max_attr, s.data->ds);
  }

  void Prepare() {
    const auto& ids = s_.nodes_of_replica[tid_];
    preps_.resize(ids.size());
    size_t max_n = 1;
    int max_terms = 1;
    const auto& labels = Labels(*s_.data);
    for (size_t k = 0; k < ids.size(); ++k) {
      Prep& p = preps_[k];
      p.bank_idx = ids[k];
      p.node = &s_.bank->nodes[ids[k]];
      if (absl::GetFlag(FLAGS_node_subset) == "root_all") {
        p.private_rows = p.node->rows;
        p.rows = &p.private_rows;
      } else {
        p.rows = &p.node->rows;
      }
      SampleNode(*s_.cfg, s_.data->ds, Seed(absl::GetFlag(FLAGS_seed), 23, ids[k], tid_), &p.ps,
                 &p.projs, &p.mono);
      dt::ClassificationLabelStats ls(labels);
      ls.num_label_classes = 3;
      p.labels = dt::ExtractLabels(ls, *p.rows);
      p.dist.SetNumClasses(3);
      for (int32_t l : p.labels) p.dist.Add(l, 1.0);
      p.exact = static_cast<int64_t>(p.rows->size()) < absl::GetFlag(FLAGS_rf_threshold);
      p.ma = static_cast<int64_t>(p.rows->size()) * static_cast<int64_t>(p.ps.attr.size());
      p.key = Seed(absl::GetFlag(FLAGS_seed), 29, ids[k], tid_);
      max_n = std::max(max_n, p.rows->size());
      max_terms = std::max<int>(max_terms, p.ps.attr.size());
    }
    const int P = s_.cfg->num_projections;
    scratch_.Reserve(P, max_terms, s_.cfg->max_attr);
    const size_t arena = std::min(s_.arena_floats, static_cast<size_t>(s_.arena_mult) * max_n);
    scratch_.arena = AllocPrefaulted(arena);
    scratch_.arena_floats = arena;
    scratch_.values.reserve(max_n);
    scratch_.values.resize(max_n);  // pre-faulted, resize(n) never reallocates afterwards
    libvals_.reserve(max_n);
    libvals_.resize(max_n);
    ref_.resize(max_n);
    conds_.resize(P);
    better_.resize(P);
    for (auto& c : conds_) c.set_split_score(0);  // allocates proto internals once
    results_.assign(s_.passes, std::vector<std::vector<Cellv>>(preps_.size(), std::vector<Cellv>(s_.arms.size())));
    ref_cond_.assign(preps_.size(), "");
    ref_best_.assign(preps_.size(), -2);
    const_proj_.assign(preps_.size(), 0);
  }

  // V1 (outputs vs S-lib, memcmp) and V2 (conditions vs S-copy) on every node and arm.
  void CheckPass(bool pre) {
    const char* when = pre ? "pre" : "post";
    for (size_t k = 0; k < preps_.size(); ++k) {
      Prep& p = preps_[k];
      check_ctx_prep_ = &p;
      if (pre) {  // constant projections (min == max) from S-lib outputs
        int c = 0;
        for (int q = 0; q < p.ps.P; ++q) {
          CHECK_OK(ev_.Evaluate(p.projs[q], *p.rows, &libvals_));
          const auto [mn, mx] = std::minmax_element(libvals_.begin(), libvals_.end());
          c += *mn == *mx;
        }
        const_proj_[k] = c;
      }
      for (const ArmDef& a : s_.arms) {
        if (a.cls != ArmClass::kLocal) continue;
        v1_bad_ = 0;
        lf::RunArm(a.spec, s_.assoc, cols_.data(), p.rows->data(), p.rows->size(), p.ps,
                   p.node->BytesPerRow(), s_.l2_bytes, &scratch_, &V1Sink, this);
        if (v1_bad_ > 0) {
          Fail(absl::StrCat("V1 (", when, "): arm ", a.name, " differs from S-lib on node ",
                            p.bank_idx, " (n = ", p.rows->size(), "): ", v1_bad_,
                            " values, first ", v1_first_));
        }
      }
      if (s_.level != 'B') continue;
      // V2 reference: S-copy, sequential, per-(node, p) bin engines.
      ArmDef scopy;
      scopy.name = "s_copy";
      lf::ParseLocalArm("s_copy", &scopy.spec);
      int best = -1;
      std::string ref;
      RunNodeB(p, scopy, nullptr, &best, &ref);
      ref_cond_[k] = ref;
      ref_best_[k] = best;
      for (const ArmDef& a : s_.arms) {
        if (a.cls == ArmClass::kSLibSeq && !p.exact) continue;  // bins drawn differently
        int b2 = -1;
        std::string c2;
        RunNodeB(p, a, nullptr, &b2, &c2);
        if (b2 != best || c2 != ref) {
          Fail(absl::StrCat("V2 (", when, "): arm ", a.name, " condition differs from S-copy on node ",
                            p.bank_idx, " (n = ", p.rows->size(), ", best p ", b2, " vs ", best, ")"));
        }
      }
    }
  }

  void Run() {
    const int A = s_.arms.size();
    CheckPass(true);
    s_.barrier->Wait();
    int block = 0;
    for (int pass = 0; pass < s_.passes; ++pass) {
      // Drift blocks first and last, the other arms rotated by pass. Bridge: s_lib only.
      std::vector<int> order;
      if (s_.level == 'b') {
        order = {1};
      } else {
        order.push_back(0);
        for (int r = 0; r < A - 2; ++r) order.push_back(1 + (r + pass) % (A - 2));
        if (absl::GetFlag(FLAGS_arm_order) == "reverse_rotate") std::reverse(order.begin() + 1, order.end());
        order.push_back(A - 1);
      }
      std::mt19937_64 orng(Seed(absl::GetFlag(FLAGS_seed), 17, tid_, pass));
      std::vector<int> local(preps_.size());
      std::iota(local.begin(), local.end(), 0);
      // Shuffle within bins, keep the cyclic bin order of the replica's list.
      for (size_t i = 0; i < local.size();) {
        size_t j = i;
        while (j < local.size() && preps_[local[j]].node->bin == preps_[local[i]].node->bin) ++j;
        std::shuffle(local.begin() + i, local.begin() + j, orng);
        i = j;
      }
      for (int ai : order) {
        const ArmDef& arm = s_.arms[ai];
        s_.barrier->Wait();
        int prev_bin = -1;
        for (size_t i = 0; i < local.size(); ++i) {
          Prep& p = preps_[local[i]];
          if (p.node->bin != prev_bin) {  // untimed warm-up: the bin's last nodes, never the next timed one
            prev_bin = p.node->bin;
            size_t end = i;
            while (end < local.size() && preps_[local[end]].node->bin == prev_bin) ++end;
            const size_t w = std::min<size_t>(s_.warmup, end - i - 1);
            for (size_t j = end - w; j < end; ++j) Measure(preps_[local[j]], arm, nullptr);
          }
          Cellv& c = results_[pass][local[i]][ai];
          Measure(p, arm, &c);
          if (s_.level == 'B' && arm.cls != ArmClass::kSLibSeq) CheckCondition(local[i], arm);
        }
        // Keep the load on until the slowest replica is done with this arm.
        const int target = (++block) * s_.threads;
        s_.done->fetch_add(1);
        for (size_t i = 0; s_.done->load() < target; i = (i + 1) % std::max<size_t>(1, local.size()))
          if (!local.empty()) Measure(preps_[local[i]], arm, nullptr);
      }
    }
    s_.barrier->Wait();
    CheckPass(false);
  }

  const std::vector<Prep>& preps() const { return preps_; }
  const std::vector<std::vector<std::vector<Cellv>>>& results() const { return results_; }
  const std::vector<int>& const_proj() const { return const_proj_; }

 private:
  void CheckCondition(int k, const ArmDef& a) {
    if (last_best_ != ref_best_[k] || last_cond_ != ref_cond_[k]) {
      Fail(absl::StrCat("V2 (timed pass): arm ", a.name, " condition differs on node ",
                        preps_[k].bank_idx));
    }
  }

  static void V1Sink(void* c, int p, const float* out, size_t n) {
    auto* w = static_cast<Worker*>(c);
    const Prep& pr = *w->check_ctx_prep_;
    CHECK_OK(w->ev_.Evaluate(pr.projs[p], *pr.rows, &w->ref_));
    if (memcmp(out, w->ref_.data(), n * sizeof(float)) != 0) {
      for (size_t i = 0; i < n; ++i) {
        if (Bits(out[i]) != Bits(w->ref_[i])) {
          if (w->v1_bad_ == 0)
            w->v1_first_ = absl::StrCat("p ", p, " row ", i, ": ", out[i], " vs ", w->ref_[i]);
          ++w->v1_bad_;
        }
      }
    }
  }

  // One finder call, as the driver's EvaluateProjection call.
  dt::SplitSearchResult Finder(const BCtx& b, int p, const float* vals, size_t n,
                               dt::proto::NodeCondition* cond) {
    dt::ClassificationLabelStats ls(Labels(*s_.data));
    ls.num_label_classes = 3;
    ls.label_distribution = b.pr->dist;
    ydf::utils::RandomEngine* rng = nullptr;
    if (b.hist) {
      if (b.seq_rng != nullptr) {
        rng = b.seq_rng;
      } else {
        bin_rng_.seed(static_cast<uint32_t>(Seed(b.pr->key, p, 0)));
        rng = &bin_rng_;
      }
    }
    auto r = dt::EvaluateProjection(*b.d, ls, absl::MakeConstSpan(s_.iota.data(), n), empty_w_,
                                    b.pr->labels, absl::MakeConstSpan(vals, n), internal_,
                                    b.pr->projs[p].front().attribute_idx, constraints_,
                                    b.pr->mono[p], cond, &cache_, rng);
    CHECK_OK(r.status());
    return *r;
  }

  static void BSink(void* c, int p, const float* out, size_t n) {
    auto* b = static_cast<BCtx*>(c);
    Worker* w = b->w;
    if (b->reduce) {
      w->conds_[p].Clear();
      w->better_[p] = w->Finder(*b, p, out, n, &w->conds_[p]) == dt::SplitSearchResult::kBetterSplitFound;
    } else if (w->Finder(*b, p, out, n, &w->best_) == dt::SplitSearchResult::kBetterSplitFound) {
      w->best_p_ = p;
    }
  }

  // In-order reduction of per-projection results, float ties rerun from the running best (4.4).
  void Reduce(const BCtx& b, const Prep& pr, Cellv* c) {
    const size_t n = pr.rows->size();
    bool initial = true;
    for (int p = 0; p < pr.ps.P; ++p) {
      if (!better_[p]) continue;
      if (initial) {
        best_.CopyFrom(conds_[p]);
        best_p_ = p;
        initial = false;
        continue;
      }
      const float sp = conds_[p].split_score(), sb = best_.split_score();
      if (sp > sb) {
        best_.CopyFrom(conds_[p]);
        best_p_ = p;
      } else if (sp == sb) {
        const uint64_t t0 = TickStart();
        tie_.CopyFrom(best_);
        // Recompute p's projected values with the stock kernel, then the stock finder call.
        s_copy_once_.resize(n);
        CHECK_OK(ev_.Evaluate(pr.projs[p], *pr.rows, &s_copy_once_));
        if (Finder(b, p, s_copy_once_.data(), n, &tie_) == dt::SplitSearchResult::kBetterSplitFound) {
          best_.CopyFrom(tie_);
          best_p_ = p;
        }
        const uint64_t t1 = TickEnd();
        if (c) {
          c->rerun_ticks += double(t1 - t0);
          ++c->reruns;
        }
      }
    }
  }

  // Level B over one node. Timed when c != nullptr. Writes best p and serialized condition.
  void RunNodeB(Prep& p, const ArmDef& a, Cellv* c, int* best_p, std::string* cond) {
    const size_t n = p.rows->size();
    const auto* d = p.exact ? &s_.cfg->exact : &s_.cfg->base;
    if (a.cls == ArmClass::kSLibSeq && !p.exact) seq_rng_.seed(static_cast<uint32_t>(Seed(p.key, 99, 0)));
    BCtx b{this, &p, d, !p.exact, a.reorders, a.cls == ArmClass::kSLibSeq ? &seq_rng_ : nullptr};
    best_.Clear();
    best_p_ = -1;
    lf::ArmRunInfo info;
    const uint64_t t0 = TickStart();
    if (a.cls == ArmClass::kLocal) {
      info = lf::RunArm(a.spec, s_.assoc, cols_.data(), p.rows->data(), n, p.ps, p.node->BytesPerRow(),
                        s_.l2_bytes, &scratch_, &BSink, &b);
      if (a.reorders) Reduce(b, p, c);  // a fallback still filled conds_ through the sink
    } else {
      for (int q = 0; q < p.ps.P; ++q) {
        CHECK_OK(ev_.Evaluate(p.projs[q], *p.rows, &libvals_));
        BSink(&b, q, libvals_.data(), n);
      }
    }
    const uint64_t t1 = TickEnd();
    if (c) {
      c->ticks = double(t1 - t0);
      c->fallback = info.fallback;
      c->tile_rows = info.tile_rows;
      c->units = info.units;
    }
    *best_p = best_p_;
    *cond = best_.SerializeAsString();
  }

  // Bridge: S-lib with sequential bins, one tick pair around each Evaluate call.
  void RunNodeBridge(Prep& p, Cellv* c) {
    const size_t n = p.rows->size();
    const auto* d = p.exact ? &s_.cfg->exact : &s_.cfg->base;
    if (!p.exact) seq_rng_.seed(static_cast<uint32_t>(Seed(p.key, 99, 0)));
    BCtx b{this, &p, d, !p.exact, false, &seq_rng_};
    best_.Clear();
    best_p_ = -1;
    double ap = 0;
    const uint64_t t0 = TickStart();
    for (int q = 0; q < p.ps.P; ++q) {
      const uint64_t a0 = TickStart();
      CHECK_OK(ev_.Evaluate(p.projs[q], *p.rows, &libvals_));
      const uint64_t a1 = TickEnd();
      ap += double(a1 - a0);
      BSink(&b, q, libvals_.data(), n);
    }
    const uint64_t t1 = TickEnd();
    if (c) {
      c->ticks = double(t1 - t0);
      c->ap_ticks = ap;
    }
  }

  void Measure(Prep& p, const ArmDef& a, Cellv* c) {
    if (s_.self_warm) {
      lf::ArmSpec sc;
      lf::ParseLocalArm("s_copy", &sc);
      lf::RunArm(sc, s_.assoc, cols_.data(), p.rows->data(), p.rows->size(), p.ps,
                 p.node->BytesPerRow(), s_.l2_bytes, &scratch_, nullptr, nullptr);
    }
    if (s_.level == 'b') return RunNodeBridge(p, c);
    if (s_.level == 'B') return RunNodeB(p, a, c, &last_best_, &last_cond_);
    // Level A: AP only, no sink.
    const size_t n = p.rows->size();
    lf::ArmRunInfo info;
    const uint64_t t0 = TickStart();
    if (a.cls == ArmClass::kSLib) {
      for (int q = 0; q < p.ps.P; ++q) CHECK_OK(ev_.Evaluate(p.projs[q], *p.rows, &libvals_));
    } else {
      info = lf::RunArm(a.spec, s_.assoc, cols_.data(), p.rows->data(), n, p.ps,
                        p.node->BytesPerRow(), s_.l2_bytes, &scratch_, nullptr, nullptr);
    }
    const uint64_t t1 = TickEnd();
    if (c) {
      c->ticks = double(t1 - t0);
      c->fallback = info.fallback;
      c->tile_rows = info.tile_rows;
      c->units = info.units;
    }
  }

  const Shared& s_;
  const int tid_;
  dt::internal::ProjectionEvaluator ev_;
  std::vector<const float*> cols_;
  std::vector<Prep> preps_;
  lf::Scratch scratch_;
  std::vector<float> libvals_, ref_, s_copy_once_, empty_w_;
  std::vector<dt::proto::NodeCondition> conds_;
  std::vector<uint8_t> better_;
  dt::proto::NodeCondition best_, tie_;
  int best_p_ = -1;
  dt::SplitterPerThreadCache cache_;
  dt::InternalTrainConfig internal_;
  dt::NodeConstraints constraints_;
  ydf::utils::RandomEngine bin_rng_, seq_rng_;
  std::vector<std::vector<std::vector<Cellv>>> results_;
  std::vector<std::string> ref_cond_;
  std::vector<int> ref_best_, const_proj_;
  int last_best_ = -1;
  std::string last_cond_;
  const Prep* check_ctx_prep_ = nullptr;
  int64_t v1_bad_ = 0;
  std::string v1_first_;
};

// Outputs of n floats alive at once for the widest arm (anchor chunks <= 16, batches B, tile P).
int ArenaMult(const std::vector<ArmDef>& arms, int P) {
  int m = 1;
  for (const auto& a : arms) {
    if (a.cls != ArmClass::kLocal) continue;
    switch (a.spec.kind) {
      case lf::ArmKind::kFAnchor: m = std::max(m, std::min(16, P)); break;
      case lf::ArmKind::kFBatch:
      case lf::ArmKind::kFOrderedBatch: m = std::max(m, a.spec.param < 0 ? P : std::min(a.spec.param, P)); break;
      case lf::ArmKind::kTTile: m = std::max(m, P); break;
      default: break;
    }
  }
  return m;
}

// Index of the tree root (depth 1) in the bank. Exit 2 if absent (banks from before root_kept).
int64_t RootIndex(const Bank& bank) {
  for (size_t i = 0; i < bank.nodes.size(); ++i)
    if (bank.nodes[i].depth == 1) return static_cast<int64_t>(i);
  Fail("the bank holds no depth-1 node (rebuild it: root_kept=1)");
}

// Bank nodes dealt to replicas: per bin, largest first to the least-loaded replica (n x P work).
std::vector<std::vector<int64_t>> DealNodes(const Bank& bank, int T) {
  std::vector<std::vector<int64_t>> by_bin(80);
  const double frac = absl::GetFlag(FLAGS_bank_fraction);
  std::mt19937_64 rng(Seed(absl::GetFlag(FLAGS_seed), 61, 0));
  for (size_t i = 0; i < bank.nodes.size(); ++i) by_bin[bank.nodes[i].bin].push_back(i);
  std::vector<std::vector<int64_t>> per(T);
  if (absl::GetFlag(FLAGS_node_subset) == "root_all") {
    const int64_t root = RootIndex(bank);
    for (auto& v : per) v.push_back(root);
    return per;
  }
  std::vector<double> load(T, 0);
  std::vector<std::vector<std::vector<int64_t>>> per_bin(T, std::vector<std::vector<int64_t>>(80));
  for (int b = 0; b < 80; ++b) {
    auto ids = by_bin[b];
    if (ids.empty()) continue;
    std::shuffle(ids.begin(), ids.end(), rng);
    if (frac < 1) {
      const size_t keep = std::min(ids.size(), std::max<size_t>(2, std::ceil(frac * ids.size())));
      ids.resize(keep);
    }
    std::vector<uint64_t> keys;  // (n << 24) | id, largest first
    for (int64_t id : ids) keys.push_back((static_cast<uint64_t>(bank.nodes[id].rows.size()) << 24) | id);
    hwy::VQSort(keys.data(), keys.size(), hwy::SortDescending());
    for (size_t k = 0; k < keys.size(); ++k) ids[k] = static_cast<int64_t>(keys[k] & 0xFFFFFF);
    for (int64_t id : ids) {
      const int t = std::min_element(load.begin(), load.end()) - load.begin();
      load[t] += bank.nodes[id].rows.size();
      per_bin[t][b].push_back(id);
    }
  }
  for (int t = 0; t < T; ++t) {  // cyclic bin order from a replica-specific start bin
    const int start = (t * 80) / T;
    for (int k = 0; k < 80; ++k)
      for (int64_t id : per_bin[t][(start + k) % 80]) per[t].push_back(id);
  }
  return per;
}

void WriteBinaryMeta(const std::string& path, const Data& data, const Configs& cfg, lf::Assoc assoc,
                     double tpn, double empty_ns, int argc, char** argv) {
  std::ofstream m(path);
  char host[256] = {0};
  gethostname(host, sizeof(host) - 1);
  std::vector<std::string> args(argv, argv + argc);
  m << "argv=" << absl::StrJoin(args, " ") << "\nhost=" << host << "\nticks_per_ns=" << tpn
    << "\nempty_region_ns=" << empty_ns << "\nhardware_threads=" << std::thread::hardware_concurrency()
    << "\nassociation=" << lf::AssocName(assoc) << "\ndataset=" << data.name
    << "\nnum_projections=" << cfg.num_projections << "\nnum_features="
    << cfg.link.numerical_features_size() << "\neffective_dt_config=" << cfg.base.ShortDebugString()
    << "\n";
}

void TimeMode(const Data& data, const Configs& cfg, lf::Assoc assoc, int argc, char** argv) {
  const std::string out = absl::GetFlag(FLAGS_out_dir);
  const std::string lv = absl::GetFlag(FLAGS_level);
  const Bank bank = LoadBank(absl::GetFlag(FLAGS_bank));
  if (bank.dataset != data.name || bank.nrow != data.ds.nrow() || bank.P != cfg.num_projections)
    Fail(absl::StrCat("bank (", bank.dataset, ", P = ", bank.P, ") does not match the dataset/config"));
  Shared s;
  s.data = &data;
  s.cfg = &cfg;
  s.bank = &bank;
  s.assoc = assoc;
  s.level = lv == "bridge" ? 'b' : lv[0];
  const std::vector<ArmDef> user = ParseArms(lv == "bridge" ? "s_lib" : absl::GetFlag(FLAGS_arms),
                                             s.level == 'b' ? 'A' : s.level);
  ArmDef drift;
  lf::ParseLocalArm("s_copy", &drift.spec);
  if (s.level != 'b') {
    drift.name = "s_copy@first";
    s.arms.push_back(drift);
  }
  for (const auto& a : user) s.arms.push_back(a);
  if (s.level != 'b') {
    drift.name = "s_copy@last";
    s.arms.push_back(drift);
  }
  if (s.level == 'b') {  // the rotation code expects the two drift slots
    s.arms.insert(s.arms.begin(), user[0]);
    s.arms.push_back(user[0]);
  }
  s.threads = ThreadCount(absl::GetFlag(FLAGS_threads));
  s.passes = absl::GetFlag(FLAGS_passes);
  s.warmup = absl::GetFlag(FLAGS_warmup_nodes);
  s.self_warm = absl::GetFlag(FLAGS_entry) == "self_warm";
  s.arena_floats = static_cast<size_t>(absl::GetFlag(FLAGS_slab_budget_mb)) * (1 << 20) / sizeof(float);
  s.l2_bytes = absl::GetFlag(FLAGS_l2_bytes);
  s.arena_mult = ArenaMult(s.arms, cfg.num_projections);
  s.nodes_of_replica = DealNodes(bank, s.threads);
  size_t max_n = 1;
  for (const auto& nd : bank.nodes) max_n = std::max(max_n, nd.rows.size());
  s.iota.resize(max_n);
  std::iota(s.iota.begin(), s.iota.end(), 0);
  SpinBarrier barrier(s.threads);
  std::atomic<int> done{0};
  s.barrier = &barrier;
  s.done = &done;

  const double tpn = CalibrateTicksPerNs();
  const double empty_ticks = EmptyRegionTicks();
  const std::string tag = absl::StrCat(data.name, "_level", lv, "_t", s.threads, "_", absl::GetFlag(FLAGS_entry),
                                       absl::GetFlag(FLAGS_node_subset) == "root_all" ? "_root_all" : "",
                                       absl::GetFlag(FLAGS_tag).empty() ? "" : "_" + absl::GetFlag(FLAGS_tag));
  WriteBinaryMeta(absl::StrCat(out, "/time_", tag, ".binary_meta"), data, cfg, assoc, tpn,
                  empty_ticks / tpn, argc, argv);

  std::vector<std::unique_ptr<Worker>> workers;
  for (int t = 0; t < s.threads; ++t) workers.push_back(std::make_unique<Worker>(s, t));
  const auto t0 = std::chrono::steady_clock::now();
  std::vector<std::thread> pool;
  for (int t = 0; t < s.threads; ++t) {
    pool.emplace_back([&, t] {
      workers[t]->Prepare();
      barrier.Wait();
      workers[t]->Run();
    });
    Pin(pool.back(), t);
  }
  for (auto& th : pool) th.join();
  const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

  const std::string path = absl::StrCat(out, "/nodes_", tag, ".csv");
  std::ofstream o(path);
  o << "dataset,F,P,level,arm,threads,entry,node_subset,arm_order,tag,assoc,replica,bank_idx,node_id,depth,n,distinct_rows,"
       "lines_per_row,ma,exact_node,const_projections,ns_median,ns_min,ns_max,ns_passes,ns_rerun_median,"
       "ns_ap_median,reruns,fallback,tile_rows,units,passes\n";
  for (int t = 0; t < s.threads; ++t) {
    const auto& w = *workers[t];
    for (size_t k = 0; k < w.preps().size(); ++k) {
      const Prep& p = w.preps()[k];
      const int A = s.arms.size();
      for (int a = 0; a < A; ++a) {
        if (s.level == 'b' && (a == 0 || a == A - 1)) continue;
        std::vector<double> v, rr, ap;
        int reruns = 0, fb = 0, tr = 0, units = 0;
        for (int ps = 0; ps < s.passes; ++ps) {
          const Cellv& c = w.results()[ps][k][a];
          v.push_back(std::max(0.0, c.ticks - empty_ticks) / tpn);
          rr.push_back(c.rerun_ticks / tpn);
          ap.push_back(std::max(0.0, c.ap_ticks - cfg.num_projections * empty_ticks) / tpn);
          reruns = std::max(reruns, c.reruns);
          fb = std::max(fb, c.fallback);
          tr = c.tile_rows;
          units = c.units;
        }
        o << data.name << "," << cfg.link.numerical_features_size() << "," << cfg.num_projections << ","
          << lv << "," << s.arms[a].name << "," << s.threads << "," << absl::GetFlag(FLAGS_entry) << ","
          << absl::GetFlag(FLAGS_node_subset) << "," << absl::GetFlag(FLAGS_arm_order) << ","
          << absl::GetFlag(FLAGS_tag) << "," << lf::AssocName(assoc) << "," << t << "," << p.bank_idx << "," << p.node->node_id << ","
          << p.node->depth << "," << p.rows->size() << "," << p.node->distinct << ","
          << double(p.node->lines) / std::max<size_t>(1, p.rows->size()) << "," << p.ma << ","
          << p.exact << "," << w.const_proj()[k] << "," << Median(v) << ","
          << *std::min_element(v.begin(), v.end()) << "," << *std::max_element(v.begin(), v.end())
          << "," << absl::StrJoin(v, "|") << "," << Median(rr) << "," << Median(ap) << "," << reruns << "," << fb << "," << tr << ","
          << units << "," << s.passes << "\n";
      }
    }
  }
  fprintf(stderr, "time: level %s, %d threads, %zu arms, wall %.1f s, %s, wrote %s\n", lv.c_str(),
          s.threads, user.size(), wall,
          s.level == 'B' ? "V1 and V2 passed" : s.level == 'A' ? "V1 passed" : "bridge (S-lib only)",
          path.c_str());
}
/* #endregion */

/* #region Counter mode: arm blocks with phase marks for perf stat -I */
void CounterMode(const Data& data, const Configs& cfg, lf::Assoc assoc) {
  const std::string out = absl::GetFlag(FLAGS_out_dir);
  const Bank bank = LoadBank(absl::GetFlag(FLAGS_bank));
  if (bank.dataset != data.name || bank.P != cfg.num_projections) Fail("bank does not match dataset/config");
  const auto arms = ParseArms(absl::GetFlag(FLAGS_arms), 'A');
  const int T = ThreadCount(absl::GetFlag(FLAGS_threads));
  const double block_s = absl::GetFlag(FLAGS_counter_block_s);
  // Per target size: up to T nodes nearest in log size, one per replica (cycled if fewer).
  std::vector<std::pair<std::string, std::vector<int64_t>>> targets;
  for (const auto& t : SplitList(absl::GetFlag(FLAGS_counter_targets))) {
    double want = 0;
    if (t == "root") {  // the tree root itself, on every replica
      targets.push_back({t, std::vector<int64_t>{RootIndex(bank)}});
      continue;
    } else {
      want = std::atof(t.c_str());
      if (want < 1) Fail("--counter_targets entries must be root or a node size");
    }
    std::vector<uint64_t> keys;  // (log-distance in 1e-6 units << 24) | id, nearest first
    for (size_t i = 0; i < bank.nodes.size(); ++i) {
      const double d = std::abs(std::log(bank.nodes[i].rows.size() / want));
      keys.push_back((static_cast<uint64_t>(d * 1e6) << 24) | i);
    }
    hwy::VQSort(keys.data(), keys.size(), hwy::SortAscending());
    std::vector<int64_t> ids;
    for (uint64_t k : keys) ids.push_back(static_cast<int64_t>(k & 0xFFFFFF));
    ids.resize(std::min<size_t>(ids.size(), T));
    targets.push_back({t, ids});
  }
  std::ofstream marks(absl::StrCat(out, "/counter_phases_", data.name, absl::GetFlag(FLAGS_tag).empty() ? "" : "_" + absl::GetFlag(FLAGS_tag), ".csv"));
  marks << "phase,target,arm,start_s,end_s,node_n_mean,ma_total\n";
  SpinBarrier barrier(T);
  const size_t arena_floats = static_cast<size_t>(absl::GetFlag(FLAGS_slab_budget_mb)) * (1 << 20) / sizeof(float);
  struct Rep {
    std::unique_ptr<dt::internal::ProjectionEvaluator> ev;
    std::vector<const float*> cols;
    lf::Scratch s;
    std::vector<float> vals;
  };
  std::vector<Rep> reps(T);
  std::vector<int64_t> ma_per(T, 0);
  std::atomic<bool> stop{false};
  for (const auto& tg : targets) {
    const std::string& tname = tg.first;
    const std::vector<int64_t>& ids = tg.second;
    double nmean = 0;
    for (int64_t id : ids) nmean += bank.nodes[id].rows.size();
    nmean /= ids.size();
    for (const auto& arm : arms) {
      std::fill(ma_per.begin(), ma_per.end(), 0);
      stop = false;
      double start_s = 0;
      std::vector<std::thread> pool;
      for (int t = 0; t < T; ++t) {
        pool.emplace_back([&, t] {
          Rep& r = reps[t];
          if (!r.ev) {
            r.ev = std::make_unique<dt::internal::ProjectionEvaluator>(data.ds, cfg.link.numerical_features());
            r.cols = ColumnTable(*r.ev, cfg.max_attr, data.ds);
          }
          const Node& nd = bank.nodes[ids[t % ids.size()]];
          lf::ProjSet ps;
          std::vector<dt::internal::Projection> projs;
          std::vector<int8_t> mono;
          SampleNode(cfg, data.ds, Seed(absl::GetFlag(FLAGS_seed), 71, ids[t % ids.size()], t), &ps, &projs, &mono);
          if (r.s.arena == nullptr) {
            r.s.Reserve(cfg.num_projections, 64 * cfg.num_projections, cfg.max_attr);
            size_t max_n = 1;
            for (const auto& b : bank.nodes) max_n = std::max(max_n, b.rows.size());
            r.s.arena_floats = std::min(arena_floats, static_cast<size_t>(ArenaMult(arms, cfg.num_projections)) * max_n);
            r.s.arena = AllocPrefaulted(r.s.arena_floats);
            r.vals.resize(max_n);
          }
          barrier.Wait();
          if (t == 0) start_s = SinceStart();
          barrier.Wait();
          int64_t my_ma = 0;  // per thread, summed after the join (no shared line in the window)
          while (!stop.load(std::memory_order_relaxed)) {
            if (arm.cls == ArmClass::kSLib) {
              for (int q = 0; q < ps.P; ++q) CHECK_OK(r.ev->Evaluate(projs[q], nd.rows, &r.vals));
            } else {
              lf::RunArm(arm.spec, assoc, r.cols.data(), nd.rows.data(), nd.rows.size(), ps,
                         nd.BytesPerRow(), absl::GetFlag(FLAGS_l2_bytes), &r.s, nullptr, nullptr);
            }
            my_ma += static_cast<int64_t>(nd.rows.size()) * ps.attr.size();
            if (t == 0 && SinceStart() - start_s >= block_s) stop = true;
          }
          ma_per[t] = my_ma;
        });
        Pin(pool.back(), t);
      }
      for (auto& th : pool) th.join();
      marks << tname << "_" << arm.name << "," << tname << "," << arm.name << "," << start_s << ","
            << SinceStart() << "," << nmean << "," << std::accumulate(ma_per.begin(), ma_per.end(), int64_t{0}) << "\n";
      marks.flush();
    }
  }
}
/* #endregion */

/* #region Calibrate: measured roofs on this box */
void CalibrateMode() {
  const int T = ThreadCount(absl::GetFlag(FLAGS_threads));
  const size_t floats = static_cast<size_t>(absl::GetFlag(FLAGS_calibrate_mb)) * (1 << 20) / 4;
  std::vector<float*> buf(T);
  std::vector<std::vector<uint32_t>> lines(T);
  SpinBarrier barrier(T);
  std::ofstream o(absl::StrCat(absl::GetFlag(FLAGS_out_dir), "/roofs", absl::GetFlag(FLAGS_tag).empty() ? "" : "_" + absl::GetFlag(FLAGS_tag), ".csv"));
  o << "test,threads,seconds,bytes,gb_per_s\n";
  for (const char* test : {"seq_read", "seq_write", "seq_write_nt", "gather_line"}) {
    std::atomic<int64_t> bytes{0};
    std::atomic<double> secs{0};
    std::vector<std::thread> pool;
    std::atomic<float> sink{0};
    for (int t = 0; t < T; ++t) {
      pool.emplace_back([&, t] {
        if (buf[t] == nullptr) {
          buf[t] = AllocPrefaulted(floats);
          lines[t].resize(floats / 16);
          std::iota(lines[t].begin(), lines[t].end(), 0);
          std::shuffle(lines[t].begin(), lines[t].end(), std::mt19937_64(t + 1));
        }
        float* b = buf[t];
        barrier.Wait();
        const auto c0 = std::chrono::steady_clock::now();
        int64_t moved = 0;
        float acc = 0;
        while (std::chrono::steady_clock::now() - c0 < std::chrono::seconds(2)) {
          const std::string tt = test;
          if (tt == "seq_read") {  // 8 independent accumulators so loads, not adds, bound it
            float a8[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            for (size_t i = 0; i + 8 <= floats; i += 8)
              for (int k = 0; k < 8; ++k) a8[k] += b[i + k];
            for (float v : a8) acc += v;
            moved += floats / 8 * 8 * 4;
          } else if (tt == "seq_write") {
            for (size_t i = 0; i < floats; ++i) b[i] = acc;
            moved += floats * 4;
          } else if (tt == "seq_write_nt") {
            for (size_t i = 0; i < floats; ++i) __builtin_nontemporal_store(acc, &b[i]);
            moved += floats * 4;
          } else {
            const auto& L = lines[t];
            float a4[4] = {0, 0, 0, 0};
            for (size_t i = 0; i + 4 <= L.size(); i += 4)
              for (int k = 0; k < 4; ++k) a4[k] += b[static_cast<size_t>(L[i + k]) * 16];
            for (float v : a4) acc += v;
            moved += L.size() / 4 * 4 * 64;
          }
        }
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - c0).count();
        bytes += moved;
        double cur = secs.load();
        while (cur < s && !secs.compare_exchange_weak(cur, s)) {
        }
        sink = acc;
      });
      Pin(pool.back(), t);
    }
    for (auto& th : pool) th.join();
    o << test << "," << T << "," << secs.load() << "," << bytes.load() << ","
      << bytes.load() / secs.load() / 1e9 << "\n";
    fprintf(stderr, "calibrate %s: %.1f GB/s at %d threads\n", test, bytes.load() / secs.load() / 1e9, T);
  }
}
/* #endregion */

/* #region node_hist: node-size histogram of a saved forest (N_g(b)) */
void NodeHistMode() {
  std::unique_ptr<ydf::model::AbstractModel> model;
  CHECK_OK(ydf::model::LoadModel(absl::GetFlag(FLAGS_model_dir), &model));
  const auto* forest = dynamic_cast<const ydf::model::DecisionForestInterface*>(model.get());
  if (forest == nullptr) Fail("model is not a decision forest");
  const std::string path = absl::StrCat(absl::GetFlag(FLAGS_out_dir), "/node_hist",
                                        absl::GetFlag(FLAGS_tag).empty() ? "" : "_" + absl::GetFlag(FLAGS_tag), ".csv");
  std::ofstream o(path);
  o << "tree,is_leaf,num_examples,count\n";
  for (size_t t = 0; t < forest->decision_trees().size(); ++t) {
    std::map<std::pair<int, int64_t>, int64_t> hist;
    std::vector<const dt::NodeWithChildren*> st = {&forest->decision_trees()[t]->root()};
    while (!st.empty()) {
      const auto* n = st.back();
      st.pop_back();
      const int64_t k = n->IsLeaf() ? n->node().num_pos_training_examples_without_weight()
                                    : n->node().condition().num_training_examples_without_weight();
      hist[{n->IsLeaf() ? 1 : 0, k}]++;
      if (!n->IsLeaf()) {
        st.push_back(n->neg_child());
        st.push_back(n->pos_child());
      }
    }
    for (const auto& [key, v] : hist) o << t << "," << key.first << "," << key.second << "," << v << "\n";
  }
  fprintf(stderr, "node_hist: %zu trees -> %s\n", forest->decision_trees().size(), path.c_str());
}
/* #endregion */

}  // namespace

int main(int argc, char** argv) {
  const std::vector<char*> positional = absl::ParseCommandLine(argc, argv);
  if (positional.size() > 1) Fail(absl::StrCat("unexpected positional argument: ", positional[1]));
  const std::string mode = absl::GetFlag(FLAGS_mode);
  CheckFlags(mode);
  const std::string out = absl::GetFlag(FLAGS_out_dir);
  if (mode == "selftest") return SelfTest();
  if (mode == "calibrate") return CalibrateMode(), 0;
  if (mode == "node_hist") return NodeHistMode(), 0;
  // Every mode that touches kernels or S-lib runs the probe first.
  const lf::Assoc assoc = ProbeAssociation(out);
  if (mode == "probe") return 0;
  Data data = LoadData();
  const Configs cfg = MakeConfigs(data.ds, data.label_idx);
  if (mode == "bank") {
    if (absl::GetFlag(FLAGS_dataset) == "csv" && !absl::GetFlag(FLAGS_dataset_cache).empty())
      WriteDatasetCache(data, absl::GetFlag(FLAGS_dataset_cache));
    return BuildBank(data, cfg), 0;
  }
  if (mode == "count") return CountMode(data, cfg, assoc), 0;
  if (mode == "time") return TimeMode(data, cfg, assoc, argc, argv), 0;
  if (mode == "counter") return CounterMode(data, cfg, assoc), 0;
  Fail("unreachable mode");
}
