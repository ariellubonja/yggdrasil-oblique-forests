// Benchmark harness for the May-2025 upstream YDF baseline (branch
// ydf-may-2025). Port of the fork's examples/train_oblique_forest.cc: same
// flag names, same trunk generator (bit-identical datasets), same log lines
// (parse_log_to_csv.py anchors), trimmed to what this code base supports.
// Not available here (upstream has no such code): the Dynamic histogram split
// types, --dynamic_split_threshold, --dataset_layout=row, single-pass CSV
// load, RM_MAX_ROWS / NO_EARLY_EXIT shortcuts.

#include <atomic>
#include <cerrno>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <mutex>
#include <set>
#include <vector>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include "absl/status/status.h"
#include "absl/strings/ascii.h"
#include "absl/strings/numbers.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_split.h"
#include "absl/strings/string_view.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <utility>

#include "absl/flags/flag.h"
#include "absl/flags/parse.h"
#include "absl/status/statusor.h"

#include "yggdrasil_decision_forests/dataset/data_spec.h"
#include "yggdrasil_decision_forests/dataset/data_spec.pb.h"
#include "yggdrasil_decision_forests/dataset/data_spec_inference.h"
#include "yggdrasil_decision_forests/dataset/vertical_dataset.h"
#include "yggdrasil_decision_forests/dataset/vertical_dataset_io.h"
#include "yggdrasil_decision_forests/learner/decision_tree/oblique.h"
#include "yggdrasil_decision_forests/learner/gradient_boosted_trees/gradient_boosted_trees.pb.h"
#include "yggdrasil_decision_forests/learner/learner_library.h"
#include "yggdrasil_decision_forests/learner/random_forest/random_forest.pb.h"
#include "yggdrasil_decision_forests/metric/metric.h"
#include "yggdrasil_decision_forests/metric/metric.pb.h"
#include "yggdrasil_decision_forests/metric/report.h"
#include "yggdrasil_decision_forests/model/model_library.h"
#include "yggdrasil_decision_forests/utils/logging.h"
#include "yggdrasil_decision_forests/utils/random.h"

/* #region ABSL Flags (names match the fork's harness) */
ABSL_FLAG(std::string, input_mode, "", "Data input mode: csv or trunk.");
ABSL_FLAG(std::string, train_csv, "./benchmarks/data/HIGGS_with_header.csv",
          "Path to training CSV file (for csv mode).");
ABSL_FLAG(std::string, test_csv, "",
          "Optional held-out test CSV (csv mode only).");
ABSL_FLAG(std::string, label_col, "class", "Name of label column.");
ABSL_FLAG(std::string, model_out_dir, "",
          "Path to output trained model directory (optional).");
ABSL_FLAG(int, num_threads, -1, "Number of threads to use.");
ABSL_FLAG(int, num_trees, 240, "Number of trees in the random forest.");
ABSL_FLAG(int, tree_depth, -1, "Maximum depth of trees (-1 for unlimited).");

ABSL_FLAG(std::string, feature_split_type, "Oblique",
          "'Axis Aligned' or 'Oblique'.");
ABSL_FLAG(int, max_num_projections, 1000,
          "Maximum number of projections for oblique splits.");
ABSL_FLAG(float, projection_density_factor, 1.5f,
          "Projection density factor.");
ABSL_FLAG(float, num_projections_exponent, .5,
          "Exponent to determine number of projections.");

ABSL_FLAG(std::string, ensemble_method, "Bagging",
          "'Bagging' (Random Forest) or 'Boosting' (GBT).");
ABSL_FLAG(float, shrinkage, 0.1f, "Learning rate for boosting.");
ABSL_FLAG(std::string, growing_strategy, "Local",
          "'Local' or 'GlobalBestFirst'.");
ABSL_FLAG(bool, bootstrap_training_dataset, true,
          "Whether to use bootstrap sampling (Bagging only).");
ABSL_FLAG(bool, compute_oob_performances, false,
          "Whether to compute out-of-bag performances.");

ABSL_FLAG(int64_t, rows, 4096, "Number of examples (trunk mode).");
ABSL_FLAG(int, cols, 4096, "Number of numerical features (trunk mode).");
ABSL_FLAG(uint32_t, seed, 1, "PRNG seed (trunk generation and training).");

// Upstream May-2025 has EXACT, HISTOGRAM_RANDOM and HISTOGRAM_EQUAL_WIDTH
// only; the Dynamic variants are fork-side inventions and rejected here.
ABSL_FLAG(std::string, numerical_split_type, "Exact",
          "'Exact', 'Random' or 'Equal Width'.");
ABSL_FLAG(int, histogram_num_bins, 64, "Number of bins for histogram splits.");

using namespace yggdrasil_decision_forests;
/* #endregion */

/* #region Trunk synthetic dataset — byte-identical to the fork's generator */
dataset::proto::DataSpecification MakeSyntheticSpec(
    int cols, int64_t rows, const std::string& label_col) {
  dataset::proto::DataSpecification spec;
  for (int c = 0; c < cols; ++c) {
    auto* f = spec.add_columns();
    f->set_name("x" + std::to_string(c));
    f->set_type(dataset::proto::NUMERICAL);
  }
  auto* lbl = spec.add_columns();
  lbl->set_name(label_col);
  lbl->set_type(dataset::proto::CATEGORICAL);
  lbl->mutable_categorical()->set_number_of_unique_values(3);  // OOD, 1, 2
  lbl->mutable_categorical()->set_is_already_integerized(true);
  spec.set_created_num_rows(rows);
  return spec;
}

dataset::VerticalDataset MakeTrunkDataset(
    const dataset::proto::DataSpecification& spec, int64_t rows, int cols,
    uint32_t seed) {
  dataset::VerticalDataset ds;
  ds.set_data_spec(spec);
  CHECK_OK(ds.CreateColumnsFromDataspec());
  ds.Resize(rows);
  using RNG = std::minstd_rand;

  constexpr int kNInformative = 256;
  const int ninform = std::min(kNInformative, cols);

  std::vector<float> mu0(cols, 0.f), mu1(cols, 0.f);
  for (int j = 0; j < ninform; ++j) {
    const float f = 1.f / std::sqrt(float(j + 1));
    mu0[j] = -f;
    mu1[j] = f;
  }

  for (int j = 0; j < cols; ++j) {
    std::seed_seq seq{seed, static_cast<uint32_t>(j)};
    RNG rng(seq);
    std::normal_distribution<float> normal(0.0f, 1.0f);
    auto* col = ds.MutableColumnWithCast<
        dataset::VerticalDataset::NumericalColumn>(j)->mutable_values();
    for (int64_t i = 0; i < rows; ++i) {
      const bool cls1 = (i >= rows / 2);
      const float mean = cls1 ? mu1[j] : mu0[j];
      (*col)[i] = mean + normal(rng);
    }
  }

  auto* y = ds.MutableColumnWithCast<
      dataset::VerticalDataset::CategoricalColumn>(cols)->mutable_values();
  for (int64_t i = 0; i < rows; ++i) (*y)[i] = (i >= rows / 2) ? 2 : 1;

  return ds;
}
/* #endregion */

// Single-pass, block-parallel CSV loader ported from the fork harness (01eef3541, 6885c5769): one parallel parse
// instead of CreateDataSpec + the learner's own LoadVerticalDataset. Data loading only, never timed as training.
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


int main(int argc, char** argv) {
  const auto t_main_start = std::chrono::high_resolution_clock::now();
  absl::ParseCommandLine(argc, argv);
  // The RF learner has the fork's benchmark shortcut: it exit(0)s right after
  // the training block (skipping model finalization + return). Any
  // post-training use of the returned model needs it disabled.
  if (!absl::GetFlag(FLAGS_test_csv).empty() ||
      !absl::GetFlag(FLAGS_model_out_dir).empty()) {
    setenv("NO_EARLY_EXIT", "1", /*overwrite=*/1);
  }
  const auto mode = absl::GetFlag(FLAGS_input_mode);
  if (mode.empty()) {
    std::cerr << "Error: --input_mode is required. Use csv or trunk.\n";
    return 1;
  }

  dataset::proto::DataSpecification data_spec;
  std::unique_ptr<dataset::VerticalDataset> tf_ds;
  dataset::VerticalDataset* ds_ptr = nullptr;
  std::string csv_path;
  std::string label_col;

  if (mode == "csv") {
    csv_path = absl::GetFlag(FLAGS_train_csv);
    label_col = absl::GetFlag(FLAGS_label_col);
    if (csv_path.empty() || label_col.empty()) {
      std::cerr << "Error: --train_csv and --label_col required in csv mode.\n";
      return 1;
    }
    LOG(INFO) << "Loading CSV in a single pass: " << csv_path;
    auto ds_or = single_pass_csv::Load(csv_path, label_col);
    if (!ds_or.ok()) {
      std::cerr << "CSV load failed: " << ds_or.status().message() << "\n";
      return 1;
    }
    tf_ds = std::move(ds_or).value();
    ds_ptr = tf_ds.get();
    data_spec = tf_ds->data_spec();
  } else if (mode == "trunk") {
    LOG(INFO) << "Generating trunk synthetic dataset: rows="
              << absl::GetFlag(FLAGS_rows)
              << ", cols=" << absl::GetFlag(FLAGS_cols);
    label_col = "y";
    data_spec = MakeSyntheticSpec(absl::GetFlag(FLAGS_cols),
                                  absl::GetFlag(FLAGS_rows), label_col);
    auto ds = MakeTrunkDataset(data_spec, absl::GetFlag(FLAGS_rows),
                               absl::GetFlag(FLAGS_cols),
                               absl::GetFlag(FLAGS_seed));
    tf_ds = std::make_unique<dataset::VerticalDataset>(std::move(ds));
    ds_ptr = tf_ds.get();
  } else {
    std::cerr << "Unknown input_mode: " << mode << ". Use csv or trunk.\n";
    return 1;
  }

  // Configure learner.
  model::proto::TrainingConfig train_config;
  train_config.set_task(model::proto::Task::CLASSIFICATION);
  train_config.set_label(label_col);

  model::proto::DeploymentConfig deploy_config;
  const int num_threads_flag = absl::GetFlag(FLAGS_num_threads);
  if (num_threads_flag > 0) {
    LOG(INFO) << "Running with " << num_threads_flag
              << " threads, as requested.";
    deploy_config.set_num_threads(num_threads_flag);
  } else if (num_threads_flag == -1) {
    unsigned int cpu_count = std::thread::hardware_concurrency();
    if (cpu_count == 0) cpu_count = 1;
    LOG(INFO) << "-1 (automatic) threads requested. " << cpu_count
              << " threads set.";
    deploy_config.set_num_threads(cpu_count);
  } else {
    std::cerr << "Invalid --num_threads: " << num_threads_flag << "\n";
    return 1;
  }

  const std::string ensemble_method = absl::GetFlag(FLAGS_ensemble_method);
  model::decision_tree::proto::DecisionTreeTrainingConfig* dt_config;
  if (ensemble_method == "Bagging") {
    train_config.set_learner("RANDOM_FOREST");
    auto& rf = *train_config.MutableExtension(
        model::random_forest::proto::random_forest_config);
    rf.set_num_trees(absl::GetFlag(FLAGS_num_trees));
    rf.set_bootstrap_training_dataset(
        absl::GetFlag(FLAGS_bootstrap_training_dataset));
    rf.set_bootstrap_size_ratio(1.0);
    rf.set_winner_take_all_inference(false);
    rf.set_compute_oob_performances(
        absl::GetFlag(FLAGS_compute_oob_performances));
    dt_config = rf.mutable_decision_tree();
  } else if (ensemble_method == "Boosting") {
    train_config.set_learner("GRADIENT_BOOSTED_TREES");
    auto& gbt = *train_config.MutableExtension(
        model::gradient_boosted_trees::proto::gradient_boosted_trees_config);
    gbt.set_num_trees(absl::GetFlag(FLAGS_num_trees));
    gbt.set_shrinkage(absl::GetFlag(FLAGS_shrinkage));
    gbt.set_validation_set_ratio(0);
    gbt.set_early_stopping(
        model::gradient_boosted_trees::proto::
            GradientBoostedTreesTrainingConfig::NONE);
    dt_config = gbt.mutable_decision_tree();
  } else {
    std::cerr << "Unknown ensemble_method: " << ensemble_method << "\n";
    return 1;
  }

  train_config.set_random_seed(absl::GetFlag(FLAGS_seed));

  int tree_depth = absl::GetFlag(FLAGS_tree_depth);
  if (ensemble_method == "Boosting" && tree_depth == -1) tree_depth = 6;
  dt_config->set_max_depth(tree_depth);
  dt_config->set_min_examples(ensemble_method == "Boosting" ? 5 : 1);

  const auto growing_strategy = absl::GetFlag(FLAGS_growing_strategy);
  if (growing_strategy == "GlobalBestFirst") {
    dt_config->mutable_growing_strategy_best_first_global()->set_max_num_nodes(
        -1);
  } else if (growing_strategy != "Local") {
    std::cerr << "Unknown growing_strategy: " << growing_strategy << "\n";
    return 1;
  }

  const std::string feature_split_type =
      absl::GetFlag(FLAGS_feature_split_type);
  if (feature_split_type == "Oblique") {
    LOG(INFO) << "Configuring oblique splits";
    auto* sos = dt_config->mutable_sparse_oblique_split();
    sos->set_max_num_projections(absl::GetFlag(FLAGS_max_num_projections));
    sos->set_projection_density_factor(
        absl::GetFlag(FLAGS_projection_density_factor));
    sos->set_num_projections_exponent(
        absl::GetFlag(FLAGS_num_projections_exponent));
  } else if (feature_split_type == "Axis Aligned") {
    LOG(INFO) << "Using axis-aligned splits";
    auto* sos = dt_config->mutable_sparse_oblique_split();
    sos->set_max_num_projections(absl::GetFlag(FLAGS_max_num_projections));
    sos->set_num_projections_exponent(
        absl::GetFlag(FLAGS_num_projections_exponent));
    int num_numerical_features = 0;
    for (int i = 0; i < data_spec.columns_size(); ++i) {
      if (data_spec.columns(i).type() == dataset::proto::NUMERICAL) {
        num_numerical_features++;
      }
    }
    const int num_candidates = model::decision_tree::GetNumProjections(
        *dt_config, num_numerical_features);
    dt_config->set_num_candidate_attributes(num_candidates);
    dt_config->clear_sparse_oblique_split();
    LOG(INFO) << "Num Candidate Attributes: " << num_candidates;
  } else {
    std::cerr << "Unknown feature_split_type: " << feature_split_type << "\n";
    return 1;
  }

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
  } else {
    std::cerr << "Unknown numerical_split_type for the May-2025 baseline: "
              << hist_type << ". Use 'Exact', 'Random' or 'Equal Width'.\n";
    return 1;
  }

  std::unique_ptr<model::AbstractLearner> learner;
  CHECK_OK(model::GetLearner(train_config, &learner, deploy_config));

  {
    const std::chrono::duration<double> init_dur =
        std::chrono::high_resolution_clock::now() - t_main_start;
    LOG(INFO) << "train_oblique_forest wall-time - Loading/Init (pre-train): "
              << init_dur.count() << "s";
  }
  const auto start = std::chrono::high_resolution_clock::now();
  absl::StatusOr<std::unique_ptr<model::AbstractModel>> model_or;
  model_or = learner->TrainWithStatus(*ds_ptr);   // csv and trunk: in-memory dataset
  if (!model_or.ok()) {
    std::cerr << "Training failed: " << model_or.status().message()
              << std::endl;
    return 1;
  }
  auto model_ptr = std::move(model_or.value());
  const std::chrono::duration<double> dur =
      std::chrono::high_resolution_clock::now() - start;
  LOG(INFO) << "train_oblique_forest wall-time - Training + Post-Processing: "
            << dur.count() << "s";

  const std::string out_dir = absl::GetFlag(FLAGS_model_out_dir);
  if (!out_dir.empty()) {
    const auto save_status = model::SaveModel(out_dir, *model_ptr);
    if (!save_status.ok()) {
      std::cerr << "Could not save model: " << save_status.message()
                << std::endl;
      return 1;
    }
    LOG(INFO) << "Model saved to: " << out_dir;
  }

  const std::string test_csv = absl::GetFlag(FLAGS_test_csv);
  if (!test_csv.empty()) {
    if (mode != "csv") {
      LOG(ERROR) << "--test_csv is only supported in csv mode; skipping.";
    } else {
      dataset::VerticalDataset test_ds;
      const absl::Status load_status = dataset::LoadVerticalDataset(
          "csv:" + test_csv, model_ptr->data_spec(), &test_ds);
      if (!load_status.ok()) {
        LOG(ERROR) << "Could not load test CSV '" << test_csv
                   << "': " << load_status.message();
      } else {
        metric::proto::EvaluationOptions eval_options;
        eval_options.set_task(model::proto::Task::CLASSIFICATION);
        utils::RandomEngine rnd(absl::GetFlag(FLAGS_seed));
        auto eval_or =
            model_ptr->EvaluateWithStatus(test_ds, eval_options, &rnd);
        if (!eval_or.ok()) {
          LOG(ERROR) << "Test-set evaluation failed: "
                     << eval_or.status().message();
        } else {
          const float test_acc = metric::Accuracy(eval_or.value());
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
        }
      }
    }
  }

  return 0;
}
