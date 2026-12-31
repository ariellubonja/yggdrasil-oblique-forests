// Bin lookup timed alone (no histogram update): std::upper_bound, jump-free scalar, the two-pass SIMD
// lookup and Equal Width, on the real lookup streams of emulated depth-6 SPO-RF / SPO-GBT trees.
// Linux: perf_event_open counters around the lookup loop only. macOS: wall time only.
//
// usage: lookup_microbench --csv <train.csv> --rows N [--cache f.bin] --mode rf|gbt --trees T
//        [--measure_trees a,b,..] [--cb_proj K] [--threads K] [--synthetic N F] --out <prefix>
#include <chrono>
#include <numeric>
#include <sstream>

#include "benchmarks/src/microbenchmarks/bin_lookup/equal_width_hwy.h"
#include "benchmarks/src/microbenchmarks/bin_lookup/lookup_stream_emulator.h"

#if defined(__x86_64__)
#include <immintrin.h>
#endif
#ifdef __linux__
#include <linux/perf_event.h>
#include <sys/ioctl.h>
#include <sys/syscall.h>
#endif

using namespace bl;
namespace dt = yggdrasil_decision_forests::model::decision_tree;

namespace {

constexpr size_t kBlock = 512;  // kHistogramBlockSize of training.cc: bins of a block, then the update
#define NOINLINE __attribute__((noinline))

struct Counters {
  int fd[4] = {-1, -1, -1, -1};
  bool on = false;
  void Open() {
#ifdef __linux__
    const uint64_t cfg[4] = {PERF_COUNT_HW_BRANCH_INSTRUCTIONS, PERF_COUNT_HW_BRANCH_MISSES,
                             PERF_COUNT_HW_INSTRUCTIONS, PERF_COUNT_HW_CPU_CYCLES};
    for (int i = 0; i < 4; i++) {
      perf_event_attr a;
      memset(&a, 0, sizeof(a));
      a.type = PERF_TYPE_HARDWARE;
      a.size = sizeof(a);
      a.config = cfg[i];
      a.disabled = (i == 0);
      a.exclude_kernel = 1;
      a.exclude_hv = 1;
      a.read_format = PERF_FORMAT_TOTAL_TIME_ENABLED | PERF_FORMAT_TOTAL_TIME_RUNNING;
      fd[i] = (int)syscall(SYS_perf_event_open, &a, 0, -1, i == 0 ? -1 : fd[0], 0);
      if (fd[i] < 0) { perror("perf_event_open"); exit(3); }
    }
    on = true;
#endif
  }
  void Start() {
#ifdef __linux__
    ioctl(fd[0], PERF_EVENT_IOC_RESET, PERF_IOC_FLAG_GROUP);
    ioctl(fd[0], PERF_EVENT_IOC_ENABLE, PERF_IOC_FLAG_GROUP);
#endif
  }
  void Stop(double* out) {
#ifdef __linux__
    ioctl(fd[0], PERF_EVENT_IOC_DISABLE, PERF_IOC_FLAG_GROUP);
    for (int i = 0; i < 4; i++) {
      uint64_t r[3];
      if (read(fd[i], r, sizeof(r)) != sizeof(r)) { perror("read"); exit(3); }
      if (r[1] != r[2]) { fprintf(stderr, "counter %d multiplexed\n", i); exit(4); }
      out[i] += (double)r[0];
    }
#else
    (void)out;
#endif
  }
};

/* #region Kernels copied from training.cc (origin/main 2337bf09f), bodies unchanged */
// EqualWidthThresholdIndex: index of the last equal-width threshold <= a, -1 below the first.
__attribute__((always_inline)) inline int EqualWidthThresholdIndex(const float attribute, const float min_value,
                                                                   const float max_value, const int num_splits) {
  if (num_splits <= 0) return -1;
  const float range = max_value - min_value;
  if (range <= 0.0f) return -1;
  const float width = range / static_cast<float>(num_splits);
  const float x = (attribute - min_value) / width - 0.5f;
  int idx = static_cast<int>(floorf(x));
  if (idx < 0) return -1;
  if (idx >= num_splits) idx = num_splits - 1;
  const float Nf = static_cast<float>(num_splits);
  const float jf = static_cast<float>(idx);
  const float Tj = min_value + (range * (jf + 0.5f)) / Nf;
  if (attribute < Tj) {
    --idx;
    return (idx >= 0) ? idx : -1;
  }
  if (idx + 1 < num_splits) {
    const float Tnext = min_value + (range * (jf + 1.5f)) / Nf;
    if (attribute >= Tnext) ++idx;
  }
  return idx;
}

#if defined(__x86_64__)
__attribute__((target("avx2,popcnt"))) inline int Avx2UpperBoundIndex64(const float x, const float* thr64,
                                                                        const float* coarse8) {
  const __m256 vx = _mm256_set1_ps(x);
  const unsigned mc =
      static_cast<unsigned>(_mm256_movemask_ps(_mm256_cmp_ps(vx, _mm256_load_ps(coarse8), _CMP_GE_OQ)));
  const unsigned K = static_cast<unsigned>(_mm_popcnt_u32(mc));
  if (K >= 8) return 63;
  const __m256 vthr = _mm256_load_ps(thr64 + (K << 3));
  const unsigned mf = static_cast<unsigned>(_mm256_movemask_ps(_mm256_cmp_ps(vx, vthr, _CMP_GE_OQ)));
  return static_cast<int>((K << 3) + _mm_popcnt_u32(mf)) - 1;
}

__attribute__((target("avx512f,popcnt"))) inline int Avx512UpperBoundIndex256(const float x, const float* thr256,
                                                                              const float* coarse16) {
  const __m512 vx = _mm512_set1_ps(x);
  const __mmask16 mc = _mm512_cmp_ps_mask(vx, _mm512_load_ps(coarse16), _CMP_GE_OQ);
  const unsigned K = static_cast<unsigned>(_mm_popcnt_u32(mc));
  if (K >= 16) return 255;
  const __m512 vthr = _mm512_load_ps(thr256 + (K << 4));
  const __mmask16 mf = _mm512_cmp_ps_mask(vx, vthr, _CMP_GE_OQ);
  return static_cast<int>((K << 4) + _mm_popcnt_u32(mf)) - 1;
}
#endif
/* #endregion */

// HistogramBinner of training.cc, lookups only. The searches stay calls, as SearchIndex is there.
struct Binner {
  std::vector<float> thr;
  float lo = 0, hi = 0;
  int bins = 0;
  alignas(64) float thr256[256];
  alignas(64) float coarse16[16];
  alignas(32) float thr64[64];
  alignas(32) float coarse8[8];

  void Init(const float* t, const int k, const float lo_in, const float hi_in) {
    thr.assign(t, t + k);
    bins = k;
    lo = lo_in;
    hi = hi_in;
    if (k == 256) {
      for (int i = 0; i < 256; ++i) thr256[i] = t[i];
      for (int g = 0; g < 16; ++g) coarse16[g] = thr256[(g + 1) * 16 - 1];
    }
    if (k == 64) {
      for (int i = 0; i < 64; ++i) thr64[i] = t[i];
      for (int g = 0; g < 8; ++g) coarse8[g] = thr64[(g + 1) * 8 - 1];
    }
  }
  NOINLINE int UpperBound(const float x) const {  // HistogramBinner::ScalarIndex
    auto it = std::upper_bound(thr.begin(), thr.end(), x);
    if (it == thr.begin()) return -1;
    return static_cast<int>(it - thr.begin()) - 1;
  }
#if defined(__x86_64__)
  NOINLINE int Avx2(const float x) const { return Avx2UpperBoundIndex64(x, thr64, coarse8); }
  NOINLINE int Avx512(const float x) const { return Avx512UpperBoundIndex256(x, thr256, coarse16); }
#endif
};

// Jump-free binary search (no data-dependent branch), bins a power of two. Not in the library.
inline int JumpFree(const float* t, size_t n, const float x) {
  const float* base = t;
  while (n > 1) {
    const size_t h = n / 2;
    base += (base[h - 1] <= x) * h;
    n -= h;
  }
  return static_cast<int>(base - t) + (*base <= x) - 1;
}

/* #region One block of at most kBlock values -> bin indices. NaN -> 0, as the finder's na_replacement */
#define VALUE(i) (std::isnan(v[i]) ? 0.f : v[i])
uint32_t g_iota[kBlock];

NOINLINE void BlockUpperBound(const Binner& b, const float* v, const size_t m, int32_t* out) {
  for (size_t i = 0; i < m; i++) out[i] = b.UpperBound(VALUE(i));
}
NOINLINE void BlockJumpFree(const Binner& b, const float* v, const size_t m, int32_t* out) {
  for (size_t i = 0; i < m; i++) out[i] = JumpFree(b.thr.data(), b.bins, VALUE(i));
}
NOINLINE void BlockEqualWidthScalar(const Binner& b, const float* v, const size_t m, int32_t* out) {
  for (size_t i = 0; i < m; i++) out[i] = EqualWidthThresholdIndex(VALUE(i), b.lo, b.hi, b.bins);
}
// The paper's Equal Width: Highway kernel over the block, scalar tail (as SimdEqualWidthSlots64's caller).
NOINLINE void BlockEqualWidthHwy(const Binner& b, const float* v, const size_t m, int32_t* out) {
  size_t i = dt::EqualWidthBinIndexHwy(v, g_iota, m, 0.f, b.lo, b.hi, b.bins, out);
  for (; i < m; i++) out[i] = EqualWidthThresholdIndex(VALUE(i), b.lo, b.hi, b.bins);
}
#if defined(__x86_64__)
NOINLINE void BlockAvx2(const Binner& b, const float* v, const size_t m, int32_t* out) {
  for (size_t i = 0; i < m; i++) out[i] = b.Avx2(VALUE(i));
}
NOINLINE void BlockAvx512(const Binner& b, const float* v, const size_t m, int32_t* out) {
  for (size_t i = 0; i < m; i++) out[i] = b.Avx512(VALUE(i));
}
#endif
/* #endregion */

using BlockFn = void (*)(const Binner&, const float*, size_t, int32_t*);
enum Ref { kRefUpperBound, kRefEqualWidth };  // which reference an arm's indices must equal
struct Arm { const char* name; int bins; BlockFn fn; Ref ref; };

struct Acc { double lookups = 0, c[4] = {0, 0, 0, 0}, ns = 0; };

std::vector<std::string> Split(const std::string& s, char sep) {
  std::vector<std::string> out;
  std::stringstream ss(s);
  std::string t;
  while (std::getline(ss, t, sep)) if (!t.empty()) out.push_back(t);
  return out;
}

void RunBlocks(const BlockFn fn, const Binner& b, const float* v, const size_t n, int32_t* out, const bool keep) {
  for (size_t b0 = 0; b0 < n; b0 += kBlock) fn(b, v + b0, std::min(kBlock, n - b0), keep ? out + b0 : out);
}

}  // namespace

int main(int argc, char** argv) {
  std::string csv, cache, out = "lookup", mode = "rf", measure_s;
  size_t rows = 0, syn_n = 0;
  int trees = 1, threads = 1, P = -1, cb_proj = 1 << 30, syn_f = 28;
  uint64_t seed = 1;
  for (int i = 1; i < argc; i++) {
    const std::string a = argv[i];
    const auto nx = [&] { return std::string(argv[++i]); };
    if (a == "--csv") csv = nx(); else if (a == "--cache") cache = nx(); else if (a == "--out") out = nx();
    else if (a == "--mode") mode = nx(); else if (a == "--rows") rows = std::stoull(nx());
    else if (a == "--trees") trees = std::stoi(nx()); else if (a == "--threads") threads = std::stoi(nx());
    else if (a == "--P") P = std::stoi(nx()); else if (a == "--cb_proj") cb_proj = std::stoi(nx());
    else if (a == "--seed") seed = std::stoull(nx()); else if (a == "--measure_trees") measure_s = nx();
    else if (a == "--synthetic") { syn_n = std::stoull(nx()); syn_f = std::stoi(nx()); }
    else { fprintf(stderr, "unknown flag %s\n", a.c_str()); return 2; }
  }
  if (mode != "rf" && mode != "gbt") { fprintf(stderr, "--mode must be rf or gbt\n"); return 2; }
  Data d;
  const auto t0 = std::chrono::steady_clock::now();
  const auto el = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); };
  if (syn_n) MakeGaussian(syn_n, syn_f, 99, &d);
  else if (!LoadCsv(csv, rows, cache, &d)) return 1;
  fprintf(stderr, "data: %zu rows, %d features, %.0fs\n", d.n, d.f, el());

  Cfg cfg;
  for (int j = 0; j < d.f; j++) cfg.features.push_back(j);
  cfg.bootstrap = mode == "rf";
  cfg.regression = mode == "gbt";
  cfg.min_examples = mode == "gbt" ? 5 : 1;
  cfg.num_proj = P > 0 ? P : (mode == "gbt" ? d.f : (int)std::ceil(std::sqrt((double)d.f)));
  cfg.cb_proj = cb_proj;
  cfg.inner_threads = mode == "gbt" ? threads : 1;

  std::iota(g_iota, g_iota + kBlock, 0u);
  std::vector<Arm> arms;
  for (const int k : {64, 256}) {
    arms.push_back({"upper_bound", k, BlockUpperBound, kRefUpperBound});
    arms.push_back({"jump_free", k, BlockJumpFree, kRefUpperBound});
#if defined(__x86_64__)
    if (k == 64 && __builtin_cpu_supports("avx2")) arms.push_back({"simd_avx2", k, BlockAvx2, kRefUpperBound});
    if (k == 256 && __builtin_cpu_supports("avx512f")) arms.push_back({"simd_avx512", k, BlockAvx512, kRefUpperBound});
#endif
    arms.push_back({"equal_width_scalar", k, BlockEqualWidthScalar, kRefEqualWidth});
    arms.push_back({"equal_width_hwy", k, BlockEqualWidthHwy, kRefEqualWidth});
  }
  const int A = (int)arms.size();
  fprintf(stderr, "EW_HWY target=%s, %d arms\n", dt::EqualWidthHwyTargetName(), A);

  Counters ctr;
  ctr.Open();
  std::vector<std::array<Acc, 8>> acc(A);
  std::mt19937_64 g(seed * 77 + 5);
  Binner b64, b256;
  std::vector<int32_t> ref, chk;
  uint64_t hist_count = 0, ew_vs_upper_bound_mismatch = 0, ew_checked = 0;
  const HistCb cb = [&](const Hist& h) {
    const size_t n = h.n;
    if (n == 0) return;
    float t256[256];
    std::uniform_real_distribution<float> u(h.lo, h.hi);  // 256 thresholds, drawn as GenThresholds draws 64
    for (float& t : t256) t = u(g);
    std::sort(t256, t256 + 256);
    b64.Init(h.thr, kBins, h.lo, h.hi);
    b256.Init(t256, 256, h.lo, h.hi);
    ref.resize(n);
    chk.resize(n);
    // Untimed: every arm must return the indices of its reference. Also warms the values.
    for (const int k : {64, 256}) {
      const Binner& b = k == 64 ? b64 : b256;
      for (const Ref r : {kRefUpperBound, kRefEqualWidth}) {
        RunBlocks(r == kRefUpperBound ? BlockUpperBound : BlockEqualWidthScalar, b, h.v, n, ref.data(), true);
        for (const Arm& a : arms) {
          if (a.bins != k || a.ref != r) continue;
          RunBlocks(a.fn, b, h.v, n, chk.data(), true);
          for (size_t i = 0; i < n; i++) {
            if (chk[i] != ref[i]) {
              fprintf(stderr, "MISMATCH arm %s bins %d value %.9g: %d vs reference %d\n", a.name, k, h.v[i], chk[i], ref[i]);
              exit(5);
            }
          }
        }
        if (r != kRefEqualWidth) continue;
        // The library's debug invariant: Equal Width index == upper_bound over its own thresholds.
        std::vector<float> te(k);
        const float range = h.hi - h.lo;
        for (int j = 0; j < k; j++) te[j] = h.lo + (range * (j + 0.5f)) / static_cast<float>(k);
        for (size_t i = 0; i < n; i++) {
          const int e = static_cast<int>(std::upper_bound(te.begin(), te.end(), h.v[i]) - te.begin()) - 1;
          ew_vs_upper_bound_mismatch += e != ref[i];
        }
        ew_checked += n;
      }
    }
    int32_t bin[kBlock + 16];
    for (int s = 0; s < A; s++) {
      const int ai = (int)((s + hist_count) % A);  // rotate the arm order per histogram
      const Arm& a = arms[ai];
      const Binner& b = a.bins == 64 ? b64 : b256;
      Acc& x = acc[ai][h.depth];
      const auto a0 = std::chrono::steady_clock::now();
      ctr.Start();
      RunBlocks(a.fn, b, h.v, n, bin, false);
      const auto a1 = std::chrono::steady_clock::now();
      ctr.Stop(x.c);
      x.ns += std::chrono::duration<double, std::nano>(a1 - a0).count();
      x.lookups += (double)n;
    }
    hist_count++;
  };

  if (mode == "rf") {
    for (int t = 0; t < trees; t++) {
      GrowTree(d, cfg, nullptr, seed * 100 + t, t, cb);
      fprintf(stderr, "tree %d done, %.0fs\n", t, el());
    }
  } else {
    std::unordered_set<int> measure;
    for (auto& s : Split(measure_s, ',')) measure.insert(std::stoi(s));
    double pos = 0;
    for (size_t i = 0; i < d.n; i++) pos += d.y[i];
    std::vector<float> f(d.n, (float)std::log(pos / (d.n - pos))), grad(d.n), prob(d.n);
    for (int t = 0; t < trees; t++) {
      for (size_t i = 0; i < d.n; i++) { prob[i] = 1.f / (1.f + std::exp(-f[i])); grad[i] = d.y[i] - prob[i]; }
      cfg.cb_enabled = measure.count(t) > 0;
      GrowTree(d, cfg, grad.data(), seed * 100 + t, t, cb, [&](const uint32_t* r, size_t n) {
        double sg = 0, sh = 0;
        for (size_t i = 0; i < n; i++) { sg += grad[r[i]]; sh += prob[r[i]] * (1 - prob[r[i]]); }
        const float v = (float)(0.1 * sg / std::max(sh, 1e-12));
        for (size_t i = 0; i < n; i++) f[r[i]] += v;
      });
      fprintf(stderr, "gbt tree %d done%s, %.0fs\n", t, cfg.cb_enabled ? " (measured)" : "", el());
    }
  }

  FILE* fo = fopen((out + ".lookup.tsv").c_str(), "w");
  if (!fo) { perror("fopen"); return 1; }
  fprintf(fo, "# counters %s. equal_width_hwy target %s. histograms %llu. Equal Width vs upper_bound over its own thresholds: "
              "%llu mismatches in %llu lookups.\n",
          ctr.on ? "on (perf_event_open, user space, around the lookup loop only)" : "OFF (not Linux): time only",
          dt::EqualWidthHwyTargetName(), (unsigned long long)hist_count, (unsigned long long)ew_vs_upper_bound_mismatch,
          (unsigned long long)ew_checked);
  fprintf(fo, "arm\tbins\tdepth\tlookups\tns_per_lookup\tcycles_per_lookup\tinstructions_per_lookup\tbranches_per_lookup\tbranch_misses_per_lookup\n");
  for (int ai = 0; ai < A; ai++) {
    Acc tot;
    for (int dpt = 0; dpt <= 8; dpt++) {
      Acc a;
      if (dpt < 8) {
        a = acc[ai][dpt];
        tot.lookups += a.lookups; tot.ns += a.ns;
        for (int k = 0; k < 4; k++) tot.c[k] += a.c[k];
      } else {
        a = tot;
      }
      if (a.lookups == 0) continue;
      fprintf(fo, "%s\t%d\t%s\t%.0f\t%.3f\t%.2f\t%.2f\t%.3f\t%.4f\n", arms[ai].name, arms[ai].bins,
              dpt < 8 ? std::to_string(dpt).c_str() : "all", a.lookups, a.ns / a.lookups, a.c[3] / a.lookups,
              a.c[2] / a.lookups, a.c[0] / a.lookups, a.c[1] / a.lookups);
      if (dpt == 8) printf("%-20s %3d bins  lookups %.3g  ns/lookup %.2f  cycles %.1f  instructions %.1f  branch misses %.3f\n",
                           arms[ai].name, arms[ai].bins, a.lookups, a.ns / a.lookups, a.c[3] / a.lookups, a.c[2] / a.lookups,
                           a.c[1] / a.lookups);
    }
  }
  fclose(fo);
  printf("equal_width vs upper_bound over its own thresholds: %llu mismatches in %llu lookups\n",
         (unsigned long long)ew_vs_upper_bound_mismatch, (unsigned long long)ew_checked);
  return 0;
}
