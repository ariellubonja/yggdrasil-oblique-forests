
#include <immintrin.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <vector>
typedef uint32_t UnsignedExampleIdx;
#define CHECK(x) do { if (!(x)) __builtin_trap(); } while (0)
#define CHECK_LE(a, b) CHECK((a) <= (b))
#define CHRONO_SCOPE_EP(ID) int scope_##__LINE__ = ID; (void)scope_##__LINE__
namespace yggdrasil_decision_forests { namespace chrono_prof { enum { kAssignSamplesToHistogram, kSortInitBuckets, kSortFeatures, kSortScanSplits }; } }
struct HistogramBinner { std::vector<float> scalar_thr; float min_value, max_value, inv_width; int num_bins; bool use_equal_width;
  int Index(float x) const { int idx = static_cast<int>(floorf((x - min_value) * inv_width - 0.5f)); if (idx < 0) return -1; if (idx >= num_bins) idx = num_bins - 1;
    const float* thr = scalar_thr.data(); if (x < thr[idx]) return idx - 1; if (idx + 1 < num_bins && x >= thr[idx + 1]) ++idx; return idx; } };
struct Dist { double c[4] = {0,0,0,0}; void Add(int k, double v) { c[k] += v; } };
struct CandidateSplit { float threshold; Dist pos_label_distribution; int64_t num_positive_examples_without_weights = 0; };
template <typename T> struct Span { const T* p; size_t n; const T* data() const { return p; } size_t size() const { return n; } const T& operator[](size_t i) const { return p[i]; } };
#ifdef BIN_BLK
// Measurement-only (2026-12-12 EW lower bound). Never commit.
// Exact equal-width slots, 64 thresholds, 16 lanes, no gather: thresholds are
// looked up in registers (vpermt2ps). slot = (idx << 2) + label, dump if < 0.
#ifndef BIN_BLK_TABLES
#define BIN_BLK_TABLES 1
#endif
struct BlkEwTables {
  alignas(64) float lo[64];
  alignas(64) float hi[64];  // lo shifted by one, last = +inf
};
static_assert(sizeof(UnsignedExampleIdx) == 4, "kernel assumes 32-bit rows");
__attribute__((noinline, target("avx512f,avx512dq")))
static size_t SimdEqualWidthSlots64(
    const float* attributes, const int32_t* labels,
    const UnsignedExampleIdx* sel, const size_t n, const float na_replacement,
    const HistogramBinner& b, const BlkEwTables& tb, const int32_t dump,
    int32_t* out) {
  const __m512 vmin = _mm512_set1_ps(b.min_value);
  const __m512 vinv = _mm512_set1_ps(b.inv_width);
  const __m512 vhalf = _mm512_set1_ps(0.5f);
  const __m512 vna = _mm512_set1_ps(na_replacement);
  const __m512i vzero = _mm512_setzero_si512();
  const __m512i vlast = _mm512_set1_epi32(b.num_bins - 1);
  const __m512i vone = _mm512_set1_epi32(1);
  const __m512i v32 = _mm512_set1_epi32(32);
  const __m512i vdump = _mm512_set1_epi32(dump);
  const __m512i viota =
      _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
  const __m512 T0 = _mm512_load_ps(tb.lo), T1 = _mm512_load_ps(tb.lo + 16);
  const __m512 T2 = _mm512_load_ps(tb.lo + 32), T3 = _mm512_load_ps(tb.lo + 48);
  const __m512 U0 = _mm512_load_ps(tb.hi), U1 = _mm512_load_ps(tb.hi + 16);
  const __m512 U2 = _mm512_load_ps(tb.hi + 32), U3 = _mm512_load_ps(tb.hi + 48);
  size_t i = 0;
  for (; i + 16 <= n; i += 16) {
    // Rows first..first+15 (always so on the oblique path): contiguous loads.
    const __m512i vsel = _mm512_loadu_si512(sel + i);
    const UnsignedExampleIdx first = sel[i];
    const __mmask16 scattered = _mm512_cmpneq_epi32_mask(
        vsel, _mm512_add_epi32(_mm512_set1_epi32(static_cast<int>(first)), viota));
    __m512 x;
    __m512i lab;
    if (__builtin_expect(scattered == 0, 1)) {
      x = _mm512_loadu_ps(attributes + first);
      lab = _mm512_loadu_si512(labels + first);
    } else {
      x = _mm512_i32gather_ps(vsel, attributes, 4);
      lab = _mm512_i32gather_epi32(vsel, labels, 4);
    }
    x = _mm512_mask_mov_ps(x, _mm512_cmp_ps_mask(x, x, _CMP_UNORD_Q), vna);
    const __m512 t =
        _mm512_sub_ps(_mm512_mul_ps(_mm512_sub_ps(x, vmin), vinv), vhalf);
    __m512i idx = _mm512_cvt_roundps_epi32(
        t, _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC);
    const __mmask16 neg = _mm512_cmplt_epi32_mask(idx, vzero);
    idx = _mm512_max_epi32(_mm512_min_epi32(idx, vlast), vzero);
#ifdef BIN_BLK_NOCORR
    const __m512i r = idx;  // inexact (as EW_VARIANT 3): bound reference only
#else
    const __mmask16 b5 = _mm512_test_epi32_mask(idx, v32);
    const __m512 tlo =
        _mm512_mask_blend_ps(b5, _mm512_permutex2var_ps(T0, idx, T1),
                             _mm512_permutex2var_ps(T2, idx, T3));
    const __m512 thi =
        _mm512_mask_blend_ps(b5, _mm512_permutex2var_ps(U0, idx, U1),
                             _mm512_permutex2var_ps(U2, idx, U3));
    const __mmask16 lo = _mm512_cmp_ps_mask(x, tlo, _CMP_LT_OQ);
    const __mmask16 hi = static_cast<__mmask16>(
        _mm512_cmp_ps_mask(x, thi, _CMP_GE_OQ) & ~lo);
    __m512i r = _mm512_mask_sub_epi32(idx, lo, idx, vone);
    r = _mm512_mask_add_epi32(r, hi, idx, vone);
#endif
    __m512i s = _mm512_add_epi32(_mm512_slli_epi32(r, 2), lab);
    const __mmask16 bad = static_cast<__mmask16>(
        neg | _mm512_cmplt_epi32_mask(r, vzero));
    s = _mm512_mask_mov_epi32(s, bad, vdump);
    _mm512_storeu_si512(out + i, s);
  }
  return i;
}
#endif


void Assign(Span<UnsignedExampleIdx> selected_examples, const std::vector<float>& weights, Span<float> attributes,
            const std::vector<int32_t>& labels, int num_label_classes, float na_replacement, const HistogramBinner& binner,
            std::vector<CandidateSplit>& candidate_splits) {
#if defined(BIN_BLK)
  // Measurement-only (2026-12-12 EW lower bound). Never commit.
  // Blocked two-pass Assign: 16-lane exact slots into a small buffer, then one
  // uint32 increment per sample. BIN_BLK = block size, 0 = whole node.
  {
    CHRONO_SCOPE_EP(
        ::yggdrasil_decision_forests::chrono_prof::kAssignSamplesToHistogram);
    const size_t n = selected_examples.size();
    const size_t nb = candidate_splits.size();
    CHECK(weights.empty());
    CHECK_LE(num_label_classes, 4);
    const size_t stride = (nb + 1) * 4;  // last 4 counters: dump bin (idx < 0)
    const int32_t dump = static_cast<int32_t>(nb * 4);
    static thread_local std::vector<uint32_t> lean_buf;
    lean_buf.assign(stride * BIN_BLK_TABLES, 0);
    uint32_t* const lean = lean_buf.data();
    const size_t blk = (BIN_BLK > 0) ? static_cast<size_t>(BIN_BLK) : n;
    const size_t cap = std::min(blk, n) + 16;
    static thread_local std::vector<int32_t> slot_buf;
    if (slot_buf.size() < cap) slot_buf.resize(cap);
    int32_t* const slot = slot_buf.data();
    const bool simd = binner.use_equal_width && nb == 64;
    BlkEwTables tb;
    if (simd) {
      for (size_t j = 0; j < 64; j++) tb.lo[j] = binner.scalar_thr[j];
      for (size_t j = 0; j + 1 < 64; j++) tb.hi[j] = binner.scalar_thr[j + 1];
      tb.hi[63] = std::numeric_limits<float>::infinity();
    }
    const auto lookup = [&](const size_t b0, const size_t m,
                            int32_t* const out) {
      size_t j = 0;
      if (simd) {
        j = SimdEqualWidthSlots64(attributes.data(), labels.data(),
                                  selected_examples.data() + b0, m,
                                  na_replacement, binner, tb, dump, out);
      }
      for (; j < m; j++) {
        const auto example_idx = selected_examples[b0 + j];
        float attribute = attributes[example_idx];
        if (std::isnan(attribute)) {
          attribute = na_replacement;
        }
        const int idx = binner.Index(attribute);
        out[j] = idx < 0 ? dump : (idx << 2) + labels[example_idx];
      }
    };
    const auto update = [&](const int32_t* const s, const size_t m,
                            uint32_t* const tab) {
      uint32_t* const t0 = tab;
      uint32_t* const t1 = tab + (1 % BIN_BLK_TABLES) * stride;
      uint32_t* const t2 = tab + (2 % BIN_BLK_TABLES) * stride;
      uint32_t* const t3 = tab + (3 % BIN_BLK_TABLES) * stride;
      size_t j = 0;
      for (; j + 4 <= m; j += 4) {
        t0[s[j]]++;
        t1[s[j + 1]]++;
        t2[s[j + 2]]++;
        t3[s[j + 3]]++;
      }
      for (; j < m; j++) t0[s[j]]++;
    };
#ifdef BIN_DUP_LOOKUP
    // Timing-only: BIN_DUP_LOOKUP extra lookups of each block (scratch output).
    static thread_local std::vector<int32_t> dup_slot_buf;
    static thread_local volatile int64_t dup_sink = 0;
    if (dup_slot_buf.size() < cap) dup_slot_buf.resize(cap);
#endif
#ifdef BIN_DUP_UPDATE
    // Timing-only: BIN_DUP_UPDATE extra updates of each block (scratch table).
    static thread_local std::vector<uint32_t> dup_tab_buf;
    if (dup_tab_buf.size() < stride * BIN_BLK_TABLES) {
      dup_tab_buf.assign(stride * BIN_BLK_TABLES, 0);
    }
#endif
#if BIN_BLK == 0
#ifdef BIN_BLK_NULL
    {
      // Timing-only floor of pass 1: read values and labels, write slots.
      CHRONO_SCOPE_EP(
          ::yggdrasil_decision_forests::chrono_prof::kSortInitBuckets);
      static thread_local volatile int64_t null_sink = 0;
      const size_t nn = std::min(n, attributes.size()) & ~size_t{15};
      const __m512 vna = _mm512_set1_ps(na_replacement);
      const __m512i v63 = _mm512_set1_epi32(63);
      for (size_t i = 0; i < nn; i += 16) {
        __m512 x = _mm512_loadu_ps(attributes.data() + i);
        x = _mm512_mask_mov_ps(x, _mm512_cmp_ps_mask(x, x, _CMP_UNORD_Q), vna);
        const __m512i lab = _mm512_loadu_si512(labels.data() + i);
        const __m512i r = _mm512_and_si512(
            _mm512_srli_epi32(_mm512_castps_si512(x), 12), v63);
        _mm512_storeu_si512(slot + i,
                            _mm512_add_epi32(_mm512_slli_epi32(r, 2), lab));
      }
      if (nn > 0) null_sink = null_sink + slot[nn / 2];
    }
#endif
    {
      CHRONO_SCOPE_EP(::yggdrasil_decision_forests::chrono_prof::kSortFeatures);
      lookup(0, n, slot);
    }
    {
      CHRONO_SCOPE_EP(
          ::yggdrasil_decision_forests::chrono_prof::kSortScanSplits);
      update(slot, n, lean);
    }
#else
    for (size_t b0 = 0; b0 < n; b0 += blk) {
      const size_t m = std::min(blk, n - b0);
      lookup(b0, m, slot);
#ifdef BIN_DUP_LOOKUP
      for (int rep = 0; rep < BIN_DUP_LOOKUP; rep++) {
        lookup(b0, m, dup_slot_buf.data());
        dup_sink = dup_sink + dup_slot_buf[m - 1];
      }
#endif
      update(slot, m, lean);
#ifdef BIN_DUP_UPDATE
      for (int rep = 0; rep < BIN_DUP_UPDATE; rep++) {
        update(slot, m, dup_tab_buf.data());
      }
#endif
    }
#endif
    for (size_t b = 0; b < nb; b++) {
      auto& dst = candidate_splits[b];
      for (int c = 0; c < num_label_classes; c++) {
        uint64_t v = 0;
        for (size_t t = 0; t < BIN_BLK_TABLES; t++) {
          v += lean[t * stride + (b << 2) + c];
        }
        if (v != 0) {
          dst.num_positive_examples_without_weights += v;
          dst.pos_label_distribution.Add(c, static_cast<double>(v));
        }
      }
    }
  }
#endif
}
int main() {
  const size_t n = 100003; std::vector<float> v(n); std::vector<int32_t> lab(n); std::vector<uint32_t> sel(n);
  uint64_t st = 88172645463325252ull; auto rnd = [&]() { st ^= st << 13; st ^= st >> 7; st ^= st << 17; return st; };
  float mn = 1e30f, mx = -1e30f;
  for (size_t i = 0; i < n; i++) { v[i] = (float)((rnd() % 2000001) / 1e6 - 1.0) * (float)((rnd() % 1000) / 500.0); lab[i] = 1 + (rnd() & 1); sel[i] = i; mn = std::min(mn, v[i]); mx = std::max(mx, v[i]); }
  HistogramBinner b; b.min_value = mn; b.max_value = mx; b.num_bins = 64; b.use_equal_width = true; b.inv_width = 64.f / (mx - mn);
  b.scalar_thr.resize(64); for (int j = 0; j < 64; j++) b.scalar_thr[j] = mn + (mx - mn) * (j + 0.5f) / b.scalar_thr.size();
  v[5] = b.scalar_thr[0]; v[6] = b.scalar_thr[63]; v[7] = mx; v[8] = mn; v[9] = b.scalar_thr[10];
  std::vector<CandidateSplit> cs(64), ref(64);
  Assign({sel.data(), n}, {}, {v.data(), n}, lab, 3, 0.f, b, cs);
  for (size_t i = 0; i < n; i++) { int idx = b.Index(v[i]); if (idx < 0) continue; ref[idx].num_positive_examples_without_weights++; ref[idx].pos_label_distribution.Add(lab[i], 1.0); }
  long bad = 0; for (int j = 0; j < 64; j++) { bad += cs[j].num_positive_examples_without_weights != ref[j].num_positive_examples_without_weights; for (int c = 0; c < 4; c++) bad += cs[j].pos_label_distribution.c[c] != ref[j].pos_label_distribution.c[c]; }
  // scattered rows (duplicates, gaps) exercise the gather path
  std::vector<uint32_t> sel2; for (size_t i = 0; i < n; i++) { if (rnd() % 3) sel2.push_back(i); if (rnd() % 5 == 0) sel2.push_back(i); }
  std::vector<CandidateSplit> cs2(64), ref2(64);
  Assign({sel2.data(), sel2.size()}, {}, {v.data(), n}, lab, 3, 0.f, b, cs2);
  for (uint32_t r : sel2) { int idx = b.Index(v[r]); if (idx < 0) continue; ref2[idx].num_positive_examples_without_weights++; ref2[idx].pos_label_distribution.Add(lab[r], 1.0); }
  for (int j = 0; j < 64; j++) { bad += cs2[j].num_positive_examples_without_weights != ref2[j].num_positive_examples_without_weights; for (int c = 0; c < 4; c++) bad += cs2[j].pos_label_distribution.c[c] != ref2[j].pos_label_distribution.c[c]; }
  printf("blk_selftest mismatching_counters=%ld\n", bad); return bad != 0;
}
