// Standalone microbenchmark of Equal Width (EW) histogram binning kernels.
// Measurement only (2026-12-12 EW lower bound). Not part of the library.
// Build: icpx -O3 -march=native -std=c++17 -pthread ew_kernel_microbench.cc
//
// Kernel kinds: L = lookup pass (value -> bin index, n-sized output),
// U = update pass (index stream -> histogram), F = whole Assign (L + U).
// Cycles are user-mode core cycles of the calling thread (perf_event_open).
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <thread>
#include <vector>
#if defined(__AVX512F__)
#include <immintrin.h>
#endif
#if defined(__linux__)
#include <linux/perf_event.h>
#include <pthread.h>
#include <sched.h>
#include <sys/ioctl.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

#define NOINLINE __attribute__((noinline))
static const int kBins = 64;
static const size_t kBlk = 512;

struct EmuSplit {  // stand-in for CandidateSplit (3 read-modify-writes)
  float threshold;
  double sum;
  size_t meta;
  double counts[8];
  int64_t n;
};

struct Ctx {
  size_t n = 0;
  float* v = nullptr;
  int32_t* lab = nullptr;
  uint32_t* sel = nullptr;
  int32_t* out = nullptr;      // n + 64, written by L kernels
  int32_t* ref = nullptr;      // exact bin index per sample
  int32_t* refslot = nullptr;  // exact (idx << 2) + label, dump if idx < 0
  uint32_t* tab = nullptr;     // 4 lean tables of `stride` counters
  EmuSplit* emu = nullptr;
  alignas(64) float thr[kBins];
  alignas(64) float hi[kBins];  // thr shifted by one, last = +inf
  alignas(64) int32_t blkslot[kBlk + 16];
  alignas(64) int32_t blkslot2[kBlk + 16];
  float min_value = 0, max_value = 0, inv_width = 0, na = 0;
  int num_bins = kBins;
  size_t stride = (kBins + 1) * 4;
  int32_t dump = kBins * 4;
  volatile int64_t sink = 0;
};

template <typename T>
static T* Alloc(size_t n) {
  void* p = nullptr;
  if (posix_memalign(&p, 64, std::max<size_t>(64, n * sizeof(T))) != 0) abort();
  memset(p, 0, n * sizeof(T));
  return static_cast<T*>(p);
}

// ---- scalar index functions -------------------------------------------------
// Verbatim copy of training.cc EqualWidthThresholdIndex (stock EW).
static inline int StockIndex(const float attribute, const float min_value,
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
// EW_VARIANT 2 of the 2026-12-11 patch (reciprocal + threshold-table correction).
static inline int IndexV2(const Ctx& c, const float x) {
  int idx = static_cast<int>(floorf((x - c.min_value) * c.inv_width - 0.5f));
  if (idx < 0) return -1;
  if (idx >= c.num_bins) idx = c.num_bins - 1;
  if (x < c.thr[idx]) return idx - 1;
  if (idx + 1 < c.num_bins && x >= c.thr[idx + 1]) ++idx;
  return idx;
}
// EW_VARIANT 3 (no correction, inexact).
static inline int IndexV3(const Ctx& c, const float x) {
  int idx = static_cast<int>(floorf((x - c.min_value) * c.inv_width - 0.5f));
  if (idx < 0) return -1;
  if (idx >= c.num_bins) idx = c.num_bins - 1;
  return idx;
}
static inline int UpperBoundIndex(const Ctx& c, const float x) {
  return static_cast<int>(std::upper_bound(c.thr, c.thr + c.num_bins, x) -
                          c.thr) - 1;
}

// ---- L kernels: scalar --------------------------------------------------------
NOINLINE static void L_null_scalar(Ctx& c) {
#pragma clang loop vectorize(disable) interleave(disable)
  for (size_t i = 0; i < c.n; i++) {
    float a = c.v[c.sel[i]];
    if (std::isnan(a)) a = c.na;
    uint32_t bits;
    std::memcpy(&bits, &a, sizeof(bits));
    c.out[i] = static_cast<int32_t>((bits >> 12) & 63u);
  }
}
NOINLINE static void L_stock_scalar(Ctx& c) {
  for (size_t i = 0; i < c.n; i++) {
    float a = c.v[c.sel[i]];
    if (std::isnan(a)) a = c.na;
    c.out[i] = StockIndex(a, c.min_value, c.max_value, c.num_bins);
  }
}
NOINLINE static void L_v2_scalar(Ctx& c) {
  for (size_t i = 0; i < c.n; i++) {
    float a = c.v[c.sel[i]];
    if (std::isnan(a)) a = c.na;
    c.out[i] = IndexV2(c, a);
  }
}
NOINLINE static void L_v3_scalar(Ctx& c) {
  for (size_t i = 0; i < c.n; i++) {
    float a = c.v[c.sel[i]];
    if (std::isnan(a)) a = c.na;
    c.out[i] = IndexV3(c, a);
  }
}

// ---- L kernels: 16 lanes ------------------------------------------------------
#if defined(__AVX512F__)
#define RND (_MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC)
NOINLINE static void L_null_simd(Ctx& c) {
  const __m512 vna = _mm512_set1_ps(c.na);
  const __m512i v63 = _mm512_set1_epi32(63);
  for (size_t i = 0; i < c.n; i += 16) {
    __m512 x = _mm512_loadu_ps(c.v + i);
    x = _mm512_mask_mov_ps(x, _mm512_cmp_ps_mask(x, x, _CMP_UNORD_Q), vna);
    const __m512i r =
        _mm512_and_si512(_mm512_srli_epi32(_mm512_castps_si512(x), 12), v63);
    _mm512_storeu_si512(c.out + i, r);
  }
}
// Verbatim kernel of the 2026-12-11 patch (SimdEqualWidthIndex): 3 gathers.
NOINLINE static void L_simd_gather3(Ctx& c) {
  const __m512 vmin = _mm512_set1_ps(c.min_value);
  const __m512 vinv = _mm512_set1_ps(c.inv_width);
  const __m512 vhalf = _mm512_set1_ps(0.5f);
  const __m512 vna = _mm512_set1_ps(c.na);
  const __m512i vzero = _mm512_setzero_si512();
  const __m512i vlast = _mm512_set1_epi32(c.num_bins - 1);
  const __m512i vone = _mm512_set1_epi32(1);
  const float* thr = c.thr;
  for (size_t i = 0; i < c.n; i += 16) {
    const __m512i vsel = _mm512_loadu_si512(c.sel + i);
    __m512 x = _mm512_i32gather_ps(vsel, c.v, 4);
    x = _mm512_mask_mov_ps(x, _mm512_cmp_ps_mask(x, x, _CMP_UNORD_Q), vna);
    const __m512 t =
        _mm512_sub_ps(_mm512_mul_ps(_mm512_sub_ps(x, vmin), vinv), vhalf);
    __m512i idx = _mm512_cvttps_epi32(_mm512_roundscale_ps(t, RND));
    const __mmask16 neg = _mm512_cmplt_epi32_mask(idx, vzero);
    idx = _mm512_max_epi32(_mm512_min_epi32(idx, vlast), vzero);
    const __m512 tlo = _mm512_i32gather_ps(idx, thr, 4);
    const __mmask16 lo = _mm512_cmp_ps_mask(x, tlo, _CMP_LT_OQ);
    const __m512i idx1 = _mm512_add_epi32(idx, vone);
    const __mmask16 has_next = _mm512_cmple_epi32_mask(idx1, vlast);
    const __m512 thi =
        _mm512_mask_i32gather_ps(_mm512_setzero_ps(), has_next, idx1, thr, 4);
    const __mmask16 hi = static_cast<__mmask16>(
        has_next & _mm512_cmp_ps_mask(x, thi, _CMP_GE_OQ) & ~lo);
    __m512i r = _mm512_mask_sub_epi32(idx, lo, idx, vone);
    r = _mm512_mask_add_epi32(r, hi, idx, vone);
    r = _mm512_mask_set1_epi32(r, neg, -1);
    _mm512_storeu_si512(c.out + i, r);
  }
}
// Same, value gather replaced by a contiguous load (rows are 0..n-1).
NOINLINE static void L_simd_gather2(Ctx& c) {
  const __m512 vmin = _mm512_set1_ps(c.min_value);
  const __m512 vinv = _mm512_set1_ps(c.inv_width);
  const __m512 vhalf = _mm512_set1_ps(0.5f);
  const __m512 vna = _mm512_set1_ps(c.na);
  const __m512i vzero = _mm512_setzero_si512();
  const __m512i vlast = _mm512_set1_epi32(c.num_bins - 1);
  const __m512i vone = _mm512_set1_epi32(1);
  const float* thr = c.thr;
  for (size_t i = 0; i < c.n; i += 16) {
    __m512 x = _mm512_loadu_ps(c.v + i);
    x = _mm512_mask_mov_ps(x, _mm512_cmp_ps_mask(x, x, _CMP_UNORD_Q), vna);
    const __m512 t =
        _mm512_sub_ps(_mm512_mul_ps(_mm512_sub_ps(x, vmin), vinv), vhalf);
    __m512i idx = _mm512_cvttps_epi32(_mm512_roundscale_ps(t, RND));
    const __mmask16 neg = _mm512_cmplt_epi32_mask(idx, vzero);
    idx = _mm512_max_epi32(_mm512_min_epi32(idx, vlast), vzero);
    const __m512 tlo = _mm512_i32gather_ps(idx, thr, 4);
    const __mmask16 lo = _mm512_cmp_ps_mask(x, tlo, _CMP_LT_OQ);
    const __m512i idx1 = _mm512_add_epi32(idx, vone);
    const __mmask16 has_next = _mm512_cmple_epi32_mask(idx1, vlast);
    const __m512 thi =
        _mm512_mask_i32gather_ps(_mm512_setzero_ps(), has_next, idx1, thr, 4);
    const __mmask16 hi = static_cast<__mmask16>(
        has_next & _mm512_cmp_ps_mask(x, thi, _CMP_GE_OQ) & ~lo);
    __m512i r = _mm512_mask_sub_epi32(idx, lo, idx, vone);
    r = _mm512_mask_add_epi32(r, hi, idx, vone);
    r = _mm512_mask_set1_epi32(r, neg, -1);
    _mm512_storeu_si512(c.out + i, r);
  }
}

// Exact bin index of 16 values, no gather: the 64 thresholds sit in 4 + 4
// registers and are looked up with vpermt2ps. `neg` = closed form below 0.
struct EwK {
  __m512 vmin, vinv, vhalf, vna, T0, T1, T2, T3, U0, U1, U2, U3;
  __m512i vzero, vlast, vone, v32;
  explicit EwK(const Ctx& c) {
    vmin = _mm512_set1_ps(c.min_value);
    vinv = _mm512_set1_ps(c.inv_width);
    vhalf = _mm512_set1_ps(0.5f);
    vna = _mm512_set1_ps(c.na);
    T0 = _mm512_load_ps(c.thr); T1 = _mm512_load_ps(c.thr + 16);
    T2 = _mm512_load_ps(c.thr + 32); T3 = _mm512_load_ps(c.thr + 48);
    U0 = _mm512_load_ps(c.hi); U1 = _mm512_load_ps(c.hi + 16);
    U2 = _mm512_load_ps(c.hi + 32); U3 = _mm512_load_ps(c.hi + 48);
    vzero = _mm512_setzero_si512();
    vlast = _mm512_set1_epi32(c.num_bins - 1);
    vone = _mm512_set1_epi32(1);
    v32 = _mm512_set1_epi32(32);
  }
};
static inline __attribute__((always_inline)) __m512i EwPermIdx(
    __m512 x, const EwK& k, __mmask16* neg_out) {
  x = _mm512_mask_mov_ps(x, _mm512_cmp_ps_mask(x, x, _CMP_UNORD_Q), k.vna);
  const __m512 t =
      _mm512_sub_ps(_mm512_mul_ps(_mm512_sub_ps(x, k.vmin), k.vinv), k.vhalf);
  __m512i idx = _mm512_cvt_roundps_epi32(t, RND);
  const __mmask16 neg = _mm512_cmplt_epi32_mask(idx, k.vzero);
  idx = _mm512_max_epi32(_mm512_min_epi32(idx, k.vlast), k.vzero);
  const __mmask16 b5 = _mm512_test_epi32_mask(idx, k.v32);
  const __m512 tlo =
      _mm512_mask_blend_ps(b5, _mm512_permutex2var_ps(k.T0, idx, k.T1),
                           _mm512_permutex2var_ps(k.T2, idx, k.T3));
  const __m512 thi =
      _mm512_mask_blend_ps(b5, _mm512_permutex2var_ps(k.U0, idx, k.U1),
                           _mm512_permutex2var_ps(k.U2, idx, k.U3));
  const __mmask16 lo = _mm512_cmp_ps_mask(x, tlo, _CMP_LT_OQ);
  // hi[63] is +inf, so the last bin never moves right for finite x.
  const __mmask16 hi = static_cast<__mmask16>(
      _mm512_cmp_ps_mask(x, thi, _CMP_GE_OQ) & ~lo);
  __m512i r = _mm512_mask_sub_epi32(idx, lo, idx, k.vone);
  r = _mm512_mask_add_epi32(r, hi, idx, k.vone);
  *neg_out = neg;
  return r;
}
static inline __attribute__((always_inline)) __m512i EwV3Idx(
    __m512 x, const EwK& k, __mmask16* neg_out) {
  x = _mm512_mask_mov_ps(x, _mm512_cmp_ps_mask(x, x, _CMP_UNORD_Q), k.vna);
  const __m512 t =
      _mm512_sub_ps(_mm512_mul_ps(_mm512_sub_ps(x, k.vmin), k.vinv), k.vhalf);
  __m512i idx = _mm512_cvt_roundps_epi32(t, RND);
  *neg_out = _mm512_cmplt_epi32_mask(idx, k.vzero);
  return _mm512_max_epi32(_mm512_min_epi32(idx, k.vlast), k.vzero);
}
NOINLINE static void L_simd_perm(Ctx& c) {
  const EwK k(c);
  for (size_t i = 0; i < c.n; i += 16) {
    __mmask16 neg;
    __m512i r = EwPermIdx(_mm512_loadu_ps(c.v + i), k, &neg);
    r = _mm512_mask_set1_epi32(r, neg, -1);
    _mm512_storeu_si512(c.out + i, r);
  }
}
NOINLINE static void L_simd_v3(Ctx& c) {
  const EwK k(c);
  for (size_t i = 0; i < c.n; i += 16) {
    __mmask16 neg;
    __m512i r = EwV3Idx(_mm512_loadu_ps(c.v + i), k, &neg);
    r = _mm512_mask_set1_epi32(r, neg, -1);
    _mm512_storeu_si512(c.out + i, r);
  }
}
// Slot = (idx << 2) + label, dump slot when idx < 0. `m` multiple of 16.
template <bool kExact>
static inline __attribute__((always_inline)) void SlotBlock(
    const Ctx& c, const EwK& k, const size_t b0, const size_t m, int32_t* out) {
  const __m512i vdump = _mm512_set1_epi32(c.dump);
  for (size_t j = 0; j < m; j += 16) {
    __mmask16 neg;
    const __m512 x = _mm512_loadu_ps(c.v + b0 + j);
    const __m512i r = kExact ? EwPermIdx(x, k, &neg) : EwV3Idx(x, k, &neg);
    const __m512i lab = _mm512_loadu_si512(c.lab + b0 + j);
    __m512i s = _mm512_add_epi32(_mm512_slli_epi32(r, 2), lab);
    const __mmask16 bad = neg | _mm512_cmplt_epi32_mask(r, k.vzero);
    s = _mm512_mask_mov_epi32(s, bad, vdump);
    _mm512_storeu_si512(out + j, s);
  }
}
NOINLINE static void L_simd_perm_slot(Ctx& c) {
  const EwK k(c);
  SlotBlock<true>(c, k, 0, c.n, c.out);
}
#endif  // __AVX512F__

// ---- U kernels ------------------------------------------------------------------
NOINLINE static void U_lean(Ctx& c) {  // pass 2 of lean2p (2026-12-11 patch)
  uint32_t* const lean = c.tab;
  for (size_t i = 0; i < c.n; i++) {
    const auto example_idx = c.sel[i];
    const int idx = c.ref[i];
    if (idx < 0) continue;
    const int32_t label = c.lab[example_idx];
    lean[(static_cast<size_t>(idx) << 2) + label]++;
  }
}
NOINLINE static void U_struct_emu(Ctx& c) {
  for (size_t i = 0; i < c.n; i++) {
    const auto example_idx = c.sel[i];
    const int idx = c.ref[i];
    if (idx < 0) continue;
    const int32_t label = c.lab[example_idx];
    EmuSplit& s = c.emu[idx];
    s.n++;
    s.counts[label] += 1.0;
    s.sum += 1.0;
  }
}
template <int K>
static inline __attribute__((always_inline)) void SlotUpdate(
    uint32_t* tab, const size_t stride, const int32_t* s, const size_t m) {
  uint32_t* const t0 = tab;
  uint32_t* const t1 = tab + (1 % K) * stride;
  uint32_t* const t2 = tab + (2 % K) * stride;
  uint32_t* const t3 = tab + (3 % K) * stride;
  size_t j = 0;
  for (; j + 4 <= m; j += 4) {
    t0[s[j]]++;
    t1[s[j + 1]]++;
    t2[s[j + 2]]++;
    t3[s[j + 3]]++;
  }
  for (; j < m; j++) t0[s[j]]++;
}
NOINLINE static void U_slot1(Ctx& c) { SlotUpdate<1>(c.tab, c.stride, c.refslot, c.n); }
NOINLINE static void U_slot2(Ctx& c) { SlotUpdate<2>(c.tab, c.stride, c.refslot, c.n); }
NOINLINE static void U_slot4(Ctx& c) { SlotUpdate<4>(c.tab, c.stride, c.refslot, c.n); }

// ---- F kernels (whole Assign) -----------------------------------------------------
NOINLINE static void F_fused_v2_struct_emu(Ctx& c) {  // shape of stock inl_v2
  for (size_t i = 0; i < c.n; i++) {
    const auto example_idx = c.sel[i];
    const int32_t label = c.lab[example_idx];
    float a = c.v[example_idx];
    if (std::isnan(a)) a = c.na;
    const int idx = IndexV2(c, a);
    if (idx < 0) continue;
    EmuSplit& s = c.emu[idx];
    s.n++;
    s.counts[label] += 1.0;
    s.sum += 1.0;
  }
}
NOINLINE static void F_fused_v2_lean(Ctx& c) {  // shape of lean_v2
  uint32_t* const lean = c.tab;
  for (size_t i = 0; i < c.n; i++) {
    const auto example_idx = c.sel[i];
    float a = c.v[example_idx];
    if (std::isnan(a)) a = c.na;
    const int idx = IndexV2(c, a);
    if (idx < 0) continue;
    const int32_t label = c.lab[example_idx];
    lean[(static_cast<size_t>(idx) << 2) + label]++;
  }
}
#if defined(__AVX512F__)
NOINLINE static void F_2p_gather3_lean(Ctx& c) {  // shape of simdlean2p_v2
  L_simd_gather3(c);
  uint32_t* const lean = c.tab;
  for (size_t i = 0; i < c.n; i++) {
    const auto example_idx = c.sel[i];
    const int idx = c.out[i];
    if (idx < 0) continue;
    const int32_t label = c.lab[example_idx];
    lean[(static_cast<size_t>(idx) << 2) + label]++;
  }
}
template <bool kExact, int K>
static inline __attribute__((always_inline)) void BlkAssign(Ctx& c) {
  const EwK k(c);
  for (size_t b0 = 0; b0 < c.n; b0 += kBlk) {
    const size_t m = std::min(kBlk, c.n - b0);
    SlotBlock<kExact>(c, k, b0, m, c.blkslot);
    SlotUpdate<K>(c.tab, c.stride, c.blkslot, m);
  }
}
NOINLINE static void F_blk_perm_t1(Ctx& c) { BlkAssign<true, 1>(c); }
NOINLINE static void F_blk_perm_t2(Ctx& c) { BlkAssign<true, 2>(c); }
NOINLINE static void F_blk_perm_t4(Ctx& c) { BlkAssign<true, 4>(c); }
NOINLINE static void F_blk_v3_t1(Ctx& c) { BlkAssign<false, 1>(c); }
NOINLINE static void F_blk_v3_t4(Ctx& c) { BlkAssign<false, 4>(c); }
// Zero-cost lookup: values are read (NaN check) at vector speed, the exact slot
// comes from a precomputed stream that stands in for the label stream.
template <int K>
static inline __attribute__((always_inline)) void BlkNull(Ctx& c) {
  const __m512 vna = _mm512_set1_ps(c.na);
  const __m512i v63 = _mm512_set1_epi32(63);
  for (size_t b0 = 0; b0 < c.n; b0 += kBlk) {
    const size_t m = std::min(kBlk, c.n - b0);
    for (size_t j = 0; j < m; j += 16) {
      __m512 x = _mm512_loadu_ps(c.v + b0 + j);
      x = _mm512_mask_mov_ps(x, _mm512_cmp_ps_mask(x, x, _CMP_UNORD_Q), vna);
      _mm512_storeu_si512(
          c.blkslot2 + j,
          _mm512_and_si512(_mm512_srli_epi32(_mm512_castps_si512(x), 12), v63));
    }
    c.sink = c.sink + c.blkslot2[m - 1];
    SlotUpdate<K>(c.tab, c.stride, c.refslot + b0, m);
  }
}
NOINLINE static void F_blk_null_t1(Ctx& c) { BlkNull<1>(c); }
NOINLINE static void F_blk_null_t4(Ctx& c) { BlkNull<4>(c); }
#endif

struct Kernel {
  const char* name;
  void (*fn)(Ctx&);
  char kind;       // L, U, F
  int out_kind;    // 0 none, 1 idx in out, 2 slot in out
  bool exact;
};
static const Kernel kKernels[] = {
    {"L_null_scalar", L_null_scalar, 'L', 0, false},
    {"L_stock_scalar", L_stock_scalar, 'L', 1, true},
    {"L_v2_scalar", L_v2_scalar, 'L', 1, true},
    {"L_v3_scalar", L_v3_scalar, 'L', 1, false},
#if defined(__AVX512F__)
    {"L_null_simd", L_null_simd, 'L', 0, false},
    {"L_simd_gather3", L_simd_gather3, 'L', 1, true},
    {"L_simd_gather2", L_simd_gather2, 'L', 1, true},
    {"L_simd_perm", L_simd_perm, 'L', 1, true},
    {"L_simd_perm_slot", L_simd_perm_slot, 'L', 2, true},
    {"L_simd_v3", L_simd_v3, 'L', 1, false},
#endif
    {"U_struct_emu", U_struct_emu, 'U', 0, false},
    {"U_lean", U_lean, 'U', 0, false},
    {"U_slot1", U_slot1, 'U', 0, false},
    {"U_slot2", U_slot2, 'U', 0, false},
    {"U_slot4", U_slot4, 'U', 0, false},
    {"F_fused_v2_struct_emu", F_fused_v2_struct_emu, 'F', 0, false},
    {"F_fused_v2_lean", F_fused_v2_lean, 'F', 0, false},
#if defined(__AVX512F__)
    {"F_2p_gather3_lean", F_2p_gather3_lean, 'F', 0, false},
    {"F_blk_perm_t1", F_blk_perm_t1, 'F', 0, false},
    {"F_blk_perm_t2", F_blk_perm_t2, 'F', 0, false},
    {"F_blk_perm_t4", F_blk_perm_t4, 'F', 0, false},
    {"F_blk_v3_t1", F_blk_v3_t1, 'F', 0, false},
    {"F_blk_v3_t4", F_blk_v3_t4, 'F', 0, false},
    {"F_blk_null_t1", F_blk_null_t1, 'F', 0, false},
    {"F_blk_null_t4", F_blk_null_t4, 'F', 0, false},
#endif
};
static const int kNumKernels = sizeof(kKernels) / sizeof(kKernels[0]);

// ---- data ---------------------------------------------------------------------
static void SetRange(Ctx& c, const float mn, const float mx) {
  c.min_value = mn;
  c.max_value = mx;
  c.inv_width = static_cast<float>(c.num_bins) / (mx - mn);
  // GenHistogramBins, HISTOGRAM_EQUAL_WIDTH.
  std::vector<float> t(c.num_bins);
  for (int j = 0; j < c.num_bins; j++) {
    t[j] = mn + (mx - mn) * (j + 0.5f) / t.size();
  }
  std::sort(t.begin(), t.end());
  for (int j = 0; j < c.num_bins; j++) c.thr[j] = t[j];
  for (int j = 0; j + 1 < c.num_bins; j++) c.hi[j] = t[j + 1];
  c.hi[c.num_bins - 1] = std::numeric_limits<float>::infinity();
}
static void FillRefs(Ctx& c) {
  for (size_t i = 0; i < c.n; i++) {
    const int idx = UpperBoundIndex(c, c.v[i]);
    c.ref[i] = idx;
    c.refslot[i] = idx < 0 ? c.dump : (idx << 2) + c.lab[i];
  }
}
static void AllocCtx(Ctx& c, const size_t n) {
  c.n = n;
  c.v = Alloc<float>(n + 64);
  c.lab = Alloc<int32_t>(n + 64);
  c.sel = Alloc<uint32_t>(n + 64);
  c.out = Alloc<int32_t>(n + 64);
  c.ref = Alloc<int32_t>(n + 64);
  c.refslot = Alloc<int32_t>(n + 64);
  c.tab = Alloc<uint32_t>(4 * c.stride);
  c.emu = Alloc<EmuSplit>(kBins + 1);
  for (size_t i = 0; i < n + 64; i++) c.sel[i] = static_cast<uint32_t>(i);
}
static void FreeCtx(Ctx& c) {
  free(c.v); free(c.lab); free(c.sel); free(c.out); free(c.ref);
  free(c.refslot); free(c.tab); free(c.emu);
}
// sticky = probability that a sample repeats the previous value (same bin).
static double MakeData(Ctx& c, const size_t n, const double sticky,
                       const uint64_t seed) {
  AllocCtx(c, n);
  std::mt19937_64 rng(seed);
  std::normal_distribution<float> nd(0.f, 1.f);
  std::uniform_real_distribution<double> ud(0., 1.);
  float mn = 0, mx = 0;
  for (size_t i = 0; i < n; i++) {
    c.v[i] = (i > 0 && ud(rng) < sticky) ? c.v[i - 1] : nd(rng);
    c.lab[i] = 1 + static_cast<int32_t>(rng() & 1);
    if (i == 0 || c.v[i] < mn) mn = c.v[i];
    if (i == 0 || c.v[i] > mx) mx = c.v[i];
  }
  c.na = 0.f;
  SetRange(c, mn, mx);
  FillRefs(c);
  size_t same = 0;
  for (size_t i = 1; i < n; i++) same += c.ref[i] == c.ref[i - 1];
  return static_cast<double>(same) / n;
}

// ---- exactness ------------------------------------------------------------------
static int CheckExactness() {
  std::mt19937_64 rng(7);
  const float ranges[][2] = {{-4.7f, 5.1f},     {0.f, 1.f},        {-1e-3f, 2e-3f},
                             {1000.f, 1001.f},  {-3e6f, 5e6f},     {0.1f, 0.1000123f},
                             {-17.25f, -17.f},  {1e-20f, 3e-20f},  {-64.f, 64.f},
                             {123456.f, 123457.f}};
  long bad_total = 0;
  for (const auto& rg : ranges) {
    Ctx c;
    std::vector<float> vals;
    c.num_bins = kBins;
    SetRange(c, rg[0], rg[1]);
    std::uniform_real_distribution<float> ud(rg[0], rg[1]);
    for (int i = 0; i < 200000; i++) vals.push_back(ud(rng));
    for (int j = 0; j < kBins; j++) {
      float lo = c.thr[j], hi = c.thr[j];
      vals.push_back(lo);
      for (int s = 0; s < 3; s++) {
        lo = std::nextafter(lo, -INFINITY);
        hi = std::nextafter(hi, INFINITY);
        vals.push_back(lo);
        vals.push_back(hi);
      }
    }
    for (float e : {rg[0], rg[1]}) {
      vals.push_back(e);
      vals.push_back(std::nextafter(e, -INFINITY));
      vals.push_back(std::nextafter(e, INFINITY));
    }
    while (vals.size() % 16) vals.push_back(rg[0]);
    const float mn = rg[0], mx = rg[1];
    AllocCtx(c, vals.size());
    for (size_t i = 0; i < vals.size(); i++) {
      c.v[i] = vals[i];
      c.lab[i] = 1 + (i & 1);
    }
    c.na = 0.5f * (mn + mx);
    SetRange(c, mn, mx);
    FillRefs(c);
    long stock_vs_ub = 0;
    for (size_t i = 0; i < c.n; i++) {
      stock_vs_ub += StockIndex(c.v[i], mn, mx, kBins) != c.ref[i];
    }
    printf("exact,range=[%g;%g],n=%zu,stock_vs_upper_bound=%ld", mn, mx, c.n,
           stock_vs_ub);
    for (const Kernel& k : kKernels) {
      if (k.kind != 'L' || k.out_kind == 0) continue;
      k.fn(c);
      // Mismatches vs upper_bound / vs stock / vs stock away from thr[0].
      // Known hole: at x ~ thr[0] the closed form can round below 0 and
      // return -1 before any correction (stock does the same).
      long bad_ub = 0, bad_stock = 0, bad_off_edge = 0;
      for (size_t i = 0; i < c.n; i++) {
        int idx = c.out[i];
        if (k.out_kind == 2) {
          if (idx != c.dump && (idx & 3) != c.lab[i]) bad_off_edge++;
          idx = idx == c.dump ? -1 : idx >> 2;
        }
        const int st = StockIndex(c.v[i], mn, mx, kBins);
        bad_ub += idx != c.ref[i];
        bad_stock += idx != st;
        float e0 = c.thr[0], e1 = c.thr[0];
        for (int s = 0; s < 4; s++) {
          e0 = std::nextafter(e0, -INFINITY);
          e1 = std::nextafter(e1, INFINITY);
        }
        const bool edge = c.v[i] >= e0 && c.v[i] <= e1;
        bad_off_edge += (idx != st) && !edge;
      }
      printf(",%s=%ld/%ld/%ld", k.name, bad_ub, bad_stock, bad_off_edge);
      if (k.exact) bad_total += bad_off_edge;
    }
    printf("\n");
    FreeCtx(c);
  }
  printf("exact_summary,mismatches_vs_stock_of_exact_kernels_away_from_thr0=%ld\n",
         bad_total);
  return bad_total == 0 ? 0 : 1;
}

// ---- counters -------------------------------------------------------------------
struct Counter {
  int fd_cyc = -1, fd_ins = -1;
  void Open() {
#if defined(__linux__)
    perf_event_attr pe;
    memset(&pe, 0, sizeof(pe));
    pe.type = PERF_TYPE_HARDWARE;
    pe.size = sizeof(pe);
    pe.config = PERF_COUNT_HW_CPU_CYCLES;
    pe.exclude_kernel = 1;
    pe.exclude_hv = 1;
    fd_cyc = static_cast<int>(syscall(SYS_perf_event_open, &pe, 0, -1, -1, 0));
    pe.config = PERF_COUNT_HW_INSTRUCTIONS;
    fd_ins = static_cast<int>(syscall(SYS_perf_event_open, &pe, 0, -1, -1, 0));
#endif
  }
  static uint64_t Rd(const int fd) {
    uint64_t v = 0;
#if defined(__linux__)
    if (fd >= 0 && read(fd, &v, sizeof(v)) != sizeof(v)) v = 0;
#endif
    return v;
  }
  uint64_t Cyc() const { return Rd(fd_cyc); }
  uint64_t Ins() const { return Rd(fd_ins); }
};
static double NowNs() {
  return std::chrono::duration<double, std::nano>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}
static void Pin(const int cpu) {
#if defined(__linux__)
  cpu_set_t set;
  CPU_ZERO(&set);
  CPU_SET(cpu, &set);
  pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
#else
  (void)cpu;
#endif
}

struct Res { double cyc, ns, ins; };
static double Median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

#if defined(__linux__)
static pthread_barrier_t g_barrier;
#endif
static void Sync(const bool mt) {
#if defined(__linux__)
  if (mt) pthread_barrier_wait(&g_barrier);
#else
  (void)mt;
#endif
}

static void Worker(const int tid, const bool mt, const size_t n,
                   const double sticky, std::vector<Res>* res, double* same) {
  Pin(tid);
  Ctx* cp = new Ctx();
  Ctx& c = *cp;
  *same = MakeData(c, n, sticky, 1000 + tid);
  Counter ctr;
  ctr.Open();
  const size_t reps = std::max<size_t>(3, (16u << 20) / n);
  const int trials = 5;
  res->resize(kNumKernels);
  for (int ki = 0; ki < kNumKernels; ki++) {
    const Kernel& k = kKernels[ki];
    Sync(mt);
    k.fn(c);  // warm
    std::vector<double> cyc, ns, ins;
    for (int t = 0; t < trials; t++) {
      const uint64_t c0 = ctr.Cyc(), i0 = ctr.Ins();
      const double t0 = NowNs();
      for (size_t r = 0; r < reps; r++) k.fn(c);
      const double t1 = NowNs();
      const uint64_t c1 = ctr.Cyc(), i1 = ctr.Ins();
      const double s = static_cast<double>(reps) * n;
      cyc.push_back((c1 - c0) / s);
      ns.push_back((t1 - t0) / s);
      ins.push_back((i1 - i0) / s);
    }
    (*res)[ki] = {Median(cyc), Median(ns), Median(ins)};
  }
  FreeCtx(c);
  delete cp;
}

int main(int argc, char** argv) {
  int threads = 1;
  double seconds = 1.5;
  std::string only, sizes = "4096,65536,1048576", dists = "0.37,0";
  bool check = false;
  for (int i = 1; i < argc; i++) {
    const std::string a = argv[i];
    auto next = [&]() { return std::string(i + 1 < argc ? argv[++i] : ""); };
    if (a == "--threads") threads = atoi(next().c_str());
    else if (a == "--only") only = next();
    else if (a == "--sizes") sizes = next();
    else if (a == "--sticky") dists = next();
    else if (a == "--seconds") seconds = atof(next().c_str());
    else if (a == "--check") check = true;
  }
  auto split = [](const std::string& s) {
    std::vector<double> o;
    size_t p = 0;
    while (p < s.size()) {
      const size_t q = s.find(',', p);
      o.push_back(atof(s.substr(p, q - p).c_str()));
      if (q == std::string::npos) break;
      p = q + 1;
    }
    return o;
  };
  if (check) return CheckExactness();
  if (!only.empty()) {  // one kernel in a loop, for perf stat
    Pin(2);
    Ctx* c = new Ctx();
    const size_t n = static_cast<size_t>(split(sizes)[0]);
    const double same = MakeData(*c, n, split(dists)[0], 1000);
    for (const Kernel& k : kKernels) {
      if (only != k.name) continue;
      const double t0 = NowNs();
      uint64_t calls = 0;
      while (NowNs() - t0 < seconds * 1e9) {
        for (int r = 0; r < 64; r++) k.fn(*c);
        calls += 64;
      }
      printf("only,%s,n=%zu,same_bin=%.3f,samples=%llu,ns_per_sample=%.4f\n",
             k.name, n, same, static_cast<unsigned long long>(calls * n),
             (NowNs() - t0) / (static_cast<double>(calls) * n));
      return 0;
    }
    fprintf(stderr, "unknown kernel %s\n", only.c_str());
    return 2;
  }
  printf("threads,sticky,same_bin,n,kernel,kind,cyc_per_sample,ns_per_sample,"
         "ins_per_sample,cyc_min_thread,cyc_max_thread\n");
  for (const double sticky : split(dists)) {
    for (const double nd : split(sizes)) {
      const size_t n = static_cast<size_t>(nd);
      std::vector<std::vector<Res>> res(threads);
      std::vector<double> same(threads);
#if defined(__linux__)
      if (threads > 1) pthread_barrier_init(&g_barrier, nullptr, threads);
#endif
      std::vector<std::thread> th;
      for (int t = 0; t < threads; t++) {
        th.emplace_back(Worker, t, threads > 1, n, sticky, &res[t], &same[t]);
      }
      for (auto& t : th) t.join();
#if defined(__linux__)
      if (threads > 1) pthread_barrier_destroy(&g_barrier);
#endif
      for (int ki = 0; ki < kNumKernels; ki++) {
        std::vector<double> cyc, ns, ins;
        for (int t = 0; t < threads; t++) {
          cyc.push_back(res[t][ki].cyc);
          ns.push_back(res[t][ki].ns);
          ins.push_back(res[t][ki].ins);
        }
        printf("%d,%.2f,%.3f,%zu,%s,%c,%.3f,%.4f,%.2f,%.3f,%.3f\n", threads,
               sticky, same[0], n, kKernels[ki].name, kKernels[ki].kind,
               Median(cyc), Median(ns), Median(ins),
               *std::min_element(cyc.begin(), cyc.end()),
               *std::max_element(cyc.begin(), cyc.end()));
      }
      fflush(stdout);
    }
  }
  return 0;
}
