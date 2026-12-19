#!/usr/bin/env python3
"""Adds BIN_UPMATH to training.cc already patched with the v4 lookup-only patch.
BIN_UPMATH: 16-lane equal-width kernel with UPSTREAM arithmetic (EqualWidthThresholdIndex: divide by width, edges
recomputed as min + range*(j+0.5)/N). No reciprocal, no stored-threshold check. Built WITHOUT -DEW_VARIANT so the scalar
tail is the stock function too. BIN_UPMATH_STRICT pins the float ops as written (no reciprocal, no contraction).
Measurement only, never commit. Usage (in the repo, after git apply v4): make_v5_upstream_math_patch.py <training.cc>"""
import sys
p = sys.argv[1]; s = open(p).read()

old_guard = ("#ifdef BIN_BLK\n// Measurement-only (2026-12-12 EW lower bound). Never commit.\n"
             "// Exact equal-width slots, 64 thresholds, 16 lanes, no gather")
assert s.count(old_guard) == 1
kernel = r'''#ifdef BIN_UPMATH
// Measurement-only (2026-12-16 upstream-arithmetic kernel). Never commit.
// Upstream equal-width math (EqualWidthThresholdIndex), 16 lanes: divide by
// width, edges recomputed from min/range/N. Same name as the table kernel.
#ifndef BIN_BLK_TABLES
#define BIN_BLK_TABLES 1
#endif
struct BlkEwTables {
  alignas(64) float lo[64];
  alignas(64) float hi[64];  // filled by the caller, unused here
};
static_assert(sizeof(UnsignedExampleIdx) == 4, "kernel assumes 32-bit rows");
__attribute__((noinline, target("avx512f,avx512dq")))
static size_t SimdEqualWidthSlots64(
    const float* attributes, const int32_t* labels,
    const UnsignedExampleIdx* sel, const size_t n, const float na_replacement,
    const HistogramBinner& b, const BlkEwTables& tb, const int32_t dump,
    int32_t* out) {
#ifdef BIN_UPMATH_STRICT
#pragma clang fp reassociate(off) reciprocal(off) contract(off)
#endif
  (void)tb;
  const float range = b.max_value - b.min_value;
  const float Nfs = static_cast<float>(b.num_bins);
  const float width = range / Nfs;
  const __m512 vmin = _mm512_set1_ps(b.min_value);
  const __m512 vrange = _mm512_set1_ps(range);
  const __m512 vN = _mm512_set1_ps(Nfs);
  const __m512 vwidth = _mm512_set1_ps(width);
  const __m512 vhalf = _mm512_set1_ps(0.5f);
  const __m512 v1half = _mm512_set1_ps(1.5f);
  const __m512 vna = _mm512_set1_ps(na_replacement);
  const __m512i vzero = _mm512_setzero_si512();
  const __m512i vlast = _mm512_set1_epi32(b.num_bins - 1);
  const __m512i vone = _mm512_set1_epi32(1);
  const __m512i vdump = _mm512_set1_epi32(dump);
  const __m512i viota =
      _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
  size_t i = 0;
  for (; i + 16 <= n; i += 16) {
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
    // Float arithmetic written with operators so the fp pragma applies to it.
    const __m512 t = (x - vmin) / vwidth - vhalf;
    __m512i idx = _mm512_cvt_roundps_epi32(
        t, _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC);
    const __mmask16 neg = _mm512_cmplt_epi32_mask(idx, vzero);
    idx = _mm512_max_epi32(_mm512_min_epi32(idx, vlast), vzero);
    const __m512 jf = _mm512_cvtepi32_ps(idx);
    const __m512 tj = vmin + (vrange * (jf + vhalf)) / vN;
    const __m512 tnext = vmin + (vrange * (jf + v1half)) / vN;
    const __mmask16 lo = _mm512_cmp_ps_mask(x, tj, _CMP_LT_OQ);
    const __mmask16 has_next =
        _mm512_cmple_epi32_mask(_mm512_add_epi32(idx, vone), vlast);
    const __mmask16 hi = static_cast<__mmask16>(
        has_next & _mm512_cmp_ps_mask(x, tnext, _CMP_GE_OQ) & ~lo);
    __m512i r = _mm512_mask_sub_epi32(idx, lo, idx, vone);
    r = _mm512_mask_add_epi32(r, hi, idx, vone);
#ifdef BIN_BLK_STRUCT
    __m512i s = r;  // plain bin index, dump = -1
    (void)lab;
#else
    __m512i s = _mm512_add_epi32(_mm512_slli_epi32(r, 2), lab);
#endif
    const __mmask16 bad = static_cast<__mmask16>(
        neg | _mm512_cmplt_epi32_mask(r, vzero));
    s = _mm512_mask_mov_epi32(s, bad, vdump);
    _mm512_storeu_si512(out + i, s);
  }
  return i;
}
#endif

#if defined(BIN_BLK) && !defined(BIN_UPMATH)
// Measurement-only (2026-12-12 EW lower bound). Never commit.
// Exact equal-width slots, 64 thresholds, 16 lanes, no gather'''
s = s.replace(old_guard, kernel)
open(p, "w").write(s)
print("v5 edits applied")
