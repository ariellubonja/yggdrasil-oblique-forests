#!/usr/bin/env python3
"""Adds BIN_HWY to training.cc already patched with the v5 upstream-math patch, and histogram_ew_hwy.{h,cc} to the
`training` BUILD target. BIN_HWY: the 16-lane kernel name forwards to the Highway kernel (dynamic dispatch, upstream
equal-width arithmetic). Built WITHOUT -DEW_VARIANT so the scalar tail is the stock function.
Measurement only, never commit. Usage (in the repo, after git apply v5): make_v6_highway_patch.py <training.cc> <BUILD>"""
import sys
p, bd = sys.argv[1], sys.argv[2]
s = open(p).read()

inc = '#include "yggdrasil_decision_forests/learner/decision_tree/training.h"\n'
assert s.count(inc) == 1
s = s.replace(inc, inc + '#ifdef BIN_HWY\n#include <cstdio>\n'
              '#include "yggdrasil_decision_forests/learner/decision_tree/histogram_ew_hwy.h"\n#endif\n')

up = "#ifdef BIN_UPMATH\n// Measurement-only (2026-12-16 upstream-arithmetic kernel). Never commit.\n"
assert s.count(up) == 1
hwy = r'''#ifdef BIN_HWY
// Measurement-only (2026-12-18 Highway kernel). Never commit.
// Same name as the intrinsics kernels: forwards to the Highway kernel in
// histogram_ew_hwy.cc (upstream equal-width arithmetic, dynamic dispatch).
#ifndef BIN_BLK_TABLES
#define BIN_BLK_TABLES 1
#endif
struct BlkEwTables {
  alignas(64) float lo[64];
  alignas(64) float hi[64];  // filled by the caller, unused here
};
static inline size_t SimdEqualWidthSlots64(
    const float* attributes, const int32_t* labels,
    const UnsignedExampleIdx* sel, const size_t n, const float na_replacement,
    const HistogramBinner& b, const BlkEwTables& tb, const int32_t dump,
    int32_t* out) {
  (void)tb;
  static const bool printed =
      (fprintf(stderr, "EW_HWY target=%s\n", EqualWidthHwyTargetName()), true);
  (void)printed;
#ifdef BIN_BLK_STRUCT
  (void)labels;
  (void)dump;
  return EqualWidthBinIndexHwy(attributes, sel, n, na_replacement, b.min_value,
                               b.max_value, b.num_bins, out);
#else
  return EqualWidthBinSlotHwy(attributes, labels, sel, n, na_replacement,
                              b.min_value, b.max_value, b.num_bins, dump, out);
#endif
}
#endif

#if defined(BIN_UPMATH) && !defined(BIN_HWY)
// Measurement-only (2026-12-16 upstream-arithmetic kernel). Never commit.
'''
s = s.replace(up, hwy)

old = "#if defined(BIN_BLK) && !defined(BIN_UPMATH)\n"
assert s.count(old) == 1
s = s.replace(old, "#if defined(BIN_BLK) && !defined(BIN_UPMATH) && !defined(BIN_HWY)\n")
open(p, "w").write(s)

b = open(bd).read()
src, hdr = '        "training.cc",\n', '        "training.h",\n'
assert b.count(src) == 1 and b.count(hdr) == 1
b = b.replace(src, '        "histogram_ew_hwy.cc",\n' + src).replace(hdr, '        "histogram_ew_hwy.h",\n' + hdr)
open(bd, "w").write(b)
print("v6 edits applied")
