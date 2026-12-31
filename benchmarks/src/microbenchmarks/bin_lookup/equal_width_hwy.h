// Copy of histogram_ew_hwy.h of vectorized_equal_width_highway.patch, paths renamed only. Equal-width bin lookup with Highway,
// one kernel per CPU target, chosen at run time. Upstream arithmetic
// (EqualWidthThresholdIndex): divide by width, edges recomputed from min/range/N.

#ifndef BENCHMARKS_SRC_MICROBENCHMARKS_BIN_LOOKUP_EQUAL_WIDTH_HWY_H_
#define BENCHMARKS_SRC_MICROBENCHMARKS_BIN_LOOKUP_EQUAL_WIDTH_HWY_H_

#include <cstddef>
#include <cstdint>

namespace yggdrasil_decision_forests::model::decision_tree {

// out[i] = bin of attributes[sel[i]] (-1 = below the first threshold).
// Returns the number of samples done, a multiple of the vector lane count.
size_t EqualWidthBinIndexHwy(const float* attributes, const uint32_t* sel,
                             size_t n, float na_replacement, float min_value,
                             float max_value, int num_bins, int32_t* out);

// out[i] = bin * 4 + labels[sel[i]], or `dump` below the first threshold.
size_t EqualWidthBinSlotHwy(const float* attributes, const int32_t* labels,
                            const uint32_t* sel, size_t n, float na_replacement,
                            float min_value, float max_value, int num_bins,
                            int32_t dump, int32_t* out);

// Name of the Highway target the dispatcher picked (e.g. "AVX3_SPR").
const char* EqualWidthHwyTargetName();

}  // namespace yggdrasil_decision_forests::model::decision_tree

#endif  // BENCHMARKS_SRC_MICROBENCHMARKS_BIN_LOOKUP_EQUAL_WIDTH_HWY_H_
