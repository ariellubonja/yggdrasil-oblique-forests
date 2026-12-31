// Copy of histogram_ew_hwy.cc of vectorized_equal_width_highway.patch (the paper's Equal Width kernel), paths renamed only.

#include "benchmarks/src/microbenchmarks/bin_lookup/equal_width_hwy.h"

#include <cstddef>
#include <cstdint>

// clang-format off
#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "benchmarks/src/microbenchmarks/bin_lookup/equal_width_hwy.cc"  // NOLINT
#include "hwy/foreach_target.h"  // IWYU pragma: keep
// clang-format on

// Must come after foreach_target.h to avoid redefinition errors.
#include "hwy/highway.h"

HWY_BEFORE_NAMESPACE();
namespace yggdrasil_decision_forests::model::decision_tree {
namespace HWY_NAMESPACE {

namespace hn = hwy::HWY_NAMESPACE;

// Same formulas and operation order as EqualWidthThresholdIndex, N lanes.
template <bool kSlot>
HWY_INLINE size_t EqualWidthImpl(const float* HWY_RESTRICT attributes,
                                 const int32_t* HWY_RESTRICT labels,
                                 const uint32_t* HWY_RESTRICT sel,
                                 const size_t n, const float na_replacement,
                                 const float min_value, const float max_value,
                                 const int num_bins, const int32_t dump,
                                 int32_t* HWY_RESTRICT out) {
  const float range = max_value - min_value;
  // The scalar function returns -1 for these: leave them to the scalar tail.
  if (num_bins <= 0 || !(range > 0.0f)) return 0;

  const hn::ScalableTag<float> df;
  const hn::RebindToSigned<decltype(df)> di;
  const hn::RebindToUnsigned<decltype(df)> du;
  const size_t N = hn::Lanes(df);
  const float num_bins_f = static_cast<float>(num_bins);
  const auto vmin = hn::Set(df, min_value);
  const auto vrange = hn::Set(df, range);
  const auto vnum = hn::Set(df, num_bins_f);
  const auto vwidth = hn::Set(df, range / num_bins_f);
  const auto vhalf = hn::Set(df, 0.5f);
  const auto v1half = hn::Set(df, 1.5f);
  const auto vna = hn::Set(df, na_replacement);
  const auto vzero = hn::Zero(di);
  const auto vone = hn::Set(di, 1);
  const auto vlast = hn::Set(di, num_bins - 1);
  const auto vdump = hn::Set(di, dump);
  const auto viota = hn::Iota(du, 0);

  size_t i = 0;
  for (; i + N <= n; i += N) {
    // Consecutive rows (always so on the oblique path): plain loads.
    const auto vsel = hn::LoadU(du, sel + i);
    const uint32_t first = sel[i];
    const bool contiguous =
        hn::AllTrue(du, hn::Eq(vsel, hn::Add(hn::Set(du, first), viota)));
    auto x = contiguous
                 ? hn::LoadU(df, attributes + first)
                 : hn::GatherIndex(df, attributes, hn::BitCast(di, vsel));
    x = hn::IfThenElse(hn::IsNaN(x), vna, x);

    // idx = floor((x - min) / width - 0.5), -1 if negative, clamped above.
    const auto t = hn::Sub(hn::Div(hn::Sub(x, vmin), vwidth), vhalf);
    auto idx = hn::ConvertTo(di, hn::Floor(t));
    const auto neg = hn::Lt(idx, vzero);
    idx = hn::Max(hn::Min(idx, vlast), vzero);

    // One-step edge correction against the recomputed thresholds.
    const auto jf = hn::ConvertTo(df, idx);
    const auto tj =
        hn::Add(vmin, hn::Div(hn::Mul(vrange, hn::Add(jf, vhalf)), vnum));
    const auto tnext =
        hn::Add(vmin, hn::Div(hn::Mul(vrange, hn::Add(jf, v1half)), vnum));
    const auto lo = hn::RebindMask(di, hn::Lt(x, tj));
    const auto has_next = hn::Le(hn::Add(idx, vone), vlast);
    const auto hi = hn::AndNot(
        lo, hn::And(has_next, hn::RebindMask(di, hn::Ge(x, tnext))));
    auto r = hn::Sub(idx, hn::IfThenElseZero(lo, vone));
    r = hn::Add(r, hn::IfThenElseZero(hi, vone));
    const auto bad = hn::Or(neg, hn::Lt(r, vzero));

    auto s = r;
    if (kSlot) {
      const auto lab = contiguous
                           ? hn::LoadU(di, labels + first)
                           : hn::GatherIndex(di, labels, hn::BitCast(di, vsel));
      s = hn::Add(hn::ShiftLeft<2>(r), lab);
    }
    hn::StoreU(hn::IfThenElse(bad, vdump, s), di, out + i);
  }
  return i;
}

size_t EqualWidthBinIndex(const float* attributes, const uint32_t* sel,
                          size_t n, float na_replacement, float min_value,
                          float max_value, int num_bins, int32_t* out) {
  return EqualWidthImpl<false>(attributes, nullptr, sel, n, na_replacement,
                               min_value, max_value, num_bins, -1, out);
}

size_t EqualWidthBinSlot(const float* attributes, const int32_t* labels,
                         const uint32_t* sel, size_t n, float na_replacement,
                         float min_value, float max_value, int num_bins,
                         int32_t dump, int32_t* out) {
  return EqualWidthImpl<true>(attributes, labels, sel, n, na_replacement,
                              min_value, max_value, num_bins, dump, out);
}

const char* EqualWidthTargetName() { return hwy::TargetName(HWY_TARGET); }

}  // namespace HWY_NAMESPACE
}  // namespace yggdrasil_decision_forests::model::decision_tree
HWY_AFTER_NAMESPACE();

#if HWY_ONCE
namespace yggdrasil_decision_forests::model::decision_tree {

HWY_EXPORT(EqualWidthBinIndex);
HWY_EXPORT(EqualWidthBinSlot);
HWY_EXPORT(EqualWidthTargetName);

size_t EqualWidthBinIndexHwy(const float* attributes, const uint32_t* sel,
                             size_t n, float na_replacement, float min_value,
                             float max_value, int num_bins, int32_t* out) {
  return HWY_DYNAMIC_DISPATCH(EqualWidthBinIndex)(
      attributes, sel, n, na_replacement, min_value, max_value, num_bins, out);
}

size_t EqualWidthBinSlotHwy(const float* attributes, const int32_t* labels,
                            const uint32_t* sel, size_t n, float na_replacement,
                            float min_value, float max_value, int num_bins,
                            int32_t dump, int32_t* out) {
  return HWY_DYNAMIC_DISPATCH(EqualWidthBinSlot)(
      attributes, labels, sel, n, na_replacement, min_value, max_value,
      num_bins, dump, out);
}

const char* EqualWidthHwyTargetName() {
  return HWY_DYNAMIC_DISPATCH(EqualWidthTargetName)();
}

}  // namespace yggdrasil_decision_forests::model::decision_tree
#endif  // HWY_ONCE
