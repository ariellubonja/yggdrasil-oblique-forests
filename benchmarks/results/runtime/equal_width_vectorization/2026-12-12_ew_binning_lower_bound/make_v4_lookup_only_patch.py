#!/usr/bin/env python3
"""Adds BIN_BLK_STRUCT to training.cc already patched with bin_loop_variants_v3_measurement_only.patch.
BIN_BLK_STRUCT: blocked two-pass Assign with the STOCK struct update for Random and EW alike, so only the lookup differs
(Random = AVX2 search per sample, EW 64 bins = 16-lane exact kernel). Measurement only, never commit.
Usage (in the repo, after git apply v3): make_v4_lookup_only_patch.py yggdrasil_decision_forests/learner/decision_tree/training.cc"""
import sys
p = sys.argv[1]; s = open(p).read()

old_slot = "    __m512i s = _mm512_add_epi32(_mm512_slli_epi32(r, 2), lab);\n"
new_slot = ("#ifdef BIN_BLK_STRUCT\n"
            "    __m512i s = r;  // plain bin index, dump = -1\n"
            "    (void)lab;\n"
            "#else\n" + old_slot + "#endif\n")
assert s.count(old_slot) == 1; s = s.replace(old_slot, new_slot)

old_head = "#if defined(BIN_BLK)\n  // Measurement-only (2026-12-12 EW lower bound). Never commit.\n  // Blocked two-pass Assign"
assert s.count(old_head) == 1
block = r'''#if defined(BIN_BLK) && defined(BIN_BLK_STRUCT)
  // Measurement-only (2026-12-16 lookup-only comparison). Never commit.
  // Blocked two-pass Assign with the stock struct update: only the lookup
  // differs between Random (AVX2 per sample) and EW (16-lane exact).
  {
    CHRONO_SCOPE_EP(
        ::yggdrasil_decision_forests::chrono_prof::kAssignSamplesToHistogram);
    const size_t n = selected_examples.size();
    const size_t nb = candidate_splits.size();
    const size_t blk = (BIN_BLK > 0) ? static_cast<size_t>(BIN_BLK) : n;
    const size_t cap = std::min(blk, n) + 16;
    static thread_local std::vector<int32_t> idx_buf;
    if (idx_buf.size() < cap) idx_buf.resize(cap);
    int32_t* const bin = idx_buf.data();
    const bool simd = binner.use_equal_width && nb == 64;
    BlkEwTables tb;
    if (simd) {
      for (size_t j = 0; j < 64; j++) tb.lo[j] = binner.scalar_thr[j];
      for (size_t j = 0; j + 1 < 64; j++) tb.hi[j] = binner.scalar_thr[j + 1];
      tb.hi[63] = std::numeric_limits<float>::infinity();
    }
    for (size_t b0 = 0; b0 < n; b0 += blk) {
      const size_t m = std::min(blk, n - b0);
      {
#if BIN_BLK == 0
        CHRONO_SCOPE_EP(
            ::yggdrasil_decision_forests::chrono_prof::kSortFeatures);
#endif
        size_t j = 0;
        if (simd) {
          j = SimdEqualWidthSlots64(attributes.data(), labels.data(),
                                    selected_examples.data() + b0, m,
                                    na_replacement, binner, tb, -1, bin);
        }
        for (; j < m; j++) {
          float attribute = attributes[selected_examples[b0 + j]];
          if (std::isnan(attribute)) {
            attribute = na_replacement;
          }
          bin[j] = binner.Index(attribute);
        }
      }
      {
#if BIN_BLK == 0
        CHRONO_SCOPE_EP(
            ::yggdrasil_decision_forests::chrono_prof::kSortScanSplits);
#endif
        for (size_t j = 0; j < m; j++) {
          const int idx = bin[j];
          if (idx < 0) {
            continue;
          }
          const auto example_idx = selected_examples[b0 + j];
          const int32_t label = labels[example_idx];
          const float weight = weights.empty() ? 1.f : weights[example_idx];
          auto& it_split = candidate_splits[idx];
          it_split.num_positive_examples_without_weights++;
          it_split.pos_label_distribution.Add(label, weight);
        }
      }
    }
  }
#elif defined(BIN_BLK)
  // Measurement-only (2026-12-12 EW lower bound). Never commit.
  // Blocked two-pass Assign'''
s = s.replace(old_head, block)
open(p, "w").write(s)
print("v4 edits applied")
