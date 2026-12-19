
#include <immintrin.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>
typedef uint32_t UnsignedExampleIdx;
template <typename T> struct Span { const T* p; size_t n; const T* data() const { return p; } size_t size() const { return n; } const T* begin() const { return p; } const T* end() const { return p + n; } };
bool Simd(const Span<UnsignedExampleIdx> selected_examples, const Span<float> attributes, float* min_value, float* max_value) {
  // Measurement-only (2026-12-12 EW lower bound). Never commit.
  // 16-lane min/max over the non-NaN values: same result as the scalar loop.
  const size_t n = selected_examples.size();
  const UnsignedExampleIdx* const sel = selected_examples.data();
  const float* const a = attributes.data();
  const __m512i viota =
      _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
  __m512 vmin = _mm512_set1_ps(std::numeric_limits<float>::infinity());
  __m512 vmax = _mm512_set1_ps(-std::numeric_limits<float>::infinity());
  __mmask16 any = 0;
  size_t i = 0;
  for (; i + 16 <= n; i += 16) {
    const __m512i vsel = _mm512_loadu_si512(sel + i);
    const UnsignedExampleIdx row0 = sel[i];
    const __mmask16 scattered = _mm512_cmpneq_epi32_mask(
        vsel, _mm512_add_epi32(_mm512_set1_epi32(static_cast<int>(row0)), viota));
    const __m512 x = __builtin_expect(scattered == 0, 1)
                         ? _mm512_loadu_ps(a + row0)
                         : _mm512_i32gather_ps(vsel, a, 4);
    const __mmask16 ord = _mm512_cmp_ps_mask(x, x, _CMP_ORD_Q);
    vmin = _mm512_mask_min_ps(vmin, ord, vmin, x);
    vmax = _mm512_mask_max_ps(vmax, ord, vmax, x);
    any = static_cast<__mmask16>(any | ord);
  }
  bool found = any != 0;
  float mn = found ? _mm512_reduce_min_ps(vmin) : 0.f;
  float mx = found ? _mm512_reduce_max_ps(vmax) : 0.f;
  for (; i < n; i++) {
    const float v = a[sel[i]];
    if (std::isnan(v)) continue;
    if (!found) {
      mn = mx = v;
      found = true;
    } else {
      if (v > mx) mx = v;
      if (v < mn) mn = v;
    }
  }
  *min_value = mn;
  *max_value = mx;
  return found;
}
bool Scalar(const Span<UnsignedExampleIdx> selected_examples, const Span<float> attributes_s, float* min_value, float* max_value) {
  const float* attributes = attributes_s.data();
  float local_min_value = 0; float local_max_value = 0; bool first = true;
  for (const auto example_idx : selected_examples) {
    const float attribute = attributes[example_idx];
    if (first && !std::isnan(attribute)) { local_max_value = local_min_value = attribute; first = false; }
    else if (attribute > local_max_value) { local_max_value = attribute; }
    else if (attribute < local_min_value) { local_min_value = attribute; }
  }
  *min_value = local_min_value; *max_value = local_max_value; return !first;
}
int main() {
  uint64_t st = 88172645463325252ull; auto rnd = [&]() { st ^= st << 13; st ^= st >> 7; st ^= st << 17; return st; };
  long bad = 0, cases = 0;
  for (int rep = 0; rep < 20000; rep++) {
    const size_t n = 1 + rnd() % 300; std::vector<float> v(n);
    const int mode = rnd() % 4;
    for (auto& x : v) x = mode == 0 ? (float)(rnd() % 7) - 3.f : (float)((double)(rnd() % 2000001) / 1e6 - 1.0) * (mode == 2 ? 1e-30f : 1e3f);
    std::vector<uint32_t> sel;
    if (rnd() & 1) { for (size_t i = 0; i < n; i++) sel.push_back(i); }
    else { for (size_t i = 0; i < n; i++) { if (rnd() % 3) sel.push_back(i); if (rnd() % 5 == 0) sel.push_back(i); } }
    float a0, a1, b0, b1;
    const bool ra = Simd({sel.data(), sel.size()}, {v.data(), n}, &a0, &a1), rb = Scalar({sel.data(), sel.size()}, {v.data(), n}, &b0, &b1);
    cases++;
    // compare by value (+0 == -0): the sign of a zero bound does not reach the thresholds
    if (ra != rb || (ra && (a0 != b0 || a1 != b1))) bad++;
  }
  printf("minmax_selftest cases=%ld mismatches=%ld\n", cases, bad); return bad != 0;
}
