#include <cmath>
#include <cstdio>
#include <cstdint>
#include <random>
#include <vector>
#include "yggdrasil_decision_forests/learner/decision_tree/histogram_ew_hwy.h"
using namespace yggdrasil_decision_forests::model::decision_tree;
// Copy of EqualWidthThresholdIndex (training.cc).
static inline int Ref(const float attribute, const float min_value, const float max_value, const int num_splits) {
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
  if (attribute < Tj) { --idx; return (idx >= 0) ? idx : -1; }
  if (idx + 1 < num_splits) {
    const float Tnext = min_value + (range * (jf + 1.5f)) / Nf;
    if (attribute >= Tnext) ++idx;
  }
  return idx;
}
int main() {
  printf("target=%s\n", EqualWidthHwyTargetName());
  std::mt19937 rng(1); long bad = 0, tot = 0;
  long bad_nb[3] = {0, 0, 0}, tot_nb[3] = {0, 0, 0};
  const float ranges[][2] = {{-4.7f, 5.1f}, {0, 1}, {-0.001f, 0.002f}, {1000, 1001}, {-3e6f, 5e6f}, {0.1f, 0.100012f}, {1e-20f, 3e-20f}, {-64, 64}, {2, 2}};
  for (auto& rg : ranges) for (int nb : {64, 256, 7}) for (int scattered : {0, 1}) {
    const float mn = rg[0], mx = rg[1]; const size_t n = 100003;
    std::vector<float> a(2 * n); std::vector<int32_t> lab(2 * n); std::vector<uint32_t> sel(n);
    std::uniform_real_distribution<float> u(mn, mx); std::uniform_int_distribution<int> ul(1, 2), uk(0, nb - 1), ud(-3, 3);
    for (size_t i = 0; i < 2 * n; i++) {
      float v = u(rng);
      if (i % 3 == 0) { v = mn + (mx - mn) * (uk(rng) + 0.5f) / nb; for (int k = ud(rng); k > 0; k--) v = std::nextafter(v, mx); for (int k = ud(rng); k > 0; k--) v = std::nextafter(v, mn); }
      if (i % 1001 == 0) v = NAN; if (i % 997 == 0) v = mn; if (i % 991 == 0) v = mx;
      a[i] = v; lab[i] = ul(rng);
    }
    for (size_t i = 0; i < n; i++) sel[i] = scattered ? 2 * i : i;
    const float na = (mn + mx) / 2; const int32_t dump = nb * 4;
    std::vector<int32_t> o1(n + 64, 12345), o2(n + 64, 12345);
    const size_t d1 = EqualWidthBinIndexHwy(a.data(), sel.data(), n, na, mn, mx, nb, o1.data());
    const size_t d2 = EqualWidthBinSlotHwy(a.data(), lab.data(), sel.data(), n, na, mn, mx, nb, dump, o2.data());
    if (d1 != d2 || d1 > n || (mx > mn && n - d1 >= 64)) { printf("done mismatch %zu %zu\n", d1, d2); bad++; }
    for (size_t i = 0; i < d1; i++) {
      float v = a[sel[i]]; if (std::isnan(v)) v = na;
      const int r = Ref(v, mn, mx, nb); tot++;
      const int k = nb == 64 ? 0 : nb == 256 ? 1 : 2; tot_nb[k]++; bad_nb[k] += o1[i] != r;
      if (o1[i] != r) { if (bad < 5) printf("idx mismatch range[%g,%g] nb=%d i=%zu v=%.9g got %d ref %d\n", mn, mx, nb, i, v, o1[i], r); bad++; }
      const int s = r < 0 ? dump : r * 4 + lab[sel[i]];
      if (o2[i] != s) { if (bad < 5) printf("slot mismatch\n"); bad++; }
    }
  }
  printf("bins64 %ld/%ld bins256 %ld/%ld bins7 %ld/%ld\n", bad_nb[0], tot_nb[0], bad_nb[1], tot_nb[1], bad_nb[2], tot_nb[2]);
  printf("checked=%ld mismatches=%ld\n", tot, bad);
  return bad != 0;
}
