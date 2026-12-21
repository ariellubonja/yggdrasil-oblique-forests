// Local ApplyProjection kernels. This TU is built with a precise fp model (BUILD copts), so each
// projected value is summed exactly in the Assoc order chosen at run time by the probe.
#include "benchmarks/src/microbenchmarks/apply_projection_loop_fusion/fused_kernels.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>

#include "hwy/contrib/sort/vqsort.h"

namespace lf {

namespace {

// One projected value in order (O, Z). get(t) returns the value of term t.
template <Order O, Zero Z, class Get>
inline float Chain(const int nnz, const float* __restrict w, Get get) {
  if constexpr (O == Order::kFwd) {
    if constexpr (Z == Zero::kKeep) {
      float v = 0.0f;
      for (int t = 0; t < nnz; ++t) v += get(t) * w[t];
      return v;
    } else {
      float v = get(0) * w[0];
      for (int t = 1; t < nnz; ++t) v += get(t) * w[t];
      return v;
    }
  } else {
    const int nb = nnz & ~3;
    int t = 0;
    int r = nnz - 1;
    float v;
    if constexpr (Z == Zero::kKeep) {
      v = 0.0f;
    } else if (nb > 0) {
      v = get(0) * w[0];
      t = 1;
    } else {
      v = get(r) * w[r];
      --r;
    }
    for (; t < nb; ++t) v += get(t) * w[t];
    for (; r >= nb; --r) v += get(r) * w[r];
    return v;
  }
}

// S-copy: the library loop (column pointer looked up per item), outputs to `out`.
template <Order O, Zero Z>
void StockLoop(const float* const* cols, const uint32_t* sel, size_t n, const int32_t* attr,
               const float* w, int nnz, float* out) {
  for (size_t i = 0; i < n; ++i) {
    const uint32_t r = sel[i];
    out[i] = Chain<O, Z>(nnz, w, [&](int t) { return cols[attr[t]][r]; });
  }
}

// C-4row: 4 rows per iteration, 4 independent accumulators, same per-row order.
template <Order O, Zero Z>
void Stock4RowLoop(const float* const* cols, const uint32_t* sel, size_t n, const int32_t* attr,
                   const float* w, int nnz, float* out) {
  size_t i = 0;
  for (; i + 4 <= n; i += 4) {
    const uint32_t r0 = sel[i], r1 = sel[i + 1], r2 = sel[i + 2], r3 = sel[i + 3];
    const float v0 = Chain<O, Z>(nnz, w, [&](int t) { return cols[attr[t]][r0]; });
    const float v1 = Chain<O, Z>(nnz, w, [&](int t) { return cols[attr[t]][r1]; });
    const float v2 = Chain<O, Z>(nnz, w, [&](int t) { return cols[attr[t]][r2]; });
    const float v3 = Chain<O, Z>(nnz, w, [&](int t) { return cols[attr[t]][r3]; });
    out[i] = v0;
    out[i + 1] = v1;
    out[i + 2] = v2;
    out[i + 3] = v3;
  }
  for (; i < n; ++i) {
    const uint32_t r = sel[i];
    out[i] = Chain<O, Z>(nnz, w, [&](int t) { return cols[attr[t]][r]; });
  }
}

// C-spec: column pointers hoisted, chain length a compile-time constant for nnz <= 3.
template <Order O, Zero Z, int K>
void SpecFixed(const float* const* cols, const uint32_t* sel, size_t n, const int32_t* attr,
               const float* w, float* out) {
  const float* c[K];
  float wk[K];
  for (int t = 0; t < K; ++t) {
    c[t] = cols[attr[t]];
    wk[t] = w[t];
  }
  for (size_t i = 0; i < n; ++i) {
    const uint32_t r = sel[i];
    out[i] = Chain<O, Z>(K, wk, [&](int t) { return c[t][r]; });
  }
}

template <Order O, Zero Z>
void SpecLoop(const float* const* cols, const uint32_t* sel, size_t n, const int32_t* attr,
              const float* w, int nnz, float* out) {
  switch (nnz) {
    case 1: return SpecFixed<O, Z, 1>(cols, sel, n, attr, w, out);
    case 2: return SpecFixed<O, Z, 2>(cols, sel, n, attr, w, out);
    case 3: return SpecFixed<O, Z, 3>(cols, sel, n, attr, w, out);
    default: break;
  }
  constexpr int kMax = 64;
  if (nnz > kMax) return StockLoop<O, Z>(cols, sel, n, attr, w, nnz, out);
  const float* c[kMax];
  for (int t = 0; t < nnz; ++t) c[t] = cols[attr[t]];
  for (size_t i = 0; i < n; ++i) {
    const uint32_t r = sel[i];
    out[i] = Chain<O, Z>(nnz, w, [&](int t) { return c[t][r]; });
  }
}

// F-anchor: one group sharing its first (lowest) attribute. The anchor is loaded once per row and
// used at term 0 of every member's chain, wherever that term falls in the summation order.
template <Order O, Zero Z>
void AnchorLoop(const float* const* cols, const uint32_t* sel, size_t n, const ProjSet& ps,
                const int32_t* members, int g, float* const* outs) {
  const float* ca = cols[ps.attr[ps.off[members[0]]]];
  for (size_t i = 0; i < n; ++i) {
    const uint32_t r = sel[i];
    const float x0 = ca[r];
    for (int k = 0; k < g; ++k) {
      const int p = members[k];
      const int32_t* attr = ps.attr.data() + ps.off[p];
      const float* w = ps.w.data() + ps.off[p];
      outs[k][i] = Chain<O, Z>(ps.nnz(p), w,
                               [&](int t) { return t == 0 ? x0 : cols[attr[t]][r]; });
    }
  }
}

// F-batch: per row, each distinct column of the batch loaded once into xs, then every member
// reads its terms from xs through its slot map.
template <Order O, Zero Z>
void BatchLoop(const float* const* cols, const uint32_t* sel, size_t n, const ProjSet& ps,
               const int32_t* members, int g, const int32_t* uni, int u, const int32_t* slot,
               float* xs, float* const* outs) {
  for (size_t i = 0; i < n; ++i) {
    const uint32_t r = sel[i];
    for (int s = 0; s < u; ++s) xs[s] = cols[uni[s]][r];
    const int32_t* sl = slot;
    for (int k = 0; k < g; ++k) {
      const int p = members[k];
      const int nz = ps.nnz(p);
      const float* w = ps.w.data() + ps.off[p];
      outs[k][i] = Chain<O, Z>(nz, w, [&](int t) { return xs[sl[t]]; });
      sl += nz;
    }
  }
}

// T-tile: all P projections over a tile of R rows before the next tile, outputs to a P x n slab.
template <Order O, Zero Z>
void TileLoop(const float* const* cols, const uint32_t* sel, size_t n, const ProjSet& ps,
              size_t R, float* slab) {
  for (size_t i0 = 0; i0 < n; i0 += R) {
    const size_t i1 = std::min(n, i0 + R);
    for (int p = 0; p < ps.P; ++p) {
      const int32_t* attr = ps.attr.data() + ps.off[p];
      const float* w = ps.w.data() + ps.off[p];
      const int nz = ps.nnz(p);
      float* out = slab + static_cast<size_t>(p) * n;
      for (size_t i = i0; i < i1; ++i) {
        const uint32_t r = sel[i];
        out[i] = Chain<O, Z>(nz, w, [&](int t) { return cols[attr[t]][r]; });
      }
    }
  }
}

// Distinct columns of members[0..g) into s->uni, term slots into s->slot. Returns the count.
int BuildUnion(const ProjSet& ps, const int32_t* members, int g, Scratch* s) {
  const int id = ++s->stamp_id;
  int u = 0, k_out = 0;
  for (int k = 0; k < g; ++k) {
    const int p = members[k];
    for (int j = ps.off[p]; j < ps.off[p + 1]; ++j) {
      const int a = ps.attr[j];
      if (s->stamp[a] != id) {
        s->stamp[a] = id;
        s->slot_of[a] = u;
        s->uni[u++] = a;
      }
      s->slot[k_out++] = s->slot_of[a];
    }
  }
  return u;
}

template <Order O, Zero Z>
ArmRunInfo RunArmT(const ArmSpec& arm, const float* const* cols, const uint32_t* sel, size_t n,
                   const ProjSet& ps, double bytes_per_row, size_t l2_bytes, Scratch* s,
                   Sink sink, void* ctx) {
  ArmRunInfo info;
  const int P = ps.P;
  auto emit = [&](int p, const float* out) {
    if (sink != nullptr) sink(ctx, p, out, n);
  };
  auto scopy = [&](int p) {
    s->values.resize(n);  // as Evaluate's values->resize(n)
    StockLoop<O, Z>(cols, sel, n, ps.attr.data() + ps.off[p], ps.w.data() + ps.off[p], ps.nnz(p),
                    s->values.data());
    ++info.units;
    emit(p, s->values.data());
  };
  auto fallback = [&] {
    info.fallback = 1;
    for (int p = 0; p < P; ++p) scopy(p);
    return info;
  };
  switch (arm.kind) {
    case ArmKind::kSCopy: {
      for (int p = 0; p < P; ++p) scopy(p);
      return info;
    }
    case ArmKind::kSSorted: {
      AnchorSortedOrder(ps, &s->keys, &s->order);
      for (int k = 0; k < P; ++k) scopy(s->order[k]);
      return info;
    }
    case ArmKind::kC4Row:
    case ArmKind::kCSpec: {
      for (int p = 0; p < P; ++p) {
        s->values.resize(n);
        const int32_t* a = ps.attr.data() + ps.off[p];
        const float* w = ps.w.data() + ps.off[p];
        if (arm.kind == ArmKind::kC4Row) {
          Stock4RowLoop<O, Z>(cols, sel, n, a, w, ps.nnz(p), s->values.data());
        } else {
          SpecLoop<O, Z>(cols, sel, n, a, w, ps.nnz(p), s->values.data());
        }
        ++info.units;
        emit(p, s->values.data());
      }
      return info;
    }
    case ArmKind::kFAnchor: {
      const int kGMax = std::min(16, P);  // a group never exceeds P members
      if (static_cast<size_t>(kGMax) * n > s->arena_floats) return fallback();
      AnchorSortedOrder(ps, &s->keys, &s->order);
      for (int k = 0; k < kGMax; ++k) s->outs[k] = s->arena + static_cast<size_t>(k) * n;
      int k0 = 0;
      while (k0 < P) {
        const int anchor = ps.attr[ps.off[s->order[k0]]];
        int k1 = k0 + 1;
        while (k1 < P && k1 - k0 < kGMax && ps.attr[ps.off[s->order[k1]]] == anchor) ++k1;
        const int g = k1 - k0;
        AnchorLoop<O, Z>(cols, sel, n, ps, s->order.data() + k0, g, s->outs.data());
        ++info.units;
        for (int k = 0; k < g; ++k) emit(s->order[k0 + k], s->outs[k]);
        k0 = k1;
      }
      return info;
    }
    case ArmKind::kFBatch:
    case ArmKind::kFOrderedBatch: {
      const int B = arm.param < 0 ? P : std::min(arm.param, P);
      if (static_cast<size_t>(B) * n > s->arena_floats) return fallback();
      if (arm.kind == ArmKind::kFBatch) {
        AnchorSortedOrder(ps, &s->keys, &s->order);
      } else {
        s->order.resize(P);
        for (int p = 0; p < P; ++p) s->order[p] = p;
      }
      for (int k = 0; k < B; ++k) s->outs[k] = s->arena + static_cast<size_t>(k) * n;
      for (int k0 = 0; k0 < P; k0 += B) {
        const int g = std::min(B, P - k0);
        const int32_t* members = s->order.data() + k0;
        const int u = BuildUnion(ps, members, g, s);
        BatchLoop<O, Z>(cols, sel, n, ps, members, g, s->uni.data(), u, s->slot.data(),
                        s->xs.data(), s->outs.data());
        ++info.units;
        for (int k = 0; k < g; ++k) emit(members[k], s->outs[k]);
      }
      return info;
    }
    case ArmKind::kTTile: {
      if (static_cast<size_t>(P) * n > s->arena_floats) return fallback();
      size_t R = static_cast<size_t>(arm.param);
      if (R == 0) {
        s->order.resize(P);
        for (int p = 0; p < P; ++p) s->order[p] = p;
        const int D = BuildUnion(ps, s->order.data(), P, s);
        const double denom = std::max(1.0, D * std::max(bytes_per_row, 4.0));
        R = static_cast<size_t>(static_cast<double>(l2_bytes) / denom);
        R = std::max<size_t>(16, R / 16 * 16);
      }
      R = std::min(R, std::max<size_t>(n, 1));
      info.tile_rows = static_cast<int>(R);
      TileLoop<O, Z>(cols, sel, n, ps, R, s->arena);
      info.units = static_cast<int>((n + R - 1) / R);
      for (int p = 0; p < P; ++p) emit(p, s->arena + static_cast<size_t>(p) * n);
      return info;
    }
  }
  abort();
}

}  // namespace

std::string AssocName(Assoc a) {
  std::string s = a.order == Order::kFwd ? "fwd" : "blk4_revrem";
  return s + (a.zero == Zero::kKeep ? "_keep0" : "_drop0");
}

bool ParseAssoc(const std::string& s, Assoc* a) {
  for (Assoc c : AllAssocs()) {
    if (AssocName(c) == s) {
      *a = c;
      return true;
    }
  }
  return false;
}

std::vector<Assoc> AllAssocs() {
  return {{Order::kFwd, Zero::kKeep}, {Order::kBlk4RevRem, Zero::kKeep},
          {Order::kFwd, Zero::kDrop}, {Order::kBlk4RevRem, Zero::kDrop}};
}

float RefChain(Assoc a, const float* x, const float* w, int nnz) {
  auto get = [&](int t) { return x[t]; };
  if (a.order == Order::kFwd) {
    return a.zero == Zero::kKeep ? Chain<Order::kFwd, Zero::kKeep>(nnz, w, get)
                                 : Chain<Order::kFwd, Zero::kDrop>(nnz, w, get);
  }
  return a.zero == Zero::kKeep ? Chain<Order::kBlk4RevRem, Zero::kKeep>(nnz, w, get)
                               : Chain<Order::kBlk4RevRem, Zero::kDrop>(nnz, w, get);
}

float RefChainOrdered(Assoc a, const float* x, const float* w, int nnz) {
  int seq[64];
  int m = 0;
  const int nb = a.order == Order::kFwd ? nnz : (nnz / 4) * 4;
  for (int t = 0; t < nb; ++t) seq[m++] = t;
  for (int t = nnz - 1; t >= nb; --t) seq[m++] = t;
  float v = a.zero == Zero::kKeep ? 0.0f + x[seq[0]] * w[seq[0]] : x[seq[0]] * w[seq[0]];
  for (int k = 1; k < m; ++k) v = v + x[seq[k]] * w[seq[k]];
  return v;
}

void ProjSet::Add(const int32_t* a, const float* wt, int k) {
  attr.insert(attr.end(), a, a + k);
  w.insert(w.end(), wt, wt + k);
  off.push_back(static_cast<int32_t>(attr.size()));
  ++P;
}

bool ParseLocalArm(const std::string& s, ArmSpec* out) {
  ArmSpec a;
  a.name = s;
  auto num = [&](const std::string& prefix, bool allow_p, bool allow_auto) -> bool {
    if (s.rfind(prefix, 0) != 0 || s.size() == prefix.size()) return false;
    const std::string rest = s.substr(prefix.size());
    if (allow_p && rest == "P") { a.param = -1; return true; }
    if (allow_auto && rest == "auto") { a.param = 0; return true; }
    for (char c : rest) if (c < '0' || c > '9') return false;
    a.param = std::atoi(rest.c_str());
    return a.param > 0;
  };
  if (s == "s_copy") a.kind = ArmKind::kSCopy;
  else if (s == "s_sorted") a.kind = ArmKind::kSSorted;
  else if (s == "c_4row") a.kind = ArmKind::kC4Row;
  else if (s == "c_spec") a.kind = ArmKind::kCSpec;
  else if (s == "f_anchor") a.kind = ArmKind::kFAnchor;
  else if (num("f_orderedbatch", false, false)) a.kind = ArmKind::kFOrderedBatch;
  else if (num("f_batch", true, false)) a.kind = ArmKind::kFBatch;
  else if (num("t_tile", false, true)) a.kind = ArmKind::kTTile;
  else return false;
  *out = a;
  return true;
}

bool ReordersProjections(const ArmSpec& a) {
  return a.kind == ArmKind::kSSorted || a.kind == ArmKind::kFAnchor ||
         a.kind == ArmKind::kFBatch;
}

void Scratch::Reserve(int max_p, int max_terms, int max_attr_idx) {
  keys.reserve(max_p);
  order.reserve(max_p);
  gstart.reserve(max_p + 1);
  slot.assign(max_terms, 0);
  uni.assign(max_terms, 0);
  xs.assign(max_terms, 0.f);
  outs.assign(std::max(max_p, 16), nullptr);
  stamp.assign(max_attr_idx + 1, 0);
  slot_of.assign(max_attr_idx + 1, 0);
  max_attr = max_attr_idx;
}

void AnchorSortedOrder(const ProjSet& ps, std::vector<uint64_t>* keys,
                       std::vector<int32_t>* order) {
  keys->resize(ps.P);
  for (int p = 0; p < ps.P; ++p) {
    const uint64_t a0 = static_cast<uint64_t>(ps.attr[ps.off[p]]);
    const uint64_t a1 = ps.nnz(p) > 1 ? static_cast<uint64_t>(ps.attr[ps.off[p] + 1]) + 1 : 0;
    (*keys)[p] = (a0 << 40) | (a1 << 16) | static_cast<uint64_t>(p);
  }
  hwy::VQSort(keys->data(), keys->size(), hwy::SortAscending());
  order->resize(ps.P);
  for (int k = 0; k < ps.P; ++k) (*order)[k] = static_cast<int32_t>((*keys)[k] & 0xFFFF);
}

ArmRunInfo RunArm(const ArmSpec& arm, Assoc assoc, const float* const* cols, const uint32_t* sel,
                  size_t n, const ProjSet& ps, double bytes_per_row, size_t l2_bytes, Scratch* s,
                  Sink sink, void* ctx) {
  if (assoc.order == Order::kFwd) {
    return assoc.zero == Zero::kKeep
               ? RunArmT<Order::kFwd, Zero::kKeep>(arm, cols, sel, n, ps, bytes_per_row,
                                                   l2_bytes, s, sink, ctx)
               : RunArmT<Order::kFwd, Zero::kDrop>(arm, cols, sel, n, ps, bytes_per_row,
                                                   l2_bytes, s, sink, ctx);
  }
  return assoc.zero == Zero::kKeep
             ? RunArmT<Order::kBlk4RevRem, Zero::kKeep>(arm, cols, sel, n, ps, bytes_per_row,
                                                        l2_bytes, s, sink, ctx)
             : RunArmT<Order::kBlk4RevRem, Zero::kDrop>(arm, cols, sel, n, ps, bytes_per_row,
                                                        l2_bytes, s, sink, ctx);
}

}  // namespace lf
