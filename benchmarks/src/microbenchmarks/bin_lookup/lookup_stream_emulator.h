// Shared by predsim.cc (predictor models) and hw_microbench.cc (hardware counters).
// Rebuilds offline the bin-lookup stream of SPO-RF / SPO-GBT training: real rows, bootstrap
// (RF) or all rows in file order (GBT), sparse BINARY projections, 64 uniform random thresholds.
#pragma once
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <random>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace bl {

constexpr int kBins = 64;
constexpr int kPos = kBins + 1;  // landing positions of upper_bound: 0..64

struct Data {
  size_t n = 0;
  int f = 0;
  std::vector<std::vector<float>> x;  // x[feature][row]
  std::vector<uint8_t> y;             // binary label
  std::vector<uint8_t> discrete;      // per feature: few distinct values
  std::vector<int> distinct;          // distinct values seen in the first 2M rows (capped)
};

inline void MarkDiscrete(Data* d) {
  d->discrete.assign(d->f, 0);
  d->distinct.assign(d->f, 0);
  const size_t m = std::min<size_t>(d->n, 2000000);
  for (int j = 0; j < d->f; j++) {
    std::unordered_set<uint32_t> s;
    for (size_t i = 0; i < m && s.size() <= 4096; i++) {
      uint32_t b;
      memcpy(&b, &d->x[j][i], 4);
      s.insert(b);
    }
    d->distinct[j] = (int)s.size();
    d->discrete[j] = s.size() <= 4096;
  }
}

// First `rows` data rows of a CSV with a header, label in column 0 (or last). Cached as raw floats.
inline bool LoadCsv(const std::string& csv, size_t rows, const std::string& cache, Data* d, bool label_last = false) {
  if (!cache.empty()) {
    if (FILE* fp = fopen(cache.c_str(), "rb")) {
      uint64_t hdr[2];
      if (fread(hdr, 8, 2, fp) == 2 && hdr[0] == rows) {
        d->n = hdr[0];
        d->f = (int)hdr[1];
        d->y.resize(d->n);
        bool ok = fread(d->y.data(), 1, d->n, fp) == d->n;
        d->x.assign(d->f, std::vector<float>(d->n));
        for (int j = 0; j < d->f && ok; j++) ok = fread(d->x[j].data(), 4, d->n, fp) == d->n;
        fclose(fp);
        if (ok) { MarkDiscrete(d); return true; }
      } else {
        fclose(fp);
      }
    }
  }
  const int fd = open(csv.c_str(), O_RDONLY);
  if (fd < 0) { perror(csv.c_str()); return false; }
  struct stat st;
  fstat(fd, &st);
  const char* base = (const char*)mmap(nullptr, st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
  if (base == MAP_FAILED) { perror("mmap"); return false; }
  const char* p = base;
  const char* end = base + st.st_size;
  int cols = 1;
  while (p < end && *p != '\n') cols += (*p++ == ',');
  p++;
  d->f = cols - 1;
  d->n = rows;
  d->y.resize(rows);
  d->x.assign(d->f, std::vector<float>(rows));
  size_t r = 0;
  for (; r < rows && p < end; r++) {
    char* q;
    if (!label_last) { d->y[r] = strtof(p, &q) > 0.5f; p = q + 1; }
    for (int j = 0; j < d->f; j++) {
      d->x[j][r] = strtof(p, &q);
      p = q + 1;
    }
    if (label_last) { d->y[r] = strtof(p, &q) > 0.5f; p = q + 1; }
  }
  munmap((void*)base, st.st_size);
  close(fd);
  if (r != rows) { fprintf(stderr, "only %zu rows in %s, wanted %zu\n", r, csv.c_str(), rows); return false; }
  if (!cache.empty()) {
    if (FILE* fp = fopen(cache.c_str(), "wb")) {
      uint64_t hdr[2] = {d->n, (uint64_t)d->f};
      fwrite(hdr, 8, 2, fp);
      fwrite(d->y.data(), 1, d->n, fp);
      for (int j = 0; j < d->f; j++) fwrite(d->x[j].data(), 4, d->n, fp);
      fclose(fp);
    }
  }
  MarkDiscrete(d);
  return true;
}

// Control data with no real-world structure: iid standard normal features, rows iid.
inline void MakeGaussian(size_t n, int f, uint64_t seed, Data* d) {
  d->n = n;
  d->f = f;
  d->x.assign(f, std::vector<float>(n));
  d->y.resize(n);
  std::vector<std::thread> th;
  for (int j = 0; j < f; j++) {
    th.emplace_back([=] {
      std::mt19937_64 g(seed * 1000 + j);
      std::normal_distribution<float> nd;
      for (size_t i = 0; i < n; i++) d->x[j][i] = nd(g);
    });
    if (th.size() == 6 || j == f - 1) { for (auto& t : th) t.join(); th.clear(); }
  }
  std::mt19937_64 g(seed);
  std::normal_distribution<float> nd;
  for (size_t i = 0; i < n; i++) {
    float s = 0.6f * nd(g);
    for (int j = 0; j < std::min(f, 6); j++) s += d->x[j][i] * ((j & 1) ? -0.5f : 0.7f);
    s += 0.5f * d->x[0][i] * d->x[1][i];
    d->y[i] = s > 0;
  }
  MarkDiscrete(d);
}

// Landing position of std::upper_bound = number of thresholds <= x (0..64).
inline int UpperBoundPos(const float* t, const float x) {
  int c = 0;
  for (int j = 0; j < kBins; j++) c += (t[j] <= x);
  return c;
}

// Search path of libstdc++ std::upper_bound over 64 elements for each landing position.
// dir = 1 is "go left" (threshold > x, the taken `ja` of the measured binary).
struct PathTable {
  uint8_t nsteps[kPos];
  uint8_t dir[kPos][7];
  uint8_t node[kPos][7];  // id of the search state (first, len) before the step
  int num_nodes = 0;
  PathTable() {
    std::map<std::pair<int, int>, int> ids;
    for (int p = 0; p < kPos; p++) {
      int first = 0, len = kBins, s = 0;
      while (len > 0) {
        const auto key = std::make_pair(first, len);
        if (!ids.count(key)) { const int id = (int)ids.size(); ids[key] = id; }
        node[p][s] = (uint8_t)ids[key];
        const int half = len >> 1, mid = first + half;
        const bool left = mid >= p;  // thr[mid] > x  <=>  mid >= landing position
        dir[p][s] = left;
        if (left) len = half; else { first = mid + 1; len = len - half - 1; }
        s++;
      }
      nsteps[p] = (uint8_t)s;
      if (first != p) { fprintf(stderr, "path table bug\n"); exit(9); }
    }
    num_nodes = (int)ids.size();
  }
};

struct Cfg {
  int num_proj = 6;          // projections per node
  int split_levels = 5;      // depth 6 in YDF = nodes of depth 0..4 are split
  double density_factor = 1.5;
  bool bootstrap = true;     // RF: n draws with replacement, sorted. false: all rows in file order.
  bool regression = false;   // GBT: variance-reduction split on `target`
  int min_examples = 1;
  std::vector<int> features; // candidate features
  int inner_threads = 1;     // threads over a node's projections (split search only)
  int cb_proj = 1 << 30;     // call the callback for the first cb_proj projections of each node
  bool cb_enabled = true;
};

struct Hist {
  int tree, depth, proj, nnz;
  uint64_t node;       // heap index, root = 1
  bool has_discrete;
  size_t n;
  float lo, hi;
  const float* v;        // projected values in the order the trainer visits them
  const uint32_t* rows;  // row ids (sorted ascending, bootstrap duplicates adjacent)
  const float* thr;      // 64 sorted thresholds
  const uint8_t* pos;    // landing position per lookup
};

struct Proj { std::vector<int> attr; std::vector<float> w; };

// SampleProjection (oblique.cc:1122): nnz ~ Binomial(F, density), 0 -> one random feature,
// BINARY weights (+1 / -1), a single feature gets weight 1.
inline void SampleProjection(const Cfg& c, std::mt19937_64& g, Proj* p) {
  const int nf = (int)c.features.size();
  std::binomial_distribution<int> binom(nf, std::min(1.0, c.density_factor / nf));
  int nnz = binom(g);
  p->attr.clear();
  p->w.clear();
  if (nnz == 0) {
    p->attr.push_back(c.features[std::uniform_int_distribution<int>(0, nf - 1)(g)]);
    p->w.push_back(1.f);
    return;
  }
  std::vector<int> idx(nf);
  for (int i = 0; i < nf; i++) idx[i] = i;
  for (int i = 0; i < nnz; i++) std::swap(idx[i], idx[i + std::uniform_int_distribution<int>(0, nf - 1 - i)(g)]);
  std::sort(idx.begin(), idx.begin() + nnz);
  std::uniform_real_distribution<float> u(-1.f, 1.f);
  for (int i = 0; i < nnz; i++) {
    p->attr.push_back(c.features[idx[i]]);
    p->w.push_back(u(g) >= 0 ? 1.f : -1.f);
  }
  if (nnz == 1) p->w[0] = 1.f;
}

inline void Project(const Data& d, const Proj& p, const uint32_t* rows, size_t n, float* v) {
  if (p.attr.size() == 1) {
    const float* c0 = d.x[p.attr[0]].data();
    const float w0 = p.w[0];
    for (size_t i = 0; i < n; i++) { float s = 0; s += c0[rows[i]] * w0; v[i] = s; }
    return;
  }
  for (size_t i = 0; i < n; i++) {
    float s = 0;
    for (size_t k = 0; k < p.attr.size(); k++) s += d.x[p.attr[k]][rows[i]] * p.w[k];
    v[i] = s;
  }
}

// GenHistogramBins (training.cc:6408), HISTOGRAM_RANDOM: 64 uniform draws in [min, max), sorted.
inline void GenThresholds(float lo, float hi, std::mt19937_64& g, float* thr) {
  std::uniform_real_distribution<float> u(lo, hi);
  for (int j = 0; j < kBins; j++) thr[j] = u(g);
  std::sort(thr, thr + kBins);
}

struct Scratch { std::vector<float> v; std::vector<uint8_t> pos; };

inline double Ent(double a, double n) {
  if (a <= 0 || a >= n) return 0;
  const double p = a / n;
  return -n * (p * std::log(p) + (1 - p) * std::log(1 - p));
}

struct ProjResult { double gain = 0; float thr = 0; bool valid = false; bool found = false; Proj proj; float t[kBins]; float lo, hi; };

// One projection of one node: sample, project, thresholds, bin every row, score every threshold.
inline void EvalProjection(const Data& d, const Cfg& c, const float* target, uint64_t seed,
                           const uint32_t* rows, size_t n, Scratch* s, ProjResult* r) {
  std::mt19937_64 g(seed);
  SampleProjection(c, g, &r->proj);
  s->v.resize(n);
  s->pos.resize(n);
  Project(d, r->proj, rows, n, s->v.data());
  float lo = s->v[0], hi = s->v[0];
  for (size_t i = 1; i < n; i++) { const float a = s->v[i]; lo = a < lo ? a : lo; hi = a > hi ? a : hi; }
  r->lo = lo; r->hi = hi; r->found = false; r->gain = 0;
  r->valid = lo != hi;
  if (!r->valid) return;
  GenThresholds(lo, hi, g, r->t);
  double cnt[kPos] = {0}, sum[kPos] = {0};
  double tot_sum = 0;
  if (c.regression) {
    for (size_t i = 0; i < n; i++) {
      const int p = UpperBoundPos(r->t, s->v[i]);
      s->pos[i] = (uint8_t)p;
      cnt[p] += 1;
      sum[p] += target[rows[i]];
    }
  } else {
    for (size_t i = 0; i < n; i++) {
      const int p = UpperBoundPos(r->t, s->v[i]);
      s->pos[i] = (uint8_t)p;
      cnt[p] += 1;
      sum[p] += d.y[rows[i]];
    }
  }
  for (int p = 0; p < kPos; p++) tot_sum += sum[p];
  // Candidate j: positive side = values >= thr[j] = landing positions > j.
  double pc = 0, ps = 0;
  const double base = c.regression ? tot_sum * tot_sum / n : -Ent(tot_sum, (double)n);
  for (int j = kBins - 1; j >= 0; j--) {
    pc += cnt[j + 1];
    ps += sum[j + 1];
    const double nc = n - pc, ns = tot_sum - ps;
    if (pc < c.min_examples || nc < c.min_examples) continue;
    const double score = c.regression ? ps * ps / pc + ns * ns / nc - base
                                      : -Ent(ps, pc) - Ent(ns, nc) - base;
    if (score > r->gain) { r->gain = score; r->thr = r->t[j]; r->found = true; }
  }
}

using HistCb = std::function<void(const Hist&)>;
using LeafCb = std::function<void(const uint32_t* rows, size_t n)>;

inline void GrowNode(const Data& d, const Cfg& c, const float* target, uint64_t tree_seed, int tree,
                     std::vector<uint32_t>& rows, int depth, uint64_t node, std::vector<Scratch>& scr,
                     const HistCb& cb, const LeafCb& leaf) {
  const size_t n = rows.size();
  bool splittable = n >= 2 && depth < c.split_levels;
  ProjResult best;
  if (splittable) {
    std::vector<ProjResult> res(c.num_proj);
    const auto seed_of = [&](int p) { return tree_seed * 0x9E3779B97F4A7C15ull + node * 1000003ull + p * 7919ull + 17; };
    std::atomic<int> next(0);
    const auto work = [&](int tid) {
      for (int p = next++; p < c.num_proj; p = next++) EvalProjection(d, c, target, seed_of(p), rows.data(), n, &scr[tid], &res[p]);
    };
    if (c.inner_threads <= 1) {
      // Sequential: the callback sees each histogram right after it is binned.
      for (int p = 0; p < c.num_proj; p++) {
        EvalProjection(d, c, target, seed_of(p), rows.data(), n, &scr[0], &res[p]);
        if (c.cb_enabled && cb && res[p].valid && p < c.cb_proj) {
          bool disc = false;
          for (int a : res[p].proj.attr) disc |= d.discrete[a];
          Hist h{tree, depth, p, (int)res[p].proj.attr.size(), node, disc, n, res[p].lo, res[p].hi,
                 scr[0].v.data(), rows.data(), res[p].t, scr[0].pos.data()};
          cb(h);
        }
      }
    } else {
      std::vector<std::thread> th;
      for (int t = 0; t < c.inner_threads; t++) th.emplace_back(work, t);
      for (auto& t : th) t.join();
      for (int p = 0; c.cb_enabled && cb && p < std::min(c.num_proj, c.cb_proj); p++) {
        if (!res[p].valid) continue;
        ProjResult again;
        EvalProjection(d, c, target, seed_of(p), rows.data(), n, &scr[0], &again);
        bool disc = false;
        for (int a : again.proj.attr) disc |= d.discrete[a];
        Hist h{tree, depth, p, (int)again.proj.attr.size(), node, disc, n, again.lo, again.hi,
               scr[0].v.data(), rows.data(), again.t, scr[0].pos.data()};
        cb(h);
      }
    }
    for (int p = 0; p < c.num_proj; p++)
      if (res[p].found && res[p].gain > best.gain) best = res[p];
    splittable = best.found;
  }
  if (!splittable || depth + 1 > c.split_levels) {
    if (leaf) leaf(rows.data(), n);
    return;
  }
  // Last split level: children are leaves. Their row sets are only needed for leaf values.
  if (depth + 1 >= c.split_levels && !leaf) return;
  scr[0].v.resize(n);
  Project(d, best.proj, rows.data(), n, scr[0].v.data());
  std::vector<uint32_t> neg, posr;
  neg.reserve(n / 2);
  posr.reserve(n / 2);
  for (size_t i = 0; i < n; i++) (scr[0].v[i] >= best.thr ? posr : neg).push_back(rows[i]);
  std::vector<uint32_t>().swap(rows);
  GrowNode(d, c, target, tree_seed, tree, posr, depth + 1, node * 2 + 1, scr, cb, leaf);
  std::vector<uint32_t>().swap(posr);
  GrowNode(d, c, target, tree_seed, tree, neg, depth + 1, node * 2, scr, cb, leaf);
}

// RandomForest SampleTrainingExamples (random_forest.cc:1585): n draws with replacement, sorted.
inline void Bootstrap(size_t n, std::mt19937_64& g, std::vector<uint32_t>* rows) {
  std::vector<uint8_t> cnt(n, 0);
  std::uniform_int_distribution<uint32_t> u(0, (uint32_t)n - 1);
  for (size_t i = 0; i < n; i++) { uint8_t& c = cnt[u(g)]; if (c < 255) c++; }
  rows->clear();
  rows->reserve(n);
  for (size_t i = 0; i < n; i++) for (int k = 0; k < cnt[i]; k++) rows->push_back((uint32_t)i);
}

inline void GrowTree(const Data& d, const Cfg& c, const float* target, uint64_t seed, int tree,
                     const HistCb& cb, const LeafCb& leaf = nullptr) {
  std::mt19937_64 g(seed * 2654435761ull + 12345);
  std::vector<uint32_t> rows;
  if (c.bootstrap) {
    Bootstrap(d.n, g, &rows);
  } else {
    rows.resize(d.n);
    for (size_t i = 0; i < d.n; i++) rows[i] = (uint32_t)i;
  }
  std::vector<Scratch> scr(std::max(1, c.inner_threads));
  GrowNode(d, c, target, seed, tree, rows, 0, 1, scr, cb, leaf);
}

// ---- Stream variants (the ablations). Each returns values in visit order and the thresholds.
enum Variant {
  kReal = 0,        // what training does
  kDedup,           // adjacent duplicate rows removed (each distinct row once, same order)
  kShuf,            // the node's values in random order (duplicates no longer adjacent)
  kDedupShuf,       // distinct rows in random order: only the histogram's skew is left
  kUnif,            // iid uniform values over [min, max], same random thresholds
  kQthr,            // real values and order, thresholds at the node's quantiles (no skew)
  kQthrDedup,       // quantile thresholds, duplicates removed, row order kept
  kQthrDedupShuf,   // quantile thresholds, distinct rows, random order: the "naive" stream
  kSorted,          // node's values sorted ascending (strongest possible order effect)
  kNumVariants
};
inline const char* VariantName(int v) {
  static const char* n[] = {"real", "dedup", "shuffle", "dedup_shuffle", "uniform_values", "quantile_thr",
                            "quantile_thr_dedup", "quantile_thr_dedup_shuffle", "sorted"};
  return n[v];
}

// Thresholds at the 1/65 .. 64/65 quantiles of the node's values (from a stride sample).
inline void QuantileThresholds(const float* v, size_t n, float* thr) {
  const size_t cap = 400000;
  const size_t stride = n > cap ? n / cap : 1;
  std::vector<float> s;
  s.reserve(n / stride + 1);
  for (size_t i = 0; i < n; i += stride) s.push_back(v[i]);
  std::sort(s.begin(), s.end());
  for (int j = 0; j < kBins; j++) thr[j] = s[std::min(s.size() - 1, (size_t)((j + 1) * (double)s.size() / (kBins + 1)))];
}

// Builds variant `var` of histogram h. window = 0: the whole node. window > 0: `window`
// consecutive lookups of the variant's stream (random offset). Returns the stream's full length.
inline size_t BuildVariant(int var, const Hist& h, size_t window, std::mt19937_64& g, const float* qthr,
                           std::vector<float>* out, const float** thr, std::vector<uint8_t>* dup = nullptr) {
  const size_t n = h.n;
  *thr = (var == kQthr || var == kQthrDedup || var == kQthrDedupShuf) ? qthr : h.thr;
  out->clear();
  if (dup) dup->clear();
  const auto is_first = [&](size_t i) { return i == 0 || h.rows[i] != h.rows[i - 1]; };
  size_t distinct = 0;
  const bool need_distinct = var == kDedup || var == kDedupShuf || var == kQthrDedup || var == kQthrDedupShuf;
  if (need_distinct) for (size_t i = 0; i < n; i++) distinct += is_first(i);
  switch (var) {
    case kReal:
    case kQthr: {
      const size_t m = window ? std::min(window, n) : n;
      const size_t o = m < n ? std::uniform_int_distribution<size_t>(0, n - m)(g) : 0;
      out->assign(h.v + o, h.v + o + m);
      if (dup) { dup->resize(m); for (size_t i = 0; i < m; i++) (*dup)[i] = !is_first(o + i); }
      return n;
    }
    case kDedup:
    case kQthrDedup: {
      const size_t m = window ? std::min(window, distinct) : distinct;
      size_t o = 0;
      const size_t span = (size_t)(1.05 * m * (double)n / distinct) + 16;  // bag entries holding m distinct rows
      if (m < distinct && span < n) o = std::uniform_int_distribution<size_t>(0, n - span)(g);
      for (size_t i = o; i < n && out->size() < m; i++) if (is_first(i)) out->push_back(h.v[i]);
      return distinct;
    }
    case kShuf:
    case kDedupShuf:
    case kQthrDedupShuf: {
      const bool dd = var != kShuf;
      const size_t len = dd ? distinct : n;
      const size_t m = window ? std::min(window, len) : len;
      if (len <= 4 * m) {
        for (size_t i = 0; i < n; i++) if (!dd || is_first(i)) out->push_back(h.v[i]);
        std::shuffle(out->begin(), out->end(), g);
        out->resize(m);
      } else {
        std::uniform_int_distribution<size_t> u(0, n - 1);
        while (out->size() < m) { const size_t i = u(g); if (!dd || is_first(i)) out->push_back(h.v[i]); }
      }
      return len;
    }
    case kUnif: {
      const size_t m = window ? std::min(window, n) : n;
      std::uniform_real_distribution<float> u(h.lo, h.hi);
      out->resize(m);
      for (auto& x : *out) x = u(g);
      return n;
    }
    case kSorted: {
      out->assign(h.v, h.v + n);
      std::sort(out->begin(), out->end());
      if (window && window < n) {
        const size_t o = std::uniform_int_distribution<size_t>(0, n - window)(g);
        std::vector<float> w(out->begin() + o, out->begin() + o + window);
        out->swap(w);
      }
      return n;
    }
  }
  return 0;
}

}  // namespace bl
