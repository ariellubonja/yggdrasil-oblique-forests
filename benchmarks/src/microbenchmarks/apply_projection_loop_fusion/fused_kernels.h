// Local ApplyProjection kernels (stock copy, controls, fused, tiled) in a selectable fp association.
// Compiled in their own TU with a precise fp model so the chosen order is the order computed.
// Design: ariel_notes/results/2026-12-18_apply_projection_loop_fusion_microbench_design/DESIGN.md
#ifndef APPLY_PROJECTION_LOOP_FUSION_FUSED_KERNELS_H_
#define APPLY_PROJECTION_LOOP_FUSION_FUSED_KERNELS_H_

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace lf {

// Summation order of one projected value. FWD: v = 0, items forward.
// BLK4_REVREM: full blocks of 4 forward, then the nnz mod 4 rest last-first (icx fast fp).
enum class Order : int { kFwd = 0, kBlk4RevRem = 1 };
// kKeep computes the leading 0.0f + x. kDrop starts from the first added term (fast-math folding).
enum class Zero : int { kKeep = 0, kDrop = 1 };
struct Assoc {
  Order order = Order::kFwd;
  Zero zero = Zero::kKeep;
};
std::string AssocName(Assoc a);
bool ParseAssoc(const std::string& s, Assoc* a);
std::vector<Assoc> AllAssocs();

// Reference value of one projection from its term values x[0..nnz) (ascending attribute order).
float RefChain(Assoc a, const float* x, const float* w, int nnz);
// Same value written independently (explicit index sequence), to cross-check RefChain.
float RefChainOrdered(Assoc a, const float* x, const float* w, int nnz);

// P projections, flat. Terms of p: [off[p], off[p+1]) in ascending attribute order.
struct ProjSet {
  int P = 0;
  std::vector<int32_t> off{0};
  std::vector<int32_t> attr;
  std::vector<float> w;
  int nnz(int p) const { return off[p + 1] - off[p]; }
  void Clear() { P = 0; off.assign(1, 0); attr.clear(); w.clear(); }
  void Add(const int32_t* a, const float* wt, int k);
};

enum class ArmKind : int {
  kSCopy, kSSorted, kC4Row, kCSpec, kFAnchor, kFBatch, kFOrderedBatch, kTTile
};
struct ArmSpec {
  ArmKind kind = ArmKind::kSCopy;
  int param = 0;  // B for batches (-1 = P), R for tiles (0 = auto)
  std::string name;
};
// Names: s_copy s_sorted c_4row c_spec f_anchor f_batch<B|P> f_orderedbatch<B> t_tile<R|auto>.
bool ParseLocalArm(const std::string& s, ArmSpec* out);
// True if the arm hands projections to the sink out of original index order.
bool ReordersProjections(const ArmSpec& a);

// Per-thread scratch. The driver owns and pre-faults `arena` (fused outputs and the tile slab).
struct Scratch {
  std::vector<float> values;  // S-copy output, resized per node as the library does
  float* arena = nullptr;
  size_t arena_floats = 0;
  int max_attr = 0;
  // Plan storage, reserved once by Reserve().
  std::vector<uint64_t> keys;
  std::vector<int32_t> order, gstart, slot, uni, stamp, slot_of;
  std::vector<float> xs;
  std::vector<float*> outs;
  int stamp_id = 0;
  void Reserve(int max_p, int max_terms, int max_attr_idx);
};

// Called once per projection, in the order the arm produces them, with its n outputs.
using Sink = void (*)(void* ctx, int p, const float* out, size_t n);

struct ArmRunInfo {
  int fallback = 0;   // 1 if the arm ran the S-copy kernel (output budget exceeded)
  int tile_rows = 0;  // R used by T-tile
  int units = 0;      // kernel passes over the rows
};

// Runs one arm over one node. cols[a] = column of attribute a, sel = sorted row ids.
// bytes_per_row feeds T-tile(auto). l2_bytes = per-core L2 size for T-tile(auto).
ArmRunInfo RunArm(const ArmSpec& arm, Assoc assoc, const float* const* cols, const uint32_t* sel,
                  size_t n, const ProjSet& ps, double bytes_per_row, size_t l2_bytes, Scratch* s,
                  Sink sink, void* ctx);

// Anchor-sorted projection order (anchor, second attribute, index), hwy::VQSort on packed keys.
void AnchorSortedOrder(const ProjSet& ps, std::vector<uint64_t>* keys, std::vector<int32_t>* order);

}  // namespace lf

#endif  // APPLY_PROJECTION_LOOP_FUSION_FUSED_KERNELS_H_
