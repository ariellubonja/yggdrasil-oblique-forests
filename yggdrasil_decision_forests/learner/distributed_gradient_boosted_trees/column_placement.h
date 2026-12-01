/*
 * Copyright 2022 Google LLC.
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     https://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

// Column placement for in-worker oblique column replication: per-worker replica
// rankings and optional owners, read from / written to a TSV file. Format:
// benchmarks/src/distributed_spo_gbt/colrep_strategies/README.md.

#ifndef YGGDRASIL_DECISION_FORESTS_LEARNER_DISTRIBUTED_GRADIENT_BOOSTED_TREES_COLUMN_PLACEMENT_H_
#define YGGDRASIL_DECISION_FORESTS_LEARNER_DISTRIBUTED_GRADIENT_BOOSTED_TREES_COLUMN_PLACEMENT_H_

#include <cstdint>
#include <string>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "yggdrasil_decision_forests/dataset/data_spec.pb.h"
#include "yggdrasil_decision_forests/learner/distributed_decision_tree/load_balancer/load_balancer.h"

namespace yggdrasil_decision_forests {
namespace model {
namespace distributed_gradient_boosted_trees {
namespace internal {

inline constexpr char kColumnPlacementHeader[] = "# column_placement v1";

struct ColumnPlacement {
  int num_workers = 0;
  // rankings[w]: column indices in priority order. lines[w][i]: its file line.
  std::vector<std::vector<int>> rankings;
  std::vector<std::vector<int>> ranking_lines;
  // owners[column] = worker, -1 for non-input columns. Empty: no owner rows.
  std::vector<int> owners;
};

// Replica candidates C_w: NUMERICAL input features not owned by "worker", in
// "features" order. "num_owned" (optional) gets the NUMERICAL ones it owns.
absl::StatusOr<std::vector<int>> ReplicaCandidates(
    int worker, const dataset::proto::DataSpecification& data_spec,
    const std::vector<int>& features,
    const distributed_decision_tree::LoadBalancer& load_balancer,
    int* num_owned = nullptr);

// Number of replicas of a worker with "num_candidates" candidates. Shared by
// the random and the file placement.
int NumColumnReplicas(float replication, size_t num_candidates);

// Parses a placement file. Checks all rules that do not need the ownership.
absl::StatusOr<ColumnPlacement> ParseColumnPlacement(
    absl::string_view content,
    const dataset::proto::DataSpecification& data_spec,
    const std::vector<int>& features, int num_workers);

// Rankings vs the effective ownership: no owned column, and each ranking holds
// at least the NumColumnReplicas(replication, C_w) prefix.
absl::Status CheckPlacementRankings(
    const ColumnPlacement& placement, float replication,
    const dataset::proto::DataSpecification& data_spec,
    const std::vector<int>& features,
    const distributed_decision_tree::LoadBalancer& load_balancer);

// Random rankings: per worker, C_w shuffled by its own (seed, worker) stream.
// The random replication keeps the first NumColumnReplicas of each.
absl::StatusOr<std::vector<std::vector<int>>> RandomReplicaRankings(
    int64_t seed, const dataset::proto::DataSpecification& data_spec,
    const std::vector<int>& features,
    const distributed_decision_tree::LoadBalancer& load_balancer);

// Worker w holds the first NumColumnReplicas(replication, C_w) of rankings[w].
absl::Status SetReplicasFromRankings(
    float replication, const std::vector<std::vector<int>>& rankings,
    const dataset::proto::DataSpecification& data_spec,
    const std::vector<int>& features,
    distributed_decision_tree::LoadBalancer* load_balancer);

// File text of the effective placement: every owner, then the full rankings.
absl::StatusOr<std::string> FormatColumnPlacement(
    const std::vector<std::vector<int>>& rankings,
    const dataset::proto::DataSpecification& data_spec,
    const distributed_decision_tree::LoadBalancer& load_balancer,
    absl::string_view comment);

}  // namespace internal
}  // namespace distributed_gradient_boosted_trees
}  // namespace model
}  // namespace yggdrasil_decision_forests

#endif  // YGGDRASIL_DECISION_FORESTS_LEARNER_DISTRIBUTED_GRADIENT_BOOSTED_TREES_COLUMN_PLACEMENT_H_
