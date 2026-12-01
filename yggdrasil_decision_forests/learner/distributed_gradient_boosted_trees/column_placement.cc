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

#include "yggdrasil_decision_forests/learner/distributed_gradient_boosted_trees/column_placement.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <tuple>
#include <string>
#include <utility>
#include <vector>

#include "absl/container/flat_hash_map.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/numbers.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_split.h"
#include "absl/strings/string_view.h"
#include "absl/strings/substitute.h"
#include "yggdrasil_decision_forests/utils/random.h"
#include "yggdrasil_decision_forests/utils/status_macros.h"

namespace yggdrasil_decision_forests {
namespace model {
namespace distributed_gradient_boosted_trees {
namespace internal {
namespace {

using dataset::proto::ColumnType;

absl::Status RowError(int line, absl::string_view text, absl::string_view why) {
  return absl::InvalidArgumentError(absl::StrCat(
      "column placement line ", line, " \"", text, "\": ", why));
}

}  // namespace

absl::StatusOr<std::vector<int>> ReplicaCandidates(
    const int worker, const dataset::proto::DataSpecification& data_spec,
    const std::vector<int>& features,
    const distributed_decision_tree::LoadBalancer& load_balancer,
    int* num_owned) {
  std::vector<int> candidates;
  int owned = 0;
  // Count columns owned vs. non-owned by this worker (replication candidates)
  for (const int feature : features) {
    // Skip non-Numeric columns (should never be needed for our ordinal datasets)
    if (data_spec.columns(feature).type() != ColumnType::NUMERICAL) {
      continue;
    }
    ASSIGN_OR_RETURN(const int owner, load_balancer.FeatureOwner(feature));
    // Gather replication column candidates : cols that don't already belong to this worker
    // Otherwise, increase num_owned by this worker
    if (owner != worker) {
      candidates.push_back(feature);
    } else {
      owned++;
    }
  }
  if (num_owned != nullptr) {
    *num_owned = owned;
  }
  return candidates;
}

int NumColumnReplicas(const float replication, const size_t num_candidates) {
  // n_replicas = rep_factor * num_non_owned_columns
  return static_cast<int>(
      std::lround(static_cast<double>(replication) * num_candidates));
}

absl::StatusOr<ColumnPlacement> ParseColumnPlacement(
    const absl::string_view content,
    const dataset::proto::DataSpecification& data_spec,
    const std::vector<int>& features, const int num_workers) {
  // Name -> column index; -2 marks a name the dataspec holds twice.
  absl::flat_hash_map<std::string, int> column_by_name;
  for (int col = 0; col < data_spec.columns_size(); col++) {
    auto [it, inserted] = column_by_name.insert({data_spec.columns(col).name(), col});
    if (!inserted) it->second = -2;
  }
  std::vector<bool> is_feature(data_spec.columns_size(), false);
  for (const int feature : features) is_feature[feature] = true;

  ColumnPlacement placement;
  placement.num_workers = num_workers;
  // Per worker: (rank, column, line) as read; owner rows: worker and line.
  std::vector<std::vector<std::tuple<int, int, int>>> ranked(num_workers);
  std::vector<absl::flat_hash_map<int, int>> line_of_ranked(num_workers);
  std::vector<int> owners(data_spec.columns_size(), -1);
  std::vector<int> owner_line(data_spec.columns_size(), 0);
  bool has_owner_rows = false;
  int num_workers_line = 0;

  const std::vector<absl::string_view> lines = absl::StrSplit(content, '\n');
  for (int i = 0; i < lines.size(); i++) {
    const int line_no = i + 1;
    absl::string_view line = lines[i];
    if (!line.empty() && line.back() == '\r') line.remove_suffix(1);
    if (i == 0) {
      if (line != kColumnPlacementHeader) {
        return RowError(line_no, line,
                        absl::StrCat("bad version line, expected \"",
                                     kColumnPlacementHeader, "\""));
      }
      continue;
    }
    if (line.empty() || line.front() == '#') continue;
    const std::vector<absl::string_view> f = absl::StrSplit(line, '\t');
    auto parse_worker = [&](absl::string_view s, int* worker) -> absl::Status {
      if (!absl::SimpleAtoi(s, worker)) {
        return RowError(line_no, line, absl::StrCat("worker \"", s, "\" is not an integer"));
      }
      if (*worker < 0 || *worker >= num_workers) {
        return RowError(line_no, line,
                        absl::StrCat("worker ", *worker, " out of range [0, ",
                                     num_workers, ")"));
      }
      return absl::OkStatus();
    };
    auto parse_column = [&](absl::string_view name, int* col) -> absl::Status {
      const auto it = column_by_name.find(name);
      if (it == column_by_name.end()) {
        return RowError(line_no, line, absl::StrCat("unknown column \"", name, "\""));
      }
      if (it->second == -2) {
        return RowError(line_no, line,
                        absl::StrCat("column name \"", name, "\" is ambiguous in the dataspec"));
      }
      if (!is_feature[it->second]) {
        return RowError(line_no, line,
                        absl::StrCat("column \"", name, "\" is not an input feature"));
      }
      *col = it->second;
      return absl::OkStatus();
    };

    if (f[0] == "num_workers" && f.size() == 2) {
      int n;
      if (!absl::SimpleAtoi(f[1], &n)) {
        return RowError(line_no, line, "num_workers is not an integer");
      }
      if (num_workers_line != 0) {
        return RowError(line_no, line,
                        absl::StrCat("duplicate num_workers row (line ", num_workers_line, ")"));
      }
      if (n != num_workers) {
        return RowError(line_no, line,
                        absl::StrCat("file is for ", n, " workers, training has ", num_workers));
      }
      num_workers_line = line_no;
    } else if (f[0] == "owner" && f.size() == 3) {
      int worker, col;
      RETURN_IF_ERROR(parse_worker(f[1], &worker));
      RETURN_IF_ERROR(parse_column(f[2], &col));
      if (owners[col] != -1) {
        return RowError(line_no, line,
                        absl::StrCat("duplicate owner of \"", f[2], "\" (line ",
                                     owner_line[col], ")"));
      }
      owners[col] = worker;
      owner_line[col] = line_no;
      has_owner_rows = true;
    } else if (f[0] == "replica" && f.size() == 4) {
      int worker, rank, col;
      RETURN_IF_ERROR(parse_worker(f[1], &worker));
      if (!absl::SimpleAtoi(f[2], &rank) || rank < 0) {
        return RowError(line_no, line, absl::StrCat("rank \"", f[2], "\" is not an integer >= 0"));
      }
      RETURN_IF_ERROR(parse_column(f[3], &col));
      if (data_spec.columns(col).type() != ColumnType::NUMERICAL) {
        return RowError(line_no, line,
                        absl::StrCat("replica column \"", f[3], "\" is ",
                                     ColumnType_Name(data_spec.columns(col).type()),
                                     ", only NUMERICAL columns are replicated"));
      }
      const auto [it, inserted] = line_of_ranked[worker].insert({col, line_no});
      if (!inserted) {
        return RowError(line_no, line,
                        absl::StrCat("duplicate column \"", f[3], "\" in worker ", worker,
                                     "'s ranking (line ", it->second, ")"));
      }
      ranked[worker].push_back({rank, col, line_no});
    } else {
      return RowError(line_no, line,
                      "expected \"num_workers<TAB>W\", \"owner<TAB>worker<TAB>column\" "
                      "or \"replica<TAB>worker<TAB>rank<TAB>column\"");
    }
  }
  if (num_workers_line == 0) {
    return absl::InvalidArgumentError("column placement: missing num_workers row");
  }
  if (has_owner_rows) {
    for (const int feature : features) {
      if (owners[feature] == -1) {
        return absl::InvalidArgumentError(absl::StrCat(
            "column placement: owner rows present but input feature \"",
            data_spec.columns(feature).name(), "\" has no owner"));
      }
    }
    placement.owners = std::move(owners);
  }
  // Ranks of a worker must be exactly 0..n-1.
  placement.rankings.resize(num_workers);
  placement.ranking_lines.resize(num_workers);
  for (int w = 0; w < num_workers; w++) {
    auto& rows = ranked[w];
    std::sort(rows.begin(), rows.end());  // Load time only, n <= #columns.
    for (int i = 0; i < rows.size(); i++) {
      const auto [rank, col, line_no] = rows[i];
      if (rank != i) {
        return absl::InvalidArgumentError(absl::StrCat(
            "column placement line ", line_no, ": worker ", w, " rank ", rank,
            (rank < i ? " is duplicated" : absl::StrCat(" skips rank ", i)),
            ", ranks must be 0..n-1"));
      }
      placement.rankings[w].push_back(col);
      placement.ranking_lines[w].push_back(line_no);
    }
  }
  return placement;
}

absl::Status CheckPlacementRankings(
    const ColumnPlacement& placement, const float replication,
    const dataset::proto::DataSpecification& data_spec,
    const std::vector<int>& features,
    const distributed_decision_tree::LoadBalancer& load_balancer) {
  for (int w = 0; w < placement.num_workers; w++) {
    const auto& ranking = placement.rankings[w];
    for (int i = 0; i < ranking.size(); i++) {
      ASSIGN_OR_RETURN(const int owner, load_balancer.FeatureOwner(ranking[i]));
      if (owner == w) {
        return absl::InvalidArgumentError(absl::StrCat(
            "column placement line ", placement.ranking_lines[w][i], ": worker ",
            w, " ranks column \"", data_spec.columns(ranking[i]).name(),
            "\", which it owns"));
      }
    }
    ASSIGN_OR_RETURN(const auto candidates, ReplicaCandidates(
                                                w, data_spec, features, load_balancer));
    const int needed = NumColumnReplicas(replication, candidates.size());
    if (ranking.size() < needed) {
      return absl::InvalidArgumentError(absl::Substitute(
          "column placement: worker $0 ranks $1 columns, column_replication $2 "
          "needs lround($2 * $3 candidates) = $4",
          w, ranking.size(), replication, candidates.size(), needed));
    }
  }
  return absl::OkStatus();
}

absl::StatusOr<std::vector<std::vector<int>>> RandomReplicaRankings(
    const int64_t seed, const dataset::proto::DataSpecification& data_spec,
    const std::vector<int>& features,
    const distributed_decision_tree::LoadBalancer& load_balancer) {
  std::vector<std::vector<int>> rankings(load_balancer.NumWorkers());
  for (int worker_idx = 0; worker_idx < rankings.size(); worker_idx++) {
    ASSIGN_OR_RETURN(auto candidates, ReplicaCandidates(worker_idx, data_spec,
                                                        features, load_balancer));
    // Own stream per (seed, worker): the training stream is left untouched.
    std::seed_seq seed_seq{static_cast<uint32_t>(seed),
                           static_cast<uint32_t>(seed >> 32),
                           static_cast<uint32_t>(worker_idx), 0x7e91u};
    utils::RandomEngine rnd(seed_seq);
    // Randomly shuffle candidates, to ensure random col selection
    std::shuffle(candidates.begin(), candidates.end(), rnd);
    // Ariel: understanding std::move below
    //  std::vector has metadata (handle) (start, end-of-used, end-of-allocated). This is in stack (scope-lifespan)
    //  it also has buffer: the actual contiguous ints. This is on heap - doesn't depend on scope. cycled by malloc/free
    // candidates (stack)            heap
    // [start | end | cap]  ──────►  [3, 17, 42, 88, ...]
    // The buffer is owned by the handle: when the handle dies, buffer is destructed

    // std::move only copies the handle to replicas[worker_idx]'s handle, and nulls out candidates

    // This is the C++ equivalent of python's a = [list_of_stuff] and b=a. b is a reference copy to a
    // can't use auto& sth = candidates (a reference copy) bcs. candidates will only live until scope, then get destructed
    //    sth will become undefined
    rankings[worker_idx] = std::move(candidates);
  }
  return rankings;
}

absl::Status SetReplicasFromRankings(
    const float replication, const std::vector<std::vector<int>>& rankings,
    const dataset::proto::DataSpecification& data_spec,
    const std::vector<int>& features,
    distributed_decision_tree::LoadBalancer* load_balancer) {
  const int num_workers = load_balancer->NumWorkers();
  if (rankings.size() != num_workers) {
    return absl::InternalError("One replica ranking per worker expected");
  }
  std::vector<std::vector<int>> replicas(num_workers);
  std::string log;
  for (int worker_idx = 0; worker_idx < num_workers; worker_idx++) {
    int num_owned = 0;
    ASSIGN_OR_RETURN(const auto candidates,
                     ReplicaCandidates(worker_idx, data_spec, features,
                                       *load_balancer, &num_owned));
    const int num_replicas = NumColumnReplicas(replication, candidates.size());
    const auto& ranking = rankings[worker_idx];
    if (ranking.size() < num_replicas) {
      return absl::InternalError("Replica ranking shorter than its prefix");
    }
    replicas[worker_idx].assign(ranking.begin(), ranking.begin() + num_replicas);
    // SubstituteAndAppend == printf
    absl::SubstituteAndAppend(&log, "\tworker $0: $1 owned + $2 replicated\n",
                              worker_idx, num_owned, num_replicas);
  }
  // here the buffer gets moved.
  // Ariel: the benefit of going through the code: this is a (tiny) wasted copy
  RETURN_IF_ERROR(load_balancer->SetReplicas(std::move(replicas)));
  LOG(INFO) << "Column replication " << replication
            << " (numerical columns per worker):\n"
            << log;
  return absl::OkStatus();
}

absl::StatusOr<std::string> FormatColumnPlacement(
    const std::vector<std::vector<int>>& rankings,
    const dataset::proto::DataSpecification& data_spec,
    const distributed_decision_tree::LoadBalancer& load_balancer,
    const absl::string_view comment) {
  auto name = [&](int col) -> absl::StatusOr<absl::string_view> {
    const auto& n = data_spec.columns(col).name();
    if (n.find_first_of("\t\r\n") != std::string::npos) {
      return absl::InvalidArgumentError(absl::StrCat(
          "column placement: column name \"", n, "\" holds a tab or newline"));
    }
    return n;
  };
  std::string out = absl::StrCat(kColumnPlacementHeader, "\n# ", comment, "\n",
                                 "num_workers\t", load_balancer.NumWorkers(), "\n");
  for (int w = 0; w < load_balancer.NumWorkers(); w++) {
    for (const int col : load_balancer.FeaturesPerWorker(w)) {
      ASSIGN_OR_RETURN(const auto n, name(col));
      absl::StrAppend(&out, "owner\t", w, "\t", n, "\n");
    }
  }
  for (int w = 0; w < rankings.size(); w++) {
    for (int rank = 0; rank < rankings[w].size(); rank++) {
      ASSIGN_OR_RETURN(const auto n, name(rankings[w][rank]));
      absl::StrAppend(&out, "replica\t", w, "\t", rank, "\t", n, "\n");
    }
  }
  return out;
}

}  // namespace internal
}  // namespace distributed_gradient_boosted_trees
}  // namespace model
}  // namespace yggdrasil_decision_forests
