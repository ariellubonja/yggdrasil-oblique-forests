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

#include "yggdrasil_decision_forests/learner/decision_tree/oblique.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <random>
#include <type_traits>
#include <utility>
#include <vector>

#include "absl/container/btree_set.h"
#include "absl/log/log.h"
#include "absl/random/distributions.h"
#include "absl/random/random.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/types/span.h"
#include "Eigen/Dense"
#include "Eigen/Eigenvalues"
#include "yggdrasil_decision_forests/dataset/data_spec.pb.h"
#include "yggdrasil_decision_forests/dataset/types.h"
#include "yggdrasil_decision_forests/dataset/vertical_dataset.h"
#include "yggdrasil_decision_forests/learner/abstract_learner.pb.h"
#include "yggdrasil_decision_forests/learner/decision_tree/decision_tree.pb.h"
#include "yggdrasil_decision_forests/learner/decision_tree/label.h"
#include "yggdrasil_decision_forests/learner/decision_tree/training.h"
#include "yggdrasil_decision_forests/learner/decision_tree/utils.h"
#include "yggdrasil_decision_forests/model/decision_tree/decision_tree.pb.h"
#include "yggdrasil_decision_forests/utils/logging.h"
#include "yggdrasil_decision_forests/utils/parallel_chrono.h"
#include "yggdrasil_decision_forests/utils/random.h"

namespace yggdrasil_decision_forests {
namespace model {
namespace decision_tree {

namespace {
using std::is_same;

using Projection = internal::Projection;
using ProjectionEvaluator = internal::ProjectionEvaluator;
using LDACache = internal::LDACache;

// Sample the number of features to use in the condition. If
// `exclude_single_feature` is true, use rejection sampling to make sure
// at least 2 features are used.
size_t SampleNumSelectedFeatures(std::binomial_distribution<size_t>& binom,
                                 const bool exclude_single_feature,
                                 utils::RandomEngine* random) {
  if (!exclude_single_feature) {
    return binom(*random);
  }
  // Note: Simply cutting the distribution at 2 creates unwanted concentration
  // around 2.
  constexpr size_t kMinNumFeatures = 2;
  DCHECK_GE(binom.t(), kMinNumFeatures);
  constexpr int kMaxNumAttempts = 100;
  for (int attempt_idx = 0; attempt_idx < kMaxNumAttempts; attempt_idx++) {
    if (const size_t k = binom(*random); k >= kMinNumFeatures) {
      return k;
    }
  }
  return kMinNumFeatures;
}

}  // namespace

namespace internal {

// Per-thread reusable ProjectionEvaluator: it depends only on (dataset,
// numerical_features), constant across nodes under GLOBAL_IMPUTATION, so the
// per-node rebuild is pure kFindObliqueSetup waste. Never cached under
// RANDOM_LOCAL_IMPUTATION, whose per-node datasets can alias a freed address.
class ProjectionEvaluatorCache {
 public:
  ProjectionEvaluator& Get(
      const dataset::VerticalDataset& train_dataset,
      const google::protobuf::RepeatedField<int32_t>& numerical_features,
      const bool reusable_dataset) {
    const bool cache_hit =
        reusable_dataset && evaluator_.has_value() &&
        train_dataset_ == &train_dataset &&
        nrow_ == static_cast<int64_t>(train_dataset.nrow()) &&
        numerical_features_.size() ==
            static_cast<size_t>(numerical_features.size()) &&
        std::equal(numerical_features_.begin(), numerical_features_.end(),
                   numerical_features.begin());
    if (!cache_hit) {
      evaluator_.emplace(train_dataset, numerical_features);
      if (reusable_dataset) {
        train_dataset_ = &train_dataset;
        nrow_ = static_cast<int64_t>(train_dataset.nrow());
        numerical_features_.assign(numerical_features.begin(),
                                   numerical_features.end());
      } else {
        train_dataset_ = nullptr;
        nrow_ = -1;
        numerical_features_.clear();
      }
    }
    return *evaluator_;
  }

 private:
  std::optional<ProjectionEvaluator> evaluator_;
  const dataset::VerticalDataset* train_dataset_ = nullptr;
  int64_t nrow_ = -1;
  std::vector<int32_t> numerical_features_;
};

}  // namespace internal

namespace {

ProjectionEvaluator& GetProjectionEvaluator(
    const dataset::VerticalDataset& train_dataset,
    const model::proto::TrainingConfigLinking& config_link,
    const proto::DecisionTreeTrainingConfig& dt_config,
    SplitterPerThreadCache* cache) {
  if (cache->projection_evaluator_cache == nullptr) {
    cache->projection_evaluator_cache =
        std::make_shared<internal::ProjectionEvaluatorCache>();
  }
  const bool reusable_dataset =
      dt_config.missing_value_policy() ==
      proto::DecisionTreeTrainingConfig::GLOBAL_IMPUTATION;
  return cache->projection_evaluator_cache->Get(
      train_dataset, config_link.numerical_features(), reusable_dataset);
}

}  // namespace

template <typename T>
std::vector<T> Extract(const std::vector<T>& values,
                       const absl::Span<const UnsignedExampleIdx> selected) {
  if (values.empty()) {
    return {};
  }
  std::vector<T> extracted(selected.size());
  for (size_t selected_idx = 0; selected_idx < selected.size();
       selected_idx++) {
    extracted[selected_idx] = values[selected[selected_idx]];
  }
  return extracted;
}

template std::vector<int32_t> Extract<int32_t>(
    const std::vector<int32_t>& values,
    const absl::Span<const UnsignedExampleIdx> selected);

template std::vector<float> Extract<float>(
    const std::vector<float>& values,
    const absl::Span<const UnsignedExampleIdx> selected);

std::vector<int32_t> ExtractLabels(
    const ClassificationLabelStats& labels,
    const absl::Span<const UnsignedExampleIdx> selected) {
  return Extract(labels.label_data, selected);
}

std::vector<float> ExtractLabels(
    const RegressionLabelStats& labels,
    const absl::Span<const UnsignedExampleIdx> selected) {
  return Extract(labels.label_data, selected);
}

GradientAndHessian ExtractLabels(
    const RegressionHessianLabelStats& labels,
    const absl::Span<const UnsignedExampleIdx> selected) {
  return {/*.gradient_data =*/Extract(labels.gradient_data, selected),
          /*.hessian_data =*/Extract(labels.hessian_data, selected)};
}

int GetNumProjections(const proto::DecisionTreeTrainingConfig& dt_config,
                      const int num_numerical_features) {
  if (num_numerical_features <= 1) {
    // Note: if there is only one feature, all the projections are the same.
    return 1;
  }
  const int max_num_projections =
      dt_config.sparse_oblique_split().max_num_projections();

  const int min_num_projections =
      std::min(dt_config.sparse_oblique_split().min_num_projections(),
               num_numerical_features);

  const int target_num_projections =
      0.5 + std::ceil(std::pow(
                num_numerical_features,
                dt_config.sparse_oblique_split().num_projections_exponent()));

  return std::max(std::min(target_num_projections, max_num_projections),
                  min_num_projections);
}

template <typename LabelStats>
absl::StatusOr<bool> FindBestConditionSparseObliqueTemplate(
    const dataset::VerticalDataset& train_dataset,
    const absl::Span<const UnsignedExampleIdx> selected_examples,
    const std::vector<float>& weights,
    const model::proto::TrainingConfig& config,
    const model::proto::TrainingConfigLinking& config_link,
    const proto::DecisionTreeTrainingConfig& dt_config,
    const proto::Node& parent, const InternalTrainConfig& internal_config,
    const LabelStats& label_stats,
    const std::optional<int>& override_num_projections,
    const NodeConstraints& constraints, proto::NodeCondition* best_condition,
    utils::RandomEngine* random, SplitterPerThreadCache* cache,
    const int first_projection_idx) {
  if (!weights.empty()) {
    DCHECK_EQ(weights.size(), train_dataset.nrow());
  }

  if (config_link.numerical_features().empty()) {
    return false;
  }
  const auto& oblique_config = dt_config.sparse_oblique_split();
  const size_t num_numerical_features = config_link.numerical_features_size();

  if (oblique_config.include_axis_aligned_splits() &&
      (num_numerical_features == 1 || oblique_config.max_num_features() == 1)) {
    // Each oblique split can only have a single feature; this is already
    // covered by the axis-aligned splits.
    return false;
  }

  // Effective number of projections to test.
  int num_projections;
  if (override_num_projections.has_value()) {
    num_projections = override_num_projections.value();
  } else {
    num_projections = GetNumProjections(dt_config, num_numerical_features);
  }

  const float projection_density = std::clamp(
      oblique_config.projection_density_factor() / num_numerical_features, 0.f,
      1.f);

  // Best and current projections.
  Projection best_projection;
  float best_threshold;
  Projection current_projection;
  auto& projection_values = cache->projection_values;

  CHRONO_BEGIN_COARSE(find_oblique_setup);
  ProjectionEvaluator& projection_evaluator =
      GetProjectionEvaluator(train_dataset, config_link, dt_config, cache);

  // Ariel: labels are densified here, once per projection
  // TODO: Cache.
  const auto selected_labels = ExtractLabels(label_stats, selected_examples);
  std::vector<float> selected_weights;
  if (!weights.empty()) {
    selected_weights = Extract(weights, selected_examples);
  }

  std::vector<UnsignedExampleIdx> dense_example_idxs(selected_examples.size());
  std::iota(dense_example_idxs.begin(), dense_example_idxs.end(), 0);
  CHRONO_END_COARSE(find_oblique_setup,
             ::yggdrasil_decision_forests::chrono_prof::kFindObliqueSetup);

  /* #region Dynamic histogram downgrade */
  // Per-node downgrade for the DYNAMIC_* split types: below
  // dynamic_split_threshold examples, sorting beats histogramming, so go EXACT.
  // Ariel: default 250, tuned on trunk_3000000_x_4096; retune if histo speeds up.
  proto::DecisionTreeTrainingConfig dynamic_dt_config = dt_config;
  const auto split_type = dt_config.numerical_split().type();
  const bool is_dynamic_histogram =
      split_type == proto::NumericalSplit::DYNAMIC_RANDOM_HISTOGRAM ||
      split_type == proto::NumericalSplit::DYNAMIC_EQUAL_WIDTH_HISTOGRAM;
  if (is_dynamic_histogram) {
    const int dynamic_split_threshold =
        dt_config.sparse_oblique_split().dynamic_split_threshold();
    if (dynamic_split_threshold >= 0 &&
        dense_example_idxs.size() <
            static_cast<size_t>(dynamic_split_threshold)) {
      dynamic_dt_config.mutable_numerical_split()->set_type(
          proto::NumericalSplit::EXACT);
    }
  }
  /* #endregion */

  /* #region Symmetric & other AP methods */
#if defined(SYMMETRIC_OPTIMIZED) || defined(OBLIQUE_CPU_PRECOMPUTED_PROJECTIONS)
  // Fused CPU Apply: when GrowTreeLocalBFS pre-computed this node's slab, skip
  // SampleProjection + Evaluate and split-search directly over its slices (one
  // per projection, length rows_n).
  const bool has_precomputed_projected =
      !internal_config.precomputed_projected_values.empty() &&
      internal_config.depthwise_projection_defs != nullptr &&
      internal_config.depthwise_monotonic != nullptr;
  if (has_precomputed_projected) {
    const auto& depth_projs = *internal_config.depthwise_projection_defs;
    const auto& depth_mono = *internal_config.depthwise_monotonic;
    const size_t rows_n = selected_examples.size();
    const size_t num_projs = depth_projs.size();
    const float* slab = internal_config.precomputed_projected_values.data();
    for (size_t proj_idx = 0; proj_idx < num_projs; ++proj_idx) {
      if (depth_projs[proj_idx].empty()) continue;
      const absl::Span<const float> values_span =
          absl::MakeConstSpan(slab + proj_idx * rows_n, rows_n);
      ASSIGN_OR_RETURN(
          const auto result,
          EvaluateProjection(dynamic_dt_config, label_stats, dense_example_idxs,
                             selected_weights, selected_labels, values_span,
                             internal_config,
                             depth_projs[proj_idx].front().attribute_idx,
                             constraints, depth_mono[proj_idx], best_condition,
                             cache, random));
      if (result == SplitSearchResult::kBetterSplitFound) {
        best_projection = depth_projs[proj_idx];
        best_threshold =
            best_condition->condition().higher_condition().threshold();
      }
    }
  }
#if defined(DEPTHWISE_1_PASS) && !defined(DW1_COLWALK_CONTROL)
  // Cold node under the DW1 hot gate: sampled by the driver but left out of the
  // fused kernel, so use the stock kernel here (the main loop would re-sample
  // and consume the RNG twice). Same fp32 order as fused => bit-identical.
  else if (internal_config.depthwise_projection_defs != nullptr &&
           internal_config.depthwise_monotonic != nullptr) {
    const auto& depth_projs = *internal_config.depthwise_projection_defs;
    const auto& depth_mono = *internal_config.depthwise_monotonic;
    for (size_t proj_idx = 0; proj_idx < depth_projs.size(); ++proj_idx) {
      if (depth_projs[proj_idx].empty()) continue;
      RETURN_IF_ERROR(projection_evaluator.Evaluate(
          depth_projs[proj_idx], selected_examples, &projection_values));
      ASSIGN_OR_RETURN(
          const auto result,
          EvaluateProjection(dynamic_dt_config, label_stats, dense_example_idxs,
                             selected_weights, selected_labels,
                             projection_values, internal_config,
                             depth_projs[proj_idx].front().attribute_idx,
                             constraints, depth_mono[proj_idx], best_condition,
                             cache, random));
      if (result == SplitSearchResult::kBetterSplitFound) {
        best_projection = depth_projs[proj_idx];
        best_threshold =
            best_condition->condition().higher_condition().threshold();
      }
    }
  }
#endif  // DEPTHWISE_1_PASS && !DW1_COLWALK_CONTROL
  else
#endif
  {
/* #endregion */


  // User's original sketch, kept for reference. Superseded by the virtual-worker code below.
//   // Distributed SPO column-replication can be expressed as biased single-machine SPO
//   //  sampling, provided the dataset fits on 1 machine.
//   // Experimental. Following math in Dist SPO paper destined for KDD27
//   if (biased_sampling) {
//     // Placeholder variables - need to include in the harness or fetch
//     float replication_factor = 0.1;
//     int n_workers = 16;
//     int n_features = features.size();
//
//     // choice of 'Random', 'Prior Model', etc. Leave implementing others for later
//     std::string replication_strategy = 'Random';
//
//     // Random - any column is equally likely to be 'replicated'
//
//     // The goal is to have a method mathematically identical to Dist SPO w/ Col-Rep
//     // These need to remain fixed across training. Can't do this per-node
//     // Maybe do this in constructor, or pre-Main Loop section
//     if (replication_strategy == 'Random') {
//       // TODO ensure replicated_columns is unique set
//
//       // build set of replicated features
//       replicated_columns = [];
//       for w_i in workers {
//         // Floyds would need to change if replication_strategy != 'Random'
//         replicated_columns.append(FloydsSampler(sample int(r * w_i.features()) from  w_i.features()));
//         // TODO need to think about duplicates. does Floyds allow duplicates?
//       }
//       
//       // "Copy" replicated features to all Workers
//       for w_i in workers {
//         w_i.features += replicated_columns;
//       }
//
//       assert each worker contains F/W + (W-1) * r * F/W 
//
//
//       // SampleProjections as normal from virtual worker W_i.
//       // Pass projections along to ApplyProjection
//     }
//
//     
//
//     // Alternatively, pass per-feature weights to SampleProjection
//     // Goal: post-SampleProjection, method should be unchanged
//   }

  // Virtual workers: node-wide projection g belongs to worker vw_idx while
  // g < vw_end, worker 0's share first. P is the node total even when this
  // call runs one chunk (override_num_projections) starting at g = first.
  const auto& virtual_workers = oblique_config.virtual_workers();
  const int num_virtual_workers = virtual_workers.size();
  int vw_total = 0;
  int vw_idx = 0;
  int vw_end = 0;
  if (num_virtual_workers > 0) {
    vw_total = GetNumProjections(dt_config, num_numerical_features);
    vw_end = internal::VirtualWorkerProjections(vw_total, num_virtual_workers,
                                                /*worker=*/0);
  }

// MAIN LOOP
  for (int projection_idx = 0; projection_idx < num_projections;
       projection_idx++) {
    // Virtual workers only swap the candidate columns and the density.
    absl::Span<const int> sample_features = config_link.numerical_features();
    float sample_density = projection_density;
    if (num_virtual_workers > 0) {
      const int global_idx = first_projection_idx + projection_idx;
      while (vw_idx < num_virtual_workers && global_idx >= vw_end) {
        if (++vw_idx < num_virtual_workers) {
          vw_end += internal::VirtualWorkerProjections(
              vw_total, num_virtual_workers, vw_idx);
        }
      }
      if (vw_idx >= num_virtual_workers) {
        return absl::InternalError(
            "Virtual workers: projection index past the node's total");
      }
      const auto& columns = virtual_workers[vw_idx].columns();
      if (columns.empty()) continue;  // As a worker without local columns.
      sample_features = absl::MakeConstSpan(columns.data(), columns.size());
      sample_density = std::clamp(oblique_config.projection_density_factor() /
                                      static_cast<float>(columns.size()),
                                  0.f, 1.f);
    }
    // Generate a current_projection.
    int8_t monotonic_direction;
    {
      CHRONO_SCOPE_COARSE(
          ::yggdrasil_decision_forests::chrono_prof::kSampleProjection);
      SampleProjection(sample_features, dynamic_dt_config,
                       train_dataset.data_spec(), config_link, sample_density,
                       &current_projection, &monotonic_direction, random,
                       /*exclude_single_feature=*/
                       oblique_config.include_axis_aligned_splits());
    }
    if (num_virtual_workers > 0) {
      if (const auto* hook = internal::VirtualWorkerProjectionHook()) {
        (*hook)(current_projection);
      }
    }

    // Pre-compute the result of the current_projection.
    RETURN_IF_ERROR(projection_evaluator.Evaluate(
        current_projection, selected_examples, &projection_values));

    ASSIGN_OR_RETURN(
        const auto result,
        EvaluateProjection(
            dynamic_dt_config, label_stats, dense_example_idxs,
            selected_weights, selected_labels, projection_values,
            internal_config, current_projection.front().attribute_idx,
            constraints, monotonic_direction, best_condition, cache, random));

    if (result == SplitSearchResult::kBetterSplitFound) {
      best_projection = current_projection;
      best_threshold =
          best_condition->condition().higher_condition().threshold();
    }
  }
  }

  // Update with the actual current_projection definition.
  if (!best_projection.empty()) {
    RETURN_IF_ERROR(SetCondition(best_projection, best_threshold,
                                 train_dataset.data_spec(), best_condition));
    return true;
  }

  return false;
}

absl::Status SolveLDA(const proto::DecisionTreeTrainingConfig& dt_config,
                      const ProjectionEvaluator& projection_evaluator,
                      const std::vector<int>& selected_features,
                      const int num_classes, const std::vector<int32_t>& labels,
                      const std::vector<float>& weights, Projection* projection,
                      utils::RandomEngine* random) {
  // TODO: Cache.
  LDACache lda_cache;
  RETURN_IF_ERROR(lda_cache.ComputeClassification(
      dt_config, projection_evaluator, selected_features, num_classes, labels,
      weights));
  const auto& sb = lda_cache.FullSB();
  const auto& sw = lda_cache.FullSW();
  const int num_features = selected_features.size();
  const Eigen::Map<const Eigen::MatrixXd> eg_sw(sw.data(), num_features,
                                                num_features);
  const Eigen::Map<const Eigen::MatrixXd> eg_sb(sb.data(), num_features,
                                                num_features);

  // Inverse the SW matrice.
  Eigen::PartialPivLU<Eigen::MatrixXd> invert_solver(eg_sw);
  if (invert_solver.determinant() == 0) {
    // The matrix is not invertible.
    return absl::OkStatus();
  }
  const auto eg_w = invert_solver.inverse() * eg_sb;

  // Get the eigenvalues / vectors.
  Eigen::EigenSolver<Eigen::MatrixXd> eigen_solver(eg_w, true);

  if (eigen_solver.info() != Eigen::Success) {
    return absl::OkStatus();
  }

  const auto& eigenvalues = eigen_solver.eigenvalues();
  const auto& eigenvectors = eigen_solver.eigenvectors();

  // Get the largest eigenvalue / vector.
  int arg_abs_max = -1;
  double abs_max = 0;
  for (int i = 0; i < num_features; i++) {
    const auto value = std::abs(eigenvalues(i).real());
    if (value > abs_max) {
      arg_abs_max = i;
      abs_max = value;
    }
  }
  if (arg_abs_max == -1) {
    return absl::OkStatus();
  }

  // Convert the top eigen vector into a projection.
  projection->clear();
  for (int i = 0; i < num_features; i++) {
    const float vector = eigenvectors(i, arg_abs_max).real();
    if (vector == 0) {
      continue;
    }
    projection->push_back({selected_features[i], vector});
  }

  return absl::OkStatus();
}

struct ScoreAndThreshold {
  float score;
  float threhsold;
};

template <typename LabelStats, typename Labels>
absl::StatusOr<SplitSearchResult> EvaluateProjection(
    const proto::DecisionTreeTrainingConfig& dt_config,
    const LabelStats& label_stats,
    const absl::Span<const UnsignedExampleIdx> dense_example_idxs,
    const std::vector<float>& selected_weights, const Labels& selected_labels,
    const absl::Span<const float> projection_values,
    const InternalTrainConfig& internal_config, const int first_attribute_idx,
    const NodeConstraints& constraints, int8_t monotonic_direction,
    proto::NodeCondition* condition, SplitterPerThreadCache* cache,
    utils::RandomEngine* random) {
  CHRONO_SCOPE_COARSE(::yggdrasil_decision_forests::chrono_prof::kEvaluateProj);
  InternalTrainConfig effective_internal_config = internal_config;
  effective_internal_config.override_sorting_strategy =
      proto::DecisionTreeTrainingConfig::Internal::SortingStrategy::
          DecisionTreeTrainingConfig_Internal_SortingStrategy_IN_NODE;

  const UnsignedExampleIdx min_num_obs =
      dt_config.in_split_min_examples_check() ? dt_config.min_examples() : 1;

  // Projection are never missing.
  const float na_replacement = 0;
#ifndef NDEBUG
  for (const float v : projection_values) {
    DCHECK(!std::isnan(v));
  }
#endif

  // Find a good split in the current_projection.
  SplitSearchResult result;
  if constexpr (is_same<LabelStats, ClassificationLabelStats>::value) {
    // Histogram-based split types go to the histogram finder, EXACT to the
    // sort-based Cart path. Only the histogram path needs a non-null `random`
    // (EXACT callers such as vector_sequence.cc pass nullptr).
    if (dt_config.numerical_split().type() ==
        proto::NumericalSplit::EXACT) {
      ASSIGN_OR_RETURN(
          result,
          FindSplitLabelClassificationFeatureNumericalCart(
              dense_example_idxs, selected_weights, projection_values,
              selected_labels, label_stats.num_label_classes, na_replacement,
              min_num_obs, dt_config, label_stats.label_distribution,
              first_attribute_idx, effective_internal_config, condition,
              cache));
    } else {
      DCHECK(random != nullptr)
          << "EvaluateProjection: histogram split type "
          << dt_config.numerical_split().type()
          << " requires a non-null RandomEngine.";
      ASSIGN_OR_RETURN(
          result,
          FindSplitLabelClassificationFeatureNumericalHistogram(
              dense_example_idxs, selected_weights, projection_values,
              selected_labels, label_stats.num_label_classes, na_replacement,
              min_num_obs, dt_config, label_stats.label_distribution,
              first_attribute_idx, random, condition));
    }
  } else if constexpr (is_same<LabelStats,
                               RegressionHessianLabelStats>::value) {
    // No histogram variant exists for hessian splits, so hessian gain always
    // takes the sort-based Cart path whatever the numerical split type is.
    if (!selected_weights.empty()) {
      ASSIGN_OR_RETURN(
          result,
          FindSplitLabelHessianRegressionFeatureNumericalCart<
              /*weighted=*/true>(
              dense_example_idxs, selected_weights, projection_values,
              selected_labels.gradient_data, selected_labels.hessian_data,
              na_replacement, min_num_obs, dt_config, label_stats.sum_gradient,
              label_stats.sum_hessian, label_stats.sum_weights,
              first_attribute_idx, effective_internal_config, constraints,
              monotonic_direction, condition, cache));

    } else {
      ASSIGN_OR_RETURN(
          result,
          FindSplitLabelHessianRegressionFeatureNumericalCart<
              /*weighted=*/false>(
              dense_example_idxs, selected_weights, projection_values,
              selected_labels.gradient_data, selected_labels.hessian_data,
              na_replacement, min_num_obs, dt_config, label_stats.sum_gradient,
              label_stats.sum_hessian, label_stats.sum_weights,
              first_attribute_idx, effective_internal_config, constraints,
              monotonic_direction, condition, cache));
    }
  } else if constexpr (is_same<LabelStats, RegressionLabelStats>::value) {
    // Same routing as classification. This is the branch GBT takes (it trains
    // regression trees on gradients); before the routing existed, a histogram
    // split type silently ran EXACT on every node.
    if (dt_config.numerical_split().type() != proto::NumericalSplit::EXACT) {
      DCHECK(random != nullptr)
          << "EvaluateProjection: histogram split type "
          << dt_config.numerical_split().type()
          << " requires a non-null RandomEngine.";
      if (!selected_weights.empty()) {
        ASSIGN_OR_RETURN(
            result,
            FindSplitLabelRegressionFeatureNumericalHistogram<
                /*weighted=*/true>(
                dense_example_idxs, selected_weights, projection_values,
                selected_labels, na_replacement, min_num_obs, dt_config,
                label_stats.label_distribution, first_attribute_idx, random,
                condition));
      } else {
        ASSIGN_OR_RETURN(
            result,
            FindSplitLabelRegressionFeatureNumericalHistogram<
                /*weighted=*/false>(
                dense_example_idxs, selected_weights, projection_values,
                selected_labels, na_replacement, min_num_obs, dt_config,
                label_stats.label_distribution, first_attribute_idx, random,
                condition));
      }
    } else if (!selected_weights.empty()) {
      ASSIGN_OR_RETURN(
          result,
          FindSplitLabelRegressionFeatureNumericalCart</*weighted=*/true>(
              dense_example_idxs, selected_weights, projection_values,
              selected_labels, na_replacement, min_num_obs, dt_config,
              label_stats.label_distribution, first_attribute_idx,
              effective_internal_config, condition, cache));
    } else {
      ASSIGN_OR_RETURN(
          result,
          FindSplitLabelRegressionFeatureNumericalCart</*weighted=*/false>(
              dense_example_idxs, selected_weights, projection_values,
              selected_labels, na_replacement, min_num_obs, dt_config,
              label_stats.label_distribution, first_attribute_idx,
              effective_internal_config, condition, cache));
    }
  } else {
    static_assert(!is_same<LabelStats, LabelStats>::value, "Not implemented.");
  }

  return result;
}

template absl::StatusOr<SplitSearchResult>
EvaluateProjection<ClassificationLabelStats, std::vector<int32_t>>(
    const proto::DecisionTreeTrainingConfig& dt_config,
    const ClassificationLabelStats& label_stats,
    const absl::Span<const UnsignedExampleIdx> dense_example_idxs,
    const std::vector<float>& selected_weights,
    const std::vector<int32_t>& selected_labels,
    const absl::Span<const float> projection_values,
    const InternalTrainConfig& internal_config, const int first_attribute_idx,
    const NodeConstraints& constraints, int8_t monotonic_direction,
    proto::NodeCondition* condition, SplitterPerThreadCache* cache,
    utils::RandomEngine* random);

template absl::StatusOr<SplitSearchResult>
EvaluateProjection<RegressionLabelStats, std::vector<float>>(
    const proto::DecisionTreeTrainingConfig& dt_config,
    const RegressionLabelStats& label_stats,
    const absl::Span<const UnsignedExampleIdx> dense_example_idxs,
    const std::vector<float>& selected_weights,
    const std::vector<float>& selected_labels,
    const absl::Span<const float> projection_values,
    const InternalTrainConfig& internal_config, const int first_attribute_idx,
    const NodeConstraints& constraints, int8_t monotonic_direction,
    proto::NodeCondition* condition, SplitterPerThreadCache* cache,
    utils::RandomEngine* random);

template absl::StatusOr<SplitSearchResult>
EvaluateProjection<RegressionHessianLabelStats, GradientAndHessian>(
    const proto::DecisionTreeTrainingConfig& dt_config,
    const RegressionHessianLabelStats& label_stats,
    const absl::Span<const UnsignedExampleIdx> dense_example_idxs,
    const std::vector<float>& selected_weights,
    const GradientAndHessian& selected_labels,
    const absl::Span<const float> projection_values,
    const InternalTrainConfig& internal_config, const int first_attribute_idx,
    const NodeConstraints& constraints, int8_t monotonic_direction,
    proto::NodeCondition* condition, SplitterPerThreadCache* cache,
    utils::RandomEngine* random);

template <typename LabelStats, typename Labels>
absl::Status EvaluateProjectionAndSetCondition(
    const dataset::proto::DataSpecification& dataspec,
    const proto::DecisionTreeTrainingConfig& dt_config,
    const LabelStats& label_stats,
    const absl::Span<const UnsignedExampleIdx> dense_example_idxs,
    const std::vector<float>& selected_weights, const Labels& selected_labels,
    const absl::Span<const float> projection_values,
    const Projection& projection, const InternalTrainConfig& internal_config,
    const int first_attribute_idx, proto::NodeCondition* condition,
    SplitterPerThreadCache* cache) {
  ASSIGN_OR_RETURN(
      const auto result,
      EvaluateProjection(dt_config, label_stats, dense_example_idxs,
                         selected_weights, selected_labels, projection_values,
                         internal_config, first_attribute_idx,
                         /*constraints=*/{}, /*monotonic_direction=*/0,
                         condition, cache));

  if (result == SplitSearchResult::kBetterSplitFound) {
    RETURN_IF_ERROR(SetCondition(
        projection, condition->condition().higher_condition().threshold(),
        dataspec, condition));
  }
  return absl::OkStatus();
}

template <typename LabelStats, typename Labels>
absl::Status EvaluateMHLDCandidates(
    const dataset::proto::DataSpecification& dataspec,
    const std::vector<std::vector<int>>& candidates,
    const proto::DecisionTreeTrainingConfig& dt_config,
    const LabelStats& label_stats,
    const absl::Span<const UnsignedExampleIdx> dense_example_idxs,
    const std::vector<float>& selected_weights, const Labels& selected_labels,
    const InternalTrainConfig& internal_config,
    const ProjectionEvaluator& projection_evaluator,
    const absl::Span<const UnsignedExampleIdx> selected_examples,
    std::vector<proto::NodeCondition>* conditions,
    SplitterPerThreadCache* cache, utils::RandomEngine* random) {
  // TODO: Multi-thread
  conditions->assign(candidates.size(), {});
  auto& projection_values = cache->projection_values;

  for (int candidate_idx = 0; candidate_idx < candidates.size();
       candidate_idx++) {
    const auto& candidate = candidates[candidate_idx];
    auto& condition = (*conditions)[candidate_idx];

    if (candidate.empty()) {
      return absl::InternalError("No candidates");
    } else if (candidate.size() == 1) {
      const auto attribute_idx = candidate.front();

      // Extract attribute value
      RETURN_IF_ERROR(projection_evaluator.ExtractAttribute(
          attribute_idx, selected_examples, &projection_values));

      RETURN_IF_ERROR(EvaluateProjectionAndSetCondition(
          dataspec, dt_config, label_stats, dense_example_idxs,
          selected_weights, selected_labels, projection_values,
          {{attribute_idx, 1.f}}, internal_config, attribute_idx, &condition,
          cache));
    } else {
      // Find best projection
      Projection projection;
      if constexpr (is_same<LabelStats, ClassificationLabelStats>::value) {
        RETURN_IF_ERROR(SolveLDA(dt_config, projection_evaluator, candidate,
                                 label_stats.num_label_classes, selected_labels,
                                 selected_weights, &projection, random));
      } else {
        return absl::InvalidArgumentError(
            "MHLD Oblique splits only available on classification. Use sparse "
            "oblique splits for other tasks.");
      }

      if (projection.empty()) {
        continue;
      }

      // Compute projection
      RETURN_IF_ERROR(projection_evaluator.Evaluate(
          projection, selected_examples, &projection_values));

      // Evaluate projection quality
      RETURN_IF_ERROR(EvaluateProjectionAndSetCondition(
          dataspec, dt_config, label_stats, dense_example_idxs,
          selected_weights, selected_labels, projection_values, projection,
          internal_config, candidate.front(), &condition, cache));
    }
  }

  return absl::OkStatus();
}

absl::StatusOr<std::vector<int>> SampleAttributes(
    const model::proto::TrainingConfigLinking& config_link,
    const model::proto::TrainingConfig& config,
    const proto::DecisionTreeTrainingConfig& dt_config,
    utils::RandomEngine* random) {
  std::vector<int> candidate_attributes{
      config_link.numerical_features().begin(),
      config_link.numerical_features().end()};

  if (dt_config.mhld_oblique_split().sample_attributes()) {
    std::shuffle(candidate_attributes.begin(), candidate_attributes.end(),
                 *random);

    const int num_attributes_to_test = NumAttributesToTest(
        dt_config, config_link.numerical_features_size(), config.task());
    if (num_attributes_to_test < 0 ||
        num_attributes_to_test > candidate_attributes.size()) {
      return absl::InternalError("Wrong number of attributes to test");
    }

    candidate_attributes.resize(num_attributes_to_test);
    std::sort(candidate_attributes.begin(), candidate_attributes.end());
  }

  return candidate_attributes;
}

template <typename LabelStats>
absl::StatusOr<bool> FindBestConditionMHLDObliqueTemplate(
    const dataset::VerticalDataset& train_dataset,
    const absl::Span<const UnsignedExampleIdx> selected_examples,
    const std::vector<float>& weights,
    const model::proto::TrainingConfig& config,
    const model::proto::TrainingConfigLinking& config_link,
    const proto::DecisionTreeTrainingConfig& dt_config,
    const proto::Node& parent, const InternalTrainConfig& internal_config,
    const LabelStats& label_stats,
    const std::optional<int>& override_num_projections,
    proto::NodeCondition* best_condition, utils::RandomEngine* random,
    SplitterPerThreadCache* cache) {
  if (config_link.numerical_features().empty()) {
    return false;
  }

  ProjectionEvaluator& projection_evaluator =
      GetProjectionEvaluator(train_dataset, config_link, dt_config, cache);

  // TODO: Cache.
  const auto selected_labels = ExtractLabels(label_stats, selected_examples);
  std::vector<float> selected_weights;
  if (!weights.empty()) {
    selected_weights = Extract(weights, selected_examples);
  }

  std::vector<UnsignedExampleIdx> dense_example_idxs(selected_examples.size());
  std::iota(dense_example_idxs.begin(), dense_example_idxs.end(), 0);

  std::vector<int> selected_features;
  ASSIGN_OR_RETURN(std::vector<int> candidate_features,
                   SampleAttributes(config_link, config, dt_config, random));
  std::vector<std::vector<int>> round_candidates;
  std::vector<float> round_scores;
  std::vector<proto::NodeCondition> round_conditions;

  float global_best_score = best_condition->split_score();
  bool found_better_global = false;

  const int num_rounds =
      std::min(static_cast<int>(candidate_features.size()),
               dt_config.mhld_oblique_split().max_num_attributes());

  for (int round_idx = 0; round_idx < num_rounds; round_idx++) {
    if (candidate_features.empty()) {
      // No more features to try.
      continue;
    }

    // Compute the sets of set of features to evaluate.
    round_candidates.clear();
    for (const auto candidate_feature : candidate_features) {
      round_candidates.push_back(selected_features);
      round_candidates.back().push_back(candidate_feature);
      std::sort(round_candidates.back().begin(), round_candidates.back().end());
    }

    // Evaluate
    RETURN_IF_ERROR(EvaluateMHLDCandidates(
        train_dataset.data_spec(), round_candidates, dt_config, label_stats,
        dense_example_idxs, selected_weights, selected_labels, internal_config,
        projection_evaluator, selected_examples, &round_conditions, cache,
        random));
    DCHECK_EQ(round_conditions.size(), round_candidates.size());

    // Find the best local and global projection.
    float round_best_score = 0;
    int round_best_candidate_idx = -1;
    for (int candidate_idx = 0; candidate_idx < round_candidates.size();
         candidate_idx++) {
      const float score = round_conditions[candidate_idx].split_score();

      if (std::isnan(score)) {
        continue;
      }
      if (score > round_best_score) {
        round_best_score = score;
        round_best_candidate_idx = candidate_idx;
      }
      if (score > global_best_score) {
        global_best_score = score;
        *best_condition = round_conditions[candidate_idx];
        found_better_global = true;
      }
    }

    if (round_best_candidate_idx == -1) {
      // No local improvement.
      continue;
    }

    selected_features.push_back(candidate_features[round_best_candidate_idx]);
    candidate_features.erase(candidate_features.begin() +
                             round_best_candidate_idx);
  }

  return found_better_global;
}

absl::StatusOr<bool> FindBestConditionOblique(
    const dataset::VerticalDataset& train_dataset,
    const absl::Span<const UnsignedExampleIdx> selected_examples,
    const std::vector<float>& weights,
    const model::proto::TrainingConfig& config,
    const model::proto::TrainingConfigLinking& config_link,
    const proto::DecisionTreeTrainingConfig& dt_config,
    const proto::Node& parent, const InternalTrainConfig& internal_config,
    const ClassificationLabelStats& label_stats,
    const std::optional<int>& override_num_projections,
    proto::NodeCondition* best_condition, utils::RandomEngine* random,
    SplitterPerThreadCache* cache, const int first_projection_idx) {
  switch (dt_config.split_axis_case()) {
    case proto::DecisionTreeTrainingConfig::kSparseObliqueSplit:
      return FindBestConditionSparseObliqueTemplate<ClassificationLabelStats>(
          train_dataset, selected_examples, weights, config, config_link,
          dt_config, parent, internal_config, label_stats,
          override_num_projections, {}, best_condition, random, cache,
          first_projection_idx);
    case proto::DecisionTreeTrainingConfig::kMhldObliqueSplit:
      return FindBestConditionMHLDObliqueTemplate<ClassificationLabelStats>(
          train_dataset, selected_examples, weights, config, config_link,
          dt_config, parent, internal_config, label_stats,
          override_num_projections, best_condition, random, cache);
    case proto::DecisionTreeTrainingConfig::SPLIT_AXIS_NOT_SET:
    case proto::DecisionTreeTrainingConfig::kAxisAlignedSplit:
      return absl::InvalidArgumentError("Oblique split expected");
  }
}

absl::StatusOr<bool> FindBestConditionOblique(
    const dataset::VerticalDataset& train_dataset,
    const absl::Span<const UnsignedExampleIdx> selected_examples,
    const std::vector<float>& weights,
    const model::proto::TrainingConfig& config,
    const model::proto::TrainingConfigLinking& config_link,
    const proto::DecisionTreeTrainingConfig& dt_config,
    const proto::Node& parent, const InternalTrainConfig& internal_config,
    const RegressionHessianLabelStats& label_stats,
    const std::optional<int>& override_num_projections,
    const NodeConstraints& constraints, proto::NodeCondition* best_condition,
    utils::RandomEngine* random, SplitterPerThreadCache* cache,
    const int first_projection_idx) {
  switch (dt_config.split_axis_case()) {
    case proto::DecisionTreeTrainingConfig::kSparseObliqueSplit:
      return FindBestConditionSparseObliqueTemplate<
          RegressionHessianLabelStats>(
          train_dataset, selected_examples, weights, config, config_link,
          dt_config, parent, internal_config, label_stats,
          override_num_projections, constraints, best_condition, random, cache,
          first_projection_idx);
    case proto::DecisionTreeTrainingConfig::kMhldObliqueSplit:
      return FindBestConditionMHLDObliqueTemplate<RegressionHessianLabelStats>(
          train_dataset, selected_examples, weights, config, config_link,
          dt_config, parent, internal_config, label_stats,
          override_num_projections, best_condition, random, cache);
    case proto::DecisionTreeTrainingConfig::SPLIT_AXIS_NOT_SET:
    case proto::DecisionTreeTrainingConfig::kAxisAlignedSplit:
      return absl::InvalidArgumentError("Oblique split expected");
  }
}

absl::StatusOr<bool> FindBestConditionOblique(
    const dataset::VerticalDataset& train_dataset,
    const absl::Span<const UnsignedExampleIdx> selected_examples,
    const std::vector<float>& weights,
    const model::proto::TrainingConfig& config,
    const model::proto::TrainingConfigLinking& config_link,
    const proto::DecisionTreeTrainingConfig& dt_config,
    const proto::Node& parent, const InternalTrainConfig& internal_config,
    const RegressionLabelStats& label_stats,
    const std::optional<int>& override_num_projections,
    proto::NodeCondition* best_condition, utils::RandomEngine* random,
    SplitterPerThreadCache* cache, const int first_projection_idx) {
  switch (dt_config.split_axis_case()) {
    case proto::DecisionTreeTrainingConfig::kSparseObliqueSplit:
      return FindBestConditionSparseObliqueTemplate<RegressionLabelStats>(
          train_dataset, selected_examples, weights, config, config_link,
          dt_config, parent, internal_config, label_stats,
          override_num_projections, {}, best_condition, random, cache,
          first_projection_idx);
    case proto::DecisionTreeTrainingConfig::kMhldObliqueSplit:
      return FindBestConditionMHLDObliqueTemplate<RegressionLabelStats>(
          train_dataset, selected_examples, weights, config, config_link,
          dt_config, parent, internal_config, label_stats,
          override_num_projections, best_condition, random, cache);
    case proto::DecisionTreeTrainingConfig::SPLIT_AXIS_NOT_SET:
    case proto::DecisionTreeTrainingConfig::kAxisAlignedSplit:
      return absl::InvalidArgumentError("Oblique split expected");
  }
}

namespace internal {

namespace {
const std::function<void(const Projection&)>* virtual_worker_hook = nullptr;
}  // namespace

void SetVirtualWorkerProjectionHookForTesting(
    const std::function<void(const Projection&)>* hook) {
  virtual_worker_hook = hook;
}

const std::function<void(const Projection&)>* VirtualWorkerProjectionHook() {
  return virtual_worker_hook;
}

absl::Status CheckVirtualWorkers(
    const proto::DecisionTreeTrainingConfig& dt_config,
    const model::proto::TrainingConfigLinking& config_link) {
  const auto& oblique_config = dt_config.sparse_oblique_split();
  if (oblique_config.virtual_workers().empty()) {
    return absl::OkStatus();
  }
  if (oblique_config.include_axis_aligned_splits()) {
    return absl::InvalidArgumentError(
        "sparse_oblique_split.virtual_workers does not support "
        "include_axis_aligned_splits=true (distributed SPO refuses it too)");
  }
  int max_column = -1;
  for (const int feature : config_link.numerical_features()) {
    max_column = std::max(max_column, feature);
  }
  // owner_stamp[c]: -1 not a numerical feature, else last worker that listed c.
  std::vector<int> owner_stamp(max_column + 1, -1);
  for (const int feature : config_link.numerical_features()) {
    owner_stamp[feature] = -2;
  }
  bool any_column = false;
  for (int w = 0; w < oblique_config.virtual_workers_size(); w++) {
    for (const int column : oblique_config.virtual_workers(w).columns()) {
      if (column < 0 || column > max_column || owner_stamp[column] == -1) {
        return absl::InvalidArgumentError(absl::StrCat(
            "sparse_oblique_split.virtual_workers[", w, "] lists column ",
            column, ", which is not a NUMERICAL input feature"));
      }
      if (owner_stamp[column] == w) {
        return absl::InvalidArgumentError(
            absl::StrCat("sparse_oblique_split.virtual_workers[", w,
                         "] lists column ", column, " twice"));
      }
      owner_stamp[column] = w;
      any_column = true;
    }
  }
  if (!any_column) {
    return absl::InvalidArgumentError(
        "sparse_oblique_split.virtual_workers: every list is empty");
  }
  return absl::OkStatus();
}

void SampleProjection(const absl::Span<const int>& features,
                      const proto::DecisionTreeTrainingConfig& dt_config,
                      const dataset::proto::DataSpecification& data_spec,
                      const model::proto::TrainingConfigLinking& config_link,
                      const float projection_density,
                      internal::Projection* projection,
                      int8_t* monotonic_direction, utils::RandomEngine* random,
                      const bool exclude_single_feature) {
  *monotonic_direction = 0;
  projection->clear();
  std::uniform_real_distribution<float> unif01;
  std::uniform_real_distribution<float> unif1m1(-1.f, 1.f);
  const auto& oblique_config = dt_config.sparse_oblique_split();

  const auto gen_weight = [&](const int feature) -> float {
    float weight = unif1m1(*random);
    switch (oblique_config.weights_case()) {
      case (proto::DecisionTreeTrainingConfig::SparseObliqueSplit::WeightsCase::
                kBinary): {
        weight = (weight >= 0) ? 1.f : -1.f;
        break;
      }
      case (proto::DecisionTreeTrainingConfig::SparseObliqueSplit::WeightsCase::
                kPowerOfTwo): {
        float sign = (weight >= 0) ? 1.f : -1.f;
        int exponent =
            absl::Uniform<int>(absl::IntervalClosed, *random,
                               oblique_config.power_of_two().min_exponent(),
                               oblique_config.power_of_two().max_exponent());
        weight = sign * std::pow(2, exponent);
        break;
      }
      case (proto::DecisionTreeTrainingConfig::SparseObliqueSplit::WeightsCase::
                kInteger): {
        weight = absl::Uniform(absl::IntervalClosed, *random,
                               oblique_config.integer().minimum(),
                               oblique_config.integer().maximum());
        break;
      }
      default: {
        // Return continuous weights.
        break;
      }
    }

    if (config_link.per_columns_size() > 0 &&
        config_link.per_columns(feature).has_monotonic_constraint()) {
      const bool direction_increasing =
          config_link.per_columns(feature).monotonic_constraint().direction() ==
          model::proto::MonotonicConstraint::INCREASING;
      if (direction_increasing == (weight < 0)) {
        weight = -weight;
      }
      // As soon as one selected feature is monotonic, the oblique split
      // becomes monotonic.
      *monotonic_direction = 1;
    }

    const auto& spec = data_spec.columns(feature).numerical();
    switch (oblique_config.normalization()) {
      case proto::DecisionTreeTrainingConfig::SparseObliqueSplit::NONE:
        return weight;
      case proto::DecisionTreeTrainingConfig::SparseObliqueSplit::
          STANDARD_DEVIATION:
        return weight / std::max(1e-6, spec.standard_deviation());
      case proto::DecisionTreeTrainingConfig::SparseObliqueSplit::MIN_MAX:
        return weight / std::max(1e-6f, spec.max_value() - spec.min_value());
    }
  };

#ifndef NDEBUG  // Keep DCHECK_EQ from for feature : features
  for (const auto feature : features) {
    DCHECK_EQ(data_spec.columns(feature).type(), dataset::proto::NUMERICAL);
  }
#endif

  // Make sure the preconditions for std::binomial_distribution are met.
  DCHECK_GE(projection_density, 0.f);
  DCHECK_LE(projection_density, 1.f);

  std::binomial_distribution<size_t> binom(features.size(), projection_density);

  // Expectation[Binomial(p,projection_density)] = num_selected_features
  const size_t num_selected_features =
      SampleNumSelectedFeatures(binom, exclude_single_feature, random);

  // TODO: Try std::bitmap
  absl::btree_set<size_t> picked_idx;

  // Floyd's sampler to select k indices uniformly
  for (size_t j = features.size() - num_selected_features; j < features.size();
       ++j) {
    size_t t = absl::Uniform<size_t>(*random, 0, j + 1);
    if (!picked_idx.insert(t).second) picked_idx.insert(j);
  }

  projection->reserve(projection_density * features.size());
  // O(k) minimal pass to fill in those indices
  for (const auto idx : picked_idx) {
    projection->push_back({features[idx], gen_weight(features[idx])});
  }

  if (projection->empty()) {
    std::uniform_int_distribution<int> unif_feature_idx(0, features.size() - 1);
    projection->push_back(
        {/*.attribute_idx =*/features[unif_feature_idx(*random)],
         /*.weight =*/1.f});
  } else if (projection->size() == 1) {
    projection->front().weight = 1.f;
  }

  int max_num_features = dt_config.sparse_oblique_split().max_num_features();
  int cur_num_projections = projection->size();

  if (max_num_features > 0 && cur_num_projections > max_num_features) {
    internal::Projection resampled_projection;
    resampled_projection.reserve(max_num_features);
    // For a small number of features, a boolean vector is more efficient.
    // Re-evaluate if this becomes a bottleneck.
    absl::btree_set<size_t> sampled_features;
    // Floyd's sampling algorithm. TODO could reuse this
    for (size_t j = cur_num_projections - max_num_features;
         j < cur_num_projections; j++) {
      // TODO: Try uint32.
      size_t t = absl::Uniform<size_t>(*random, 0, j + 1);
      if (!sampled_features.insert(t).second) {
        // t was already sampled, so insert j instead.
        sampled_features.insert(j);
        resampled_projection.push_back((*projection)[j]);
      } else {
        // t was not yet sampled.
        resampled_projection.push_back((*projection)[t]);
      }
    }
    *projection = std::move(resampled_projection);
  }
}

absl::Status SetCondition(const Projection& projection, const float threshold,
                          const dataset::proto::DataSpecification& dataspec,
                          proto::NodeCondition* condition) {
  if (projection.empty()) {
    return absl::InternalError("Empty projection");
  }
  auto& oblique_condition =
      *condition->mutable_condition()->mutable_oblique_condition();
  oblique_condition.set_threshold(threshold);
  oblique_condition.clear_attributes();
  oblique_condition.clear_weights();
  for (const auto& item : projection) {
    oblique_condition.add_attributes(item.attribute_idx);
    oblique_condition.add_weights(item.weight);
    oblique_condition.add_na_replacements(
        dataspec.columns(item.attribute_idx).numerical().mean());
  }
  condition->set_attribute(projection.front().attribute_idx);
  condition->set_na_value(false);
  return absl::OkStatus();
}

absl::Status LDACache::ComputeClassification(
    const proto::DecisionTreeTrainingConfig& dt_config,
    const ProjectionEvaluator& projection_evaluator,
    const std::vector<int>& selected_features, const int num_classes,
    const std::vector<int32_t>& labels, const std::vector<float>& weights,
    const bool index_features) {
  // Solve a LDA (Linear Discriminant Analysis) using the Eigenvalue
  // decomposition approach.
  //
  // Based on the section 2 of "Revisiting Classical Multiclass Linear
  // Discriminant Analysis with a Novel Prototype-based Interpretable
  // Solution".
  //
  // TODO: Experiment with other approaches. For instance, the singular
  // value decomposition approach.

  const int num_features = selected_features.size();
  size_ = num_features;

  // Compute the mean of the features (globally and per class).
  const int shifted_num_classes = num_classes - 1;  // Ignore class 0.
  DCHECK_GE(shifted_num_classes, 2);
  // TODO: Cache.
  std::vector<double> mean_per_feature(selected_features.size(), 0);
  std::vector<double> mean_per_feature_and_class(
      selected_features.size() * shifted_num_classes, 0);
  std::vector<double> weight_per_class(shifted_num_classes, 0);
  double sum_weights = 0;

  for (std::size_t example_idx = 0; example_idx < labels.size();
       example_idx++) {
    const int32_t shifted_class = labels[example_idx] - 1;
    DCHECK_GE(shifted_class, 0);
    DCHECK_LT(shifted_class, shifted_num_classes);
    const float weight = (weights.empty()) ? 1.f : weights[example_idx];

    sum_weights += weight;
    weight_per_class[shifted_class] += weight;

    for (int feature_idx = 0; feature_idx < num_features; feature_idx++) {
      const float feature_value = projection_evaluator.AttributeValue(
          selected_features[feature_idx], example_idx);

      mean_per_feature[feature_idx] += feature_value * weight;
      mean_per_feature_and_class[feature_idx + shifted_class * num_features] +=
          feature_value * weight;
    }
  }

  if (sum_weights == 0) {
    return absl::InvalidArgumentError("Null weight");
  }

  // Normalize the sums into means.
  DCHECK_GT(sum_weights, 0);
  const double inv_sum_weights = 1. / sum_weights;
  for (int feature_idx = 0; feature_idx < num_features; feature_idx++) {
    mean_per_feature[feature_idx] *= inv_sum_weights;

    for (int shifted_class = 0; shifted_class < shifted_num_classes;
         shifted_class++) {
      if (weight_per_class[shifted_class] == 0) {
        continue;
      }
      mean_per_feature_and_class[feature_idx + shifted_class * num_features] /=
          weight_per_class[shifted_class];
    }
  }

  // Compute Sb
  sb_.assign(num_features * num_features, 0);
  for (int shifted_class = 0; shifted_class < shifted_num_classes;
       shifted_class++) {
    internal::SubtractTransposeMultiplyAdd(
        weight_per_class[shifted_class],
        absl::MakeSpan(mean_per_feature_and_class)
            .subspan(shifted_class * num_features, num_features),
        absl::MakeSpan(mean_per_feature), sb_);
  }

  // Compute Sw
  sw_.assign(num_features * num_features, 0);
  for (std::size_t example_idx = 0; example_idx < labels.size();
       example_idx++) {
    const int shifted_class = labels[example_idx] - 1;
    DCHECK_GE(shifted_class, 0);
    const float weight = (weights.empty()) ? 1.f : weights[example_idx];

    internal::SubtractTransposeMultiplyAdd(
        weight, example_idx, selected_features, projection_evaluator,
        absl::MakeSpan(mean_per_feature_and_class)
            .subspan(shifted_class * num_features, num_features),
        sw_);
  }

  // Help the matrix to be invertible.
  for (int i = 0; i < num_features; i++) {
    sw_[i + num_features * i] += 0.001;
  }

  if (index_features) {
    // Index features.
    const int max_num_features =
        *std::max_element(selected_features.begin(), selected_features.end());
    feature_to_idx_.assign(max_num_features + 1, -1);
    for (int i = 0; i < num_features; i++) {
      feature_to_idx_[selected_features[i]] = i;
    }
  }

  return absl::OkStatus();
}

// Builds the feature mapping. "mapping[i]" is the index in "sw_" and "sb_" of
// feature "selected_features[i]".
absl::Status LDACache::BuildMapping(const std::vector<int>& selected_features,
                                    std::vector<int>* mapping) const {
  mapping->resize(selected_features.size());
  for (size_t i = 0; i < selected_features.size(); i++) {
    const int j = feature_to_idx_[selected_features[i]];
    if (j == -1) {
      return absl::InternalError("Non indexed feature");
    }
    (*mapping)[i] = j;
  }
  return absl::OkStatus();
}

absl::Status LDACache::Extract(const std::vector<int>& selected_features,
                               const std::vector<double>& in,
                               std::vector<double>* out) const {
  // TODO: Cache.
  std::vector<int> mapping;
  RETURN_IF_ERROR(BuildMapping(selected_features, &mapping));
  const int num_features = selected_features.size();

  out->resize(num_features * num_features);
  for (int col = 0; col < num_features; col++) {
    for (int row = 0; row < num_features; row++) {
      (*out)[row + col * num_features] =
          in[mapping[row] + size_ * mapping[col]];
    }
  }
  return absl::OkStatus();
}

absl::Status LDACache::GetSB(const std::vector<int>& selected_features,
                             std::vector<double>* out) const {
  return Extract(selected_features, sb_, out);
}

absl::Status LDACache::GetSW(const std::vector<int>& selected_features,
                             std::vector<double>* out) const {
  return Extract(selected_features, sw_, out);
}

size_t RowMajorMaxRows() {
  static const size_t value = [] {
    const char* e = std::getenv("RM_MAX_ROWS");
    return e != nullptr ? static_cast<size_t>(std::strtoull(e, nullptr, 10))
                        : std::numeric_limits<size_t>::max();
  }();
  return value;
}

ProjectionEvaluator::ProjectionEvaluator(
    const dataset::VerticalDataset& train_dataset,
    const google::protobuf::RepeatedField<int32_t>& numerical_features) {
  DCHECK(!numerical_features.empty());
  const int max_feature_idx =
      *std::max_element(numerical_features.begin(), numerical_features.end());

  numerical_attributes_.assign(max_feature_idx + 1, nullptr);
  numerical_attribute_data_.assign(max_feature_idx + 1, nullptr);
  na_replacement_value_.assign(max_feature_idx + 1, 0.f);

  for (const auto attribute_idx : numerical_features) {
    na_replacement_value_[attribute_idx] =
        train_dataset.data_spec().columns(attribute_idx).numerical().mean();
  }

#if defined(ROW_MAJOR_DATASET_LAYOUT)
  // Optional row-major fp32 store; when active it feeds AttributeValue (and
  // thus the single Evaluate loop) in place of the per-column vertical store.
  const auto* row_active = dataset::RowMajorFeatureMatrix::Active();
  if (row_active != nullptr) {
    DCHECK_EQ(static_cast<int64_t>(train_dataset.nrow()),
              row_active->num_rows());
    row_major_matrix_ = row_active;
    return;
  }
#endif

  for (const auto attribute_idx : numerical_features) {
    const auto column_or = train_dataset.ColumnWithCastWithStatus<
        dataset::VerticalDataset::NumericalColumn>(attribute_idx);
    constructor_status_.Update(column_or.status());
    if (!constructor_status_.ok()) {
      break;
    }

    numerical_attributes_[attribute_idx] = &column_or.value()->values();
    numerical_attribute_data_[attribute_idx] =
        column_or.value()->values().data();
  }
}

PROJECTION_EVALUATE_NOINLINE
absl::Status ProjectionEvaluator::Evaluate(
    const Projection& projection,
    const absl::Span<const UnsignedExampleIdx> selected_examples,
    std::vector<float>* values) const {
  RETURN_IF_ERROR(constructor_status_);

  // Deposits into the coarse (tree, depth) table exactly as CHRONO_SCOPE_COARSE
  // did; under --config=nodewise_chrono the same interval also lands in a
  // per-(node, projection) record. Identical to CHRONO_SCOPE_COARSE otherwise.
  CHRONO_SCOPE_NODEWISE_AP(
      ::yggdrasil_decision_forests::chrono_prof::kProjectionEvaluate,
      selected_examples.size(), projection.size());
  values->resize(selected_examples.size());

  for (size_t selected_idx = 0; selected_idx < selected_examples.size(); selected_idx++) {
    float value = 0;
    const auto example_idx = selected_examples[selected_idx];

    // This is iterating over columns : would benefit from Row-major
    for (const auto& item : projection) {
      float attribute_value = AttributeValue(item.attribute_idx, example_idx);

      DCHECK_LT(item.attribute_idx, numerical_attributes_.size());
      DCHECK_GE(item.attribute_idx, 0);

      value += attribute_value * item.weight;
    }
    (*values)[selected_idx] = value;
  }
  return absl::OkStatus();
}

absl::Status ProjectionEvaluator::ExtractAttribute(
    const int attribute_idx,
    const absl::Span<const UnsignedExampleIdx> selected_examples,
    std::vector<float>* values) const {
  RETURN_IF_ERROR(constructor_status_);
  values->resize(selected_examples.size());
  const float na_replacement_value = na_replacement_value_[attribute_idx];
  for (size_t selected_idx = 0; selected_idx < selected_examples.size();
       selected_idx++) {
    const auto example_idx = selected_examples[selected_idx];
    float value = AttributeValue(attribute_idx, example_idx);
    if (std::isnan(value)) {
      value = na_replacement_value;
    }
    (*values)[selected_idx] = value;
  }
  return absl::OkStatus();
}

void SubtractTransposeMultiplyAdd(double weight, absl::Span<double> a,
                                  absl::Span<double> b,
                                  std::vector<double>& output) {
  DCHECK_EQ(a.size(), b.size());
  DCHECK_EQ(b.size() * b.size(), output.size());

  const int n = a.size();
  for (int i = 0; i < n; i++) {
    for (int j = 0; j < n; j++) {
      output[j + i * n] += weight * (a[i] - b[i]) * (a[j] - b[j]);
    }
  }
}

void SubtractTransposeMultiplyAdd(
    double weight, std::size_t example_idx,
    const std::vector<int>& selected_features,
    const ProjectionEvaluator& projection_evaluator, absl::Span<double> b,
    std::vector<double>& output) {
  DCHECK_EQ(selected_features.size(), b.size());
  DCHECK_EQ(b.size() * b.size(), output.size());

  const int n = b.size();
  for (int i = 0; i < n; i++) {
    const double x_i = projection_evaluator.AttributeValue(
        selected_features[i], example_idx);
    for (int j = 0; j < n; j++) {
      const double x_j = projection_evaluator.AttributeValue(
          selected_features[j], example_idx);
      output[j + i * n] += weight * (x_i - b[i]) * (x_j - b[j]);
    }
  }
}

}  // namespace internal
}  // namespace decision_tree
}  // namespace model
}  // namespace yggdrasil_decision_forests
