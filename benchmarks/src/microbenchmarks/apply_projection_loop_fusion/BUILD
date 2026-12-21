# ApplyProjection loop fusion inside a node: SPO-RF microbenchmark.
# Design: ariel_notes/results/2026-12-18_apply_projection_loop_fusion_microbench_design/DESIGN.md
package(default_visibility = ["//visibility:private"])

# Local kernels only: a precise fp model so no reassociation and no 0 + x folding.
# Library flags are never changed (S-lib keeps the box's default association).
cc_library(
    name = "fused_kernels",
    srcs = ["fused_kernels.cc"],
    hdrs = ["fused_kernels.h"],
    copts = select({
        "@platforms//os:linux": ["-fp-model=precise"],
        "//conditions:default": ["-ffp-model=precise"],
    }),
    deps = [
        "@com_google_highway//:hwy",
        "@com_google_highway//hwy/contrib/sort:vqsort",
    ],
)

cc_binary(
    name = "loop_fusion_microbench",
    srcs = ["loop_fusion_microbench.cc"],
    linkopts = select({
        "@platforms//os:linux": ["-lpthread"],
        "//conditions:default": [],
    }),
    deps = [
        ":fused_kernels",
        "//yggdrasil_decision_forests/dataset:csv_example_reader",
        "//yggdrasil_decision_forests/dataset:data_spec",
        "//yggdrasil_decision_forests/dataset:data_spec_cc_proto",
        "//yggdrasil_decision_forests/dataset:data_spec_inference",
        "//yggdrasil_decision_forests/dataset:vertical_dataset",
        "//yggdrasil_decision_forests/dataset:vertical_dataset_io",
        "//yggdrasil_decision_forests/learner:abstract_learner",
        "//yggdrasil_decision_forests/learner:abstract_learner_cc_proto",
        "//yggdrasil_decision_forests/learner:learner_library",
        "//yggdrasil_decision_forests/learner/decision_tree:decision_tree_cc_proto",
        "//yggdrasil_decision_forests/learner/decision_tree:training",
        "//yggdrasil_decision_forests/learner/random_forest",
        "//yggdrasil_decision_forests/learner/random_forest:random_forest_cc_proto",
        "//yggdrasil_decision_forests/model:abstract_model",
        "//yggdrasil_decision_forests/model:model_library",
        "//yggdrasil_decision_forests/model/decision_tree",
        "//yggdrasil_decision_forests/model/decision_tree:decision_forest_interface",
        "//yggdrasil_decision_forests/model/decision_tree:decision_tree_cc_proto",
        "//yggdrasil_decision_forests/model/random_forest",
        "//yggdrasil_decision_forests/utils:random",
        "@com_google_absl//absl/flags:flag",
        "@com_google_absl//absl/flags:parse",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/strings",
        "@com_google_highway//:hwy",
        "@com_google_highway//hwy/contrib/sort:vqsort",
    ],
)
