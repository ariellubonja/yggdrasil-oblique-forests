# Bin lookup timed alone: std::upper_bound, jump-free, two-pass SIMD and Equal Width on real lookup streams.
package(default_visibility = ["//visibility:private"])

cc_library(
    name = "equal_width_hwy",
    srcs = ["equal_width_hwy.cc"],
    hdrs = ["equal_width_hwy.h"],
    deps = ["@com_google_highway//:hwy"],
)

cc_binary(
    name = "lookup_microbench",
    srcs = [
        "lookup_microbench.cc",
        "lookup_stream_emulator.h",
    ],
    linkopts = select({
        "@platforms//os:linux": ["-lpthread"],
        "//conditions:default": [],
    }),
    deps = [":equal_width_hwy"],
)
