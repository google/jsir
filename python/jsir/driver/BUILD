# Copyright 2025 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

load("@rules_python//python:py_library.bzl", "py_library")
load("@rules_python//python:py_test.bzl", "py_test")
load("//bazel:python.bzl", "nanobind_extension")
load("//maldoca/js:allowed_users.bzl", "JSIR_ALLOWED_USERS")

licenses(["notice"])

package(
    default_applicable_licenses = ["//:license"],
    default_visibility = JSIR_ALLOWED_USERS,
)

nanobind_extension(
    name = "_driver_ext",
    srcs = ["_driver_ext.cc"],
    pyi_deps = ["//python/jsir/proto:driver_pb2"],
    # Pyrefly cannot see into C++; this stub describes the module's API.
    pyi_srcs = ["_driver_ext.pyi"],
    visibility = ["//visibility:private"],
    deps = [
        "//maldoca/base:nanobind_duration_caster",
        "//maldoca/base:nanobind_proto_caster",
        "//maldoca/base:nanobind_status_caster",
        "//maldoca/js/babel",
        "//maldoca/js/driver",
        "//maldoca/js/driver:driver_cc_proto",
        "//maldoca/js/quickjs_babel",
        "@abseil-cpp//absl/algorithm:container",
        "@abseil-cpp//absl/status:statusor",
        "@abseil-cpp//absl/strings:string_view",
        "@abseil-cpp//absl/time",
        "@nanobind",
    ],
)

py_library(
    name = "driver",
    srcs = ["driver.py"],
    deps = [
        ":_driver_ext",
        "//python/jsir/proto:driver_pb2",
        "//python:import_root",
    ],
)
