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
load("//bazel:python.bzl", pybind_extension = "pybind11_extension")
load("//maldoca/js:allowed_users.bzl", "JSIR_ALLOWED_USERS")

licenses(["notice"])

package(
    default_applicable_licenses = ["//:license"],
    default_visibility = JSIR_ALLOWED_USERS,
)

pybind_extension(
    name = "driver_pybind",
    srcs = ["driver_pybind.cc"],
    deps = [
        "//maldoca/js/babel",
        "//maldoca/js/driver",
        "//maldoca/js/driver:driver_cc_proto",
        "//maldoca/js/quickjs_babel",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/types:span",
        "@llvm-project//mlir:IR",
        "@pybind11_abseil//pybind11_abseil:absl_casters",
        "@pybind11_abseil//pybind11_abseil:status_casters",
        "@pybind11_protobuf//pybind11_protobuf:native_proto_caster",
    ],
)

py_library(
    name = "driver",
    srcs = ["driver.py"],
    deps = [
        ":driver_pybind",
        "//python/jsir/proto:driver_pb2",
        "//python:import_root",
    ],
)
