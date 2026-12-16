# Copyright 2026 Google LLC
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

# Python API for @babel/parser and @babel/generator. Like the C++
# //maldoca/js/babel:babel interface, this runs the real Babel in an
# embedded JavaScript engine rather than reimplementing it.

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
    name = "babel_pybind",
    srcs = ["babel_pybind.cc"],
    # Pyrefly cannot see into C++; this stub describes the module's API.
    pyi_deps = ["//python/jsir/proto:babel_pb2"],
    pyi_srcs = ["babel_pybind.pyi"],
    deps = [
        "//maldoca/js/babel",
        "//maldoca/js/babel:babel_cc_proto",
        "//maldoca/js/quickjs_babel",
        "@abseil-cpp//absl/time",
        "@pybind11_abseil//pybind11_abseil:absl_casters",
        "@pybind11_abseil//pybind11_abseil:status_casters",
        "@pybind11_protobuf//pybind11_protobuf:native_proto_caster",
    ],
)

py_library(
    name = "babel",
    srcs = ["babel.py"],
    deps = [
        ":babel_pybind",
        ":parser_plugins",
        "//python/jsir/proto:babel_pb2",
        "//python/jsir:babel_source_map",
        "//python/jsir/ast:ast_base",
        "//python/jsir/ast:ast_generated",
        "//python:import_root",
        "//python/jsir/_pybind11_abseil:status",
        "@pypi//dacite",
    ],
)

py_library(
    name = "parser_plugins",
    srcs = ["parser_plugins.py"],
    deps = [
        "//python/jsir/proto:babel_pb2",
        "//python:import_root",
    ],
)

py_test(
    name = "parser_plugins_test",
    srcs = ["parser_plugins_test.py"],
    deps = [
        ":parser_plugins",
        "//python:import_root",
        "@pypi//absl_py",
    ],
)

py_test(
    name = "babel_test",
    srcs = ["babel_test.py"],
    deps = [
        ":babel",
        ":babel_pybind",
        "//python/jsir/proto:babel_pb2",
        "//python/jsir:babel_source_map",
        "//python/jsir/ast:ast_generated",
        "//python:import_root",
        "@pypi//absl_py",
    ],
)
