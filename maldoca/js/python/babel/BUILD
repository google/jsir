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
load("//bazel:python.bzl", "nanobind_extension")
load("//maldoca/js:allowed_users.bzl", "JSIR_ALLOWED_USERS")

licenses(["notice"])

package(
    default_applicable_licenses = ["//:license"],
    default_visibility = JSIR_ALLOWED_USERS,
)

nanobind_extension(
    name = "_babel_ext",
    srcs = ["_babel_ext.cc"],
    pyi_deps = ["//maldoca/js/babel:babel_py_pb2"],
    # Pyrefly cannot see into C++; this stub describes the module's API.
    pyi_srcs = ["_babel_ext.pyi"],
    visibility = ["//visibility:private"],
    deps = [
        "//maldoca/base:nanobind_duration_caster",
        "//maldoca/base:nanobind_proto_caster",
        "//maldoca/base:nanobind_status_caster",
        "//maldoca/js/babel",
        "//maldoca/js/babel:babel_cc_proto",
        "//maldoca/js/quickjs_babel",
        "@abseil-cpp//absl/status:statusor",
        "@nanobind",
    ],
)

py_library(
    name = "babel",
    srcs = ["babel.py"],
    deps = [
        ":_babel_ext",
        ":parser_plugins",
        "//maldoca/js/babel:babel_py_pb2",
        "//maldoca/js/python:babel_source_map",
        "//maldoca/js/python/ast:ast_base",
        "//maldoca/js/python/ast:ast_generated",
        "@pypi//dacite",
    ],
)

py_library(
    name = "parser_plugins",
    srcs = ["parser_plugins.py"],
    deps = ["//maldoca/js/babel:babel_py_pb2"],
)

py_test(
    name = "parser_plugins_test",
    srcs = ["parser_plugins_test.py"],
    deps = [
        ":parser_plugins",
        "@pypi//absl_py",
    ],
)

py_test(
    name = "babel_test",
    srcs = ["babel_test.py"],
    deps = [
        ":_babel_ext",
        ":babel",
        "//maldoca/js/babel:babel_py_pb2",
        "//maldoca/js/python:babel_source_map",
        "//maldoca/js/python/ast:ast_generated",
        "@pypi//absl_py",
    ],
)
