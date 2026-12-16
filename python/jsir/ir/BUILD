# Copyright 2024 Google LLC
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

# Python bindings and dialect libraries for JSIR.

load("@llvm-project//mlir:tblgen.bzl", "gentbl_filegroup")
load("@rules_python//python:py_library.bzl", "py_library")
load("@rules_python//python:py_test.bzl", "py_test")
load("//bazel:python.bzl", "mlir_python_extension", pybind_extension = "pybind11_extension")
load("//maldoca/js:allowed_users.bzl", "JSIR_ALLOWED_USERS")

licenses(["notice"])

package(
    default_applicable_licenses = ["//:license"],
    default_visibility = [
        "//maldoca/js:__subpackages__", "//python:__subpackages__",
    ],
)

# =========================================================================
# Python dialect libraries
# =========================================================================

gentbl_filegroup(
    name = "jsir_ops_raw_gen",
    tbl_outs = [
        (
            [
                "-gen-python-op-bindings",
                "-bind-dialect=jsir",
            ],
            "_jsir_ops_raw_gen.py",
        ),
    ],
    tblgen = "@llvm-project//mlir:mlir-tblgen",
    td_file = "//maldoca/js/ir:jsir_ops.td",
    deps = [
        "//maldoca/js/ir:jsir_ops_td_files",
    ],
)

# Rename generated module-level `def super(` to `def super_(` so it doesn't shadow Python's built-in `super`.
genrule(
    name = "jsir_ops_gen",
    srcs = [":jsir_ops_raw_gen"],
    outs = ["_jsir_ops_gen.py"],
    cmd = "sed 's/^def super(/def super_(/g' $< > $@",
)

gentbl_filegroup(
    name = "jshir_ops_gen",
    tbl_outs = [
        (
            [
                "-gen-python-op-bindings",
                "-bind-dialect=jshir",
            ],
            "_jshir_ops_gen.py",
        ),
    ],
    tblgen = "@llvm-project//mlir:mlir-tblgen",
    td_file = "//maldoca/js/ir:jsir_ops.td",
    deps = [
        "//maldoca/js/ir:jsir_ops_td_files",
    ],
)

exports_files([
    "_jsir_attrs_generated.pyi",
    "_jsir_ops_ext_generated.py",
    "jsir_attrs.generated.cc",
])

# Runs JsirGenHermetic() (//maldoca/js/ir:jsir_gen_lib) from
# Python. See jsir_gen_test.py for an example.
pybind_extension(
    name = "jsir_gen_lib",
    srcs = ["jsir_gen_lib_pybind.cc"],
    # Pyrefly cannot see into C++; this stub describes the module's API.
    pyi_deps = ["//python/jsir/proto:driver_pb2"],
    pyi_srcs = ["jsir_gen_lib.pyi"],
    visibility = JSIR_ALLOWED_USERS,
    deps = [
        "//maldoca/js/driver:driver_cc_proto",
        "//maldoca/js/ir:jsir_gen_lib",
        "@abseil-cpp//absl/status:statusor",
        "@abseil-cpp//absl/strings:string_view",
        "@pybind11_abseil//pybind11_abseil:absl_casters",
        "@pybind11_abseil//pybind11_abseil:status_casters",
        "@pybind11_protobuf//pybind11_protobuf:native_proto_caster",
    ],
)

py_test(
    name = "jsir_gen_test",
    srcs = ["jsir_gen_test.py"],
    deps = [
        ":jsir_gen_lib",
        "//python/jsir/proto:driver_pb2",
        "//python:import_root",
        "@pypi//absl_py",
    ],
)

mlir_python_extension(
    name = "_jsir_ext",
    srcs = [
        "_jsir_ext.cc",
        "attr_binder.h",
        "jsir_attrs.cc",
        "jsir_attrs.generated.cc",
        "jsir_attrs.h",
    ],
    data = [
        "_jsir_attrs_generated.pyi",
        "_jsir_ext.pyi",
    ],
    visibility = JSIR_ALLOWED_USERS,
    deps = [
        "//maldoca/js/ast",
        "//maldoca/js/ast:ast_util",
        "//maldoca/js/babel",
        "//maldoca/js/babel:babel_cc_proto",
        "//maldoca/js/ir",
        "//maldoca/js/ir/conversion:utils",
        "//maldoca/js/quickjs_babel",
        "@abseil-cpp//absl/time",
        "@llvm-project//llvm:Support",
        "@llvm-project//mlir:CAPIIRHeaders",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:MLIRBindingsPythonNanobindHeaders",
        "@nanobind",
    ],
)

# Private so that, with Python strict deps, clients cannot import the raw tblgen
# modules (`_jsir_ops_gen`, `_jshir_ops_gen`) directly. Use `:jsir` / `:jshir`,
# which always load the extended op classes from `_jsir_ops_ext_generated`. Only
# the JSIR traversal in //python/jsir/traverse, which works on
# the op classes and their mutation API directly, may depend on it.
py_library(
    name = "_ops_gen",
    srcs = [
        "_jsir_mutation.py",
        "_jsir_ops_ext_base.py",
        "_jsir_ops_ext_generated.py",
        "_ods_common.py",
        ":jshir_ops_gen",
        ":jsir_ops_gen",
    ],
    visibility = ["//python/jsir/traverse:__pkg__"],
    deps = [
        ":_jsir_ext",
        "//python/jsir/ast:ast_base",
        "//python/jsir/ast:ast_generated",
        "//python:import_root",
        "//python/jsir/mlir",
    ],
)

py_library(
    name = "jsir",
    srcs = [
        "jsir.py",
    ],
    visibility = JSIR_ALLOWED_USERS,
    deps = [
        ":_jsir_ext",
        ":_ops_gen",
        "//python:import_root",
        "//python/jsir/mlir",
    ],
)

py_library(
    name = "jshir",
    srcs = [
        "jshir.py",
    ],
    visibility = JSIR_ALLOWED_USERS,
    deps = [
        ":_jsir_ext",
        ":_ops_gen",
        "//python:import_root",
        "//python/jsir/mlir",
    ],
)

# Builds JSIR/JSHIR nodes from JS source in mutation build callbacks, like
# @babel/template.
py_library(
    name = "ir_template",
    srcs = ["ir_template.py"],
    deps = [
        ":_jsir_ext",
        ":_ops_gen",
        "//python:import_root",
        "//python/jsir/mlir",
    ],
)

py_library(
    name = "conversion",
    srcs = ["conversion.py"],
    visibility = JSIR_ALLOWED_USERS,
    deps = [
        ":_jsir_ext",
        ":jsir",
        "//python:import_root",
        "//python/jsir/mlir",
    ],
)

py_library(
    name = "py_dialects",
    visibility = JSIR_ALLOWED_USERS,
    deps = [
        ":conversion",
        ":jshir",
        ":jsir",
        "//python:import_root",
    ],
)

py_test(
    name = "dialects_test",
    srcs = ["dialects_test.py"],
    deps = [
        ":_jsir_ext",
        ":conversion",
        ":jshir",
        ":jsir",
        "//python:import_root",
        "//python/jsir/mlir",
        "@pypi//absl_py",
    ],
)

py_test(
    name = "_jsir_ops_ext_base_test",
    srcs = ["_jsir_ops_ext_base_test.py"],
    deps = [
        ":_ops_gen",
        ":jshir",
        ":jsir",
        "//python/jsir/ast:ast_generated",
        "//python:import_root",
        "//python/jsir/mlir",
        "@pypi//absl_py",
    ],
)

py_test(
    name = "_jsir_mutation_test",
    srcs = ["_jsir_mutation_test.py"],
    deps = [
        ":_jsir_ext",
        ":_ops_gen",
        ":conversion",
        ":jshir",
        ":jsir",
        "//python:import_root",
        "//python/jsir/mlir",
        "@pypi//absl_py",
    ],
)

py_test(
    name = "ir_mutation_snippets_test",
    srcs = ["ir_mutation_snippets_test.py"],
    deps = [
        ":_jsir_ext",
        ":conversion",
        ":ir_template",
        ":jshir",
        ":jsir",
        "//python/jsir/traverse:ir",
        "//python:import_root",
        "//python/jsir/mlir",
        "@pypi//absl_py",
    ],
)

py_test(
    name = "ir_template_test",
    srcs = ["ir_template_test.py"],
    deps = [
        ":_jsir_ext",
        ":_ops_gen",
        ":conversion",
        ":ir_template",
        ":jshir",
        ":jsir",
        "//python:import_root",
        "//python/jsir/mlir",
        "@pypi//absl_py",
    ],
)
