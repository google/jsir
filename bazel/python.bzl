"""Rules for the Python extensions of JSIR in the open-source Bazel build.

The Google monorepo builds the Python extensions with its own rules, which work
only there. The BUILD files load those rules under the names of the macros here,
and Copybara strip markers replace the loads with loads of this file:

*   `pybind11_extension`: a pybind11 extension that links its C++ dependencies
    statically, with the casters of pybind11_abseil and pybind11_protobuf. Use
    it for extensions that do not pass MLIR objects to or from the `jsir.mlir`
    Python package.
*   `mlir_python_extension`: a nanobind extension that works with the
    `jsir.mlir` Python package of //python/jsir/mlir. It links MLIR
    dynamically from //python/jsir/mlir:mlir_capi, the same shared library that
    the `jsir.mlir` package uses, so that both see one MLIR.
"""

load("@rules_cc//cc:cc_binary.bzl", "cc_binary")
load("@rules_python//python:py_library.bzl", "py_library")

# The copts and features of nanobind, as in the MLIR Python bindings of
# llvm-project. pybind11 needs the same.
NANOBIND_COPTS = [
    "-fexceptions",
    "-frtti",
]

# The extensions that use the MLIR Python bindings need C++20, like the Google
# monorepo. The rest of the build uses C++17 (see .bazelrc).
PYTHON_EXTENSION_COPTS = ["-std=c++20"]

NANOBIND_FEATURES = [
    "-use_header_modules",
]

def pybind11_extension(
        name,
        srcs,
        deps = [],
        data = [],
        py_deps = [],
        pyi_srcs = [],
        pyi_deps = [],
        copts = [],
        visibility = None,
        testonly = False,
        tags = [],
        **kwargs):
    """A pybind11 extension module `name`, usable as a `py_library` dep.

    The `absl::Status` casters of pybind11_abseil import the status module of
    pybind11_abseil. The wheel has it as `jsir._pybind11_abseil.status` (see
    //python/jsir/_pybind11_abseil and .bazelrc).

    Args:
      name: The module name. The shared library is `<name>.so`.
      srcs: The C++ sources.
      deps: The C++ dependencies, e.g. the casters of pybind11_abseil and
        pybind11_protobuf. pybind11 itself is added.
      data: Runtime data of the `py_library`.
      py_deps: Python dependencies of the module, e.g. the `*_pb2` modules of
        the protos that it returns.
      pyi_srcs: The type stubs of the module.
      pyi_deps: Python dependencies of the type stubs only.
      copts: Extra compiler options.
      visibility: The visibility of the `py_library`.
      testonly: Whether the targets are test-only.
      tags: The tags of both targets.
      **kwargs: Passed to the `cc_binary` of the shared library.
    """
    cc_binary(
        name = name + ".so",
        srcs = srcs,
        # C++17, like the rest of the build: with C++20, the absl::Status
        # helpers in the headers call overloads that the C++17 absl lacks.
        copts = copts + NANOBIND_COPTS + ["-fvisibility=hidden"],
        features = NANOBIND_FEATURES,
        linkopts = select({
            "@platforms//os:macos": [],
            "//conditions:default": ["-Wl,-Bsymbolic"],
        }),
        linkshared = 1,
        tags = tags,
        testonly = testonly,
        visibility = ["//visibility:private"],
        deps = deps + [
            "@pybind11",
            "@rules_python//python/cc:current_py_cc_headers",
        ],
        **kwargs
    )
    py_library(
        name = name,
        data = data + pyi_srcs + [":" + name + ".so"],
        tags = tags,
        testonly = testonly,
        visibility = visibility,
        deps = py_deps + [dep for dep in pyi_deps if dep not in py_deps] + [
            Label("//python/jsir/_pybind11_abseil:status"),
        ],
    )

def mlir_python_extension(
        name,
        srcs,
        deps = [],
        data = [],
        copts = [],
        visibility = None,
        testonly = False,
        tags = [],
        **kwargs):
    """A nanobind extension module `name` that uses the `jsir.mlir` package.

    Args:
      name: The module name. The shared library is `<name>.so`.
      srcs: The C++ sources.
      deps: The C++ dependencies.
      data: Runtime data of the `py_library`.
      copts: Extra compiler options.
      visibility: The visibility of the `py_library`.
      testonly: Whether the targets are test-only.
      tags: The tags of both targets.
      **kwargs: Passed to the `cc_binary` of the shared library.
    """
    cc_binary(
        name = name + ".so",
        srcs = srcs,
        copts = copts + NANOBIND_COPTS + PYTHON_EXTENSION_COPTS,
        dynamic_deps = [Label("//python/jsir/mlir:mlir_capi")],
        features = NANOBIND_FEATURES,
        linkshared = 1,
        tags = tags,
        testonly = testonly,
        visibility = ["//visibility:private"],
        deps = deps + [Label("//python/jsir/mlir:package_prefix")],
        **kwargs
    )
    py_library(
        name = name,
        data = data + [":" + name + ".so"],
        tags = tags,
        testonly = testonly,
        visibility = visibility,
        deps = [Label("//python/jsir/mlir")],
    )

def _python_package_files_impl(ctx):
    outputs = []
    for src in ctx.files.srcs:
        index = src.path.find(ctx.attr.strip_prefix)
        if index < 0:
            fail("%s does not contain %s" % (src.path, ctx.attr.strip_prefix))
        relative_path = src.path[index + len(ctx.attr.strip_prefix):]
        output = ctx.actions.declare_file(relative_path)
        ctx.actions.symlink(output = output, target_file = src)
        outputs.append(output)
    return [
        DefaultInfo(
            files = depset(outputs),
            runfiles = ctx.runfiles(files = outputs),
        ),
    ]

python_package_files = rule(
    implementation = _python_package_files_impl,
    doc = """Places files into the current package, at their path after
    `strip_prefix`. For example, with `strip_prefix = "mlir/python/"`, the file
    `mlir/python/mlir/ir.py` of llvm-project becomes `mlir/ir.py` here.""",
    attrs = {
        "srcs": attr.label_list(allow_files = True, mandatory = True),
        "strip_prefix": attr.string(mandatory = True),
    },
)
