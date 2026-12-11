"""Module extensions for non-BCR dependencies."""

load("@bazel_tools//tools/build_defs/repo:git.bzl", "new_git_repository")
load("@bazel_tools//tools/build_defs/repo:http.bzl", "http_archive")

def _llvm_deps_impl(_):
    """Implementation of the llvm_deps module extension."""

    # LLVM is pinned to the same commit used in the Google monorepo. The export
    # from the Google monorepo sets it.
    LLVM_COMMIT = "51ff0e04f4bbeb489f09dcb50d183c374f0c6cfe"

    # The build files from the LLVM monorepo are overlaid via llvm_configure
    # (called via use_repo_rule in MODULE.bazel) to produce @llvm-project.
    new_git_repository(
        name = "llvm-raw",
        build_file_content = "# empty",
        commit = LLVM_COMMIT,
        init_submodules = False,
        remote = "https://github.com/llvm/llvm-project.git",
    )

    # QuickJS is pinned to the same version as the Google monorepo
    # (third_party/quickjs/METADATA). Keep QUICKJS_VERSION in sync with it, and
    # update CONFIG_VERSION and the file list in bazel/quickjs.BUILD too.
    QUICKJS_VERSION = "2025-09-13"
    QUICKJS_SHA256 = "6f1f322aea3bb3a90858db85c9fe717013fde4df7dfcafe2f57e78f5bb4b4a0c"

    http_archive(
        name = "quickjs",
        build_file = "@jsir//:bazel/quickjs.BUILD",
        sha256 = QUICKJS_SHA256,
        urls = ["https://bellard.org/quickjs/quickjs-%s.tar.xz" % QUICKJS_VERSION],
        strip_prefix = "quickjs-%s" % QUICKJS_VERSION,
        add_prefix = "quickjs",
    )

llvm_deps = module_extension(
    implementation = _llvm_deps_impl,
)
