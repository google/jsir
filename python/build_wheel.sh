#!/bin/bash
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

# Builds the wheel of the JSIR Python API, makes it self-contained, and tests it
# in a new virtual environment.
#
# Usage, from the root of the repository:
#
#   python/build_wheel.sh [OUTPUT_DIR]
#
# Requires bazelisk, python3 with venv, and network access (to install
# auditwheel and patchelf). The wheel goes to OUTPUT_DIR (default: dist/).
#
# The platform tag of the wheel depends on the glibc of the build machine, e.g.
# manylinux_2_39 on Ubuntu 24.04. For a wheel that works on more systems, build
# in a manylinux container.

set -euo pipefail

OUTPUT_DIR="$(realpath -m "${1:-dist}")"
WHEEL_TARGET=//python:jsir_wheel
TOOLS_DIR="$(mktemp -d)"
TEST_DIR="$(mktemp -d)"
trap 'rm -rf "${TOOLS_DIR}" "${TEST_DIR}"' EXIT

bazelisk build "${WHEEL_TARGET}"
BAZEL_BIN="$(bazelisk info bazel-bin)"
WHEEL="$(find "${BAZEL_BIN}/python" -maxdepth 1 -name 'jsir-*.whl' -print -quit)"
if [[ ! -f "${WHEEL}" ]]; then
  echo "error: no wheel in ${BAZEL_BIN}/python" >&2
  exit 1
fi

python3 -m venv "${TOOLS_DIR}"
"${TOOLS_DIR}/bin/pip" install --quiet auditwheel patchelf

# auditwheel copies the shared libraries that the wheel needs, but is missing,
# into the wheel. libjsir_mlir_capi.so is in the Bazel output.
MLIR_CAPI="$(find -L "${BAZEL_BIN}"/_solib_* -name 'libjsir_mlir_capi.so' \
    -print -quit)"
if [[ ! -f "${MLIR_CAPI}" ]]; then
  echo "error: no libjsir_mlir_capi.so in ${BAZEL_BIN}" >&2
  exit 1
fi
# Remove the wheels of earlier runs, so that only the new wheel is installed.
mkdir -p "${OUTPUT_DIR}"
rm -f "${OUTPUT_DIR}"/jsir-*.whl
PATH="${TOOLS_DIR}/bin:${PATH}" \
LD_LIBRARY_PATH="$(dirname "${MLIR_CAPI}")" \
    auditwheel repair --plat auto --strip --wheel-dir "${OUTPUT_DIR}" "${WHEEL}"

# Install the wheel in a new virtual environment, and run the smoke test outside
# of the repository, so that Python imports the installed package.
python3 -m venv "${TEST_DIR}/venv"
"${TEST_DIR}/venv/bin/pip" install --quiet "${OUTPUT_DIR}"/jsir-*.whl
SMOKE_TEST="$(realpath "$(dirname "$0")/smoke_test.py")"
(cd "${TEST_DIR}" && "${TEST_DIR}/venv/bin/python" "${SMOKE_TEST}")
