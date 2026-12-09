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

# Type stubs for the _driver_ext nanobind extension module (_driver_ext.cc).
#
# Keep in sync with _driver_ext.cc. A duration of None means no limit
# (absl::InfiniteDuration()). Errors returned as absl::Status are raised as
# Python exceptions: INVALID_ARGUMENT as ValueError, DEADLINE_EXCEEDED as
# TimeoutError, UNIMPLEMENTED as NotImplementedError, and all other codes as
# RuntimeError (see nanobind_status_caster.h).

import datetime

from maldoca.js.driver import driver_pb2

class RunPassesResult:
  """maldoca::JsPassRunner::Result."""

  @property
  def output_repr_pb(self) -> driver_pb2.JsReprPb: ...
  @property
  def analysis_outputs(self) -> driver_pb2.JsAnalysisOutputs: ...

def run_passes_unsandboxed(
    original_source: str,
    input_repr_pb: driver_pb2.JsReprPb,
    pass_configs: driver_pb2.JsPassConfigs,
) -> RunPassesResult:
  """Runs a pipeline of JS passes."""
