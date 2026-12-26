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

"""JSIR driver API in Python."""

# TODO(tzx): Explore adding a .pyi file so this wrapper can be removed.

import dataclasses

from jsir.proto import driver_pb2
from jsir.driver import driver_pybind


@dataclasses.dataclass
class RunPassesResult:
  output_repr_pb: driver_pb2.JsReprPb
  analysis_outputs: driver_pb2.JsAnalysisOutputs


def run_passes_unsandboxed(
    original_source: str,
    input_repr_pb: driver_pb2.JsReprPb,
    pass_configs: driver_pb2.JsPassConfigs,
) -> RunPassesResult:
  result = driver_pybind.run_passes_unsandboxed(
      original_source, input_repr_pb, pass_configs
  )
  return RunPassesResult(
      output_repr_pb=result.output_repr_pb,
      analysis_outputs=result.analysis_outputs,
  )
