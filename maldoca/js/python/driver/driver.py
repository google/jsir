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

"""JSIR driver API in Python.

Wraps the _driver_ext nanobind extension and returns a dataclass.
"""

import dataclasses

from maldoca.js.driver import driver_pb2
from maldoca.js.python.driver import _driver_ext


@dataclasses.dataclass
class RunPassesResult:
  output_repr_pb: driver_pb2.JsReprPb
  analysis_outputs: driver_pb2.JsAnalysisOutputs


def _to_result(result: _driver_ext.RunPassesResult) -> RunPassesResult:
  return RunPassesResult(
      output_repr_pb=result.output_repr_pb,
      analysis_outputs=result.analysis_outputs,
  )


def run_passes_unsandboxed(
    original_source: str,
    input_repr_pb: driver_pb2.JsReprPb,
    pass_configs: driver_pb2.JsPassConfigs,
) -> RunPassesResult:
  """Runs a pipeline of JS passes.

  Args:
    original_source: The original JavaScript source.
    input_repr_pb: The input representation.
    pass_configs: The passes to run.

  Returns:
    The output representation and the analysis outputs.

  Raises:
    ValueError: A pass failed with INVALID_ARGUMENT.
    TimeoutError: The passes failed with DEADLINE_EXCEEDED.
    RuntimeError: A pass failed with another error.
  """
  return _to_result(
      _driver_ext.run_passes_unsandboxed(
          original_source, input_repr_pb, pass_configs
      )
  )
