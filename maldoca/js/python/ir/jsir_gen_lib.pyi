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

# Type stubs for the jsir_gen_lib nanobind extension module (jsir_gen_lib.cc).
#
# Keep in sync with jsir_gen_lib.cc. Errors returned as absl::Status are raised
# as Python exceptions: INVALID_ARGUMENT as ValueError, DEADLINE_EXCEEDED as
# TimeoutError, UNIMPLEMENTED as NotImplementedError, and all other codes as
# RuntimeError (see nanobind_status_caster.h).

from collections.abc import Sequence
import enum

from maldoca.js.driver import driver_pb2

class JsirPassKind(enum.Enum):
  """maldoca::JsirPassKind."""

  # Conversion
  SOURCE_TO_AST = ...
  AST_TO_JSHIR = ...
  JSHIR_TO_AST = ...
  AST_TO_SOURCE = ...

  # Transform
  CONSTANT_PROPAGATION = ...
  DYNAMIC_CONSTANT_PROPAGATION = ...
  MOVE_NAMED_FUNCTIONS = ...
  NORMALIZE_OBJECT_PROPERTIES = ...
  PEEL_PARENTHESES = ...
  SPLIT_SEQUENCE_EXPRESSIONS = ...
  SPLIT_DECLARATION_STATEMENTS = ...
  ERASE_COMMENTS = ...
  EXTRACT_PRELUDE = ...
  REMOVE_DIRECTIVES = ...
  DEAD_CODE_ELIMINATION = ...

class JsirGenOutput:
  """maldoca::JsirGenOutput."""

  @property
  def repr(self) -> str: ...
  @property
  def analysis_outputs(self) -> driver_pb2.JsAnalysisOutputs: ...

def JsirGenHermetic(
    source: str,
    passes: Sequence[JsirPassKind],
    analysis_config: driver_pb2.JsirAnalysisConfig,
    transform_configs: Sequence[driver_pb2.JsirTransformConfig],
) -> JsirGenOutput:
  """Converts `source` to JSIR, runs `passes` on it, and returns the result.

  Runs Babel in this process, without a sandbox.
  """
