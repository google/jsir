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

# Type stubs for the _babel_ext nanobind extension module (_babel_ext.cc).
#
# Keep in sync with _babel_ext.cc. A duration of None means no limit
# (absl::InfiniteDuration()). Errors returned as absl::Status are raised as
# Python exceptions: INVALID_ARGUMENT as ValueError, DEADLINE_EXCEEDED as
# TimeoutError, UNIMPLEMENTED as NotImplementedError, and all other codes as
# RuntimeError (see nanobind_status_caster.h).

import datetime

from maldoca.js.babel import babel_pb2

class BabelParseResult:
  """maldoca::BabelParseResult."""

  @property
  def ast_string(self) -> babel_pb2.BabelAstString: ...
  @property
  def errors(self) -> babel_pb2.BabelErrors: ...

class BabelGenerateResult:
  """maldoca::BabelGenerateResult."""

  @property
  def source_code(self) -> str: ...
  @property
  def error(self) -> babel_pb2.BabelError | None: ...
  @property
  def source_map(self) -> str | None: ...

class Babel:
  """maldoca::Babel.

  `parse` and `generate` release the GIL. Unless the backend is thread-safe, do
  not call an instance from two threads at once.
  """

  def parse(
      self,
      source_code: str,
      request: babel_pb2.BabelParseRequest,
      timeout: datetime.timedelta | None,
  ) -> BabelParseResult:
    """Uses @babel/parser to parse a piece of JavaScript code."""

  def generate(
      self,
      ast_string: babel_pb2.BabelAstString,
      options: babel_pb2.BabelGenerateOptions,
      timeout: datetime.timedelta | None,
  ) -> BabelGenerateResult:
    """Uses @babel/generator to generate JavaScript code from an AST."""

class QuickJsBabel(Babel):
  """maldoca::QuickJsBabel."""

  def __init__(self) -> None: ...
