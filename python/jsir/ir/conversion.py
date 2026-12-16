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

"""Conversion utilities for JavaScript AST and JSIR/JSHIR MLIR dialects."""

from jsir.mlir import ir
from . import jsir
from ._jsir_ext import parse_js_to_file_op as _parse_js_to_file_op


def parse_js_to_file_op(
    source: str,
    context: ir.Context | None = None,
) -> jsir.JsirFileOp:
  """Parses JavaScript source code directly into a typed JsirFileOp.

  Preserves source line/column location information directly on MLIR operations
  without textual round-tripping.

  Args:
    source: JavaScript source code.
    context: MLIR context to use. If None, creates a new context.

  Returns:
    A typed JsirFileOp containing the JSIR/JSHIR AST.
  """
  if context is None:
    context = ir.Context()
    context.allow_unregistered_dialects = True
  raw_op = _parse_js_to_file_op(source, context._CAPIPtr)  # pylint: disable=protected-access
  return raw_op.opview
