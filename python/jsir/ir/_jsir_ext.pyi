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

# Type stubs for the _jsir_ext native extension module.

import enum

from jsir.mlir import ir

# Re-export generated JSIR attributes
from ._jsir_attrs_generated import *

class JsirForInOfKind(enum.Enum):
  ForIn = ...
  ForOf = ...

class JsirForInOfKindAttr(ir.Attribute):
  @staticmethod
  def isinstance(other_attribute: ir.Attribute) -> bool: ...
  def __repr__(self) -> str: ...
  @staticmethod
  def get_static_typeid() -> ir.TypeID: ...
  @classmethod
  def get(
      cls,
      value: JsirForInOfKind,
      context: ir.Context | None = None,
  ) -> JsirForInOfKindAttr:
    """Creates a JsirForInOfKindAttr."""

  @property
  def value(self) -> JsirForInOfKind: ...

class JsirPositionAttr(ir.Attribute):
  @staticmethod
  def isinstance(other_attribute: ir.Attribute) -> bool: ...
  def __repr__(self) -> str: ...
  @staticmethod
  def get_static_typeid() -> ir.TypeID: ...
  @classmethod
  def get(
      cls,
      line: int,
      column: int,
      context: ir.Context | None = None,
  ) -> JsirPositionAttr:
    """Creates a JsirPositionAttr."""

  @property
  def line(self) -> int: ...
  @property
  def column(self) -> int: ...

def register_dialects(context: ir.Context) -> None:
  """Load JSIR and JSHIR dialects into the MLIR context."""

def parse_js_to_file_op(source: str, context: ir.Context) -> ir.Operation:
  """Parses JavaScript source code into a maldoca::JsirFileOp preserving location info."""

def set_operands(
    op: ir.Operation,
    start: int,
    length: int,
    values: list[ir.Value],
    segment: int | None = None,
) -> None:
  """Replaces the operands [start, start + length) of `op` with `values`.

  The number of operands may change. For an op with `operandSegmentSizes`,
  `segment` names the operand group that the range covers, whose size is then
  updated.
  """

def operand_segment_sizes(op: ir.Operation) -> list[int] | None:
  """Returns the operand group sizes of an `AttrSizedOperandSegments` op."""

def print_js(op: ir.Operation) -> str:
  """Prints the JavaScript source of a jsir.file op."""

def parse_js_to_ast_json(source: str) -> str:
  """Parses JavaScript source into the JSON of its Babel `File` AST.

  The AST is the one that `parse_js_to_file_op` converts to JSIR.
  """

def generate_js(ast_json: str) -> str:
  """Prints the JavaScript source of the JSON of a Babel `File` AST."""

def drop_all_references(op: ir.Operation) -> None:
  """Drops the uses that `op` and its nested ops make of other values.

  The dropped operands become null: afterwards, `op` must only be erased.
  """

def clear_region(op: ir.Operation, index: int) -> None:
  """Erases all blocks of region `index` of `op`.

  Python references to the erased ops become invalid.
  """
