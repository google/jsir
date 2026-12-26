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

"""Builds JSIR/JSHIR nodes from JS source, like @babel/template.

`expression()`, `statement()` and `statements()` parse a JS snippet into ops,
like `template.expression.ast`, `template.statement.ast` and
`template.statements.ast` of @babel/template. They are called in the build
callback of a mutation (see `ir_traverse`), and insert the ops at the mutation's
insertion point:

    path.replace_with(lambda: ir_template.expression('a + 1'))
    path.insert_after(lambda: ir_template.statements('let x = 1; f(x);'))

The ops can be combined with ops built by op constructors:

    path.replace_with(lambda: jsir.JsirBinaryExpressionOp(
        '+', ir_template.expression('a'), path.node))

Unlike @babel/template, there are no placeholders: build the parts that vary
with op constructors or `ir_traverse.clone()` instead.

A snippet is parsed as a separate program, so it cannot use what is only valid
in context: top-level `await`, `yield`, `super`, `new.target`, `return`, or
labels of enclosing statements. The parsed ops keep the locations of the
snippet, not of the tree.
"""

from __future__ import annotations

from collections.abc import Iterator
import contextlib

from jsir.mlir import ir

from . import _jsir_ext
from . import _jsir_mutation
from . import _jsir_ops_gen
from ._jsir_ops_ext_base import JsirNodeOpInterface


def expression(source: str) -> JsirNodeOpInterface:
  """Parses a JS expression into ops at the current insertion point.

      path.replace_with(lambda: ir_template.expression('double(y)'))

  Args:
    source: An expression, e.g. `'a + 1'`.

  Returns:
    The expression op.

  Raises:
    ValueError: If `source` is not a single expression.
    RuntimeError: If no build callback is running.
  """
  context = _jsir_mutation.current_build_context('expression')
  # The newlines end any trailing line comment in `source`.
  with _parse(context, f'(\n{source}\n);', 'an expression', 1) as statements_:
    (statement_op,) = statements_
    if not isinstance(statement_op, _jsir_ops_gen.JsirExpressionStatementOp):
      raise ValueError(f'{source!r} is not an expression.')
    expression_op = statement_op.typed_expression
    while isinstance(
        expression_op, _jsir_ops_gen.JsirParenthesizedExpressionOp
    ):
      expression_op = expression_op.typed_expression
    _move_to_insertion_point(expression_op)
  return expression_op


def statement(source: str) -> JsirNodeOpInterface:
  """Parses a JS statement into ops at the current insertion point.

  Args:
    source: A statement, e.g. `'f(x);'`.

  Returns:
    The statement op.

  Raises:
    ValueError: If `source` is not a single statement, or is a directive.
    RuntimeError: If no build callback is running.
  """
  (statement_op,) = _statements(
      _jsir_mutation.current_build_context('statement'),
      source,
      'one statement',
      1,
  )
  return statement_op


def statements(source: str) -> list[JsirNodeOpInterface]:
  """Parses JS statements into ops at the current insertion point.

  Args:
    source: Statements, e.g. `'let x = 1; f(x);'`.

  Returns:
    The statement ops, in order.

  Raises:
    ValueError: If `source` has directives, e.g. `'use strict';`.
    RuntimeError: If no build callback is running.
  """
  return _statements(
      _jsir_mutation.current_build_context('statements'),
      source,
      'statements',
      None,
  )


def _statements(
    context: ir.Context, source: str, what: str, count: int | None
) -> list[JsirNodeOpInterface]:
  with _parse(context, source, what, count) as statement_ops:
    for statement_op in statement_ops:
      _move_to_insertion_point(statement_op)
  return statement_ops


@contextlib.contextmanager
def _parse(
    context: ir.Context, source: str, what: str, count: int | None
) -> Iterator[list[JsirNodeOpInterface]]:
  """Parses `source` in `context` and yields its statements.

  The caller moves what it needs out of the parsed program within the `with`
  block; the rest is erased when it exits.

  Args:
    context: The MLIR context of the active build.
    source: A JS program.
    what: What `source` should be, for error messages.
    count: The number of statements that `source` must have, if any.

  Yields:
    The program's top-level statements.

  Raises:
    ValueError: If `source` has directives or not `count` statements.
  """
  file_op = _jsir_ext.parse_js_to_file_op(
      source, context._CAPIPtr  # pylint: disable=protected-access
  ).opview
  try:
    program = file_op.typed_program
    if program.typed_directives:
      raise ValueError(
          f'{source!r} has directives, which the template helpers do not'
          ' support.'
      )
    statement_ops = program.typed_body
    if count is not None and len(statement_ops) != count:
      raise ValueError(f'{source!r} is not {what}.')
    yield statement_ops
  finally:
    # Drops the uses of moved values, e.g. by a `ParenthesizedExpression`.
    _jsir_ext.drop_all_references(file_op.operation)
    file_op.operation.erase()


def _move_to_insertion_point(node: JsirNodeOpInterface) -> None:
  """Moves the ops of `node` to the current insertion point."""
  ip = ir.InsertionPoint.current
  for op in _jsir_mutation.subtree_ops(node):
    ip.insert(op.operation.detach_from_parent().operation)
