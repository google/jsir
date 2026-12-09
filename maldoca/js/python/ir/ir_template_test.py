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

"""Tests for building JSIR/JSHIR nodes from JS source with `ir_template`."""

from typing import TypeVar

from absl.testing import absltest
from mlir import ir

from maldoca.js.python.ir import _jsir_ext
from maldoca.js.python.ir import _jsir_mutation as mutation
from maldoca.js.python.ir import conversion
from maldoca.js.python.ir import ir_template
from maldoca.js.python.ir import jshir
from maldoca.js.python.ir import jsir

_OpT = TypeVar('_OpT', bound=ir.OpView)


class IrTemplateTest(absltest.TestCase):

  ctx: ir.Context
  # Receives the ops that mutations remove, which `_print` erases.
  graveyard: mutation.Graveyard

  def setUp(self) -> None:
    super().setUp()
    self.ctx = ir.Context()
    self.ctx.allow_unregistered_dialects = True
    jsir.register_dialects(self.ctx)
    self.enterContext(self.ctx)
    self.graveyard = mutation.Graveyard()

  def _parse(self, source: str) -> jsir.JsirFileOp:
    return conversion.parse_js_to_file_op(source, context=self.ctx)

  def _single_op(self, file_op: jsir.JsirFileOp, op_type: type[_OpT]) -> _OpT:
    ops: list[_OpT] = []

    def callback(op: ir.Operation) -> ir.WalkResult:
      if isinstance(op.opview, op_type):
        ops.append(op.opview)
      return ir.WalkResult.ADVANCE

    file_op.walk(callback)
    self.assertLen(ops, 1)
    return ops[0]

  def _print(self, file_op: jsir.JsirFileOp) -> str:
    """Flushes the graveyard, verifies `file_op` and prints it."""
    self.graveyard.flush()
    self.assertTrue(file_op.verify())
    return _jsir_ext.print_js(file_op.operation)

  def test_outside_a_build(self):
    for helper in (
        ir_template.expression,
        ir_template.statement,
        ir_template.statements,
    ):
      with self.subTest(helper=helper.__name__):
        with self.assertRaisesRegex(
            RuntimeError,
            f'`{helper.__name__}\\(\\)` can only be called in a build callback',
        ):
          helper('a;')

  def test_expression(self):
    file_op = self._parse('f(a);')
    call = self._single_op(file_op, jsir.JsirCallExpressionOp)
    mutation.replace_child(
        call,
        'arguments',
        0,
        call.typed_arguments[0],
        lambda: ir_template.expression('{ x: 1 } // comment'),
        self.graveyard,
    )
    self.assertEqual(self._print(file_op), 'f({\n  x: 1\n});')

  def test_expression_in_built_op(self):
    file_op = self._parse('a;')
    statement = self._single_op(file_op, jsir.JsirExpressionStatementOp)
    mutation.replace_child(
        statement,
        'expression',
        None,
        statement.typed_expression,
        lambda: jsir.JsirBinaryExpressionOp(
            '+', ir_template.expression('(b)'), ir_template.expression('c * d')
        ),
        self.graveyard,
    )
    self.assertEqual(self._print(file_op), 'b + c * d;')

  def test_statements(self):
    file_op = self._parse('a;')
    program = file_op.typed_program
    mutation.replace_child(
        program,
        'body',
        0,
        program.typed_body[0],
        lambda: ir_template.statement('if (x) { y(); }'),
        self.graveyard,
    )
    mutation.insert_children(
        program, 'body', 1, lambda: ir_template.statements('let z = 1;\nz++;')
    )
    self.assertEqual(
        self._print(file_op), 'if (x) {\n  y();\n}\nlet z = 1;\nz++;'
    )

  def test_statements_in_regions(self):
    file_op = self._parse('a;')
    program = file_op.typed_program
    mutation.insert_children(
        program,
        'body',
        1,
        lambda: jshir.JshirBlockStatementOp(
            body=lambda: ir_template.statements('b;\nc;')
        ),
    )
    self.assertEqual(self._print(file_op), 'a;\n{\n  b;\n  c;\n}')

  def test_invalid_sources(self):
    file_op = self._parse('f(a);')
    call = self._single_op(file_op, jsir.JsirCallExpressionOp)
    program = file_op.typed_program
    cases = [
        (
            'arguments',
            0,
            lambda: ir_template.expression('a); (b'),
            'not an expr',
        ),
        (
            'body',
            0,
            lambda: ir_template.statement('a; b;'),
            'not one statement',
        ),
        (
            'body',
            0,
            lambda: ir_template.statements("'use strict';"),
            'directives',
        ),
    ]
    for key, index, build, message in cases:
      with self.subTest(message=message):
        owner = call if key == 'arguments' else program
        old = (
            call.typed_arguments[index]
            if key == 'arguments'
            else program.typed_body[index]
        )
        with self.assertRaisesRegex(ValueError, message):
          mutation.replace_child(owner, key, index, old, build, self.graveyard)
    self.assertEqual(self._print(file_op), 'f(a);')


if __name__ == '__main__':
  absltest.main()
