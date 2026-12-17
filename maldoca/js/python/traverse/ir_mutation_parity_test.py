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

"""Checks that JSIR mutations produce the same JavaScript as AST mutations.

Each case parses the same source into a Python AST and into JSIR, applies a
transform to each with the matching traversal, and compares the JavaScript that
both print. Visitors that only read, skip or remove are shared by both trees;
visitors that replace or insert build nodes, so they are written once per tree:
with node objects for the AST, and with build callbacks for JSIR.
"""

import json

from absl.testing import absltest
from mlir import ir

from maldoca.js.python.ast import ast_generated as ast
from maldoca.js.python.ir import _jsir_ext
from maldoca.js.python.ir import conversion
from maldoca.js.python.ir import ir_template
from maldoca.js.python.ir import jsir
from maldoca.js.python.traverse import ast as ast_tr
from maldoca.js.python.traverse import ir as ir_tr

_OPERATORS = {
    '+': lambda a, b: a + b,
    '-': lambda a, b: a - b,
    '*': lambda a, b: a * b,
}

# A path of either tree, for the visitors that both trees share.
_AnyNodePath = ast_tr.AstNodePath | ir_tr.IrNodePath


def _remove_console_log(path: _AnyNodePath) -> None:
  """Removes `console.log(...)` calls, and their statements. Shared."""
  callee = path.get('callee')
  if (
      callee.is_member_expression()
      and callee.get('object').is_identifier(name='console')
      and callee.get('property').is_identifier(name='log')
  ):
    if path.parent_path.is_expression_statement():
      path.parent_path.remove()
    else:
      path.remove()


class TraverseMutationParityTest(absltest.TestCase):

  ctx: ir.Context

  def setUp(self) -> None:
    super().setUp()
    self.ctx = ir.Context()
    self.ctx.allow_unregistered_dialects = True
    jsir.register_dialects(self.ctx)
    self.enterContext(self.ctx)

  def _assert_parity(
      self,
      source: str,
      ast_options: ast_tr.Options,
      ir_options: ir_tr.Options,
      expected: str,
  ) -> None:
    """Transforms `source` on both trees and checks that both print `expected`.

    Args:
      source: The JavaScript to transform.
      ast_options: The visitors to traverse the AST with.
      ir_options: The visitors to traverse the JSIR with.
      expected: The JavaScript that both transformed trees must print.
    """
    file_node = ast.Node.from_json(
        json.loads(_jsir_ext.parse_js_to_ast_json(source))
    )
    ast_tr.traverse(file_node, ast_options)
    ast_result = _jsir_ext.generate_js(json.dumps(file_node.to_json()))

    file_op = conversion.parse_js_to_file_op(source, context=self.ctx)
    ir_tr.traverse(file_op, ir_options)
    self.assertTrue(file_op.verify())
    ir_result = _jsir_ext.print_js(file_op.operation)

    self.assertEqual(ast_result, ir_result)
    self.assertEqual(ir_result, expected)

  def test_remove(self):
    options = dict(CallExpression=_remove_console_log)
    self._assert_parity(
        "console.log('a');\nconsole.warn('b');\nf(console.log('c'));",
        ast_tr.Options(**options),
        ir_tr.Options(**options),
        "console.warn('b');\nf();",
    )

  def test_remove_optional_field(self):
    def remove_argument(path: _AnyNodePath) -> None:
      path.get('argument').remove()

    self._assert_parity(
        'function f() {\n  return a;\n}',
        ast_tr.Options(ReturnStatement=remove_argument),
        ir_tr.Options(ReturnStatement=remove_argument),
        'function f() {\n  return;\n}',
    )

  def test_skip_and_remove(self):
    def skip(path: _AnyNodePath) -> None:
      path.skip()

    def remove(path: _AnyNodePath) -> None:
      path.remove()

    self._assert_parity(
        'debugger;\nfunction f() {\n  debugger;\n}',
        ast_tr.Options(Function=skip, DebuggerStatement=remove),
        ir_tr.Options(Function=skip, DebuggerStatement=remove),
        'function f() {\n  debugger;\n}',
    )

  def test_constant_folding(self):
    def fold_ast(path: ast_tr.AstNodePath) -> None:
      left, right = path.node.left, path.node.right
      if isinstance(left, ast.NumericLiteral) and isinstance(
          right, ast.NumericLiteral
      ):
        value = _OPERATORS[path.node.operator](left.value, right.value)
        path.replace_with(ast.NumericLiteral(value=value))

    def fold_ir(path: ir_tr.IrNodePath) -> None:
      left, right = path.node.typed_left, path.node.typed_right
      if isinstance(left, jsir.JsirNumericLiteralOp) and isinstance(
          right, jsir.JsirNumericLiteralOp
      ):
        value = _OPERATORS[path.node.typed_operator](
            left.typed_value, right.typed_value
        )
        path.replace_with(lambda: jsir.JsirNumericLiteralOp(value))

    self._assert_parity(
        'const x = 2 + 3 * 4 - y;',
        ast_tr.Options(BinaryExpression=ast_tr.NodeVisitor(exit=fold_ast)),
        ir_tr.Options(BinaryExpression=ir_tr.NodeVisitor(exit=fold_ir)),
        'const x = 14 - y;',
    )

  def test_list_mutations(self):
    def statement_name(path: _AnyNodePath) -> str | None:
      expression = path.get('expression')
      if not expression.is_identifier():
        return None
      node = expression.node
      return node.name if isinstance(node, ast.Node) else node.typed_name

    def mutate_ast(path: ast_tr.AstNodePath) -> None:
      def stmt(name: str) -> ast.ExpressionStatement:
        return ast.ExpressionStatement(expression=ast.Identifier(name=name))

      if statement_name(path) == 'target':
        path.insert_before(stmt('before'))
        path.insert_after(stmt('after'))
        path.replace_with_multiple([stmt('r1'), stmt('r2')])

    def mutate_ir(path: ir_tr.IrNodePath) -> None:
      if statement_name(path) == 'target':
        path.insert_before(lambda: jsir.JsirIdentifierOp('before'))
        path.insert_after(lambda: ir_template.statement('after;'))
        path.replace_with_multiple(lambda: ir_template.statements('r1;\nr2;'))

    self._assert_parity(
        'first;\ntarget;\nlast;',
        ast_tr.Options(ExpressionStatement=mutate_ast),
        ir_tr.Options(ExpressionStatement=mutate_ir),
        'first;\nbefore;\nr1;\nr2;\nafter;\nlast;',
    )

  def test_replace_reusing_descendants(self):
    def swap_ast(path: ast_tr.AstNodePath) -> None:
      if path.node.operator == '-':
        path.replace_with(
            ast.BinaryExpression(
                operator='+', left=path.node.right, right=path.node.left
            )
        )

    def swap_ir(path: ir_tr.IrNodePath) -> None:
      if path.node.typed_operator == '-':
        path.replace_with(
            lambda: jsir.JsirBinaryExpressionOp(
                '+', path.get('right').node, path.get('left').node
            )
        )

    self._assert_parity(
        'f(a - g(b));',
        ast_tr.Options(BinaryExpression=swap_ast),
        ir_tr.Options(BinaryExpression=swap_ir),
        'f(g(b) + a);',
    )

  def test_replace_with_snippet(self):
    def double_ast(path: ast_tr.AstNodePath) -> None:
      if path.node.name == 'x':
        path.replace_with(
            ast.CallExpression(
                callee=ast.Identifier(name='double'),
                arguments=[ast.Identifier(name='y')],
            )
        )

    def double_ir(path: ir_tr.IrNodePath) -> None:
      if path.node.typed_name == 'x':
        path.replace_with(lambda: ir_template.expression('double(y)'))

    self._assert_parity(
        'x + 1;',
        ast_tr.Options(Identifier=double_ast),
        ir_tr.Options(Identifier=double_ir),
        'double(y) + 1;',
    )


if __name__ == '__main__':
  absltest.main()
