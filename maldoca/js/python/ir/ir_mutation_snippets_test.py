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

"""Checks standalone JSIR mutation snippets against their expected JS output.

Each case is a JS input, up to two Python snippets that mutate the parsed JSIR,
and the JS that the mutated JSIR should print as:

  raw: An implementation using the raw MLIR Python bindings, or None.
  traverse: An implementation using the JSIR traverse API, or None.

Each implementation runs on a fresh parse of `source`, and both must print as
`expected`. To add a case, paste these fields into `_CASES`. The snippets run
with these names bound:

  module_op: The `jsir.file` op parsed from `source`.
  ir: `mlir.ir`.
  jsir, jshir: The JSIR and JSHIR dialect modules.
  tr: The JSIR traversal API (`ir_traverse`).
  traverse, Options: `tr.traverse` and `tr.Options`.
  ir_template: Builds nodes from JS source (`ir_template`).
  constant_propagation: `ConstantPropagation`; call it on `module_op`.
"""

from collections.abc import Callable
import math
import textwrap
import traceback
from typing import Any

from absl.testing import absltest
from absl.testing import parameterized
from mlir import ir

from maldoca.js.python.ir import _jsir_ext
from maldoca.js.python.ir import conversion
from maldoca.js.python.ir import ir_template
from maldoca.js.python.ir import jshir
from maldoca.js.python.ir import jsir
from maldoca.js.python.traverse import ir as tr

# The value of an op that `ConstantPropagation` cannot determine.
_UNKNOWN = object()


def _js_string(value: Any) -> str:
  """Converts a constant to a string the way JavaScript's `String()` does."""
  if isinstance(value, bool):
    return 'true' if value else 'false'
  if isinstance(value, float) and value.is_integer():
    return str(int(value))
  return str(value)


def _strict_equals(left: Any, right: Any) -> bool:
  return type(left) is type(right) and left == right


def _add(left: Any, right: Any) -> Any:
  if isinstance(left, str) or isinstance(right, str):
    return _js_string(left) + _js_string(right)
  return left + right


_BINARY_OPERATORS: dict[str, Callable[[Any, Any], Any]] = {
    '+': _add,
    '-': lambda left, right: left - right,
    '*': lambda left, right: left * right,
    '===': _strict_equals,
    '!==': lambda left, right: not _strict_equals(left, right),
}


class ConstantPropagation:
  """A small constant propagation over JSIR, for snippets.

  A Python stand-in for the C++ JSIR constant propagation, which is not exposed
  to Python. It folds:
    - string, numeric and boolean literals;
    - `+`, `-`, `*`, `===` and `!==` on constants;
    - parenthesized expressions;
    - `?:`: the taken branch if the test is constant, otherwise the value both
      branches agree on (the join of the two regions);
    - identifiers declared exactly once with an initializer and never
      reassigned.
  """

  # The initializer of each identifier declared exactly once and never
  # reassigned, None for the other declared identifiers.
  _inits: dict[str, ir.OpView | None]

  def __init__(self, module_op: ir.OpView) -> None:
    self._inits = {}
    declarations: dict[str, int] = {}
    reassigned: set[str] = set()

    def visit(op: ir.Operation) -> ir.WalkResult:
      view = op.opview
      if isinstance(view, jsir.JsirVariableDeclaratorOp):
        target = view.typed_id
        if isinstance(target, jsir.JsirIdentifierRefOp):
          name = target.typed_name
          declarations[name] = declarations.get(name, 0) + 1
          self._inits[name] = view.typed_init
      elif isinstance(view, jsir.JsirAssignmentExpressionOp):
        target = view.typed_left
        if isinstance(target, jsir.JsirIdentifierRefOp):
          reassigned.add(target.typed_name)
      elif isinstance(view, jsir.JsirUpdateExpressionOp):
        target = view.typed_argument
        if isinstance(target, jsir.JsirIdentifierRefOp):
          reassigned.add(target.typed_name)
      return ir.WalkResult.ADVANCE

    module_op.walk(visit)
    for name, count in declarations.items():
      if count != 1 or name in reassigned:
        self._inits[name] = None

  def lookup(self, op: ir.Operation | ir.OpView | None) -> Any:
    """Returns the constant value of `op`'s result, or None if unknown."""
    value = self._evaluate(op, frozenset())
    return None if value is _UNKNOWN else value

  def truthiness(self, op: ir.Operation | ir.OpView | None) -> bool | None:
    """Returns whether `op`'s result is truthy in JavaScript, or None."""
    value = self._evaluate(op, frozenset())
    if value is _UNKNOWN:
      return None
    if isinstance(value, float) and math.isnan(value):
      return False
    return bool(value)

  def _evaluate(self, op: Any, resolving: frozenset[str]) -> Any:
    """Returns the constant value of `op`, or `_UNKNOWN`.

    Args:
      op: An op, or anything else (which is unknown).
      resolving: Identifiers being resolved, to stop on cyclic definitions.
    """
    if isinstance(op, ir.Operation):
      op = op.opview
    if not isinstance(op, ir.OpView):
      return _UNKNOWN
    if isinstance(
        op,
        (
            jsir.JsirStringLiteralOp,
            jsir.JsirNumericLiteralOp,
            jsir.JsirBooleanLiteralOp,
        ),
    ):
      return op.typed_value
    if isinstance(op, jsir.JsirParenthesizedExpressionOp):
      return self._evaluate(op.typed_expression, resolving)
    if isinstance(op, jsir.JsirBinaryExpressionOp):
      fold = _BINARY_OPERATORS.get(op.typed_operator)
      left = self._evaluate(op.typed_left, resolving)
      right = self._evaluate(op.typed_right, resolving)
      if fold is None or _UNKNOWN in (left, right):
        return _UNKNOWN
      return fold(left, right)
    if isinstance(op, jshir.JshirConditionalExpressionOp):
      test = self.truthiness(op.typed_test)
      consequent = self._evaluate(op.typed_consequent, resolving)
      alternate = self._evaluate(op.typed_alternate, resolving)
      if test is not None:
        return consequent if test else alternate
      if consequent is not _UNKNOWN and _strict_equals(consequent, alternate):
        return consequent
      return _UNKNOWN
    if isinstance(op, jsir.JsirIdentifierOp):
      name = op.typed_name
      if name in resolving:
        return _UNKNOWN
      return self._evaluate(self._inits.get(name), resolving | {name})
    return _UNKNOWN


_CASES = (
    dict(
        testcase_name='dead_branch',
        source="""
            const env = "production";
            const debug = env !== "production";
            if (debug) {
              log("debug build");
            } else {
              let start = now();
              run(start);
            }
        """,
        raw="""
            consts = constant_propagation(module_op)

            def visitor(op: ir.Operation) -> ir.WalkResult:
              op_view = op.opview
              if not isinstance(op_view, jshir.JshirIfStatementOp):
                return ir.WalkResult.ADVANCE
              t = consts.truthiness(op_view.test.owner)
              if t is None:
                return ir.WalkResult.ADVANCE
              region: ir.Region = op_view.consequent if t else op_view.alternate
              if region.blocks:             # branch present?
                # Check invariants:
                assert len(region.blocks) == 1
                block: ir.Block = region.blocks[0]
                assert len(block.operations) == 1
                block_op: ir.Operation = block.operations[0]
                block_op.move_before(op)
              op.erase()
              return ir.WalkResult.ADVANCE

            module_op.walk(visitor)
        """,
        traverse="""
            consts = constant_propagation(module_op)
            def visit_if(path: tr.IrNodePath[jshir.JshirIfStatementOp]) -> None:
              t = consts.truthiness(path.node.typed_test)
              if t is None:
                return
              kept = path.get('consequent' if t else 'alternate')
              path.replace_with(lambda: kept.node)
            traverse(module_op, Options(IfStatement=visit_if))
        """,
        expected="""
            const env = "production";
            const debug = env !== "production";
            {
              let start = now();
              run(start);
            }
        """,
    ),
    dict(
        testcase_name='dynamic_call',
        source="""
            var k = cond ? "ev" + "al" : "eval";
            window[k]("alert(1)");
        """,
        raw="""
            consts = constant_propagation(module_op)
            def visitor(op: ir.Operation) -> ir.WalkResult:
              op_view: ir.OpView = op.opview
              if not isinstance(op_view, jsir.JsirCallExpressionOp):
                return ir.WalkResult.ADVANCE
              callee: ir.OpView | ir.Block = op_view.callee.owner
              if (not isinstance(callee, jsir.JsirMemberExpressionOp)
                  or callee.literal_property is not None):
                return ir.WalkResult.ADVANCE
              property: ir.OpView | ir.Block = callee.computed_property.owner
              name = consts.lookup(property)
              if not (isinstance(name, str) and name.isidentifier()):
                return ir.WalkResult.ADVANCE
              with ir.InsertionPoint(callee):
                static = jsir.JsirMemberExpressionOp(
                    callee.object, literal_property=jsir.JsirIdentifierAttr.get(name))
              callee.result.replace_all_uses_with(static.result)
              callee.erase()
              property.erase()
              return ir.WalkResult.ADVANCE
            module_op.walk(visitor)
        """,
        traverse="""
            consts = constant_propagation(module_op)
            def visit_call(
                path: tr.IrNodePath[jsir.JsirCallExpressionOp],
            ) -> None:
              callee = path.get('callee')
              if not callee.is_member_expression():
                return
              name = consts.lookup(callee.node.typed_property)
              if not (isinstance(name, str) and name.isidentifier()):
                return
              obj = callee.get('object')
              attr = jsir.JsirIdentifierAttr.get(name)
              callee.replace_with(
                  lambda: jsir.JsirMemberExpressionOp(
                      obj.node, literal_property=attr))
            traverse(module_op, Options(CallExpression=visit_call))
        """,
        expected="""
            var k = cond ? "ev" + "al" : "eval";
            window.eval("alert(1)");
        """,
    ),
    dict(
        testcase_name='static_member',
        source="""
            window["eval"]("alert(1)");
        """,
        raw="""
            def visitor(op: ir.Operation) -> ir.WalkResult:
              op_view: ir.OpView = op.opview
              if (not isinstance(op_view, jsir.JsirMemberExpressionOp)
                  or op_view.literal_property is not None):
                return ir.WalkResult.ADVANCE
              obj = op_view.object.owner
              prop = op_view.computed_property.owner
              if not (isinstance(obj, jsir.JsirIdentifierOp)
                      and isinstance(prop, jsir.JsirStringLiteralOp)):
                return ir.WalkResult.ADVANCE
              with ir.InsertionPoint(op_view):
                static = jsir.JsirMemberExpressionOp(
                    op_view.object,
                    literal_property=jsir.JsirIdentifierAttr.get(prop.typed_value))
              op_view.result.replace_all_uses_with(static.result)
              op.erase()
              prop.erase()
              return ir.WalkResult.ADVANCE
            module_op.walk(visitor)
        """,
        traverse="""
            def visit_member(
                path: tr.IrNodePath[jsir.JsirMemberExpressionOp],
            ) -> None:
              obj, prop = path.get('object'), path.get('property')
              if obj.is_identifier() and prop.is_string_literal():
                name = f'{obj.node.typed_name}.{prop.node.typed_value}'
                path.replace_with(lambda: ir_template.expression(name))

            tr.traverse(module_op, tr.Options(MemberExpression=visit_member))
        """,
        expected="""
            window.eval("alert(1)");
        """,
    ),
    dict(
        testcase_name='constant_loop_test',
        source="""
            const env = "developer";
            const debug = env !== "production";
            while (debug) {
              log("debugging build");
            }
        """,
        raw="""
            consts = constant_propagation(module_op)
            def visitor(op: ir.Operation) -> ir.WalkResult:
              op_view: ir.OpView = op.opview
              if not isinstance(op_view, jshir.JshirWhileStatementOp):
                return ir.WalkResult.ADVANCE
              test = op_view.test.blocks[0].operations[-1].argument.owner
              t = consts.truthiness(test)
              if t is None:
                return ir.WalkResult.ADVANCE
              with ir.InsertionPoint(test):
                literal = jsir.JsirBooleanLiteralOp(ir.BoolAttr.get(t))
              test.result.replace_all_uses_with(literal.result)
              test.erase()
              return ir.WalkResult.ADVANCE
            module_op.walk(visitor)
        """,
        traverse="""
            consts = constant_propagation(module_op)
            def visit_while(
                path: tr.IrNodePath[jshir.JshirWhileStatementOp],
            ) -> None:
              test = path.get('test')
              t = consts.truthiness(test.node)
              if t is None:
                return
              test.replace_with(lambda: jsir.JsirBooleanLiteralOp(t))
            traverse(module_op, Options(WhileStatement=visit_while))
        """,
        expected="""
            const env = "developer";
            const debug = env !== "production";
            while (true) {
              log("debugging build");
            }
        """,
    ),
    dict(
        # Same as `constant_loop_test`, but builds the literal from JS source.
        testcase_name='constant_loop_test_expression',
        source="""
            const env = "developer";
            const debug = env !== "production";
            while (debug) {
              log("debugging build");
            }
        """,
        raw=None,
        traverse="""
            consts = constant_propagation(module_op)

            def visit_while(
                path: tr.IrNodePath[jshir.JshirWhileStatementOp],
            ) -> None:
              op = path.node  # JshirWhileStatementOp
              t = consts.truthiness(op.typed_test)
              if t is None:
                return
              path.get('test').replace_with(
                  lambda: ir_template.expression('true' if t else 'false'))

            traverse(module_op, Options(WhileStatement=visit_while))
        """,
        expected="""
            const env = "developer";
            const debug = env !== "production";
            while (true) {
              log("debugging build");
            }
        """,
    ),
)


def _dedent(snippet: str) -> str:
  return textwrap.dedent(snippet).strip()


class IrMutationSnippetsTest(parameterized.TestCase):

  ctx: ir.Context

  def setUp(self) -> None:
    super().setUp()
    self.ctx = ir.Context()
    self.ctx.allow_unregistered_dialects = True
    jsir.register_dialects(self.ctx)
    self.enterContext(self.ctx)
    self.enterContext(ir.Location.unknown())

  def _check_snippet(
      self, source: str, snippet: str | None, expected: str
  ) -> None:
    """Runs `snippet` on a fresh parse of `source` and checks the printed JS."""
    if snippet is None:
      self.skipTest('No implementation for this case.')
    module_op = conversion.parse_js_to_file_op(
        _dedent(source), context=self.ctx
    )
    names = {
        'module_op': module_op,
        'ir': ir,
        'jsir': jsir,
        'jshir': jshir,
        'tr': tr,
        'traverse': tr.traverse,
        'Options': tr.Options,
        'ir_template': ir_template,
        'constant_propagation': ConstantPropagation,
    }
    try:
      exec(_dedent(snippet), names)  # pylint: disable=exec-used
    except Exception:  # pylint: disable=broad-exception-caught
      self.fail(
          f'The snippet raised:\n{traceback.format_exc()}\nIR:\n{module_op}'
      )

    self.assertTrue(module_op.verify(), f'Invalid IR:\n{module_op}')
    self.assertEqual(_jsir_ext.print_js(module_op.operation), _dedent(expected))

  @parameterized.named_parameters(*_CASES)
  def test_raw(self, source: str, raw: str | None, traverse: str | None,
               expected: str):
    """Runs the case's raw MLIR Python bindings implementation."""
    del traverse  # Unused.
    self._check_snippet(source, raw, expected)

  @parameterized.named_parameters(*_CASES)
  def test_traverse(self, source: str, raw: str | None, traverse: str | None,
                    expected: str):
    """Runs the case's JSIR traverse API implementation."""
    del raw  # Unused.
    self._check_snippet(source, traverse, expected)


if __name__ == '__main__':
  absltest.main()
