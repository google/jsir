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

"""Tests for the Babel-style traversal of JSIR/JSHIR ops."""

from absl.testing import absltest
from mlir import ir
from maldoca.js.python.ir import conversion
from maldoca.js.python.ir import jsir
from maldoca.js.python.traverse import ir as tr
from maldoca.js.python.traverse import ir_generated as trg


class TraverseTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.ctx = ir.Context()
    self.ctx.allow_unregistered_dialects = True
    jsir.register_dialects(self.ctx)
    self.enterContext(self.ctx)

  def _parse(self, source: str) -> jsir.JsirFileOp:
    return conversion.parse_js_to_file_op(source, context=self.ctx)

  def _visit_order(self, source: str) -> list[str]:
    """Returns `enter:<type>` / `exit:<type>` events for every visited node."""
    events: list[str] = []
    tr.traverse(
        self._parse(source),
        tr.Options(
            enter=lambda path: events.append(f'enter:{path.node.NODE_TYPE}'),
            exit=lambda path: events.append(f'exit:{path.node.NODE_TYPE}'),
        ),
    )
    return events

  def test_enter_exit_traversal_order(self):
    """Verifies pre-order (enter) and post-order (exit) traversal order."""
    events: list[str] = []

    def name(path: tr.IrNodePath[jsir.JsirFunctionDeclarationOp]) -> str:
      return path.node.typed_id.name.value

    tr.traverse(
        self._parse('function outer() { function inner() {} }'),
        tr.Options(
            FunctionDeclaration=tr.Options(
                enter=lambda path: events.append(f'enter:{name(path)}'),
                exit=lambda path: events.append(f'exit:{name(path)}'),
            )
        ),
    )

    self.assertEqual(
        events, ['enter:outer', 'enter:inner', 'exit:inner', 'exit:outer']
    )

  def test_visits_the_same_node_types_as_the_ast(self):
    """Verifies the visited tree, including attribute and region children."""
    self.assertEqual(
        self._visit_order('L: if (a.b && c) { break L; }'),
        [
            'enter:Program',
            'enter:LabeledStatement',
            'enter:Identifier',  # The `L` label attribute.
            'exit:Identifier',
            'enter:IfStatement',
            'enter:LogicalExpression',
            'enter:MemberExpression',
            'enter:Identifier',  # The `a` object op.
            'exit:Identifier',
            'enter:Identifier',  # The `b` property attribute.
            'exit:Identifier',
            'exit:MemberExpression',
            'enter:Identifier',  # The `c` operand, in the `right` region.
            'exit:Identifier',
            'exit:LogicalExpression',
            'enter:BlockStatement',
            'enter:BreakStatement',
            'enter:Identifier',
            'exit:Identifier',
            'exit:BreakStatement',
            'exit:BlockStatement',
            'exit:IfStatement',
            'exit:LabeledStatement',
            'exit:Program',
        ],
    )

  def test_hooks_receive_ops_and_attribute_nodes(self):
    """Verifies that hooks receive ops and attributes for a node type."""
    nodes: list[trg.IdentifierNode] = []
    tr.traverse(
        self._parse('function f(a) {} a.b;'),
        tr.Options(Identifier=lambda path: nodes.append(path.node)),
    )

    self.assertEqual(
        [(type(node), node.typed_name) for node in nodes],
        [
            (jsir.JsirIdentifierAttr, 'f'),
            (jsir.JsirIdentifierRefOp, 'a'),
            (jsir.JsirIdentifierOp, 'a'),
            (jsir.JsirIdentifierAttr, 'b'),
        ],
    )

  def test_alias_visitors_and_definition_order(self):
    """Verifies concrete hooks run before alias hooks, in definition order."""
    events: list[str] = []
    tr.traverse(
        self._parse('x + 1;'),
        tr.Options(
            Literal=lambda path: events.append(
                f'Literal:{path.node.node_type}'
            ),
            Expression=lambda path: events.append(
                f'Expression:{path.node.node_type}'
            ),
            Identifier=lambda path: events.append('Identifier'),
            exit=lambda path: events.append(f'exit:{path.node.node_type}'),
        ),
    )

    self.assertEqual(
        events,
        [
            'Expression:BinaryExpression',
            'Identifier',
            'Expression:Identifier',
            'exit:Identifier',
            'Literal:NumericLiteral',
            'Expression:NumericLiteral',
            'exit:NumericLiteral',
            'exit:BinaryExpression',
            'exit:ExpressionStatement',
            'exit:Program',
        ],
    )

  def test_skip_and_stop(self):
    """Verifies `skip()` prunes children and `stop()` halts the traversal."""
    events: list[str] = []

    def on_function(
        path: tr.IrNodePath[jsir.JsirFunctionDeclarationOp],
    ) -> None:
      events.append(f'function:{path.node.typed_id.name.value}')
      path.skip()

    def on_call(path: tr.IrNodePath[jsir.JsirCallExpressionOp]) -> None:
      events.append('call')
      path.stop()

    tr.traverse(
        self._parse('function f() { g(); } h(); i();'),
        tr.Options(
            FunctionDeclaration=on_function,
            CallExpression=on_call,
            Identifier=lambda path: events.append(path.node.typed_name),
        ),
    )

    self.assertEqual(events, ['function:f', 'call'])

  def test_node_path_navigation(self):
    """Verifies keys, `get()`, `find_parent()` and ancestry checks."""
    file_op = self._parse('class A extends B { m() { return 1; } }')
    paths: dict[str, tr.IrNodePath[tr.JsirNode]] = {}

    def record(path: tr.IrNodePath[tr.JsirNode]) -> None:
      paths.setdefault(path.node.node_type, path)

    tr.traverse(file_op, tr.Options(enter=record))

    class_path = paths['ClassDeclaration']
    self.assertEqual(class_path.key, ('body', 0))
    self.assertEqual(class_path.listKey, 'body')
    self.assertTrue(class_path.in_list)
    self.assertEqual(class_path.parent_key, 'body')
    self.assertIsInstance(class_path.parent, jsir.JsirProgramOp)

    super_class = class_path.get('super_class')
    self.assertEqual(super_class.key, 'super_class')
    self.assertTrue(super_class.is_identifier(name='B'))
    self.assertFalse(super_class.is_identifier(name='A'))
    self.assertTrue(super_class.isExpression())
    self.assertEqual(class_path.get('superClass').node, super_class.node)
    self.assertEqual(class_path.get('id').node.typed_name, 'A')
    self.assertIsNone(class_path.get('missing'))

    method = class_path.get('body.body.0')
    self.assertTrue(method.is_class_method())
    (statement,) = method.get('body.body')
    self.assertTrue(statement.is_return_statement())
    self.assertTrue(statement.get('argument').is_numeric_literal(value=1.0))

    return_path = paths['ReturnStatement']
    self.assertIs(
        return_path.find_parent(lambda p: p.is_class_declaration()),
        class_path,
    )
    self.assertTrue(return_path.is_descendant_of(class_path))
    self.assertTrue(class_path.is_ancestor(return_path))
    self.assertFalse(class_path.is_descendant_of(return_path))
    # Paths created by `get()` are equal to the traversal's by node identity.
    self.assertTrue(return_path.is_descendant_of(class_path.get('body')))

  def test_get_indexes_past_list_holes(self):
    """Verifies `get()` indexes the raw list, holes included."""
    file_op = self._parse('[a, , b];')
    array_paths: list[tr.IrNodePath[jsir.JsirArrayExpressionOp]] = []
    tr.traverse(file_op, tr.Options(ArrayExpression=array_paths.append))

    self.assertLen(array_paths, 1)
    array_path = array_paths[0]
    self.assertIsNone(array_path.get('elements.1'))
    self.assertEqual(array_path.get('elements.2').node.typed_name, 'b')
    self.assertEqual(
        [path.key for path in array_path.get('elements')],
        [('elements', 0), ('elements', 2)],
    )

  def test_attribute_node_keys_are_distinct_per_location(self):
    """Verifies equal attributes at different locations are both visited."""
    names: list[str] = []
    tr.traverse(
        self._parse('a.x; b.x;'),
        tr.Options(
            MemberExpression=lambda path: names.append(
                path.get('property').node.typed_name
            ),
            Identifier=lambda path: names.append(path.node.typed_name),
        ),
    )

    self.assertEqual(names, ['x', 'a', 'x', 'x', 'b', 'x'])

  def test_state_and_sub_traversal(self):
    """Verifies state passing and `IrNodePath.traverse()` sub-traversals."""
    counts: dict[str, int] = {}

    def count_identifiers(
        path: tr.IrNodePath[trg.IdentifierNode], state: dict[str, int]
    ) -> None:
      state[path.node.typed_name] = state.get(path.node.typed_name, 0) + 1

    def on_function(
        path: tr.IrNodePath[jsir.JsirFunctionDeclarationOp],
    ) -> None:
      path.traverse(tr.Options(Identifier=count_identifiers), counts)
      path.skip()

    tr.traverse(
        self._parse('function f(x) { return x + y; } z;'),
        tr.Options(FunctionDeclaration=on_function),
    )

    self.assertEqual(counts, {'f': 1, 'x': 2, 'y': 1})

  def test_visit_self(self):
    """Verifies `visit_self` visits the root path before its descendants."""
    file_op = self._parse('a;')
    events: list[str] = []
    tr.traverse(
        file_op,
        tr.Options(enter=lambda path: events.append(path.node.node_type)),
        parent_path=tr.IrNodePath(file_op),
        visit_self=True,
    )

    self.assertEqual(
        events, ['File', 'Program', 'ExpressionStatement', 'Identifier']
    )

    with self.assertRaisesRegex(ValueError, 'providing an IrNodePath'):
      tr.traverse(file_op, tr.Options(), visit_self=True)
    with self.assertRaisesRegex(ValueError, 'must be the IrNodePath'):
      tr.traverse(
          file_op,
          tr.Options(),
          parent_path=tr.IrNodePath(file_op.typed_program),
      )

  def test_node_key_identifies_ops_across_op_views(self):
    """Verifies paths to the same op compare equal across `OpView` objects."""
    file_op = self._parse('a;')
    program = file_op.typed_program
    self.assertEqual(
        tr.IrNodePath(program).node_key(),
        tr.IrNodePath(file_op.typed_program).node_key(),
    )
    # The traversal accepts a `parent_path` holding a different `OpView` of the
    # same op.
    tr.traverse(
        file_op.typed_program, tr.Options(), parent_path=tr.IrNodePath(program)
    )

  def test_jshir_regions_are_traversed(self):
    """Verifies children in JSHIR statement and expression regions."""
    self.assertEqual(
        [
            event
            for event in self._visit_order(
                'while (a) { b ? c : d; } for (;;) {}'
            )
            if event.startswith('enter:')
        ],
        [
            'enter:Program',
            'enter:WhileStatement',
            'enter:Identifier',
            'enter:BlockStatement',
            'enter:ExpressionStatement',
            'enter:ConditionalExpression',
            'enter:Identifier',
            'enter:Identifier',
            'enter:Identifier',
            'enter:ForStatement',
            'enter:BlockStatement',
        ],
    )


if __name__ == '__main__':
  absltest.main()
