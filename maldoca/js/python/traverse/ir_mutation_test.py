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

"""Tests for the mutation methods of the JSIR traversal `IrNodePath`.

Ports the mutation cases of the Python AST's `ast_traverse_test.py`, checking
the mutated JSIR by printing it as JavaScript.
"""

import gc

from absl.testing import absltest
from mlir import ir
from maldoca.js.python.ir import _jsir_ext
from maldoca.js.python.ir import conversion
from maldoca.js.python.ir import jshir
from maldoca.js.python.ir import jsir
from maldoca.js.python.traverse import ir as tr
from maldoca.js.python.traverse import ir_generated as trg


class TraverseMutationTest(absltest.TestCase):

  ctx: ir.Context

  def setUp(self) -> None:
    super().setUp()
    self.ctx = ir.Context()
    self.ctx.allow_unregistered_dialects = True
    jsir.register_dialects(self.ctx)
    self.enterContext(self.ctx)

  def _parse(self, source: str) -> jsir.JsirFileOp:
    return conversion.parse_js_to_file_op(source, context=self.ctx)

  def _print(self, file_op: jsir.JsirFileOp) -> str:
    self.assertTrue(file_op.verify())
    return _jsir_ext.print_js(file_op.operation)

  def _statement_name(
      self, path: tr.IrNodePath[jsir.JsirExpressionStatementOp]
  ) -> str | None:
    """Returns the name of an `<identifier>;` statement, or None."""
    expression = path.get('expression')
    if expression.is_identifier():
      return expression.node.typed_name
    return None

  def test_remove_console_log_calls(self):
    """Removes console.log() statements while keeping console.warn()."""
    file_op = self._parse(
        "console.log('start');\n"
        "console.warn('large');\n"
        'const count = 5;\n'
        "console.log('end');"
    )

    def handle_call(path: tr.IrNodePath[jsir.JsirCallExpressionOp]) -> None:
      callee = path.get('callee')
      if (
          callee.is_member_expression()
          and callee.get('object').is_identifier(name='console')
          and callee.get('property').is_identifier(name='log')
      ):
        if path.parent_path and path.parent_path.is_expression_statement():
          path.parent_path.remove()
        else:
          path.remove()

    tr.traverse(file_op, tr.Options(CallExpression=handle_call))
    self.assertEqual(
        self._print(file_op), "console.warn('large');\nconst count = 5;"
    )

  def test_constant_folding_bottom_up(self):
    """Evaluates `2 + 3 * 4` to 14 with an exit hook."""
    file_op = self._parse('const computed = 2 + 3 * 4;')
    operators = {
        '+': lambda a, b: a + b,
        '*': lambda a, b: a * b,
    }

    def fold(path: tr.IrNodePath[jsir.JsirBinaryExpressionOp]) -> None:
      left, right = path.node.typed_left, path.node.typed_right
      if isinstance(left, jsir.JsirNumericLiteralOp) and isinstance(
          right, jsir.JsirNumericLiteralOp
      ):
        value = operators[path.node.typed_operator](
            left.typed_value, right.typed_value
        )
        path.replace_with(lambda: jsir.JsirNumericLiteralOp(value))

    tr.traverse(file_op, tr.Options(BinaryExpression=tr.NodeVisitor(exit=fold)))
    self.assertEqual(self._print(file_op), 'const computed = 14;')

  def test_list_mutations(self):
    """insert_before, insert_after and replace_with_multiple in a list."""
    file_op = self._parse('first;\ntarget;\nlast;')

    def visit(path: tr.IrNodePath[jsir.JsirExpressionStatementOp]) -> None:
      if self._statement_name(path) == 'target':
        # Expressions are wrapped in expression statements, like Babel does.
        path.insert_before(lambda: jsir.JsirIdentifierOp('before'))
        path.insert_after(lambda: jsir.JsirIdentifierOp('after'))
        path.replace_with_multiple(
            lambda: [
                jsir.JsirIdentifierOp('repl1'),
                jsir.JsirIdentifierOp('repl2'),
            ]
        )

    tr.traverse(file_op, tr.Options(ExpressionStatement=visit))
    self.assertEqual(
        self._print(file_op),
        'first;\nbefore;\nrepl1;\nrepl2;\nafter;\nlast;',
    )

  def test_list_mutations_visit_order(self):
    """Inserted nodes are visited after the queued siblings, as in Babel."""
    file_op = self._parse('a;\nb;\nc;')
    visited: list[str] = []

    def visit(path: tr.IrNodePath[jsir.JsirExpressionStatementOp]) -> None:
      name = self._statement_name(path)
      visited.append(name)
      if name == 'a':
        path.insert_before(lambda: jsir.JsirIdentifierOp('pre_a'))
        path.insert_after(lambda: jsir.JsirIdentifierOp('post_a'))
      elif name == 'b':
        path.remove()

    tr.traverse(file_op, tr.Options(ExpressionStatement=visit))
    self.assertEqual(visited, ['a', 'b', 'c', 'pre_a', 'post_a'])
    self.assertEqual(self._print(file_op), 'pre_a;\na;\npost_a;\nc;')

  def test_list_mutations_return_paths_to_inserted_nodes(self):
    """List mutations return paths to the new nodes."""
    file_op = self._parse('target;')
    program_path = tr.IrNodePath(file_op).get('program')
    path = program_path.get('body.0')

    before_paths = path.insert_before(
        lambda: [jsir.JsirIdentifierOp('b1'), jsir.JsirIdentifierOp('b2')]
    )
    self.assertEqual([p.key for p in before_paths], [('body', 0), ('body', 1)])
    self.assertEqual(path.key, ('body', 2))

    after_paths = path.insert_after(lambda: jsir.JsirIdentifierOp('a1'))
    self.assertLen(after_paths, 1)
    after_path = after_paths[0]
    self.assertEqual(after_path.key, ('body', 3))

    repl_paths = path.replace_with_multiple(
        lambda: [jsir.JsirIdentifierOp('r1'), jsir.JsirIdentifierOp('r2')]
    )
    self.assertTrue(path.removed)
    self.assertEqual([p.key for p in repl_paths], [('body', 2), ('body', 3)])
    for p in [*before_paths, after_path, *repl_paths]:
      self.assertIs(p.parent_path, program_path)
      self.assertIsInstance(p.node, jsir.JsirExpressionStatementOp)
    self.assertEqual(self._print(file_op), 'b1;\nb2;\nr1;\nr2;\na1;')

    # Mutations re-locate the node first, so an out-of-date key is fine.
    self.assertEqual(after_path.key, ('body', 3))
    after_path.replace_with(jsir.JsirDebuggerStatementOp)
    self.assertEqual(after_path.key, ('body', 4))
    self.assertEqual(self._print(file_op), 'b1;\nb2;\nr1;\nr2;\ndebugger;')

    self.assertEmpty(repl_paths[0].replace_with_multiple(lambda: []))
    self.assertTrue(repl_paths[0].removed)
    self.assertEqual(self._print(file_op), 'b1;\nb2;\nr2;\ndebugger;')

    # Like Babel, removed paths cannot be mutated.
    with self.assertRaises(ValueError):
      repl_paths[0].insert_after(lambda: jsir.JsirIdentifierOp('z'))
    with self.assertRaises(ValueError):
      repl_paths[0].replace_with(lambda: jsir.JsirIdentifierOp('z'))

  def test_replace_with_multiple_visits_replacements(self):
    """Replacement nodes are visited after the queued siblings, as in Babel."""
    file_op = self._parse('old;\nnext;')
    visited: list[str] = []

    def visit_stmt(path: tr.IrNodePath[jsir.JsirExpressionStatementOp]) -> None:
      if self._statement_name(path) == 'old':
        path.replace_with_multiple(
            lambda: [
                jsir.JsirIdentifierOp('new1'),
                jsir.JsirIdentifierOp('new2'),
            ]
        )

    tr.traverse(
        file_op,
        tr.Options(
            ExpressionStatement=visit_stmt,
            Identifier=lambda path: visited.append(path.node.typed_name),
        ),
    )
    self.assertEqual(visited, ['next', 'new1', 'new2'])

  def test_replace_with_visits_replacement(self):
    """replace_with() in enter visits the new node instead of the old one."""
    file_op = self._parse('foo;')
    events: list[str] = []

    def on_identifier(path: tr.IrNodePath[trg.IdentifierNode]) -> None:
      events.append('enter Identifier')
      path.replace_with(lambda: jsir.JsirNumericLiteralOp(0.0))

    tr.traverse(
        file_op,
        tr.Options(
            Identifier=tr.NodeVisitor(
                enter=on_identifier,
                exit=lambda _: events.append('exit Identifier'),
            ),
            NumericLiteral=lambda _: events.append('NumericLiteral'),
        ),
    )
    self.assertEqual(events, ['enter Identifier', 'NumericLiteral'])
    self.assertEqual(self._print(file_op), '0;')

  def test_replace_with_returns_one_element_tuple(self):
    """replace_with() returns `(path,)`, like Babel's `[path]`."""
    file_op = self._parse('a;')
    path = tr.IrNodePath(file_op).get('program.body.0.expression')
    (new_path,) = path.replace_with(lambda: jsir.JsirIdentifierOp('b'))
    self.assertIs(new_path, path)
    self.assertIsInstance(new_path.node, jsir.JsirIdentifierOp)
    self.assertEqual(new_path.node.typed_name, 'b')
    self.assertEqual(self._print(file_op), 'b;')

  def test_replace_reuses_descendants(self):
    """Descendants of the replaced node are moved into the new node."""
    file_op = self._parse('a - b;')

    def swap(path: tr.IrNodePath[jsir.JsirBinaryExpressionOp]) -> None:
      if path.node.typed_operator == '-':
        path.replace_with(
            lambda: jsir.JsirBinaryExpressionOp(
                '+', path.get('right').node, path.get('left').node
            )
        )

    tr.traverse(file_op, tr.Options(BinaryExpression=swap))
    self.assertEqual(self._print(file_op), 'b + a;')

  def test_replace_moves_region_contents_into_new_node(self):
    """A new op's region can reuse the regions of the node it replaces.

    The old consequent (the return statement and its argument) is moved into
    the new `if`, and the old test, which the new `if` doesn't reference, is
    removed with the old `if`.
    """
    file_op = self._parse('function f() {\n  if (true) return 0;\n}')
    old_return = None

    def on_if(path: tr.IrNodePath[jshir.JshirIfStatementOp]) -> None:
      nonlocal old_return
      if not path.node.typed_test.typed_value:
        return  # The replacement.
      old_test = path.node.typed_test
      old_return = path.node.typed_consequent
      path.replace_with(
          lambda: jshir.JshirIfStatementOp(
              jsir.JsirBooleanLiteralOp(False),
              consequent=lambda: path.node.typed_consequent,
          )
      )
      # The old test is buried: detached from the tree, and erased when the
      # traversal returns.
      self.assertIsNone(old_test.operation.parent)
      self.assertIsNotNone(old_return.operation.parent)

    tr.traverse(file_op, tr.Options(IfStatement=on_if))
    self.assertEqual(
        self._print(file_op), 'function f() {\n  if (false) return 0;\n}'
    )
    literals: list[bool] = []
    returns: list[ir.OpView] = []

    def collect(op: ir.Operation) -> ir.WalkResult:
      if isinstance(op.opview, jsir.JsirBooleanLiteralOp):
        literals.append(op.opview.typed_value)
      if isinstance(op.opview, jsir.JsirReturnStatementOp):
        returns.append(op.opview)
      return ir.WalkResult.ADVANCE

    file_op.walk(collect)
    self.assertEqual(literals, [False])
    # The return statement is the old op, moved rather than copied.
    self.assertLen(returns, 1)
    new_return = returns[0]
    self.assertEqual(new_return.operation, old_return.operation)
    self.assertIsInstance(
        new_return.operation.parent.opview, jshir.JshirIfStatementOp
    )

  def test_replace_attribute_children(self):
    """Children that map to attributes are replaced like ops."""
    file_op = self._parse('function f() {}\na.b;\nL: for (;;) break L;')

    def rename(path: tr.IrNodePath[trg.IdentifierNode]) -> None:
      # The replacement is visited too, so only lowercase names are renamed.
      name = path.node.typed_name
      if isinstance(path.node, jsir.JsirIdentifierAttr) and name.islower():
        path.replace_with(lambda: jsir.JsirIdentifierAttr.get(name.upper()))

    tr.traverse(file_op, tr.Options(Identifier=rename))
    self.assertEqual(
        self._print(file_op), 'function F() {}\na.B;\nL: for (;;) break L;'
    )

  def test_replace_attribute_with_equal_attribute_is_a_no_op(self):
    """Replacing an attribute with itself, e.g. a clone, changes nothing.

    Attributes are uniqued, so `clone()` returns the same attribute.
    Like replacing a node with itself in Babel, the path is not visited again,
    so the children of the attribute are visited once.
    """
    file_op = self._parse("import d from 'm';")
    events: list[str] = []

    def on_specifier(
        path: tr.IrNodePath[jsir.JsirImportDefaultSpecifierAttr],
    ) -> None:
      events.append('ImportDefaultSpecifier')
      (new_path,) = path.replace_with(lambda: tr.clone(path))
      self.assertIs(new_path, path)

    tr.traverse(
        file_op,
        tr.Options(
            ImportDefaultSpecifier=on_specifier,
            Identifier=lambda path: events.append(path.node.typed_name),
        ),
    )
    self.assertEqual(events, ['ImportDefaultSpecifier', 'd'])
    self.assertEqual(self._print(file_op), "import d from 'm';")

  def test_replace_attribute_node_child(self):
    """Replacing a child of an attribute rebuilds the attribute."""
    file_op = self._parse('class C {\n  #p;\n  m() {\n    this.#p;\n  }\n}')

    def rename(path: tr.IrNodePath[trg.IdentifierNode]) -> None:
      if (
          path.node.typed_name == 'p'
          and path.parent_path.is_private_name()
          and isinstance(path.parent_path.node, jsir.JsirPrivateNameAttr)
      ):
        path.replace_with(lambda: jsir.JsirIdentifierAttr.get('q'))

    tr.traverse(file_op, tr.Options(Identifier=rename))
    self.assertIn('this.#q;', self._print(file_op))

  def test_remove_optional_and_required_fields(self):
    """remove() unsets optional fields and refuses required ones."""
    file_op = self._parse('function f() {\n  return a;\n}')
    tr.traverse(
        file_op,
        tr.Options(ReturnStatement=lambda p: p.get('argument').remove()),
    )
    self.assertEqual(self._print(file_op), 'function f() {\n  return;\n}')

    with self.assertRaisesRegex(ValueError, 'required field'):
      tr.traverse(
          self._parse('a + b;'), tr.Options(Identifier=lambda p: p.remove())
      )

  def test_resync_after_front_insertions_and_removals(self):
    """Queued paths are re-located after their keys shift either way."""
    names = [f's{i}' for i in range(20)]
    file_op = self._parse(''.join(f'{name};\n' for name in names))
    visited: list[str] = []
    keys: dict[str, tuple[str, int]] = {}

    def visit(path: tr.IrNodePath[jsir.JsirExpressionStatementOp]) -> None:
      name = self._statement_name(path)
      visited.append(name)
      keys[name] = path.key
      if name == 's0':
        # Shifts every later sibling forward by 3.
        path.insert_before(
            lambda: [jsir.JsirIdentifierOp(f'p{i}') for i in range(3)]
        )
      elif name == 's10':
        # Shifts every later sibling back by 1.
        path.remove()

    tr.traverse(file_op, tr.Options(ExpressionStatement=visit))
    self.assertEqual(visited, [*names, 'p0', 'p1', 'p2'])
    self.assertEqual(keys['s5'], ('body', 8))
    self.assertEqual(keys['s19'], ('body', 21))

  def test_babel_replaced_paths_can_be_skipped(self):
    """replace_with() + skip() skips the replacement."""
    file_op = self._parse('foo;')
    visited_numeric_literal = False

    def on_identifier(path: tr.IrNodePath[trg.IdentifierNode]) -> None:
      path.replace_with(lambda: jsir.JsirNumericLiteralOp(0.0))
      path.skip()

    def on_numeric_literal(_: tr.IrNodePath[trg.NumericLiteralNode]) -> None:
      nonlocal visited_numeric_literal
      visited_numeric_literal = True

    tr.traverse(
        file_op,
        tr.Options(Identifier=on_identifier, NumericLiteral=on_numeric_literal),
    )
    self.assertFalse(visited_numeric_literal)
    self.assertEqual(self._print(file_op), '0;')

  def test_babel_replace_with_in_exit_does_not_stop_traversal(self):
    """replace_with() in an exit hook still runs the parent's exit hooks."""
    file_op = self._parse('function fn() {\n  return () => {};\n}')
    exited_function_declaration = False

    def exit_function(path: tr.IrNodePath[trg.FunctionOp]) -> None:
      if path.is_arrow_function_expression():
        path.replace_with(lambda: jsir.JsirIdentifierOp('x'))

    def exit_function_declaration(
        _: tr.IrNodePath[jsir.JsirFunctionDeclarationOp],
    ) -> None:
      nonlocal exited_function_declaration
      exited_function_declaration = True

    tr.traverse(
        file_op,
        tr.Options(
            Function=tr.NodeVisitor(exit=exit_function),
            FunctionDeclaration=tr.NodeVisitor(exit=exit_function_declaration),
        ),
    )
    self.assertTrue(exited_function_declaration)
    self.assertEqual(self._print(file_op), 'function fn() {\n  return x;\n}')

  def test_paths_under_a_replaced_node_are_not_visited(self):
    """Queued siblings under a replaced parent are dropped, not visited."""
    file_op = self._parse('f(a, b);')
    visited: list[str] = []

    def on_identifier(path: tr.IrNodePath[trg.IdentifierNode]) -> None:
      visited.append(path.node.typed_name)
      if path.node.typed_name == 'a':
        # Replaces the call while `b`, another argument, is still queued.
        path.parent_path.replace_with(lambda: jsir.JsirIdentifierOp('g'))

    tr.traverse(file_op, tr.Options(Identifier=on_identifier))
    self.assertEqual(visited, ['f', 'a', 'g'])
    self.assertEqual(self._print(file_op), 'g;')

  def test_mutation_outside_a_traversal(self):
    """Mutations work on paths created outside a traversal."""
    file_op = self._parse('a;\nb;')
    tr.IrNodePath(file_op).get('program.body.0').remove()
    self.assertEqual(self._print(file_op), 'b;')

  def test_babel_children_of_a_removed_ancestor_are_visited(self):
    """Like Babel, removing an ancestor doesn't stop visiting its children."""
    file_op = self._parse('f(a, b);\nc;')
    visited: list[str] = []

    def on_identifier(path: tr.IrNodePath[trg.IdentifierNode]) -> None:
      visited.append(path.node.typed_name)
      if path.node.typed_name == 'a':
        # Removes the statement while `b`, another argument, is still queued.
        path.find_parent(lambda p: p.is_expression_statement()).remove()

    tr.traverse(file_op, tr.Options(Identifier=on_identifier))
    self.assertEqual(visited, ['f', 'a', 'b', 'c'])
    self.assertEqual(self._print(file_op), 'c;')

  def test_babel_paths_under_a_removed_node_resync_against_their_parent(self):
    """A path under a removed node is in place if its parent still holds it."""
    file_op = self._parse('f(a, b);\nc;')
    root = tr.IrNodePath(file_op)
    statement = root.get('program.body.0')
    argument = statement.get('expression.arguments.1')
    statement.remove()
    # The removed ops stay intact while a path of the tree is alive.
    self.assertTrue(argument._resync())  # pylint: disable=protected-access
    self.assertEqual(argument.key, ('arguments', 1))
    self.assertTrue(argument.is_identifier(name='b'))
    self.assertEqual(self._print(file_op), 'c;')

  def test_removed_ops_outside_a_traversal_are_erased_with_the_root_path(self):
    """The root path of a tree outside a traversal owns its removed ops."""
    file_op = self._parse('f(a, b);\nc;\nd;')
    root = tr.IrNodePath(file_op)
    statement = root.get('program.body.0')
    argument = statement.get('expression.arguments.1')
    statement.remove()
    graveyard = root._graveyard  # pylint: disable=protected-access
    assert graveyard is not None
    self.assertNotEmpty(graveyard)
    # Another removal in the same tree goes to the same graveyard.
    root.get('program.body.0').remove()
    self.assertIs(root._graveyard, graveyard)  # pylint: disable=protected-access
    del root, statement
    gc.collect()
    # `argument` keeps the root path alive through `parent_path`.
    self.assertNotEmpty(graveyard)
    self.assertTrue(argument.is_identifier(name='b'))
    del argument
    gc.collect()
    self.assertEmpty(graveyard)
    self.assertEqual(self._print(file_op), 'd;')

  def test_traversing_a_tree_keeps_the_removed_ops_of_another(self):
    """A traversal does not erase the ops removed from another tree."""
    file_a = self._parse('f(a, b);\nc;')
    file_b = self._parse('d;')
    statement = tr.IrNodePath(file_a).get('program.body.0')
    argument = statement.get('expression.arguments.1')
    statement.remove()
    tr.traverse(file_b, tr.Options())
    self.assertTrue(argument._resync())  # pylint: disable=protected-access
    self.assertTrue(argument.is_identifier(name='b'))
    self.assertEqual(self._print(file_a), 'c;')

  def test_traversal_from_a_root_with_a_graveyard_does_not_flush_it(self):
    """A traversal uses the graveyard of its root path, and keeps its ops."""
    file_op = self._parse('f(a, b);\nc;\nd;')
    root = tr.IrNodePath(file_op)
    statement = root.get('program.body.0')
    argument = statement.get('expression.arguments.1')
    statement.remove()
    graveyard = root._graveyard  # pylint: disable=protected-access
    assert graveyard is not None
    num_buried = len(graveyard)

    def on_statement(path: tr.IrNodePath[jsir.JsirExpressionStatementOp]):
      if self._statement_name(path) == 'c':
        path.remove()

    tr.traverse(
        file_op,
        tr.Options(ExpressionStatement=on_statement),
        parent_path=root,
    )
    self.assertIs(root._graveyard, graveyard)  # pylint: disable=protected-access
    self.assertGreater(len(graveyard), num_buried)
    self.assertTrue(argument.is_identifier(name='b'))
    self.assertEqual(self._print(file_op), 'd;')
    del root, statement, argument
    gc.collect()
    self.assertEmpty(graveyard)
    self.assertEqual(self._print(file_op), 'd;')

  def test_traversal_graveyard_is_cleared_on_return(self):
    """After a traversal, mutations outside one create a graveyard."""
    file_op = self._parse('a;\nb;\nc;')
    root = tr.IrNodePath(file_op)

    def on_statement(path: tr.IrNodePath[jsir.JsirExpressionStatementOp]):
      if self._statement_name(path) == 'a':
        path.remove()

    tr.traverse(
        file_op, tr.Options(ExpressionStatement=on_statement), parent_path=root
    )
    self.assertIsNone(root._graveyard)  # pylint: disable=protected-access
    root.get('program.body.0').remove()
    self.assertIsNotNone(root._graveyard)  # pylint: disable=protected-access
    self.assertEqual(self._print(file_op), 'c;')

  def test_nodes_under_a_removed_node_cannot_be_mutated(self):
    """The ops under a removed node are out of the tree, so they can't change."""
    file_op = self._parse('f(a, b);\nc;')
    statement = tr.IrNodePath(file_op).get('program.body.0')
    argument = statement.get('expression.arguments.0')
    statement.remove()
    with self.assertRaisesRegex(ValueError, 'under a removed node'):
      argument.replace_with(lambda: jsir.JsirIdentifierOp('x'))
    with self.assertRaisesRegex(ValueError, 'under a removed node'):
      argument.remove()
    self.assertEqual(self._print(file_op), 'c;')

  def test_failed_build_leaves_the_tree_untouched(self):
    """A build callback that raises does not change the tree."""
    file_op = self._parse('a + b;')

    def build() -> ir.OpView:
      raise RuntimeError('boom')

    def on_binary(path: tr.IrNodePath[jsir.JsirBinaryExpressionOp]) -> None:
      with self.assertRaisesRegex(RuntimeError, 'boom'):
        path.replace_with(build)
      with self.assertRaisesRegex(TypeError, 'Expected'):
        path.replace_with(jsir.JsirDebuggerStatementOp)

    tr.traverse(file_op, tr.Options(BinaryExpression=on_binary))
    self.assertEqual(self._print(file_op), 'a + b;')


if __name__ == '__main__':
  absltest.main()
