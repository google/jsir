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

"""Comprehensive test suite for code-generated Python AST and @babel/traverse engine."""

# CamelCase visitor methods (`enter_BinaryExpression`, `Identifier`) and
# PascalCase `Options` fields (`FunctionDeclaration`) intentionally mirror
# Babel's `@babel/traverse` API and ESTree node names.
# pylint: disable=invalid-name

import dataclasses
from typing import Any

from absl.testing import absltest

from maldoca.js.python.ast import ast_generated as ast
from maldoca.js.python.traverse import ast as tr


def _traverse_with_root(
    node: ast.Node, visitor: tr.Options[Any], state: Any = None
) -> tr.AstNodePath[ast.Node]:
  """Visits `node` and its descendants, like Babel's `visitSelf`.

  Args:
    node: The root node to visit.
    visitor: The visitor to run.
    state: The traversal state passed to the visitor.

  Returns:
    The root path, whose `node` reflects any replacement of the root.
  """
  path = tr.AstNodePath(node)
  tr.traverse(node, visitor, state=state, parent_path=path, visit_self=True)
  return path


class AstGenerationAndTraverseTest(absltest.TestCase):

  def test_codegen_registry_and_metadata(self):
    """Verifies that all ESTree dataclasses and metadata are code-generated."""
    # Ensure 87 concrete ESTree nodes and 101 metadata entries are registered,
    # plus the non-AST helpers: all 7 have metadata, and the 3 whose JSON has a
    # `type` (the comments and `InterpreterDirective`) are in NODE_REGISTRY.
    # Babel's `extra` is a generic `dict` field on `Node`, so there are no
    # typed literal `extra` classes.
    self.assertLen(ast.NODE_REGISTRY, 87 + 3)
    self.assertNotIn('StringLiteralExtra', ast.NODE_REGISTRY)
    self.assertLen(ast.AST_METADATA, 101 + 7)

    # Check specific node metadata and VISITOR_KEYS
    self.assertIn('BinaryExpression', ast.NODE_REGISTRY)
    self.assertEqual(
        ast.BinaryExpression.VISITOR_KEYS,
        ('left', 'right'),
    )
    self.assertEqual(
        ast.IfStatement.VISITOR_KEYS,
        ('test', 'consequent', 'alternate'),
    )
    self.assertEqual(
        ast.FunctionDeclaration.VISITOR_KEYS,
        ('id', 'params', 'body'),
    )
    self.assertEqual(
        ast.VariableDeclaration.VISITOR_KEYS,
        ('declarations',),
    )

    # Verify inheritance hierarchy
    bin_expr = ast.BinaryExpression(
        operator='+',
        left=ast.NumericLiteral(value=1.0),
        right=ast.NumericLiteral(value=2.0),
    )
    self.assertIsInstance(bin_expr, ast.Expression)
    self.assertIsInstance(bin_expr, ast.Node)
    self.assertIn('Expression', bin_expr.ALIASES)

  def test_enter_exit_traversal_order(self):
    """Verifies exact pre-order (enter) and post-order (exit) traversal order."""
    # function outer() { function inner() {} }
    inner_fn = ast.FunctionDeclaration(
        id=ast.Identifier(name='inner'),
        params=[],
        body=ast.BlockStatement(body=[]),
    )
    outer_fn = ast.FunctionDeclaration(
        id=ast.Identifier(name='outer'),
        params=[],
        body=ast.BlockStatement(body=[inner_fn]),
    )
    program = ast.Program(source_type='script', body=[outer_fn])

    events: list[str] = []

    tr.traverse(
        program,
        tr.Options(
            FunctionDeclaration=tr.Options(
                enter=lambda path: events.append(f'enter:{path.node.id.name}'),
                exit=lambda path: events.append(f'exit:{path.node.id.name}'),
            )
        ),
    )

    self.assertEqual(
        events,
        [
            'enter:outer',
            'enter:inner',
            'exit:inner',
            'exit:outer',
        ],
    )

  def test_options_dataclass_type_safety_and_defaults(self):
    """Verifies Options dataclass defaults, NodeVisitor, global hooks, and TypeError on invalid fields."""
    default_opts = tr.Options()
    for f in dataclasses.fields(default_opts):
      self.assertIsNone(getattr(default_opts, f.name))

    with self.assertRaises(TypeError):
      # Unexpected keyword argument should raise TypeError at construction time.
      tr.Options(**{'NotAnAstNode': lambda p: None})

    tree = ast.BinaryExpression(
        operator='+',
        left=ast.Identifier(name='x'),
        right=ast.NumericLiteral(value=1),
    )
    log: list[str] = []
    # Matches @babel/traverse (`lib/path/context.js:call()`), which runs BOTH
    # the global `opts[key]` (`enter`/`exit`) and the node-specific
    # `opts[this.node.type][key]` (`BinaryExpression.enter`/`exit`).
    _traverse_with_root(
        tree,
        tr.Options(
            enter=lambda p: log.append(f'global_enter:{p.type}'),
            exit=lambda p: log.append(f'global_exit:{p.type}'),
            BinaryExpression=tr.NodeVisitor(
                enter=lambda p: log.append('enter_bin'),
                exit=lambda p: log.append('exit_bin'),
            ),
            Identifier=lambda p: log.append(f'id:{p.node.name}'),
        ),
    )
    self.assertEqual(
        log,
        [
            'global_enter:BinaryExpression',
            'enter_bin',
            'global_enter:Identifier',
            'id:x',
            'global_exit:Identifier',
            'global_enter:NumericLiteral',
            'global_exit:NumericLiteral',
            'exit_bin',
            'global_exit:BinaryExpression',
        ],
    )

  def test_traversal_skip_and_stop(self):
    """Verifies path.skip() and path.stop() control mechanisms."""
    # a + (b * c)
    tree = ast.BinaryExpression(
        operator='+',
        left=ast.Identifier(name='a'),
        right=ast.BinaryExpression(
            operator='*',
            left=ast.Identifier(name='b'),
            right=ast.Identifier(name='c'),
        ),
    )

    # 1. Test path.skip() on the '*' BinaryExpression
    visited_ids: list[str] = []
    tr.traverse(
        tree,
        tr.Options(
            BinaryExpression=lambda path: (
                path.skip() if path.node.operator == '*' else None
            ),
            Identifier=lambda path: visited_ids.append(path.node.name),
        ),
    )
    # Only 'a' should be visited; 'b' and 'c' are children of skipped '*'
    self.assertEqual(visited_ids, ['a'])

    # 2. Test path.stop() after first Identifier
    visited_before_stop: list[str] = []

    def on_id(path: tr.AstNodePath[ast.Identifier]):
      visited_before_stop.append(path.node.name)
      path.stop()

    tr.traverse(tree, tr.Options(Identifier=on_id))
    self.assertEqual(visited_before_stop, ['a'])

  def test_alias_visitors_and_definition_order(self):
    """Verifies Babel type aliases ('Function', 'Expression') on Options and definition order."""
    program = ast.Program(
        source_type='script',
        body=[
            ast.FunctionDeclaration(
                id=ast.Identifier(name='declFn'),
                params=[],
                body=ast.BlockStatement(body=[]),
            ),
            ast.ExpressionStatement(
                expression=ast.ArrowFunctionExpression(
                    params=[],
                    body=ast.NumericLiteral(value=42),
                )
            ),
        ],
    )

    alias_matched: list[tr.NodeType] = []
    tr.traverse(
        program,
        tr.Options(
            Function=lambda p: alias_matched.append(p.type),
        ),
    )
    self.assertEqual(
        alias_matched,
        [
            tr.NodeType.FUNCTION_DECLARATION,
            tr.NodeType.ARROW_FUNCTION_EXPRESSION,
        ],
    )

    # Verify that multiple matching aliases execute in the exact order they
    # were defined on the visitor (after the concrete node type), matching
    # @babel/traverse's `explode()`.
    arrow = ast.ArrowFunctionExpression(
        params=[], body=ast.NumericLiteral(value=1)
    )

    order_func_then_expr: list[str] = []
    _traverse_with_root(
        arrow,
        tr.Options(
            Function=lambda p: order_func_then_expr.append('Function'),
            Expression=lambda p: order_func_then_expr.append('Expression'),
            ArrowFunctionExpression=lambda p: order_func_then_expr.append(
                'ArrowFunctionExpression'
            ),
        ),
    )
    self.assertEqual(
        order_func_then_expr[:3],
        ['ArrowFunctionExpression', 'Function', 'Expression'],
    )

    order_expr_then_func: list[str] = []
    _traverse_with_root(
        arrow,
        tr.Options(
            Expression=lambda p: order_expr_then_func.append('Expression'),
            Function=lambda p: order_expr_then_func.append('Function'),
            ArrowFunctionExpression=lambda p: order_expr_then_func.append(
                'ArrowFunctionExpression'
            ),
        ),
    )
    self.assertEqual(
        order_expr_then_func[:3],
        ['ArrowFunctionExpression', 'Expression', 'Function'],
    )

  def test_node_path_navigation_and_assertions(self):
    """Verifies path.get(), find_parent(), is_ancestor(), and dynamic is_<Type>() helpers."""
    ident_a = ast.Identifier(name='a')
    ident_b = ast.Identifier(name='b')
    bin_expr = ast.BinaryExpression(operator='+', left=ident_a, right=ident_b)
    stmt = ast.ExpressionStatement(expression=bin_expr)
    program = ast.Program(source_type='script', body=[stmt])

    found_paths: list[tr.AstNodePath[ast.Identifier]] = []

    def visit_ident(path: tr.AstNodePath):
      if path.is_identifier(name='a'):
        # TypeGuard narrows `path` to `tr.AstNodePath[ast.Identifier]`.
        found_paths.append(path)
        self.assertIs(path.type, tr.NodeType.IDENTIFIER)
        self.assertEqual(path.node.name, 'a')
        self.assertTrue(path.isIdentifier(name='a'))
        self.assertTrue(path.is_type(ast.Identifier, name='a'))
        self.assertFalse(path.is_identifier(name='b'))
        self.assertEqual(path.key, 'left')
        self.assertEqual(path.parent_key, 'left')
        self.assertEqual(path.parentKey, 'left')
        self.assertIs(path.parent, bin_expr)

        # find_parent up to ExpressionStatement
        parent_stmt = path.find_parent(lambda p: p.is_expression_statement())
        self.assertIsNotNone(parent_stmt)
        self.assertIs(parent_stmt.node, stmt)
        # A list element's `parent_key` is the list field, not its index.
        self.assertEqual(parent_stmt.key[1], 0)
        self.assertEqual(parent_stmt.parent_key, 'body')

        # Verify ancestor/descendant checks
        self.assertTrue(path.is_descendant_of(parent_stmt))
        self.assertTrue(parent_stmt.is_ancestor(path))

    tr.traverse(program, tr.Options(Identifier=visit_ident))
    self.assertLen(found_paths, 1)

    # Test path.get("body.0.expression.right") from root
    root_path = tr.AstNodePath(program)
    self.assertIsNone(root_path.parent_key)
    right_path = root_path.get('body.0.expression.right')
    self.assertIsInstance(right_path, tr.AstNodePath)
    self.assertIs(right_path.node, ident_b)
    self.assertIsNone(root_path.get('body.not_an_int'))
    self.assertIsNone(root_path.get('body.99'))

  def test_node_path_get_indexes_past_list_holes(self):
    """Verifies `get()` indices match the list field despite `None` holes."""
    ident_a = ast.Identifier(name='a')
    ident_b = ast.Identifier(name='b')
    # `[a, , b]`
    array = ast.ArrayExpression(elements=[ident_a, None, ident_b])
    array_path = tr.AstNodePath(array)

    self.assertIsNone(array_path.get('elements.1'))
    b_path = array_path.get('elements.2')
    self.assertIsInstance(b_path, tr.AstNodePath)
    self.assertIs(b_path.node, ident_b)
    self.assertEqual(b_path.key[1], 2)
    self.assertEqual(b_path.list_key, 'elements')

    # A path ending at the list field skips holes but keeps original keys.
    element_paths = array_path.get('elements')
    self.assertIsInstance(element_paths, list)
    self.assertEqual([p.node for p in element_paths], [ident_a, ident_b])
    self.assertEqual([p.key[1] for p in element_paths], [0, 2])

  def test_example1_remove_console_log_calls(self):
    """Example 1 from guide: removes console.log() statements while keeping console.warn()."""

    def make_console_call(
        method_name: str, msg: str
    ) -> ast.ExpressionStatement:
      return ast.ExpressionStatement(
          expression=ast.CallExpression(
              callee=ast.MemberExpression(
                  object=ast.Identifier(name='console'),
                  property=ast.Identifier(name=method_name),
                  computed=False,
              ),
              arguments=[ast.StringLiteral(value=msg)],
          )
      )

    program = ast.Program(
        source_type='script',
        body=[
            make_console_call('log', 'Starting processing'),
            make_console_call('warn', 'Large batch detected'),
            ast.VariableDeclaration(
                kind='const',
                declarations=[
                    ast.VariableDeclarator(
                        id=ast.Identifier(name='count'),
                        init=ast.NumericLiteral(value=5),
                    )
                ],
            ),
            make_console_call('log', 'Finished processing'),
        ],
    )

    def handle_call(path: tr.AstNodePath):
      callee = path.node.callee
      if (
          isinstance(callee, ast.MemberExpression)
          and isinstance(callee.object, ast.Identifier)
          and callee.object.name == 'console'
          and isinstance(callee.property, ast.Identifier)
          and callee.property.name == 'log'
      ):
        if path.parent_path and path.parent_path.isExpressionStatement():
          path.parent_path.remove()
        else:
          path.remove()

    tr.traverse(program, tr.Options(CallExpression=handle_call))

    # Only console.warn and const count = 5 should remain (2 statements)
    self.assertLen(program.body, 2)
    self.assertIsInstance(program.body[0], ast.ExpressionStatement)
    self.assertEqual(program.body[0].expression.callee.property.name, 'warn')
    self.assertIsInstance(program.body[1], ast.VariableDeclaration)

  def test_example2_constant_folding_bottom_up(self):
    """Example 2 from guide: evaluates 2 + 3 * 4 -> 14 using bottom-up exit hook."""
    # const computed = 2 + 3 * 4;
    expr = ast.BinaryExpression(
        operator='+',
        left=ast.NumericLiteral(value=2),
        right=ast.BinaryExpression(
            operator='*',
            left=ast.NumericLiteral(value=3),
            right=ast.NumericLiteral(value=4),
        ),
    )
    program = ast.Program(
        source_type='script',
        body=[
            ast.VariableDeclaration(
                kind='const',
                declarations=[
                    ast.VariableDeclarator(
                        id=ast.Identifier(name='computed'),
                        init=expr,
                    )
                ],
            )
        ],
    )

    def fold_binary_exit(path: tr.AstNodePath):
      node = path.node
      left = node.left
      right = node.right
      if isinstance(left, ast.NumericLiteral) and isinstance(
          right, ast.NumericLiteral
      ):
        if node.operator == '+':
          res = left.value + right.value
        elif node.operator == '-':
          res = left.value - right.value
        elif node.operator == '*':
          res = left.value * right.value
        elif node.operator == '/':
          res = left.value / right.value
        else:
          return
        path.replace_with(ast.NumericLiteral(value=res))

    tr.traverse(
        program,
        tr.Options(BinaryExpression=tr.Options(exit=fold_binary_exit)),
    )

    init_node = program.body[0].declarations[0].init
    self.assertIsInstance(init_node, ast.NumericLiteral)
    self.assertEqual(init_node.value, 14)
    self.assertEqual(
        init_node.to_json(), {'type': 'NumericLiteral', 'value': 14}
    )

  def test_example4_sub_traversal_and_custom_state(self):
    """Example 4 from guide: runs isolated sub-traversal with state object."""
    ret1 = ast.ReturnStatement(argument=ast.Identifier(name='x'))
    ret_nested = ast.ReturnStatement(argument=ast.NumericLiteral(value=99))
    ret2 = ast.ReturnStatement(argument=ast.NumericLiteral(value=0))

    calc_fn = ast.FunctionDeclaration(
        id=ast.Identifier(name='calculate'),
        params=[ast.Identifier(name='x')],
        body=ast.BlockStatement(
            body=[
                ast.IfStatement(
                    test=ast.Identifier(name='x'),
                    consequent=ret1,
                ),
                ast.FunctionDeclaration(
                    id=ast.Identifier(name='nested'),
                    params=[],
                    body=ast.BlockStatement(body=[ret_nested]),
                ),
                ret2,
            ]
        ),
    )
    other_fn = ast.FunctionDeclaration(
        id=ast.Identifier(name='other'),
        params=[],
        body=ast.BlockStatement(
            body=[ast.ReturnStatement(argument=ast.NumericLiteral(value=1))]
        ),
    )
    program = ast.Program(source_type='script', body=[calc_fn, other_fn])

    collected_returns: list[ast.ReturnStatement] = []

    def visit_fn(path: tr.AstNodePath[ast.FunctionDeclaration]):
      if path.node.id and path.node.id.name == 'calculate':

        def on_return(
            ret_path: tr.AstNodePath[ast.ReturnStatement],
            state: dict[str, Any],
        ) -> None:
          enclosing_fn = ret_path.find_parent(
              lambda p: p.is_type('Function') and p is not path
          )
          if enclosing_fn is None:
            state['returns'].append(ret_path.node)

        path.traverse(
            tr.Options(ReturnStatement=on_return),
            state={'returns': collected_returns},
        )
        path.skip()

    tr.traverse(program, tr.Options(FunctionDeclaration=visit_fn))
    self.assertEqual(collected_returns, [ret1, ret2])

  def test_list_mutations_insert_before_after_and_replace_multiple(self):
    """Verifies insert_before, insert_after, remove, and replace_with_multiple inside statement lists."""
    stmt1 = ast.ExpressionStatement(expression=ast.Identifier(name='first'))
    stmt2 = ast.ExpressionStatement(expression=ast.Identifier(name='target'))
    stmt3 = ast.ExpressionStatement(expression=ast.Identifier(name='last'))
    program = ast.Program(source_type='script', body=[stmt1, stmt2, stmt3])

    def visit_stmt(path: tr.AstNodePath[ast.ExpressionStatement]):
      if (
          isinstance(path.node.expression, ast.Identifier)
          and path.node.expression.name == 'target'
      ):
        path.insert_before(
            ast.ExpressionStatement(expression=ast.Identifier(name='before'))
        )
        path.insert_after(
            ast.ExpressionStatement(expression=ast.Identifier(name='after'))
        )
        path.replace_with_multiple([
            ast.ExpressionStatement(expression=ast.Identifier(name='repl1')),
            ast.ExpressionStatement(expression=ast.Identifier(name='repl2')),
        ])

    tr.traverse(program, tr.Options(ExpressionStatement=visit_stmt))

    names = [s.expression.name for s in program.body]
    self.assertEqual(
        names, ['first', 'before', 'repl1', 'repl2', 'after', 'last']
    )

    # Also verify dynamic list traversal order when calling insert_before,
    # insert_after, and remove without replace_with_multiple.
    prog2 = ast.Program(
        source_type='script',
        body=[
            ast.ExpressionStatement(expression=ast.Identifier(name='a')),
            ast.ExpressionStatement(expression=ast.Identifier(name='b')),
            ast.ExpressionStatement(expression=ast.Identifier(name='c')),
        ],
    )
    visited_order: list[str] = []

    def visit_dynamic(path: tr.AstNodePath[ast.ExpressionStatement]):
      assert isinstance(path.node.expression, ast.Identifier)
      name = path.node.expression.name
      visited_order.append(name)
      if name == 'a':
        path.insert_before(
            ast.ExpressionStatement(expression=ast.Identifier(name='pre_a'))
        )
        path.insert_after(
            ast.ExpressionStatement(expression=ast.Identifier(name='post_a'))
        )
      elif name == 'b':
        path.remove()

    tr.traverse(prog2, tr.Options(ExpressionStatement=visit_dynamic))
    # As in Babel, inserted nodes are visited after the siblings that were
    # already queued.
    self.assertEqual(visited_order, ['a', 'b', 'c', 'pre_a', 'post_a'])
    self.assertEqual(
        [s.expression.name for s in prog2.body],
        ['pre_a', 'a', 'post_a', 'c'],
    )

  def test_list_mutations_return_paths_to_inserted_nodes(self):
    """insert_before, insert_after and replace_with_multiple return new paths."""

    def stmt(name: str) -> ast.ExpressionStatement:
      return ast.ExpressionStatement(expression=ast.Identifier(name=name))

    target = stmt('target')
    program = ast.Program(source_type='script', body=[target])
    program_path = tr.AstNodePath(program)
    path = program_path.get('body.0')
    assert isinstance(path, tr.AstNodePath)

    before = [stmt('b1'), stmt('b2')]
    before_paths = path.insert_before(before)
    self.assertEqual([p.node for p in before_paths], before)
    self.assertEqual([p.key for p in before_paths], [('body', 0), ('body', 1)])
    self.assertEqual(path.key, ('body', 2))

    after = stmt('a1')
    after_paths = path.insert_after(after)
    self.assertEqual([p.node for p in after_paths], [after])
    self.assertEqual([p.key for p in after_paths], [('body', 3)])

    repl = [stmt('r1'), stmt('r2')]
    repl_paths = path.replace_with_multiple(repl)
    self.assertTrue(path.removed)
    self.assertEqual([p.node for p in repl_paths], repl)
    self.assertEqual([p.key for p in repl_paths], [('body', 2), ('body', 3)])
    for p in [*before_paths, *after_paths, *repl_paths]:
      self.assertIs(p.parent_path, program_path)
      self.assertIs(p.container, program.body)
    self.assertEqual(program.body, [*before, *repl, after])

    # The path returned by `insert_after` is not shifted by the later
    # replacement, so reading its key directly gives an out-of-date index...
    self.assertEqual(after_paths[0].key, ('body', 3))
    self.assertIsNot(program.body[3], after)
    # ...but mutations re-locate the node by identity first.
    new_after = stmt('a2')
    after_paths[0].replace_with(new_after)
    self.assertEqual(after_paths[0].key, ('body', 4))
    self.assertEqual(program.body, [*before, *repl, new_after])

    self.assertEqual(repl_paths[0].replace_with_multiple([]), [])
    self.assertTrue(repl_paths[0].removed)
    self.assertEqual(program.body, [*before, repl[1], new_after])

    # Like Babel, removed paths cannot be mutated.
    with self.assertRaises(ValueError):
      repl_paths[0].insert_after(stmt('z'))
    with self.assertRaises(ValueError):
      repl_paths[0].replace_with(stmt('z'))

  def test_replace_with_multiple_visits_replacements(self):
    """Replacement nodes are visited after the queued siblings, as in Babel."""
    program = ast.Program(
        source_type='script',
        body=[
            ast.ExpressionStatement(expression=ast.Identifier(name='old')),
            ast.ExpressionStatement(expression=ast.Identifier(name='next')),
        ],
    )
    visited: list[str] = []

    def visit_ident(path: tr.AstNodePath[ast.Identifier]) -> None:
      visited.append(path.node.name)

    def visit_stmt(path: tr.AstNodePath[ast.ExpressionStatement]) -> None:
      assert isinstance(path.node.expression, ast.Identifier)
      if path.node.expression.name == 'old':
        path.replace_with_multiple([
            ast.ExpressionStatement(expression=ast.Identifier(name='new1')),
            ast.ExpressionStatement(expression=ast.Identifier(name='new2')),
        ])

    tr.traverse(
        program,
        tr.Options(ExpressionStatement=visit_stmt, Identifier=visit_ident),
    )

    self.assertEqual(visited, ['next', 'new1', 'new2'])

  def test_replace_with_visits_replacement(self):
    """replace_with() in enter visits the new node instead of the old one."""
    program = ast.Program(
        source_type='script',
        body=[ast.ExpressionStatement(expression=ast.Identifier(name='foo'))],
    )
    events: list[str] = []

    def on_identifier(path: tr.AstNodePath[ast.Identifier]) -> None:
      events.append('enter Identifier')
      path.replace_with(ast.NumericLiteral(value=0))

    tr.traverse(
        program,
        tr.Options(
            Identifier=tr.NodeVisitor(
                enter=on_identifier,
                exit=lambda _: events.append('exit Identifier'),
            ),
            NumericLiteral=lambda _: events.append('NumericLiteral'),
        ),
    )
    self.assertEqual(events, ['enter Identifier', 'NumericLiteral'])

  def test_replace_with_returns_one_element_tuple(self):
    """replace_with() returns `(path,)`, like Babel's `[path]`."""
    program = ast.Program(
        source_type='script',
        body=[ast.ExpressionStatement(expression=ast.Identifier(name='a'))],
    )
    path = tr.AstNodePath(program).get('body.0.expression')
    assert isinstance(path, tr.AstNodePath)
    replacement = ast.Identifier(name='b')

    (new_path,) = path.replace_with(replacement)

    self.assertIs(new_path, path)
    self.assertIs(new_path.node, replacement)
    self.assertIs(program.body[0].expression, replacement)
    # Replacing a node with itself is a no-op that still returns `(path,)`.
    self.assertEqual(path.replace_with(replacement), (path,))

  def test_traverse_visits_only_descendants_by_default(self):
    """Like Babel, traverse() does not visit `parent` unless `visit_self`."""
    program = ast.Program(
        source_type='script',
        body=[ast.ExpressionStatement(expression=ast.Identifier(name='a'))],
    )
    visited: list[tr.NodeType] = []
    visitor = tr.Options(enter=lambda p: visited.append(p.type))

    tr.traverse(program, visitor)
    self.assertEqual(
        visited,
        [tr.NodeType.EXPRESSION_STATEMENT, tr.NodeType.IDENTIFIER],
    )

    visited.clear()
    program_path = tr.AstNodePath(program)
    tr.traverse(program, visitor, parent_path=program_path, visit_self=True)
    self.assertEqual(
        visited,
        [
            tr.NodeType.PROGRAM,
            tr.NodeType.EXPRESSION_STATEMENT,
            tr.NodeType.IDENTIFIER,
        ],
    )

    with self.assertRaises(ValueError):
      tr.traverse(program, visitor, visit_self=True)
    with self.assertRaises(ValueError):
      tr.traverse(program, visitor, parent_path=tr.AstNodePath(program.body[0]))

  def test_flags_reset_between_traversals_of_same_path(self):
    """Like Babel's `pushContext()`, a new traversal starts with fresh flags."""
    root = ast.ExpressionStatement(expression=ast.Identifier(name='a'))
    root_path = tr.AstNodePath(root)
    visited: list[str] = []

    def skip_root(path: tr.AstNodePath[ast.ExpressionStatement]) -> None:
      visited.append('ExpressionStatement')
      path.skip()

    tr.traverse(
        root,
        tr.Options(ExpressionStatement=skip_root),
        parent_path=root_path,
        visit_self=True,
    )
    self.assertTrue(root_path.should_skip)

    tr.traverse(
        root,
        tr.Options(
            ExpressionStatement=lambda _: visited.append('ExpressionStatement'),
            Identifier=lambda _: visited.append('Identifier'),
        ),
        parent_path=root_path,
        visit_self=True,
    )
    self.assertEqual(
        visited, ['ExpressionStatement', 'ExpressionStatement', 'Identifier']
    )

  def test_visit_self_replaced_root_is_visible_on_path(self):
    """With `visit_self`, a replaced root is read back from the caller's path."""
    events: list[str] = []

    def replace_root(path: tr.AstNodePath[ast.Identifier]) -> None:
      events.append('Identifier')
      path.replace_with(ast.NumericLiteral(value=1))

    root_path = _traverse_with_root(
        ast.Identifier(name='x'),
        tr.Options(
            Identifier=replace_root,
            NumericLiteral=lambda _: events.append('NumericLiteral'),
        ),
    )
    self.assertIsInstance(root_path.node, ast.NumericLiteral)
    self.assertEqual(events, ['Identifier', 'NumericLiteral'])

  def test_get_paths_share_caller_context(self):
    """Replacing via a path from get() queues the new node, as in Babel."""
    program = ast.Program(
        source_type='script',
        body=[ast.ExpressionStatement(expression=ast.Identifier(name='a'))],
    )
    events: list[str] = []

    def exit_stmt(path: tr.AstNodePath[ast.ExpressionStatement]) -> None:
      child = path.get('expression')
      assert isinstance(child, tr.AstNodePath)
      self.assertIs(child.context, path.context)
      if isinstance(child.node, ast.Identifier):
        child.replace_with(ast.NumericLiteral(value=1))

    tr.traverse(
        program,
        tr.Options(
            ExpressionStatement=tr.NodeVisitor(exit=exit_stmt),
            Identifier=lambda p: events.append(f'Identifier:{p.node.name}'),
            NumericLiteral=lambda _: events.append('NumericLiteral'),
        ),
    )
    # The children of the statement were already visited when it exited, so
    # the replacement is only visited because it was queued.
    self.assertEqual(events, ['Identifier:a', 'NumericLiteral'])
    self.assertIsInstance(program.body[0].expression, ast.NumericLiteral)

  def test_resync_after_front_insertions_and_removals(self):
    """Queued paths are re-located after their keys shift either way."""

    def stmt(name: str) -> ast.ExpressionStatement:
      return ast.ExpressionStatement(expression=ast.Identifier(name=name))

    names = [f's{i}' for i in range(20)]
    program = ast.Program(source_type='script', body=[stmt(n) for n in names])
    visited: list[str] = []
    keys: dict[str, tuple[str, int]] = {}

    def visit_stmt(path: tr.AstNodePath[ast.ExpressionStatement]) -> None:
      assert isinstance(path.node.expression, ast.Identifier)
      name = path.node.expression.name
      visited.append(name)
      keys[name] = path.key
      if name == 's0':
        # Shifts every later sibling forward by 3.
        path.insert_before([stmt('p0'), stmt('p1'), stmt('p2')])
      elif name == 's10':
        # Shifts every later sibling back by 1.
        path.remove()

    tr.traverse(program, tr.Options(ExpressionStatement=visit_stmt))

    self.assertEqual(visited, [*names, 'p0', 'p1', 'p2'])
    self.assertEqual(keys['s5'], ('body', 8))
    self.assertEqual(keys['s19'], ('body', 21))
    for name, key in keys.items():
      # `s0`'s key was recorded before its own insertion moved it.
      if name not in ('s0', 's10'):
        self.assertEqual(program.body[key[1]].expression.name, name)

  def test_state_passed_to_callbacks_that_accept_it(self):
    """Two-argument callbacks always get `state`, as in Babel."""
    seen: list[tuple[str, Any]] = []

    def with_state(path: tr.AstNodePath[ast.Identifier], state: Any) -> None:
      seen.append((path.node.name, state))

    _traverse_with_root(
        ast.Identifier(name='x'), tr.Options(Identifier=with_state)
    )
    self.assertEqual(seen, [('x', None)])

    one_arg_seen: list[str] = []
    _traverse_with_root(
        ast.Identifier(name='y'),
        tr.Options(Identifier=lambda path: one_arg_seen.append(path.node.name)),
        state={'unused': True},
    )
    self.assertEqual(one_arg_seen, ['y'])

  def test_skip_prevents_children_and_exit_hooks(self):
    """Verifies that path.skip() skips both child traversal and post-order exit hooks."""
    expr = ast.BinaryExpression(
        operator='+',
        left=ast.Identifier(name='x'),
        right=ast.NumericLiteral(value=1),
    )

    events: list[str] = []

    def enter_bin(path: tr.AstNodePath[ast.BinaryExpression]) -> None:
      events.append('enter_BinaryExpression')
      path.skip()

    _traverse_with_root(
        expr,
        tr.Options(
            enter=lambda path: events.append(f'global_enter:{path.type}'),
            exit=lambda path: events.append(f'global_exit:{path.type}'),
            BinaryExpression=tr.NodeVisitor(
                enter=enter_bin,
                exit=lambda _path: events.append('exit_BinaryExpression'),
            ),
            Identifier=lambda path: events.append(
                f'Identifier:{path.node.name}'
            ),
        ),
    )

    self.assertEqual(
        events,
        [
            'global_enter:BinaryExpression',
            'enter_BinaryExpression',
        ],
    )

  def test_keyword_escaped_fields_and_scalar_remove(self):
    """Verifies Python keyword field escaping (async/await) and scalar remove()."""
    raw = {
        'type': 'FunctionDeclaration',
        'id': {'type': 'Identifier', 'name': 'fetchData'},
        'params': [],
        'body': {
            'type': 'BlockStatement',
            'body': [{
                'type': 'ReturnStatement',
                'argument': {'type': 'Identifier', 'name': 'res'},
            }],
        },
        'async': True,
        'generator': False,
    }
    fn = ast.Node.from_json(raw)
    self.assertTrue(fn.async_)
    self.assertTrue(getattr(fn, 'async'))
    self.assertTrue(fn.get_field('async'))

    # Remove the optional return statement argument using path.remove()
    tr.traverse(
        fn,
        tr.Options(ReturnStatement=lambda p: p.get('argument').remove()),
    )
    self.assertIsNone(fn.body.body[0].argument)

    # Removing a required scalar field (e.g. BinaryExpression.left) must fail.
    bin_expr = ast.BinaryExpression(
        operator='+',
        left=ast.Identifier(name='a'),
        right=ast.Identifier(name='b'),
    )
    with self.assertRaises(ValueError):
      tr.traverse(
          bin_expr,
          tr.Options(Identifier=lambda p: p.remove()),
      )

    # Verify serialization preserves 'async' key
    out = fn.to_json()
    self.assertTrue(out['async'])

  # =====================================================================
  # Tests scraped directly from upstream @babel/traverse test suite
  # (`packages/babel-traverse/test/traverse.js` and `replacement.js`)
  # =====================================================================

  def test_babel_preorder_visit_sequence_and_replace(self):
    """Verifies exact pre-order visit sequence and in-place replacement.

    Scraped from upstream `@babel/traverse`:
    - `packages/babel-traverse/test/traverse.js`: `it("traverse")`
    - `packages/babel-traverse/test/traverse.js`: `it("traverse replace")`
    """
    # var foo = "bar";
    # this.test = "wow";
    var_id = ast.Identifier(name='foo')
    var_init = ast.StringLiteral(value='bar')
    var_declarator = ast.VariableDeclarator(id=var_id, init=var_init)
    var_decl = ast.VariableDeclaration(
        kind='var', declarations=[var_declarator]
    )

    this_expr = ast.ThisExpression()
    prop_id = ast.Identifier(name='test')
    member_expr = ast.MemberExpression(
        object=this_expr, property=prop_id, computed=False
    )
    rhs_str = ast.StringLiteral(value='wow')
    assign_expr = ast.AssignmentExpression(
        operator='=', left=member_expr, right=rhs_str
    )
    expr_stmt = ast.ExpressionStatement(expression=assign_expr)

    program = ast.Program(source_type='script', body=[var_decl, expr_stmt])

    # 1. `it("traverse")`: verify exact pre-order node sequence. As in
    # @babel/traverse, `traverse(program, ...)` and `AstNodePath.traverse()`
    # visit only the descendants of `program`; `visit_self` also visits
    # `program`.
    expected_child_sequence = [
        var_decl,
        var_declarator,
        var_id,
        var_init,
        expr_stmt,
        assign_expr,
        member_expr,
        this_expr,
        prop_id,
        rhs_str,
    ]
    actual_child_sequence: list[ast.Node] = []
    tr.traverse(
        program,
        tr.Options(enter=lambda path: actual_child_sequence.append(path.node)),
    )
    self.assertEqual(actual_child_sequence, expected_child_sequence)

    actual_full_sequence: list[ast.Node] = []
    _traverse_with_root(
        program,
        tr.Options(enter=lambda path: actual_full_sequence.append(path.node)),
    )
    self.assertEqual(actual_full_sequence, [program, *expected_child_sequence])

    actual_path_sequence: list[ast.Node] = []
    tr.AstNodePath(program).traverse(
        tr.Options(enter=lambda path: actual_path_sequence.append(path.node))
    )
    self.assertEqual(actual_path_sequence, expected_child_sequence)

    # 2. `it("traverse replace")`: replace ThisExpression with StringLiteral
    replacement_str = ast.StringLiteral(value='foo')

    def replace_this(path: tr.AstNodePath[ast.Node]) -> None:
      if path.type == tr.NodeType.THIS_EXPRESSION:
        path.replace_with(replacement_str)

    tr.traverse(program, tr.Options(enter=replace_this))
    self.assertIs(program.body[1].expression.left.object, replacement_str)

  def test_babel_replaced_paths_can_be_skipped(self):
    """Verifies that calling path.replace_with() + path.skip() skips the replacement.

    Scraped from upstream `@babel/traverse`:
    - `packages/babel-traverse/test/traverse.js`:
      `describe("path.skip()")` -> `it("replaced paths can be skipped")`
    """
    # Input JS: `foo`
    program = ast.Program(
        source_type='script',
        body=[ast.ExpressionStatement(expression=ast.Identifier(name='foo'))],
    )

    skipped = True

    def on_identifier(path: tr.AstNodePath[ast.Identifier]) -> None:
      path.replace_with(ast.NumericLiteral(value=0))
      path.skip()

    def on_numeric_literal(_path: tr.AstNodePath[ast.NumericLiteral]) -> None:
      nonlocal skipped
      skipped = False

    tr.traverse(
        program,
        tr.Options(
            Identifier=on_identifier,
            NumericLiteral=on_numeric_literal,
        ),
    )
    self.assertTrue(skipped)
    self.assertIsInstance(program.body[0].expression, ast.NumericLiteral)
    self.assertEqual(program.body[0].expression.value, 0)

  def test_babel_replace_with_in_exit_does_not_stop_traversal(self):
    """Verifies that replace_with() inside an exit hook still runs parent exit hooks.

    Scraped from upstream `@babel/traverse`:
    - `packages/babel-traverse/test/traverse.js`:
      `it("#18121: replaceWith in Visitor#exit should not stop traversal")`
    """
    # Input JS: `function fn() { return () => {}; }`
    arrow_fn = ast.ArrowFunctionExpression(
        params=[],
        body=ast.BlockStatement(body=[]),
    )
    fn_decl = ast.FunctionDeclaration(
        id=ast.Identifier(name='fn'),
        params=[],
        body=ast.BlockStatement(
            body=[ast.ReturnStatement(argument=arrow_fn)],
        ),
    )
    program = ast.Program(source_type='script', body=[fn_decl])

    exited_function_declaration = False

    def exit_function(path: tr.AstNodePath[ast.Function]) -> None:
      if path.is_arrow_function_expression():
        path.replace_with(ast.Identifier(name='x'))

    def exit_function_declaration(
        _path: tr.AstNodePath[ast.FunctionDeclaration],
    ) -> None:
      nonlocal exited_function_declaration
      exited_function_declaration = True

    tr.traverse(
        program,
        tr.Options(
            Function=tr.NodeVisitor(exit=exit_function),
            FunctionDeclaration=tr.NodeVisitor(exit=exit_function_declaration),
        ),
    )
    self.assertTrue(exited_function_declaration)
    self.assertIsInstance(fn_decl.body.body[0].argument, ast.Identifier)
    self.assertEqual(fn_decl.body.body[0].argument.name, 'x')

  def test_babel_path_stop_grandchild_and_root_isolation(self):
    """Verifies path.stop() in a grandchild and isolation across nested path.traverse().

    Scraped from upstream `@babel/traverse`:
    - `packages/babel-traverse/test/traverse.js`: `describe("path.stop()")`
      - `it("should stop the traversal when a grand child is stopped")`
      - `it("should not affect root traversal")`
    """
    # Input JS: `f; g;`
    program = ast.Program(
        source_type='script',
        body=[
            ast.ExpressionStatement(expression=ast.Identifier(name='f')),
            ast.ExpressionStatement(expression=ast.Identifier(name='g')),
        ],
    )

    # 1. `it("should stop the traversal when a grand child is stopped")`
    visited_counter = 0

    def stop_on_first_id(path: tr.AstNodePath[ast.Identifier]) -> None:
      nonlocal visited_counter
      visited_counter += 1
      path.stop()

    tr.traverse(program, tr.Options(Identifier=stop_on_first_id))
    self.assertEqual(visited_counter, 1)

    # 2. `it("should not affect root traversal")`
    nested_visited_counter = 0
    root_should_stop: bool | None = None

    def on_program(path: tr.AstNodePath[ast.Program]) -> None:
      nonlocal nested_visited_counter, root_should_stop

      def stop_inner_id(inner_path: tr.AstNodePath[ast.Identifier]) -> None:
        nonlocal nested_visited_counter
        nested_visited_counter += 1
        inner_path.stop()

      path.traverse(tr.Options(Identifier=stop_inner_id))
      root_should_stop = path.should_stop

    _traverse_with_root(program, tr.Options(Program=on_program))
    self.assertEqual(nested_visited_counter, 1)
    self.assertFalse(root_should_stop)

  def test_babel_regression_12570_sibling_get_in_sub_traversal(self):
    """Verifies calling path.parent_path.get(path.list_key) in a sub-traversal preserves enter/exit order.

    Scraped from upstream `@babel/traverse`:
    - `packages/babel-traverse/test/traverse.js`: `it("regression - #12570")`
    """
    # Input JS:
    # import "a";
    # import "b";
    program = ast.Program(
        source_type='module',
        body=[
            ast.ImportDeclaration(
                specifiers=[],
                source=ast.StringLiteral(value='a'),
            ),
            ast.ImportDeclaration(
                specifiers=[],
                source=ast.StringLiteral(value='b'),
            ),
        ],
    )

    logs: list[str] = []

    def on_inner_import(p: tr.AstNodePath[ast.ImportDeclaration]) -> None:
      if p.parent_path and p.list_key:
        p.parent_path.get(p.list_key)

    _traverse_with_root(
        program,
        tr.Options(
            Program=lambda path: path.traverse(
                tr.Options(ImportDeclaration=on_inner_import)
            ),
            ImportDeclaration=tr.NodeVisitor(
                enter=lambda p: logs.append(f'ENTER {p.node.source.value}'),
                exit=lambda p: logs.append(f'EXIT {p.node.source.value}'),
            ),
        ),
    )
    self.assertEqual(logs, ['ENTER a', 'EXIT a', 'ENTER b', 'EXIT b'])

  def test_babel_replace_declaration_in_export_default_declaration(self):
    """Verifies replacing a FunctionDeclaration inside an ExportDefaultDeclaration.

    Scraped from upstream `@babel/traverse`:
    - `packages/babel-traverse/test/replacement.js`:
      `it("replaces declaration in ExportDefaultDeclaration node")`
    """
    # Input JS: `export default function() {};`
    program = ast.Program(
        source_type='module',
        body=[
            ast.ExportDefaultDeclaration(
                declaration=ast.FunctionDeclaration(
                    id=None,
                    params=[],
                    body=ast.BlockStatement(body=[]),
                )
            )
        ],
    )

    def replace_fn_decl(path: tr.AstNodePath[ast.FunctionDeclaration]) -> None:
      path.replace_with(
          ast.FunctionExpression(
              id=None,
              params=path.node.params,
              body=path.node.body,
          )
      )

    tr.traverse(
        program,
        tr.Options(FunctionDeclaration=replace_fn_decl),
    )
    self.assertIsInstance(program.body[0].declaration, ast.FunctionExpression)

  def test_unknown_node_type_raises_value_error(self):
    """Verifies that unknown node types and unmodeled fields fail `from_json()`."""
    self.assertNotIn('UNKNOWN', ast.NodeType.__members__)
    with self.assertRaisesRegex(ValueError, 'FutureNode'):
      ast.Node.from_json({
          'type': 'Program',
          'sourceType': 'script',
          'body': [{'type': 'FutureNode', 'payload': 1}],
      })
    with self.assertRaisesRegex(ValueError, r'ClassDeclaration\.declare'):
      ast.Node.from_json({
          'type': 'ClassDeclaration',
          'declare': True,
          'id': {'type': 'Identifier', 'name': 'D'},
          'body': {'type': 'ClassBody', 'body': []},
      })

  def test_from_json_checks_declared_types_like_cpp(self):
    """Verifies that `from_json()` checks each value by its declared type."""
    identifier = {'type': 'Identifier', 'name': 'x'}
    cases = (
        (
            'node_in_wrong_field',
            {
                'type': 'ExpressionStatement',
                'expression': {'type': 'EmptyStatement'},
            },
            (
                r'ExpressionStatement\.expression: expected Expression, got'
                r' EmptyStatement'
            ),
        ),
        (
            'object_without_type',
            {'type': 'ExpressionStatement', 'expression': {'name': 'x'}},
            (
                r'ExpressionStatement\.expression: expected Expression, got a'
                r' JSON object without a `type`'
            ),
        ),
        (
            'string_field',
            {'type': 'Identifier', 'name': 1},
            r'Identifier\.name: JSON is not a string',
        ),
        (
            'boolean_field',
            {
                'type': 'ArrowFunctionExpression',
                'params': [],
                'body': identifier,
                'generator': False,
                'async': 'no',
            },
            r'ArrowFunctionExpression\.async: JSON is not a boolean',
        ),
        (
            'number_field',
            {'type': 'NumericLiteral', 'value': '1'},
            r'NumericLiteral\.value: JSON is not a number',
        ),
        (
            'enum_field',
            {
                'type': 'BinaryExpression',
                'operator': '<>',
                'left': identifier,
                'right': identifier,
            },
            r'BinaryExpression\.operator: .* is not a valid BinaryOperator',
        ),
        (
            'null_list_element',
            {'type': 'Program', 'sourceType': 'script', 'body': [None]},
            r'Program\.body\[0\]: JSON is null',
        ),
        (
            'list_field',
            {'type': 'Program', 'sourceType': 'script', 'body': identifier},
            r'Program\.body: JSON is not an array',
        ),
    )
    for name, data, error in cases:
      with self.subTest(name):
        with self.assertRaisesRegex(ValueError, error):
          ast.Node.from_json(data)

  def test_from_json_accepts_non_finite_numbers(self):
    """Like C++ `JsonToDouble()`, non-finite numbers may be strings."""
    node = ast.Node.from_json({'type': 'NumericLiteral', 'value': 'Infinity'})

    self.assertEqual(node.value, 'Infinity')


if __name__ == '__main__':
  absltest.main()
