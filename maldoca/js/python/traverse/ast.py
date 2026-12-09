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

"""Python adaptation of @babel/traverse and NodePath for ESTree / JSIR ASTs.

The traversal engine and the root of the node path hierarchy
(`AbstractNodePath`) live in `shared.py`, which is shared with the JSIR/JSHIR
traversal in `ir.py`. This module adds the AST-specific half: locating nodes by
identity, and the mutation methods.

Import it as:

    from maldoca.js.python.traverse import (
        ast as ast_traverse,
    )

    ast_traverse.traverse(node, ast_traverse.Options(Identifier=on_identifier))
"""

# CamelCase method/property names (`parentPath`, `hasOwnBinding`) and PascalCase
# node type fields on `Options` intentionally mirror Babel's `@babel/traverse`
# API and ESTree node names.
# pylint: disable=invalid-name

# Traversal class hierarchy. `|-` marks a subclass (or, under
# `TraversableNode`, an implementation of the protocol). [generated] marks
# classes that astgen generates from the AST definition; (js/ir) marks the
# JSIR/JSHIR classes in js/python/ir.
#
#   traverse_shared.TraversableNode (Protocol)
#     |  NODE_TYPE, ALIASES, VISITOR_KEYS
#     |  get_field()
#     |
#     |- ast_base.AstNodeBase         Python AST nodes
#     |- _jsir_ops_ext_base.JsirNode  JSIR/JSHIR nodes (js/ir)
#          |- JsirNodeOpInterface     ops, incl. Jsir*OpInterface [generated]
#          |- JsirNodeAttrInterface   attributes that mirror AST nodes
#
#   traverse_shared.AbstractNodePath[NodeT_co] (ABC)
#     |  node checks, navigation and traversal control
#     |  @abstract child_field()
#     |  @abstract node_key()
#     |  @abstract child_path()
#     |
#     |- ast_traverse_generated.AstNodePathTypeGuards[NodeT_co]   [generated]
#     |    |  is_<node_type>() type guards
#     |    |
#     |    |- ast_traverse.AstNodePath[NodeT_co]
#     |         implements the hooks, adds mutation
#     |
#     |- ir_traverse_generated.IrNodePathTypeGuards[NodeT_co]   [generated]
#          |  (js/ir)
#          |  is_<node_type>() type guards
#          |
#          |- ir_traverse.IrNodePath[NodeT_co]   (js/ir)
#               implements the hooks
#
#   traverse_shared.NodeVisitor[NodeT, StateT]
#     |  enter / exit callbacks for one node type
#     |
#     |- ast_traverse_generated.Options[StateT]   [generated]
#     |    callbacks take AstNodePath
#     |
#     |- ir_traverse_generated.Options[StateT]   [generated] (js/ir)
#          callbacks take IrNodePath

from __future__ import annotations

from collections.abc import Callable, Sequence
import dataclasses
from typing import Generic

from maldoca.js.python.ast import ast_generated as ast
from maldoca.js.python.traverse import ast_generated as ast_traverse_generated
from maldoca.js.python.traverse import shared as traverse_shared

# Visitor types taking an `AstNodePath`; see the definitions there.
NodeVisitor = traverse_shared.NodeVisitor
NodeType = ast.NodeType
Options = ast_traverse_generated.Options

# Visitor normalization, shared with the JSIR/JSHIR traversal.
VisitPhase = traverse_shared.VisitPhase
NormalizedVisitor = traverse_shared.NormalizedVisitor
normalize_visitor = traverse_shared.normalize_visitor

# Type variables shared with `traverse_shared`; see the definitions there.
NodeT = traverse_shared.NodeT
NodeT_co = traverse_shared.NodeT_co
OtherNodeT = traverse_shared.OtherNodeT
StateT = traverse_shared.StateT


def _normalize_node_list(
    nodes: ast.Node | Sequence[ast.Node],
) -> list[ast.Node]:
  """Normalizes a single AST node or sequence of AST nodes into a list."""
  return [nodes] if isinstance(nodes, ast.Node) else list(nodes)


class AstNodePath(
    ast_traverse_generated.AstNodePathTypeGuards[NodeT_co],
    Generic[NodeT_co],
):
  """Reactive wrapper around an AST node providing context, navigation, and mutation.

  Can be parameterized by the wrapped AST node class (e.g.
  `AstNodePath[ast.Identifier]`), matching Babel's `NodePath<t.Identifier>`.
  All public snake_case methods and properties also provide camelCase aliases
  (e.g. `parentPath`, `listKey`, `inList`, `findParent`, `replaceWith`) for
  direct compatibility with `@babel/traverse`.

  See `traverse_shared.AbstractNodePath` for the attributes. A list mutation
  only
  updates the `key` of the path it is called on (e.g. `insert_before` shifts
  `self.key`) and of the paths it returns. Any other `AstNodePath` into the same
  list, including one returned by an earlier mutation, keeps its old index,
  so reading `key` directly may give an out-of-date index once the list
  changes again. Mutation methods and the traversal first re-locate `node` in
  its container by identity and update `key`, like Babel's `resync()`, so
  calling them on such a path is safe.
  """

  # --- traverse_shared.AbstractNodePath hooks ---

  def child_field(self, key: str) -> traverse_shared.ChildField:
    """Returns `self.node.get_field(key)`; lists are returned as held."""
    return self.node.get_field(key)

  def node_key(self) -> int:
    """Returns `id(self.node)`: AST nodes are unhashable dataclasses."""
    return id(self.node)

  def child_path(
      self, node: ast.Node, key: str | tuple[str, int]
  ) -> AstNodePath[ast.Node]:
    return AstNodePath(node, parent_path=self, key=key)

  @property
  def parent(self) -> ast.Node | None:
    """The parent AST node, or `None` if this path is the root."""
    return self.parent_path.node if self.parent_path else None

  # --- Tree Mutation ---

  def _require_list_container(
      self, method_name: str
  ) -> tuple[list[ast.Node | None], str, int]:
    """Prepares a list mutation and returns `(container_list, list_key, index)`."""
    self._prepare_mutation(method_name)
    if not self.in_list or not isinstance(self.container, list):
      raise ValueError(
          f'{method_name} requires a node inside a list container.'
      )
    assert isinstance(self.key, tuple)
    list_key, idx = self.key
    return self.container, list_key, idx

  # The one-element tuple mirrors Babel's `[NodePath<R>]` return type.
  def replace_with(  # pylint: disable=g-one-element-tuple
      self, new_node: OtherNodeT
  ) -> tuple[AstNodePath[OtherNodeT]]:
    """Replaces the current node in place with `new_node` (alias: `replaceWith`).

    Like `@babel/traverse`, during a traversal the replaced path is visited
    again right after the current visit, so the hooks for `new_node` run
    (unless `skip()` is called). If called from an `enter` hook, the children
    and `exit` hooks of the old node are not visited.

    Args:
      new_node: The replacement node.

    Returns:
      A one-element tuple holding `self`, now wrapping `new_node`, like Babel's
      `[path]`. (Babel can return a different path when it converts the node,
      e.g. wrapping an expression in a statement; this port does not convert
      nodes, so the path is always `self`.)

    Raises:
      ValueError: If `self` has been removed.
    """
    self._prepare_mutation('replace_with')
    if new_node is not self.node:
      if self.parent is not None:
        if self.in_list:
          assert isinstance(self.key, tuple)
          list_key, idx = self.key
          self.parent.replace_in_list(list_key, idx, new_node)
        else:
          assert isinstance(self.key, str)
          self.parent.set_field(self.key, new_node)
      self.node = new_node  # type: ignore[assignment]
      self._requeue()
    return (self,)  # type: ignore[return-value]

  # Babel camelCase alias for `replace_with`.
  replaceWith = replace_with

  def replace_with_multiple(
      self, new_nodes: Sequence[ast.Node]
  ) -> list[AstNodePath[ast.Node]]:
    """Replaces the current node with `new_nodes` inside its parent list (alias: `replaceWithMultiple`).

    Marks `self` as removed. During a traversal, the new nodes are visited
    after the siblings that were already queued, like `@babel/traverse`.

    Args:
      new_nodes: The replacement nodes. If empty, the node is just removed.

    Returns:
      One path per node in `new_nodes`.

    Raises:
      ValueError: If `self` has been removed or is not in a list.
    """
    container_list, list_key, idx = self._require_list_container(
        'replace_with_multiple'
    )
    to_insert = list(new_nodes)
    container_list[idx : idx + 1] = to_insert
    self.removed = True
    return self._insert_sibling_paths(list_key, to_insert, idx)

  # Babel camelCase alias for `replace_with_multiple`.
  replaceWithMultiple = replace_with_multiple

  def insert_before(
      self, nodes: ast.Node | Sequence[ast.Node]
  ) -> list[AstNodePath[ast.Node]]:
    """Inserts sibling node(s) immediately before `self` in its parent list (alias: `insertBefore`).

    During a traversal, the new nodes are visited after the siblings that were
    already queued, like `@babel/traverse`.

    Args:
      nodes: The node or nodes to insert.

    Returns:
      One path per inserted node. `self.key` shifts past them.

    Raises:
      ValueError: If `self` has been removed or is not in a list.
    """
    container_list, list_key, idx = self._require_list_container(
        'insert_before'
    )
    to_insert = _normalize_node_list(nodes)
    container_list[idx:idx] = to_insert
    self.key = (list_key, idx + len(to_insert))
    return self._insert_sibling_paths(list_key, to_insert, idx)

  # Babel camelCase alias for `insert_before`.
  insertBefore = insert_before

  def insert_after(
      self, nodes: ast.Node | Sequence[ast.Node]
  ) -> list[AstNodePath[ast.Node]]:
    """Inserts sibling node(s) immediately after `self` in its parent list (alias: `insertAfter`).

    During a traversal, the new nodes are visited after the siblings that were
    already queued, like `@babel/traverse`.

    Args:
      nodes: The node or nodes to insert.

    Returns:
      One path per inserted node.

    Raises:
      ValueError: If `self` has been removed or is not in a list.
    """
    container_list, list_key, idx = self._require_list_container('insert_after')
    to_insert = _normalize_node_list(nodes)
    container_list[idx + 1 : idx + 1] = to_insert
    return self._insert_sibling_paths(list_key, to_insert, idx + 1)

  # Babel camelCase alias for `insert_after`.
  insertAfter = insert_after

  def remove(self) -> None:
    """Removes the current node from its parent AST container.

    Raises:
      ValueError: If `self` has already been removed, or `node` is held by a
        required field.
    """
    self._prepare_mutation('remove')
    if self.parent is not None:
      if self.in_list:
        assert isinstance(self.key, tuple)
        list_key, idx = self.key
        self.parent.remove_from_list(list_key, idx)
      else:
        assert isinstance(self.key, str)
        field_def = next(
            (f for f in dataclasses.fields(self.parent) if f.name == self.key),
            None,
        )
        if field_def is not None and field_def.default is not None:
          raise ValueError(
              f'Cannot remove required field {self.key!r} from'
              f' {self.parent.NODE_TYPE}.'
          )
        self.parent.set_field(self.key, None)
    self.removed = True

  # --- Traversal Control ---

  def traverse(
      self, visitor: Options[StateT], state: StateT | None = None
  ) -> None:
    """Runs an isolated sub-traversal rooted at this path's children."""
    traverse(self.node, visitor, state=state, parent_path=self)


# Like `traverse_shared.VisitorCallback` and `traverse_shared.NodeHook`, but
# taking an `AstNodePath`.
VisitorCallback = (
    Callable[[AstNodePath[NodeT]], None]
    | Callable[[AstNodePath[NodeT], StateT], None]
)
NodeHook = VisitorCallback[NodeT, StateT] | NodeVisitor[NodeT, StateT]


def traverse(
    parent: ast.Node,
    visitor: Options[StateT],
    state: StateT | None = None,
    parent_path: AstNodePath[ast.Node] | None = None,
    visit_self: bool = False,
) -> None:
  """Walks the descendants of `parent` with `@babel/traverse` visitor semantics.

  Mirrors `traverse(parent, opts, scope, state, parentPath, visitSelf)` from
  `@babel/traverse`: `parent` itself is not visited, only its descendants,
  unless `visit_self` is set. `AstNodePath.traverse()` calls this with
  `parent_path=self`.

  For each visited node, hooks are invoked in the following order:
    1. Pre-order (`enter`): `global_enter` -> concrete node `enter` -> matching
       alias/supertype `enter` hooks (in visitor definition order).
    2. Child traversal across `node.VISITOR_KEYS` (skipped if `path.skip()`,
       `path.remove()` or `path.replace_with()` was called).
    3. Post-order (`exit`): concrete node `exit` -> matching alias/supertype
       `exit` hooks (in visitor definition order) -> `global_exit` (skipped if
       `path.skip()` or `path.remove()` was called).

  As in Babel's `TraversalContext`, the children in each field are visited from
  a queue built before the first of them is visited:
    - Nodes inserted next to a queued path (`insert_before()`, `insert_after()`,
      `replace_with_multiple()`) are appended to the queue, so they are visited
      after the siblings that were already queued.
    - A path whose node is replaced by `replace_with()` is visited again right
      after the current visit.
    - Before each visit, the path's key is resynced; paths that were removed or
      whose node is no longer in the tree are skipped, and so is a node that
      was already visited from the same queue.

  Args:
    parent: The node whose descendants are visited.
    visitor: `Options` dataclass defining visitor callbacks.
    state: Optional custom state object passed to every visitor callback that
      accepts a second `state` argument (`None` if not given).
    parent_path: The `AstNodePath` of `parent`, if the caller has one. Paths to
      the descendants of `parent` use it as their ancestor. If omitted, `parent`
      is treated as the root of the tree.
    visit_self: Whether to visit `parent_path` itself before its descendants.
      Requires `parent_path`, which the caller keeps, so a replacement of
      `parent` is visible afterwards as `parent_path.node`.

  Raises:
    ValueError: If `visit_self` is set without `parent_path`, or `parent_path`
      does not wrap `parent`.
  """
  if visit_self and parent_path is None:
    raise ValueError(
        'visit_self can only be used when providing an AstNodePath.'
    )
  if parent_path is not None and parent_path.node is not parent:
    raise ValueError('parent_path must be the AstNodePath of parent.')
  root_path = parent_path if parent_path is not None else AstNodePath(parent)
  traverse_shared.run_traversal(
      root_path, visitor, state=state, visit_self=visit_self
  )
