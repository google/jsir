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

"""Python adaptation of @babel/traverse and NodePath for JSIR/JSHIR ops.

Gives JSIR/JSHIR the `traverse()` / node path / `Options` API of the Python AST
(`ast.py`), on the same engine (`shared.py`). Import it as `ir_traverse`:

    from maldoca.js.python.traverse import ir as ir_traverse

    file_op = conversion.parse_js_to_file_op('console.log(a.b);')

    def on_member(
        path: ir_traverse.IrNodePath[ir_traverse_generated.MemberExpressionOp],
    ) -> None:
      if path.get('property').is_identifier(name='b'):
        ...

    ir_traverse.traverse(
        file_op, ir_traverse.Options(MemberExpression=on_member)
    )

The visited ops (e.g. `JsirIdentifierOp`) and attributes (e.g.
`JsirIdentifierAttr`, for children that map to attributes, such as a function's
`id` or a non-computed member property) mirror AST nodes, and children are read
through the generated `typed_<field>` properties. The visited tree has the
same node types and keys as the Python AST of the same source: `IrNodePath.key`
uses the snake_case Python AST field names (e.g. `'super_class'`).

The mutation methods (`replace_with`, `replace_with_multiple`, `insert_before`,
`insert_after`, `remove`) take zero-argument build callbacks instead of nodes,
so that the mutation decides where the new ops go. A callback calls tblgen op
constructors, which insert at the mutation's insertion point without `ip=` or
`loc=`:

    path.replace_with(lambda: jsir.JsirNumericLiteralOp(1.0))

The new nodes can reuse the descendants of the replaced node, which are moved
into place: as operands, as returned nodes, or as the contents of regions,
which op constructors take as zero-argument callables. Other nodes must be
copied with `clone()`:

    path.replace_with(lambda: jsir.JsirBinaryExpressionOp(
        '+', path.get('right').node, path.get('left').node))
    path.replace_with(lambda: jshir.JshirBlockStatementOp(
        body=lambda: [path.node.typed_consequent]))
    path.replace_with(lambda: clone(other_path))

`ir_template` builds nodes from JS source, like @babel/template:

    path.replace_with(lambda: ir_template.expression('double(y)'))

Like removed Babel nodes, removed and replaced ops stay intact until they are
erased, so the paths under them can still read them: a path is in place if its
parent node still holds its node, even if the parent was removed. They are
erased when the outermost `traverse()` returns; the ops removed by mutations
outside a traversal are erased when the last path of that tree of paths is
garbage-collected. Python references to them, including `IrNodePath.node` of
removed paths, must not be used afterwards. The nodes under a removed node
cannot be mutated.
"""

# CamelCase method/property names (`parentPath`, `findParent`) intentionally
# mirror Babel's `@babel/traverse` API, and `IrNodePath` uses the private
# members of other `IrNodePath`s (e.g. its parent's).
# pylint: disable=invalid-name,protected-access

from __future__ import annotations

from collections.abc import Callable, Hashable
from typing import Generic
import weakref

from maldoca.js.python.ir import _jsir_mutation
from maldoca.js.python.ir import _jsir_ops_ext_base
from maldoca.js.python.traverse import ir_generated as ir_traverse_generated
from maldoca.js.python.traverse import shared as traverse_shared

BuildFn = _jsir_mutation.BuildFn
BuildItem = _jsir_mutation.BuildItem
BuildResult = _jsir_mutation.BuildResult
clone = _jsir_mutation.clone
JsirNode = _jsir_ops_ext_base.JsirNode
JsirNodeAttrInterface = _jsir_ops_ext_base.JsirNodeAttrInterface
JsirNodeOpInterface = _jsir_ops_ext_base.JsirNodeOpInterface
NodeType = traverse_shared.NodeType
NodeVisitor = ir_traverse_generated.NodeVisitor
Options = ir_traverse_generated.Options

# Type variables shared with `ir_traverse_generated`; see the definitions there.
NodeT = ir_traverse_generated.NodeT
NodeT_co = ir_traverse_generated.NodeT_co
StateT = ir_traverse_generated.StateT

# The Python types of the scalar fields that `typed_<field>` properties return.
# Scalars are not children, so `IrNodePath.get()` does not wrap them in paths.
_SCALAR_TYPES = (str, float, int, bool)


def _is_same_node(a: JsirNode, b: JsirNode) -> bool:
  """Returns whether `a` and `b` are the same node.

  The MLIR bindings may wrap the same op in different `OpView` objects, so ops
  are compared by their underlying operation, and attributes by value.

  Args:
    a: An op or attribute that mirrors an AST node.
    b: An op or attribute that mirrors an AST node.

  Returns:
    Whether `a` and `b` are the same op or the same attribute object.
  """
  if isinstance(a, JsirNodeOpInterface) and isinstance(b, JsirNodeOpInterface):
    return a.operation == b.operation
  if isinstance(a, JsirNodeAttrInterface) and isinstance(
      b, JsirNodeAttrInterface
  ):
    return a == b
  return a is b


class IrNodePath(
    ir_traverse_generated.IrNodePathTypeGuards[NodeT_co],
    Generic[NodeT_co],
):
  """Wrapper around a JSIR/JSHIR node, for context, navigation and mutation.

  Can be parameterized by the wrapped node's union (e.g.
  `IrNodePath[ir_traverse_generated.IdentifierNode]`), matching Babel's
  `NodePath<t.Identifier>`. See `traverse_shared.AbstractNodePath` for the
  attributes, and the camelCase aliases provided for compatibility with
  `@babel/traverse`.
  """

  # The graveyard of the ops that mutations remove. Set on the root path of a
  # traversal (see `traverse`), or on the root of a tree of paths that a
  # mutation outside a traversal removes ops from (see `_mutation_graveyard`).
  _graveyard: _jsir_mutation.Graveyard | None = None

  # --- traverse_shared.AbstractNodePath hooks ---

  def child_field(self, key: str) -> traverse_shared.ChildField:
    """Returns the child node(s) in field `key`.

    Args:
      key: A camelCase JSON or snake_case Python field name.

    Returns:
      The child node, the list of child nodes (with `None` holes), or `None`
      if the field is unset or holds a scalar.
    """
    value = self.node.get_field(key)
    if value is None or isinstance(value, _SCALAR_TYPES):
      return None
    return value

  def node_key(self) -> Hashable:
    """Returns the node's operation, or its location for an attribute.

    Attributes are uniqued values rather than positions in the tree (every
    `a` identifier attribute is the same attribute), so an attribute is
    identified by its parent, key and value instead.
    """
    if isinstance(self.node, JsirNodeAttrInterface):
      parent_key = self.parent_path.node_key() if self.parent_path else None
      return (parent_key, self.key, self.node)
    return self.node.operation

  def child_path(
      self, node: JsirNode, key: str | tuple[str, int]
  ) -> IrNodePath[JsirNode]:
    """Returns a path to `node`, with `key` renamed to its Python AST name."""
    if isinstance(key, tuple):
      list_key, idx = key
      py_key = (self.node.py_field_name(list_key), idx)
    else:
      py_key = self.node.py_field_name(key)
    return IrNodePath(node, parent_path=self, key=py_key)

  def _same_node(self, a: JsirNode, b: JsirNode) -> bool:
    """See `traverse_shared.AbstractNodePath._same_node` and `_is_same_node`."""
    return _is_same_node(a, b)

  @property
  def parent(self) -> JsirNode | None:
    """The parent node, or `None` if this path is the root."""
    return self.parent_path.node if self.parent_path else None

  # --- Tree Mutation ---

  def _find_graveyard(self) -> _jsir_mutation.Graveyard | None:
    curr: IrNodePath[JsirNode] | None = self
    while curr is not None:
      if curr._graveyard is not None:
        return curr._graveyard
      curr = curr.parent_path
    return None

  def _mutation_graveyard(self) -> _jsir_mutation.Graveyard:
    """Returns the graveyard for the ops that a mutation of `self` removes.

    In a traversal, that is the traversal's graveyard (see `traverse`).
    Outside one, it is the graveyard of the root of `self`'s tree of paths,
    created by the first mutation that removes ops and flushed when the root
    path is garbage-collected: every path of the tree keeps its root alive
    through `parent_path`, so by then no path can read the removed ops.
    """
    graveyard = self._find_graveyard()
    if graveyard is not None:
      return graveyard
    root: IrNodePath[JsirNode] = self
    while root.parent_path is not None:
      root = root.parent_path
    graveyard = _jsir_mutation.Graveyard()
    root._graveyard = graveyard
    # The callback must not refer to `root`, which it would keep alive.
    # `atexit` stays set: at interpreter exit, the finalizer runs from `atexit`,
    # before modules are torn down, while `root` (and so its tree) and the
    # buried ops (which keep their context alive) still exist. Not flushing
    # would leave the buried ops to be erased during teardown by the Python
    # objects that own them, in arbitrary order and with their uses still in
    # place. An exception raised by the callback is reported, not propagated,
    # and `flush()` is idempotent.
    weakref.finalize(root, graveyard.flush)
    return graveyard

  def _location(self, method_name: str) -> tuple[JsirNode, str, int | None]:
    """Prepares a mutation and returns `(parent, field, index)`."""
    self._prepare_mutation(method_name)
    if self.parent_path is None:
      raise ValueError(f'{method_name} cannot be called on the root path.')
    if self._is_under_removed_node():
      raise ValueError(
          f'{method_name} cannot be called under a removed node, whose ops'
          ' are out of the tree.'
      )
    if isinstance(self.key, tuple):
      list_key, idx = self.key
      return self.parent_path.node, list_key, idx
    assert isinstance(self.key, str)
    return self.parent_path.node, self.key, None

  def _is_under_removed_node(self) -> bool:
    """Returns whether the nearest op of `self` or an ancestor is buried."""
    curr: IrNodePath[JsirNode] | None = self.parent_path
    while curr is not None:
      if isinstance(curr.node, JsirNodeOpInterface):
        return _jsir_mutation.is_buried(curr.node)
      curr = curr.parent_path
    return False

  def _store_attr(
      self, attr: JsirNodeAttrInterface, graveyard: _jsir_mutation.Graveyard
  ) -> None:
    """Replaces this path's attribute with `attr` in its parent."""
    owner, key, idx = self._location('replace_with')
    _, owner_attr = _jsir_mutation.replace_child(
        owner, key, idx, self.node, lambda: attr, graveyard
    )
    self.node = attr  # type: ignore[assignment]
    if owner_attr is not None:
      assert self.parent_path is not None
      self.parent_path._store_attr(owner_attr, graveyard)

  # The one-element tuple mirrors Babel's `[NodePath<R>]` return type.
  def replace_with(  # pylint: disable=g-one-element-tuple
      self, build: BuildFn[BuildItem]
  ) -> tuple[IrNodePath[JsirNode]]:
    """Replaces the node with one that `build` builds (alias: `replaceWith`).

    Like `@babel/traverse`, during a traversal the path is visited again right
    after the current visit, so the hooks for the new node run (unless `skip()`
    is called). If called from an `enter` hook, the children and `exit` hooks
    of the old node are not visited.

    Replacing an attribute with an equal attribute (e.g. with `clone()`) is a
    no-op, like replacing a node with itself in `@babel/traverse`: attributes
    are uniqued values, so the two are the same node.

    Args:
      build: Builds the new node; see the module docstring. The descendants of
        the old node that the new node references are moved into it.

    Returns:
      A one-element tuple holding `self`, now wrapping the new node.

    Raises:
      ValueError: If `self` is the root, has been removed, or is not in place.
      TypeError: If `build` builds a node that the field cannot hold.
    """
    owner, key, idx = self._location('replace_with')
    graveyard = self._mutation_graveyard()
    nodes, owner_attr = _jsir_mutation.replace_child(
        owner, key, idx, self.node, build, graveyard
    )
    if isinstance(self.node, JsirNodeAttrInterface) and nodes[0] == self.node:
      return (self,)
    self.node = nodes[0]  # type: ignore[assignment]
    if owner_attr is not None:
      assert self.parent_path is not None
      self.parent_path._store_attr(owner_attr, graveyard)
    self._requeue()
    return (self,)  # type: ignore[return-value]

  # Babel camelCase alias for `replace_with`.
  replaceWith = replace_with

  def replace_with_multiple(
      self, build: BuildFn[BuildResult]
  ) -> list[IrNodePath[JsirNode]]:
    """Replaces the node with nodes that `build` builds.

    Alias: `replaceWithMultiple`.

    Marks `self` as removed. During a traversal, the new nodes are visited
    after the siblings that were already queued, like `@babel/traverse`.

    Args:
      build: Builds a list of new nodes. If empty, the node is just removed.

    Returns:
      One path per new node.

    Raises:
      ValueError: If `self` has been removed or is not in a list.
    """
    owner, key, idx = self._location('replace_with_multiple')
    if idx is None:
      raise ValueError(
          'replace_with_multiple requires a node inside a list container.'
      )
    graveyard = self._mutation_graveyard()
    nodes, _ = _jsir_mutation.replace_child(
        owner, key, idx, self.node, build, graveyard, multiple=True
    )
    self.removed = True
    return self._insert_sibling_paths(key, nodes, idx)

  # Babel camelCase alias for `replace_with_multiple`.
  replaceWithMultiple = replace_with_multiple

  def _insert(
      self, method_name: str, offset: int, build: BuildFn[BuildResult]
  ) -> list[IrNodePath[JsirNode]]:
    owner, key, idx = self._location(method_name)
    if idx is None:
      raise ValueError(
          f'{method_name} requires a node inside a list container.'
      )
    nodes, owner_attr = _jsir_mutation.insert_children(
        owner, key, idx + offset, build
    )
    if owner_attr is not None:
      raise NotImplementedError('List fields of attribute nodes.')
    if offset == 0:
      self.key = (key, idx + len(nodes))
    return self._insert_sibling_paths(key, nodes, idx + offset)

  def insert_before(
      self, build: BuildFn[BuildResult]
  ) -> list[IrNodePath[JsirNode]]:
    """Inserts nodes that `build` builds before `self` (alias: `insertBefore`).

    During a traversal, the new nodes are visited after the siblings that were
    already queued, like `@babel/traverse`.

    Args:
      build: Builds the node or nodes to insert. In a statement list, an
        expression is wrapped in an expression statement.

    Returns:
      One path per inserted node. `self.key` shifts past them.

    Raises:
      ValueError: If `self` has been removed or is not in a list.
    """
    return self._insert('insert_before', 0, build)

  # Babel camelCase alias for `insert_before`.
  insertBefore = insert_before

  def insert_after(
      self, build: BuildFn[BuildResult]
  ) -> list[IrNodePath[JsirNode]]:
    """Inserts nodes that `build` builds after `self` (alias: `insertAfter`).

    During a traversal, the new nodes are visited after the siblings that were
    already queued, like `@babel/traverse`.

    Args:
      build: Builds the node or nodes to insert. In a statement list, an
        expression is wrapped in an expression statement.

    Returns:
      One path per inserted node.

    Raises:
      ValueError: If `self` has been removed or is not in a list.
    """
    return self._insert('insert_after', 1, build)

  # Babel camelCase alias for `insert_after`.
  insertAfter = insert_after

  def remove(self) -> None:
    """Removes the node from its parent.

    Raises:
      ValueError: If `self` has already been removed, or the node is held by a
        required field.
    """
    owner, key, idx = self._location('remove')
    graveyard = self._mutation_graveyard()
    owner_attr = _jsir_mutation.remove_child(
        owner, key, idx, self.node, graveyard
    )
    if owner_attr is not None:
      assert self.parent_path is not None
      self.parent_path._store_attr(owner_attr, graveyard)
    self.removed = True

  # --- Traversal Control ---

  def traverse(
      self, visitor: Options[StateT], state: StateT | None = None
  ) -> None:
    """Runs an isolated sub-traversal rooted at this path's children."""
    traverse(self.node, visitor, state=state, parent_path=self)


# Like `traverse_shared.VisitorCallback` and `traverse_shared.NodeHook`, but
# taking an `IrNodePath`.
VisitorCallback = (
    Callable[[IrNodePath[NodeT]], None]
    | Callable[[IrNodePath[NodeT], StateT], None]
)
NodeHook = VisitorCallback[NodeT, StateT] | NodeVisitor[NodeT, StateT]


def traverse(
    parent: JsirNode,
    visitor: Options[StateT],
    state: StateT | None = None,
    parent_path: IrNodePath[JsirNode] | None = None,
    visit_self: bool = False,
) -> None:
  """Walks the descendants of `parent` with `@babel/traverse` visitor semantics.

  The JSIR/JSHIR counterpart of the Python AST's `ast_traverse.traverse()`,
  which documents the visit order: `parent` itself is not visited, only its
  descendants, unless `visit_self` is set.

  Args:
    parent: The op whose descendants are visited, e.g. a `JsirFileOp`.
    visitor: `Options` dataclass defining visitor callbacks.
    state: Optional custom state object passed to every visitor callback that
      accepts a second `state` argument (`None` if not given).
    parent_path: The `IrNodePath` of `parent`, if the caller has one. Paths to
      the descendants of `parent` use it as their ancestor. If omitted, `parent`
      is treated as the root of the tree.
    visit_self: Whether to visit `parent_path` itself before its descendants.
      Requires `parent_path`.

  Raises:
    ValueError: If `visit_self` is set without `parent_path`, or `parent_path`
      does not wrap `parent`.
  """
  if visit_self and parent_path is None:
    raise ValueError(
        'visit_self can only be used when providing an IrNodePath.'
    )
  if parent_path is not None and not _is_same_node(parent_path.node, parent):
    raise ValueError('parent_path must be the IrNodePath of parent.')
  root_path = parent_path if parent_path is not None else IrNodePath(parent)
  # The outermost traversal owns the graveyard of the ops that mutations
  # remove, and erases them once no path can be visited anymore. Nested
  # traversals (e.g. `IrNodePath.traverse()`) share it. If `parent_path` (or an
  # ancestor) already holds the graveyard of mutations outside a traversal (see
  # `IrNodePath._mutation_graveyard`), the traversal uses it too, and the ops
  # stay until that graveyard is flushed, when its root path is collected.
  owns_graveyard = root_path._find_graveyard() is None
  if owns_graveyard:
    root_path._graveyard = _jsir_mutation.Graveyard()
  try:
    traverse_shared.run_traversal(
        root_path, visitor, state=state, visit_self=visit_self
    )
  finally:
    if owns_graveyard:
      graveyard = root_path._graveyard
      # Cleared, so that later mutations outside a traversal create their own.
      root_path._graveyard = None
      assert graveyard is not None
      graveyard.flush()
