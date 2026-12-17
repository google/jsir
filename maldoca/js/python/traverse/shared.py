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

"""Node-agnostic core of the Python adaptation of @babel/traverse.

The traversal engine (`run_traversal`), visitor normalization and the root of
the node path hierarchy (`AbstractNodePath`) only read nodes through the
`TraversableNode` protocol and three `AbstractNodePath` hooks:

  - `child_field(key)`: the child or children held by a field of the node.
  - `node_key()`: a hashable identity of the node.
  - `child_path(node, key)`: a new path to a child of the node.

Each tree representation implements these hooks in its own node path:
`ast.AstNodePath` for the Python AST, which adds the mutation methods, and
`ir.IrNodePath` for JSIR/JSHIR ops, both in this package.

This module also holds the schema-independent types that the generated
`ast_generated.py` and `ir_generated.py` in this package build on
(`TraversableNode`, `NodeVisitor` and the type variables), the same way
`js/python/ast/ast_generated.py` builds on `js/python/ast/ast_base.py`.
"""

# CamelCase method/property names (`parentPath`, `findParent`) intentionally
# mirror Babel's `@babel/traverse` API.
# pylint: disable=invalid-name

from __future__ import annotations

import abc
from collections.abc import Callable, Hashable, Sequence
import dataclasses
import enum
import inspect
import typing
from typing import ClassVar, Generic, Protocol, Self, TypeGuard, TypeVar

from maldoca.js.python.ast import ast_generated as ast

NodeType = ast.NodeType


class TraversableNode(Protocol):
  """A node that the traversal can visit.

  Implemented by the Python AST nodes (`ast_base.AstNodeBase`) and by the
  JSIR/JSHIR op and attribute classes that mirror AST nodes (`JsirNode`, via
  `JsirNodeOpInterface` and `JsirNodeAttrInterface` respectively).
  """

  # pylint: disable=invalid-name
  NODE_TYPE: ClassVar[str]
  ALIASES: ClassVar[frozenset[str]]
  VISITOR_KEYS: ClassVar[tuple[str, ...]]
  # pylint: enable=invalid-name

  def get_field(self, key: str) -> object:
    """Returns the value of the field named `key`."""
    ...


# The node type a hook or path is parameterized by.
NodeT = TypeVar('NodeT', bound=TraversableNode)
# Covariant counterpart of `NodeT`, so a path to a `SubNode` is a subtype of a
# path to a `Node`.
NodeT_co = TypeVar('NodeT_co', bound=TraversableNode, covariant=True)
# A method-scoped node type, used by `is_type()` and the mutation methods so a
# path can be narrowed to, or replaced with, a node type other than its current
# `NodeT_co`.
OtherNodeT = TypeVar('OtherNodeT', bound=TraversableNode)
# The user-defined traversal state forwarded to 2-argument visitor callbacks.
# As in `@babel/traverse`, it is opaque to the traversal engine.
StateT = TypeVar('StateT')

# The value of a node field that the traversal descends into: a child node, a
# list of child nodes (with `None` holes, e.g. in `[a, , b]`), or `None` if the
# field is unset.
ChildField = TraversableNode | Sequence[TraversableNode | None] | None


# The node type of the list that `find_in_list` searches.
_ItemT = TypeVar('_ItemT')


def find_in_list(
    items: Sequence[_ItemT | None],
    node: _ItemT,
    same: Callable[[_ItemT, _ItemT], bool],
) -> int | None:
  """Returns the index of `node` in `items`, or `None` if it is not there.

  Used by the `_resync()` of the node paths to re-locate a node in the list
  that holds it.

  Args:
    items: The list, with `None` holes.
    node: The node to find.
    same: Whether two nodes are the same node, e.g. `operator.is_`.
  """
  for i, item in enumerate(items):
    if item is not None and same(item, node):
      return i
  return None


def _takes_state(fn: Callable[..., None]) -> bool | None:
  """Returns whether `fn` accepts a second positional (`state`) argument.

  Args:
    fn: The visitor callback to inspect.

  Returns:
    Whether `fn` accepts `state`, or `None` if its signature cannot be
    inspected.
  """
  try:
    params = inspect.signature(fn).parameters.values()
  except (TypeError, ValueError):
    return None
  positional = 0
  for param in params:
    if param.kind is inspect.Parameter.VAR_POSITIONAL:
      return True
    if param.kind in (
        inspect.Parameter.POSITIONAL_ONLY,
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
    ):
      positional += 1
  return positional >= 2


def _adapt_callback(
    fn: VisitorCallback[NodeT, StateT],
) -> _StateCallback[StateT]:
  """Adapts a visitor callback to always be called as `(path, state)`.

  Args:
    fn: The visitor callback, taking `(path)` or `(path, state)`.

  Returns:
    A callback taking `(path, state)`.
  """
  takes_state = _takes_state(fn)
  if takes_state:
    return typing.cast(_StateCallback[StateT], fn)
  one_arg = typing.cast(Callable[[AbstractNodePath[NodeT]], None], fn)
  if takes_state is None:
    two_arg = typing.cast(_StateCallback[StateT], fn)
    return lambda path, state: (
        one_arg(path) if state is None else two_arg(path, state)
    )
  return lambda path, state: one_arg(path)


@dataclasses.dataclass(eq=False)
class TraversalContext:
  """Visit queue for the children of one node, like Babel's `TraversalContext`.

  `traverse()` visits the children of a node from a queue of paths, and the
  visitor callbacks may mutate the AST while that queue is being visited. The
  context is how a node path reaches the queue it is being visited from, so
  that its mutation methods can schedule the nodes they add for a visit.

    - `insert_before()`, `insert_after()` and `replace_with_multiple()` append
      the paths of the new nodes to `queue`, so they are visited after the
      siblings already queued.
    - `replace_with()` pushes the replaced path onto `priority_queue`, so the
      replacement node is visited before the traversal moves on to the next
      sibling. The `priority_queue` is essentially used as a means to skip the
      rest of the current queue.
    - Once the queue is drained (`queue` is `None`), mutations queue nothing,
      e.g. from an `exit` callback of the parent or after `traverse()`
      returns.

  The context also tells `traverse()` whether a path is entering a new queue,
  in which case its `skip()` / `stop()` flags from an earlier traversal are
  reset, or is being re-queued in the same one, in which case they are kept.

  Attributes:
    queue: The paths being visited, or `None` once the queue has been drained.
      Paths inserted next to a queued path are appended to it.
    priority_queue: Paths to visit right after the current path, e.g. a path
      whose node was replaced by `replace_with()`.
  """

  queue: list[AbstractNodePath[TraversableNode]] | None = None
  priority_queue: list[AbstractNodePath[TraversableNode]] = dataclasses.field(
      default_factory=list
  )

  def maybe_queue(
      self, path: AbstractNodePath[TraversableNode], not_priority: bool = False
  ) -> None:
    """Queues `path` for a visit if this context is still being visited."""
    if self.queue is None:
      return
    if not_priority:
      self.queue.append(path)
    else:
      self.priority_queue.append(path)


class AbstractNodePath(Generic[NodeT_co], abc.ABC):
  """Root of the node path hierarchy: node checks, navigation and control.

  Holds everything that does not depend on the tree representation or the
  schema. Each tree representation implements the abstract hooks (see the
  module docstring) in a subclass of a generated base, which adds one
  `is_<node_type>()` type guard per node type, each delegating to `is_type()`:

    AbstractNodePath[NodeT_co]
      |  @abstract child_field()
      |  @abstract node_key()
      |  @abstract child_path()
      |
      |- AstNodePathTypeGuards[NodeT_co]            [generated] is_<node_type>()
      |    |- ast_traverse.AstNodePath[NodeT_co]  implements the hooks
      |
      |- IrNodePathTypeGuards[NodeT_co]             [generated] is_<node_type>()
           |- ir_traverse.IrNodePath[NodeT_co]    implements the hooks
                                                  (js/python/ir)

  All public snake_case methods and properties also provide camelCase aliases
  (e.g. `parentPath`, `listKey`, `inList`, `findParent`) for direct
  compatibility with `@babel/traverse`.

  Attributes:
    node: The current node wrapped by this path.
    parent_path: The path of the parent node, or `None` if this is the root of
      the traversal.
    key: Records the location of `node` on `parent`. When `node` is stored
      directly on a single-child field (e.g. `BinaryExpression.left`), `key` is
      the `str` field name (`'left'`). When `node` is an element of a list field
      (e.g. `Program.body[0]`), `key` is a `(list_key, index)` tuple (`('body',
      0)`); Babel splits that pair into `listKey` and `key`. `None` for the root
      path. Field names are the snake_case Python attribute names
      (`'super_class'`), not Babel's camelCase JSON keys (`'superClass'`).
    should_skip: Whether child and post-order (`exit`) traversal should be
      skipped for this path (alias: `shouldSkip`).
    should_stop: Whether the entire traversal should halt immediately (alias:
      `shouldStop`).
    removed: Whether this node has been removed from the tree during traversal.
    context: The visit queue this path was queued in by `traverse()` (or, for a
      path returned by `get()`, the queue of the path it was called on), or
      `None` if the path was created outside a traversal.
  """

  node: NodeT_co
  parent_path: Self | None
  key: str | tuple[str, int] | None
  should_skip: bool
  should_stop: bool
  removed: bool
  context: TraversalContext | None

  def __init__(
      self,
      node: NodeT_co,
      parent_path: Self | None = None,
      key: str | tuple[str, int] | None = None,
  ) -> None:
    self.node = node
    self.parent_path = parent_path
    self.key = key

    self.should_skip = False
    self.should_stop = False
    self.removed = False
    self.context = None

  # --- Node checks ---

  @typing.overload
  def is_type(
      self, type_or_alias: type[OtherNodeT], **expected_props: object
  ) -> TypeGuard[AbstractNodePath[OtherNodeT]]:
    ...

  @typing.overload
  def is_type(self, type_or_alias: str, **expected_props: object) -> bool:
    ...

  def is_type(
      self,
      type_or_alias: str | type[TraversableNode],
      **expected_props: object,
  ) -> bool:
    """Checks if `self.node` matches `type_or_alias` and optional field values.

    Mirrors `@babel/types`' `is(type, node, opts)`: the node must match the type
    and every entry of `expected_props` must equal the corresponding field
    (compared shallowly, like Babel's `shallowEqual`).

    Args:
      type_or_alias: A node class (e.g. `ast.Identifier`), or an ESTree type or
        alias name (e.g. `'Identifier'`, `'Expression'`).
      **expected_props: Field names mapped to the values they must equal (e.g.
        `name='a'`).

    Returns:
      Whether the node matches.
    """
    if isinstance(type_or_alias, type):
      if not isinstance(self.node, type_or_alias):
        return False
    elif (
        type_or_alias != self.node.NODE_TYPE
        and type_or_alias not in self.node.ALIASES
    ):
      return False
    return all(
        self.node.get_field(prop) == expected_val
        for prop, expected_val in expected_props.items()
    )

  # --- Hooks implemented by each tree representation ---

  @abc.abstractmethod
  def child_field(self, key: str) -> ChildField:
    """Returns the child (or children) held by field `key` of `self.node`.

    Args:
      key: A field name. Visitor keys and the `key_path` segments of `get()` are
        passed through as given.
    """

  @abc.abstractmethod
  def node_key(self) -> Hashable:
    """Returns a hashable identity of `self.node`.

    The traversal compares nodes by this key rather than with `is`, since some
    representations (e.g. MLIR ops) may wrap the same node in different Python
    objects.
    """

  @abc.abstractmethod
  def child_path(
      self, node: TraversableNode, key: str | tuple[str, int]
  ) -> Self:
    """Returns a new path to `node`, a child of `self.node` at `key`."""

  def _same_node(self, a: TraversableNode, b: TraversableNode) -> bool:
    """Returns whether `a` and `b` are the same node.

    Defaults to identity. Representations that may wrap the same node in
    different Python objects (e.g. MLIR ops) override it.

    Args:
      a: A node.
      b: A node.
    """
    return a is b

  def _resync(self) -> bool:
    """Re-locates `node` in its container, like Babel's `resync()`.

    Like Babel, only the parent is checked: `node` is in place if the parent
    node still holds it in the field that `key` names, even if the parent
    itself was removed from the tree. Updates the index in `key` if the list
    holding `node` has changed.

    Returns:
      Whether `node` is still held by `parent` at the (updated) `key`. Always
      `True` for a path with no `parent` or `key`.
    """
    if self.parent_path is None or self.key is None:
      return True
    if not isinstance(self.key, tuple):
      # In a single-node field: check that it still holds the node.
      child = self.parent_path.child_field(self.key)
      return (
          child is not None
          and not isinstance(child, list)
          and self._same_node(child, self.node)
      )
    # In a list: check the old index first, then find the node's new index.
    list_key, idx = self.key
    container = self.parent_path.child_field(list_key)
    if not isinstance(container, list):
      return False
    if 0 <= idx < len(container):
      item = container[idx]
      if item is not None and self._same_node(item, self.node):
        return True
    found = find_in_list(container, self.node, self._same_node)
    if found is None:
      return False
    self.key = (list_key, found)
    return True

  # --- Mutation bookkeeping, shared by the mutation methods ---

  def _prepare_mutation(self, method_name: str) -> None:
    """Checks that `self` can be mutated and resyncs `key`."""
    if self.removed:
      raise ValueError(
          f'{method_name} cannot be called on a removed {type(self).__name__}.'
      )
    if not self._resync():
      raise ValueError(
          f'{method_name}: the node is no longer held by its parent.'
      )

  def _queue_context(self) -> TraversalContext | None:
    """Returns the nearest visit queue of `self` or an ancestor.

    Mirrors Babel's `_getQueueContexts()`.
    """
    curr: Self | None = self
    while curr is not None:
      if curr.context is not None:
        return curr.context
      curr = curr.parent_path
    return None

  def _insert_sibling_paths(
      self, list_key: str, nodes: Sequence[TraversableNode], start: int
  ) -> list[Self]:
    """Returns and queues paths for `nodes`, newly inserted at `start` onward.

    Like Babel's `_containerInsert()`, the new paths are appended to the
    current visit queue, so the traversal visits them after the siblings that
    were already queued.

    Args:
      list_key: The list field on `parent` that now holds `nodes`.
      nodes: The inserted nodes.
      start: The index of the first of `nodes` in the list.

    Returns:
      One path per node in `nodes`.
    """
    assert self.parent_path is not None
    context = self._queue_context()
    paths: list[Self] = []
    for i, node in enumerate(nodes):
      path = self.parent_path.child_path(node, (list_key, start + i))
      path.context = context
      if context is not None:
        context.maybe_queue(path, not_priority=True)
      paths.append(path)
    return paths

  def _requeue(self) -> None:
    """Queues `self` to be visited again right after the current path."""
    if not self.removed and self.context is not None:
      self.context.maybe_queue(self)

  # --- Location ---

  @property
  def parent(self) -> TraversableNode | None:
    """The parent node, or `None` if this path is the root."""
    return self.parent_path.node if self.parent_path else None

  @property
  def parentPath(self) -> Self | None:
    """Babel camelCase alias for `parent_path`."""
    return self.parent_path

  @property
  def list_key(self) -> str | None:
    """Public `@babel/traverse` property (alias: `listKey`).

    When `node` is an element of a list field on `parent`, `list_key` is the
    `str` name of that list attribute (e.g. `'body'`, `'arguments'`). When
    `node` is a single-child field or the root node, `list_key` is `None`.
    """
    return self.key[0] if self.in_list else None

  # Babel camelCase alias for `list_key`.
  listKey = list_key

  @property
  def in_list(self) -> bool:
    """Whether this node resides inside a list container on `parent` (alias: `inList`)."""
    return isinstance(self.key, tuple)

  # Babel camelCase alias for `in_list`.
  inList = in_list

  @property
  def parent_key(self) -> str | None:
    """The name of the field on `parent` that holds `node` (alias: `parentKey`).

    Mirrors `@babel/traverse`'s `parentKey` getter (`listKey || key`): the list
    field name (e.g. `'body'`) when `node` is a list element, otherwise the
    single-child field name (e.g. `'left'`). `None` for the root path.
    """
    return self.list_key or self.key

  # Babel camelCase alias for `parent_key`.
  parentKey = parent_key

  @property
  def container(self) -> ChildField | TraversableNode:
    """Returns the immediate container holding `self.node`.

    When `self.node` is inside a list field (`in_list` is `True`), returns that
    list on `parent`. When `self.node` is stored directly on a scalar field
    (`key` is a `str`), returns `parent`. Returns `None` for the root path.
    """
    if self.parent_path is None:
      return None
    if isinstance(self.key, tuple):
      return self.parent_path.child_field(self.key[0])
    return self.parent_path.node

  @property
  def type(self) -> NodeType:
    """The `NodeType` enum of the wrapped node (e.g. `NodeType.IDENTIFIER`)."""
    return NodeType(self.node.NODE_TYPE)

  # --- Navigation & Inspection ---

  def get(self, key_path: str) -> Self | list[Self] | None:
    """Returns child path(s) for a dot-separated property path.

    As in `@babel/traverse`, the returned paths share `self.context`, so a
    mutation on them during a traversal (e.g. `replace_with()`) queues nodes
    in the same visit queue as `self`.

    Args:
      key_path: Dot-separated property path (e.g. `'body.0'` or `'left'`).
    """

    def child_path(
        node: TraversableNode,
        parent_path: Self,
        key: str | tuple[str, int],
    ) -> Self:
      path = parent_path.child_path(node, key)
      path.context = self.context
      return path

    curr = self
    # A list field awaiting an index segment: its name and its raw value. The
    # raw value (holes included) is indexed so that `None` holes, e.g. in
    # `[a, , b]`, do not shift the positions of the elements after them.
    pending_list: tuple[str, Sequence[TraversableNode | None]] | None = None
    for part in key_path.split('.'):
      if pending_list is not None:
        # Indexing into the list field resolved by the preceding path segment
        # (e.g. the `'0'` in `'body.0'`).
        list_key, items = pending_list
        pending_list = None
        if not part.isdigit():
          return None
        try:
          idx = int(part)
        except ValueError:
          return None
        if idx < 0 or idx >= len(items):
          return None
        item = items[idx]
        if item is None:
          return None
        curr = child_path(item, curr, (list_key, idx))
      else:
        # Resolving a named field on `curr.node`.
        val = curr.child_field(part)
        if val is None:
          return None
        if isinstance(val, list):
          pending_list = (part, val)
        else:
          curr = child_path(val, curr, part)
    if pending_list is not None:
      # The path ends at a list field: return a path per non-hole element.
      list_key, items = pending_list
      return [
          child_path(item, curr, (list_key, i))
          for i, item in enumerate(items)
          if item is not None
      ]
    return curr

  def find(self, predicate: Callable[[Self], bool]) -> Self | None:
    """Walks upward starting from `self` (inclusive) until `predicate(path)` is truthy."""
    curr: Self | None = self
    while curr is not None:
      if predicate(curr):
        return curr
      curr = curr.parent_path
    return None

  def find_parent(self, predicate: Callable[[Self], bool]) -> Self | None:
    """Walks upward through strict ancestors until `predicate(parent)` is truthy (alias: `findParent`)."""
    return self.parent_path.find(predicate) if self.parent_path else None

  # Babel camelCase alias for `find_parent`.
  findParent = find_parent

  def is_ancestor(self, other: Self) -> bool:
    """Returns True if `self` is a strict ancestor of `other` (alias: `isAncestor`)."""
    return other.is_descendant_of(self)

  # Babel camelCase alias for `is_ancestor`.
  isAncestor = is_ancestor

  def is_descendant_of(self, other: Self) -> bool:
    """Returns True if `self` is a strict descendant of `other` (alias: `isDescendantOf`)."""
    other_key = other.node_key()
    return (
        self.find_parent(lambda p: p is other or p.node_key() == other_key)
        is not None
    )

  # Babel camelCase alias for `is_descendant_of`.
  isDescendantOf = is_descendant_of

  # --- Traversal Control ---

  @property
  def shouldSkip(self) -> bool:
    """Babel camelCase alias for `should_skip`."""
    return self.should_skip

  @property
  def shouldStop(self) -> bool:
    """Babel camelCase alias for `should_stop`."""
    return self.should_stop

  def skip(self) -> None:
    """Skips traversing children of the current node."""
    self.should_skip = True

  def stop(self) -> None:
    """Halts the entire traversal immediately."""
    self.should_stop = True


# A visitor callback adapted by `_adapt_callback` to always take
# `(path, state)`; `state` is `None` if the traversal was given none.
# In @babel/traverse (`lib/path/context.js` and `index.d.ts`), visitor callbacks
# return `None` (`void`) and control traversal via `path.skip()` and
# `path.stop()`. The generated `Options` of each tree representation narrow the
# path to their own node path class.
VisitorCallback = (
    Callable[[AbstractNodePath[NodeT]], None]
    | Callable[[AbstractNodePath[NodeT], StateT], None]
)


@dataclasses.dataclass(kw_only=True)
class NodeVisitor(Generic[NodeT, StateT]):
  """Enter and exit visitor callbacks for a node type.

  `enter` runs before the node's children are visited, and `exit` after.
  `Options` subclasses this with one hook per node type or alias, and its own
  `enter` / `exit` become global hooks. For each node, `traverse()` runs:

  1. The global `enter`, then the `enter` of the node's own type, then of each
     matching alias (e.g. `Expression`).
  2. The node's children.
  3. The `exit` of the node's own type, then of each matching alias, then the
     global `exit`.

  Alias hooks run in the order their fields were defined: keyword arguments in
  the order they were passed, then fields first set after construction, in
  assignment order. Reassigning a field keeps its position.
  """

  enter: VisitorCallback[NodeT, StateT] | None = None
  exit: VisitorCallback[NodeT, StateT] | None = None

  def __new__(
      cls, **kwargs: NodeHook[TraversableNode, StateT] | None
  ) -> NodeVisitor[NodeT, StateT]:
    instance = super().__new__(cls)
    # Preserve the caller's keyword-argument definition order (PEP 468) so
    # `traverse()` executes hooks in the order they were defined, matching
    # `@babel/traverse`.
    super().__setattr__(instance, '_field_order', list(kwargs.keys()))
    return instance

  def __setattr__(
      self, name: str, value: NodeHook[TraversableNode, StateT] | None
  ) -> None:
    super().__setattr__(name, value)
    if (
        not name.startswith('_')
        and value is not None
        and name not in self._field_order
    ):
      self._field_order.append(name)


# A hook registered for a node type on `Options`: either a bare callback (run on
# `enter`) or a `NodeVisitor` with separate `enter` / `exit` callbacks.
NodeHook = VisitorCallback[NodeT, StateT] | NodeVisitor[NodeT, StateT]

_StateCallback = Callable[
    [AbstractNodePath[TraversableNode], StateT | None], None
]


# =====================================================================
# Visitor Normalization
# =====================================================================


class VisitPhase(enum.Enum):
  """Traversal phase for a visitor hook."""

  ENTER = 'enter'
  EXIT = 'exit'


@dataclasses.dataclass
class NormalizedVisitor(Generic[StateT]):
  """Pre-computed visitor callback tables for traversal dispatch.

  Each callback is stored adapted to take `(path, state)` (see
  `_adapt_callback`), so the tables do not hold the registered callables
  themselves.

  Attributes:
    enter_hooks: Mapping from node type or alias name (e.g.
      `NodeType.IDENTIFIER`, `NodeType.EXPRESSION`) to the list of pre-order
      (`enter`) callbacks registered for that key, in registration order.
    exit_hooks: Mapping from node type or alias name to the list of post-order
      (`exit`) callbacks registered for that key, in registration order.
    global_enter: Pre-order callbacks invoked on every visited node before any
      node-type-specific or alias `enter` hooks.
    global_exit: Post-order callbacks invoked on every visited node after all
      node-type-specific and alias `exit` hooks.
  """

  # The node type is erased to `Any`: each table mixes callbacks for different
  # node types, which no single type variable can describe.
  enter_hooks: dict[NodeType, list[_StateCallback[StateT]]] = dataclasses.field(
      default_factory=dict
  )
  exit_hooks: dict[NodeType, list[_StateCallback[StateT]]] = dataclasses.field(
      default_factory=dict
  )
  global_enter: list[_StateCallback[StateT]] = dataclasses.field(
      default_factory=list
  )
  global_exit: list[_StateCallback[StateT]] = dataclasses.field(
      default_factory=list
  )

  def add_global_hook(
      self,
      phase: VisitPhase,
      fn: VisitorCallback[TraversableNode, StateT] | None,
  ) -> None:
    """Registers a callback that runs on every visited node in `phase`."""
    if fn is None:
      return
    target = (
        self.global_enter if phase is VisitPhase.ENTER else self.global_exit
    )
    target.append(_adapt_callback(fn))

  def add_hook(
      self,
      node_type: NodeType,
      phase: VisitPhase,
      fn: VisitorCallback[NodeT, StateT],
  ) -> None:
    """Registers a visitor callback for a node type or alias in `phase`."""
    target_map = (
        self.enter_hooks if phase is VisitPhase.ENTER else self.exit_hooks
    )
    target_map.setdefault(node_type, []).append(_adapt_callback(fn))

  def add_node_hook(
      self, node_type: NodeType, val: NodeHook[NodeT, StateT] | None
  ) -> None:
    """Normalizes a node-type hook (`VisitorCallback` or `NodeVisitor`) and registers it."""
    if val is None:
      return
    if isinstance(val, NodeVisitor):
      if val.enter is not None:
        self.add_hook(node_type, VisitPhase.ENTER, val.enter)
      if val.exit is not None:
        self.add_hook(node_type, VisitPhase.EXIT, val.exit)
    elif callable(val):
      self.add_hook(node_type, VisitPhase.ENTER, val)


# `Options` inherits its global hooks from `NodeVisitor`, whose `enter` / `exit`
# field names match the `VisitPhase` values.
_GLOBAL_HOOK_PHASES = {phase.value: phase for phase in VisitPhase}


def normalize_visitor(
    visitor: NodeVisitor[TraversableNode, StateT],
) -> NormalizedVisitor[StateT]:
  """Normalizes an `Options` dataclass into pre-computed dispatch tables.

  Preserves the exact order in which hooks were defined by the caller on
  `Options` so alias hooks run in definition order, matching
  `@babel/traverse`'s `visitors.explode()`.

  Args:
    visitor: An `Options` instance defining traversal callbacks. Every field
      other than `enter` / `exit` is named after a `NodeType` value.

  Returns:
    A `NormalizedVisitor` with pre-populated `global_enter`, `global_exit`,
    `enter_hooks`, and `exit_hooks` dispatch tables.
  """
  norm: NormalizedVisitor[StateT] = NormalizedVisitor()
  for field_name in getattr(visitor, '_field_order', ()):
    val = getattr(visitor, field_name)
    phase = _GLOBAL_HOOK_PHASES.get(field_name)
    if phase is not None:
      norm.add_global_hook(phase, val)
    else:
      # Every other `Options` field is named after a `NodeType` value.
      norm.add_node_hook(NodeType(field_name), val)
  return norm


# =====================================================================
# Core Traversal Engine
# =====================================================================


class _CallbackStatus(enum.Enum):
  """Result of running a sequence of visitor callbacks on a node path."""

  CONTINUE = 'continue'
  ABORT = 'abort'


def run_traversal(
    root_path: AbstractNodePath[NodeT],
    visitor: NodeVisitor[NodeT, StateT],
    state: StateT | None = None,
    visit_self: bool = False,
) -> None:
  """Walks the descendants of `root_path` with `@babel/traverse` semantics.

  The engine behind each representation's `traverse()`; see
  `ast_traverse.traverse()` for the visit order and queueing semantics.

  Args:
    root_path: The path whose descendants are visited.
    visitor: `Options` dataclass defining visitor callbacks.
    state: Optional custom state object passed to every visitor callback that
      accepts a second `state` argument (`None` if not given).
    visit_self: Whether to visit `root_path` itself before its descendants.
  """
  norm = normalize_visitor(visitor)

  stopped = False

  def _matching_callbacks(
      path: AbstractNodePath[NodeT],
      hook_map: dict[NodeType, list[_StateCallback[StateT]]],
  ) -> list[_StateCallback[StateT]]:
    callbacks: list[_StateCallback[StateT]] = []
    # In @babel/traverse (`lib/visitors.js:explode()` lines 92-115), concrete
    # keys defined on `visitor` (e.g. `visitor.ArrowFunctionExpression`) already
    # exist on the `visitor` object before the alias-expansion loop iterates
    # over `Object.keys(visitor)`. When the loop expands each alias in
    # `FLIPPED_ALIAS_KEYS[nodeType]`, `mergePair(existing, fns)` appends the
    # alias's callbacks AFTER `existing`. Consequently:
    # 1. Exact concrete node type matches always run first, even if an alias was
    #    written earlier on `visitor`.
    if path.type in hook_map:
      callbacks.extend(hook_map[path.type])
    # 2. Alias / supertype matches run in the exact order those aliases were
    #    defined on `visitor` (`hook_map` preserves insertion order).
    node_aliases = path.node.ALIASES
    if node_aliases:
      for key, fns in hook_map.items():
        if key != path.type and key in node_aliases:
          callbacks.extend(fns)
    return callbacks

  def _run_callbacks(
      path: AbstractNodePath[NodeT],
      callbacks: Sequence[_StateCallback[StateT]],
  ) -> _CallbackStatus:
    """Runs `callbacks` in order, returning `ABORT` if traversal of `path` must stop."""
    nonlocal stopped
    for fn in callbacks:
      # `node` keeps the visited node alive, so that a node key derived from
      # its `id()` cannot be reused by a replacement node.
      node = path.node  # pylint: disable=unused-variable
      node_key = path.node_key()
      fn(path, state)
      if path.should_stop:
        stopped = True
        return _CallbackStatus.ABORT
      # Like Babel's `_call()`, a replaced node is not visited further here;
      # `replace_with()` queues the path to be visited again instead.
      if path.node_key() != node_key or path.removed or path.should_skip:
        return _CallbackStatus.ABORT
    return _CallbackStatus.CONTINUE

  def _visit_path(path: AbstractNodePath[NodeT]) -> None:
    if stopped or path.removed or path.should_skip:
      return

    # --- Pre-order (enter) ---
    enter_callbacks = (
        *norm.global_enter,
        *_matching_callbacks(path, norm.enter_hooks),
    )
    if _run_callbacks(path, enter_callbacks) is _CallbackStatus.ABORT:
      return

    # --- Child Traversal ---
    _visit_children(path)
    if stopped:
      return

    # --- Post-order (exit) ---
    if not path.removed and not path.should_skip:
      exit_callbacks = (
          *_matching_callbacks(path, norm.exit_hooks),
          *norm.global_exit,
      )
      _run_callbacks(path, exit_callbacks)

  def _visit_queue(
      context: TraversalContext, queue: list[AbstractNodePath[NodeT]]
  ) -> None:
    """Visits `queue`, including paths queued during the visit (`visitQueue`)."""
    context.queue = queue
    context.priority_queue = []
    # Keyed by `node_key()`; the values keep the nodes alive so that keys
    # derived from their `id()` are not reused.
    visited: dict[Hashable, TraversableNode] = {}
    idx = 0
    # `queue` may grow while it is visited, so its length is re-read each time.
    while idx < len(queue) and not stopped:
      path = queue[idx]
      idx += 1
      if path.context is not context:
        # Like Babel's `pushContext()`, a path entering a new context starts
        # with fresh flags, so `skip()` / `stop()` from an earlier traversal of
        # a caller-owned path (e.g. with `visit_self`) do not carry over.
        # Re-queued paths stay in the same context and keep their flags.
        path.should_skip = False
        path.should_stop = False
        path.context = context
      if path.removed or not path._resync():  # pylint: disable=protected-access
        continue
      node_key = path.node_key()
      if node_key in visited:
        continue
      visited[node_key] = path.node
      _visit_path(path)
      if context.priority_queue and not stopped:
        _visit_queue(context, context.priority_queue)
        context.priority_queue = []
        context.queue = queue
    context.queue = None

  def _visit_children(path: AbstractNodePath[NodeT]) -> None:
    # One context for all the fields of `path.node`, like `traverseNode()`.
    context = TraversalContext()
    for key in path.node.VISITOR_KEYS:
      if stopped:
        return
      val = path.child_field(key)
      if val is None:
        continue
      if isinstance(val, list):
        queue = [
            path.child_path(item, (key, i))
            for i, item in enumerate(val)
            if item is not None
        ]
      else:
        queue = [path.child_path(val, key)]
      if queue:
        _visit_queue(context, queue)

  if visit_self:
    # Like Babel's `traverseNode()` with `visitSelf`: a one-element queue.
    _visit_queue(TraversalContext(), [root_path])
  else:
    _visit_children(root_path)
