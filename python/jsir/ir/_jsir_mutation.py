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

"""Building blocks for mutating JSIR/JSHIR trees.

An AST field of an op is held by an operand, a variadic operand group, a region
or an attribute; `FieldStorage` subclasses describe each kind. astgen passes one
per field to the `register_jsir_operation` or `register_jsir_attr` decorator of
every generated op and attribute class that mirrors an AST node, which derives
the class's `VISITOR_KEYS` and `FIELD_STORAGE` from them.

New nodes are built by zero-argument callbacks (`BuildFn`) rather than passed
in, so that the mutation decides where their ops go:

    replace_child(binary_op, 'left', None,
                  lambda: jsir.JsirNumericLiteralOp(1.0), graveyard)

`stage()` runs a callback with the insertion point set to a detached staging
block and validates what it built; only then are the staged ops spliced into
the tree. If the callback raises or builds the wrong kind of node, the tree is
left untouched.

A callback can reuse the descendants of the node being replaced: each existing
op that the new nodes reference (as an operand, as a returned node or as region
contents) is moved into place with its subtree (see `_adopt`). Other existing
nodes must be copied with `clone()`:

    replace_child(statement, 'expression', None, binary_op,
                  lambda: jsir.JsirBinaryExpressionOp(
                      '+', binary_op.typed_right, binary_op.typed_left),
                  graveyard)

The generated op classes take one keyword argument per region, a callback that
builds the region's contents (see `fill_stmt_region` and the other `fill_*`
functions), e.g. `jshir.JshirBlockStatementOp(body=lambda: [statement])`.

Removed and replaced subtrees are detached into a `Graveyard` and erased only
when it is flushed: the MLIR Python bindings invalidate only the one Python
object that `erase()` is called on, so erasing an op that other Python objects
(e.g. `IrNodePath`s) still refer to would leave them dangling. Until then, like
removed Babel nodes, they stay intact and readable. Babel has no equivalent of
the flush: removed JS nodes are garbage-collected objects.

A JSIR "node" is an op plus the ops that define its operands, which precede it
in the same block (see `subtree_ops`).
"""

from __future__ import annotations

import abc
from collections.abc import Callable, Collection, Sequence
import contextvars
import dataclasses
import enum
import functools
import inspect
from typing import ClassVar, Protocol, TypeVar

from jsir.mlir import ir

from . import _jsir_ext
from . import _jsir_ops_gen
from ._jsir_ops_ext_base import JsirNode
from ._jsir_ops_ext_base import JsirNodeAttrInterface
from ._jsir_ops_ext_base import JsirNodeOpInterface


class _HasNode(Protocol):
  """Anything with a `node`, e.g. an `IrNodePath`."""

  @property
  def node(self) -> JsirNode:
    ...


# What a build callback may return: an op that mirrors an AST node (or the
# value it defines), an attribute that mirrors an AST node for fields held by
# attributes, or a list of them for insertions and `replace_with_multiple`.
BuildItem = JsirNodeOpInterface | ir.Value | JsirNodeAttrInterface
BuildResult = BuildItem | Sequence[BuildItem]
# What the build callback of a region may return (see `fill_stmt_region`): ops
# or the values they define, but no attributes.
RegionItem = JsirNodeOpInterface | ir.Value

_BuiltT = TypeVar('_BuiltT')
# A build callback that returns a `_BuiltT`, e.g. `BuildFn[JsirProgramOp]` or
# `BuildFn[BuildResult]`. It takes no arguments: the mutation sets the insertion
# point and location before calling it. A bare `BuildFn` returns `Any`.
BuildFn = Callable[[], _BuiltT]
# A built node: an op, or an attribute for fields held by attributes.
BuiltNode = JsirNodeOpInterface | JsirNodeAttrInterface


# =============================================================================
# Operand groups
# =============================================================================


class OperandGroupKind(enum.Enum):
  """The kind of an ODS operand definition."""

  # `AnyType`: exactly one operand.
  SINGLE = 'single'
  # `Optional<AnyType>`: zero or one operand.
  OPTIONAL = 'optional'
  # `Variadic<AnyType>`: any number of operands.
  VARIADIC = 'variadic'


# Short names for the generated `operands=` arguments of
# `register_jsir_operation`.
SINGLE = OperandGroupKind.SINGLE
OPTIONAL = OperandGroupKind.OPTIONAL
VARIADIC = OperandGroupKind.VARIADIC

# The name and kind of each ODS operand definition (operand group) of an op, in
# ODS order, e.g. `(('callee', SINGLE), ('arguments', VARIADIC))` for a
# `JsirCallExpressionOp`.
OperandGroups = tuple[tuple[str, OperandGroupKind], ...]


def _operand_groups(op_cls: type[ir.OpView]) -> OperandGroups:
  """Returns the operand groups of `op_cls`, in ODS order.

  astgen declares them on every generated op class, through the `operands=`
  argument of `register_jsir_operation`, which sets `OPERAND_GROUPS`. Only the
  owners of fields held by operands need them (see `OperandField`,
  `OperandListField` and `SplitField`), and those are generated op classes.
  Other ops (e.g. `JsirNoneOp`, or the region terminators, whose operands
  `ExprsRegionField` sets as a whole) declare none.

  Args:
    op_cls: An op class.
  """
  return getattr(op_cls, 'OPERAND_GROUPS', ())


@dataclasses.dataclass(frozen=True)
class _OperandRange:
  """Where an operand group sits in the operands of an op.

  E.g. in `f(a, b)`, the `arguments` group of the `JsirCallExpressionOp` is
  `_OperandRange(start=1, length=2, segment=None)`: `callee` is operand 0.

  Attributes:
    start: The index in `op.operation.operands` of the group's first operand.
    length: The number of operands in the group: 1 for a single operand, 0 or 1
      for an optional one, any number for a variadic one.
    segment: The index of the group in the op's `operandSegmentSizes`
      attribute, which records the length of each group and must be updated
      when the group's length changes. None if the op has no such attribute
      (only ops with the `AttrSizedOperandSegments` trait have one); the group
      lengths then follow from the number of operands.
  """

  start: int
  length: int
  segment: int | None


def _operand_range(op: ir.OpView, name: str) -> _OperandRange:
  """Returns the operand range of the operand group `name` of `op`.

  Args:
    op: An op.
    name: The name of one of the op's ODS operands, e.g. `'arguments'`.
  """
  groups = _operand_groups(type(op))
  names = [group_name for group_name, _ in groups]
  if name not in names:
    raise TypeError(f'{type(op).__name__} has no operand group {name!r}.')
  index = names.index(name)
  sizes = _jsir_ext.operand_segment_sizes(op.operation)
  if sizes is not None:
    return _OperandRange(sum(sizes[:index]), sizes[index], index)
  # Without `operandSegmentSizes`, ODS allows at most one group that is not a
  # single operand, which holds the operands that the others don't.
  num_singles = sum(kind is SINGLE for _, kind in groups)
  if len(groups) - num_singles > 1:
    raise NotImplementedError(
        f'{type(op).__name__} has several variable-length operand groups but'
        ' no operandSegmentSizes.'
    )
  variable_length = len(op.operation.operands) - num_singles
  start = 0
  for i, (_, kind) in enumerate(groups):
    length = 1 if kind is SINGLE else variable_length
    if i == index:
      return _OperandRange(start, length, None)
    start += length
  raise AssertionError('unreachable')


def _set_operand_group(
    op: ir.OpView, name: str, values: Sequence[ir.Value]
) -> None:
  """Replaces the operands of the operand group `name` of `op` with `values`."""
  operand_range = _operand_range(op, name)
  _jsir_ext.set_operands(
      op.operation,
      operand_range.start,
      operand_range.length,
      list(values),
      operand_range.segment,
  )


def _operand_group(op: ir.OpView, name: str) -> list[ir.Value]:
  """Returns the operands of the operand group `name` of `op`."""
  operand_range = _operand_range(op, name)
  start = operand_range.start
  # Slicing an `OpOperandList` returns another `OpOperandList`, a view of the
  # op's operands; the callers edit the returned list.
  return list(op.operation.operands[start : start + operand_range.length])


# =============================================================================
# Subtrees
# =============================================================================


def _is_descendant_of(op: ir.OpView, ancestor: ir.OpView) -> bool:
  """Returns whether `op` is nested, at any depth, in a region of `ancestor`."""
  parent = op.operation.parent
  while parent is not None:
    if parent == ancestor.operation:
      return True
    parent = parent.parent
  return False


def _external_operands(op: ir.OpView) -> list[ir.Value]:
  """Returns the values that flow into the subtree of `op` from outside it.

  These are the operands of `op` itself, and the operands of the ops nested (at
  any depth) in `op`'s regions that are defined outside `op`, i.e. not by `op`
  or by an op nested in it. Operands defined inside `op` are left out, since
  they move with `op`, and so are block arguments used by nested ops. A value
  is listed once per use.

  E.g. for the `if` statement below, they are `%0` (the operand of the `if`
  itself) and `%1` (used in its `consequent` region but defined before the
  `if`), but not `%2`, which is defined in the region:

      %0 = "jsir.identifier"() <{name = "a"}>
      %1 = "jsir.identifier"() <{name = "x"}>
      "jshir.if_statement"(%0) ({
        %2 = "jsir.identifier"() <{name = "f"}>
        %3 = "jsir.call_expression"(%2, %1)
        "jsir.expression_statement"(%3)
      }, {
      })

  `AstToIr` builds the ops that define a node's operands right before the
  node, so it puts `%1` in the region; this shape arises while a mutation
  moves existing ops into the regions of a new op (see `_adopt`).

  Args:
    op: An op, possibly with regions.
  """
  operands = list(op.operation.operands)

  def callback(nested: ir.Operation) -> ir.WalkResult:
    if nested == op.operation:
      return ir.WalkResult.ADVANCE
    for value in nested.operands:
      owner = value.owner
      if isinstance(owner, ir.OpView) and not _is_descendant_of(owner, op):
        operands.append(value)
    return ir.WalkResult.ADVANCE

  op.operation.walk(callback)
  return operands


def _counts_as_use(
    user: ir.OpView | ir.Operation,
    ignored_users: Collection[ir.OpView],
    block: ir.Block,
) -> bool:
  """Returns whether a use by `user` counts in `subtree_ops`.

  Uses by buried ops never count: they are out of the tree, and drop their uses
  when they are erased (see `Graveyard`).

  Args:
    user: An op that uses a value of the subtree.
    ignored_users: See `subtree_ops`.
    block: The block of the subtree's root.
  """
  if is_buried(user):
    return False
  if user not in ignored_users:
    return True
  op = user.operation
  while op is not None:
    parent = op.parent
    # An op without a parent has no block either.
    if parent is not None and op.block == block:
      return True
    op = parent
  return False


def subtree_ops(
    root: JsirNode,
    ignored_users: Collection[ir.OpView] = (),
) -> list[ir.OpView]:
  """Returns the ops that make up the node `root`, in block order.

  These are `root` and, transitively, the ops that define its operands (and
  the operands of the ops nested in its regions), which must precede it in its
  block. Every value they define, other than `root`'s results, must be used
  exactly once, so that the subtree can be moved or removed as a whole.

  Args:
    root: An op that mirrors an AST node.
    ignored_users: Ops whose uses are not counted, e.g. those of a node being
      replaced, which still use the descendants moved out of it. Their uses
      still count if they are in `root`'s block (or nested in an op there),
      where they would be part of the subtree.

  Raises:
    NotImplementedError: If the subtree does not have this shape, e.g. a value
      is used twice or defined in another block.
  """
  block = root.operation.block
  found: dict[ir.OpView, None] = {}
  stack: list[ir.OpView] = [root]
  while stack:
    op = stack.pop()
    if op in found:
      continue
    found[op] = None
    for value in _external_operands(op):
      owner = value.owner
      if not isinstance(owner, ir.OpView):
        raise NotImplementedError(f'{type(op).__name__} uses a block argument.')
      if owner.operation.block != block:
        raise NotImplementedError(
            f'{type(op).__name__} uses a value defined in another block.'
        )
      users = [use.owner for use in value.uses]
      num_uses = len(
          [user for user in users if _counts_as_use(user, ignored_users, block)]
      )
      if num_uses != 1:
        raise NotImplementedError(
            f'The value of {type(owner).__name__} is used {num_uses} times,'
            ' not once.'
        )
      stack.append(owner)
  position = {op: i for i, op in enumerate(block.operations)}
  return sorted(found, key=position.__getitem__)


# =============================================================================
# Graveyard
# =============================================================================


class Graveyard:
  """Holds removed ops until it is safe to erase them.

  `bury()` detaches ops from the tree, but leaves them intact: like a removed
  Babel node, a buried op keeps its fields (operands, attributes and regions),
  so the paths under it can still read them, e.g. to re-locate themselves (see
  `traverse_shared.AbstractNodePath._resync`). `flush()` drops the uses that
  the buried ops make of other values and erases them. Python objects that
  refer to buried ops, e.g. `IrNodePath.node`, must not be used after
  `flush()`.

  The graveyard must also keep the detached ops alive until then: the Python
  object that `detach_from_parent()` returns owns its op and erases it when it
  is garbage-collected, while the other Python objects that wrap the same op
  are not told.
  """

  # The buried ops, detached from their blocks.
  _ops: list[ir.OpView]

  def __init__(self) -> None:
    self._ops = []

  def bury(self, ops: Sequence[ir.OpView]) -> None:
    """Detaches `ops` from their blocks, to be erased by `flush()`."""
    detached = [op.operation.detach_from_parent() for op in ops]
    for op in detached:
      op.operation.attributes[_BURIED_ATTR] = ir.UnitAttr.get(
          op.operation.context
      )
    self._ops.extend(detached)

  def flush(self) -> None:
    """Drops the uses that the buried ops make, then erases them.

    Idempotent: the graveyard is emptied first, so flushing it again is a no-op
    until more ops are buried.
    """
    ops, self._ops = self._ops, []
    # All references first: a buried op may use a value of another one.
    for op in ops:
      _jsir_ext.drop_all_references(op.operation)
    for op in ops:
      op.operation.erase()

  def __len__(self) -> int:
    return len(self._ops)


# A discardable attribute that marks the top-level ops of every graveyard,
# until they are erased. Their uses of other values (and those of the ops nested
# in them) are still in place, but don't count (see `is_buried`). The MLIR
# Python bindings don't hash operations by identity, so the ops can't be kept
# in a set instead.
_BURIED_ATTR = 'jsir_mutation.buried'


def is_buried(op: ir.OpView | ir.Operation) -> bool:
  """Returns whether `op` is in a graveyard, or nested in an op that is.

  Args:
    op: An op.
  """
  operation = op.operation
  while True:
    if _BURIED_ATTR in operation.attributes:
      return True
    parent = operation.parent
    if parent is None:
      return False
    operation = parent


# =============================================================================
# Builds and staging
# =============================================================================


@dataclasses.dataclass
class _Move:
  """Where a build moved existing ops from, so that a failed build can undo it.

  Attributes:
    ops: The moved ops, in block order.
    block: The block that held them.
    next_op: The op that followed them in `block`, or None if they were last.
  """

  ops: list[ir.OpView]
  block: ir.Block
  next_op: ir.OpView | None


class _Build:
  """The state of the build callback of one mutation, while it runs.

  `stage()` makes it the active build (see `_current_build`) and sets the
  insertion point to the end of the detached staging block, so that tblgen
  constructors (`jsir.JsirIdentifierOp('a')`) and value builders
  (`jsir.identifier('a')`) insert there without `ip=` or `loc=`. Passing
  another `ip=` makes the build fail. `ir_template.expression()`,
  `ir_template.statement()` and `ir_template.statements()` build nodes from JS
  source instead.

  Attributes:
    loc: The location of the node being replaced, or of the parent node.
    context: The MLIR context of the tree.
    block: The staging block.
    moved: The existing ops that the build moved into the new nodes.
  """

  loc: ir.Location
  context: ir.Context
  block: ir.Block
  moved: list[ir.OpView]
  # The module that owns the staging block.
  _module: ir.Module
  # The ops that define the operands of the node being replaced, which can be
  # moved themselves.
  _movable: dict[ir.OpView, None]
  # The ops of the node being replaced (`_movable` and `replaced`), whose
  # nested ops can be moved.
  _old_subtree: dict[ir.OpView, None]
  # Where the moved ops came from, so that `discard()` can move them back.
  _moves: list[_Move]

  def __init__(
      self,
      loc: ir.Location,
      movable: Sequence[ir.OpView] = (),
      replaced: ir.OpView | None = None,
  ) -> None:
    self.loc = loc
    self.context = loc.context
    self._module = ir.Module.create(loc=loc)
    self.block = self._module.body
    self._movable = dict.fromkeys(movable)
    self._old_subtree = dict.fromkeys(self._movable)
    if replaced is not None:
      self._old_subtree[replaced] = None
    self._moves = []
    self.moved = []

  def is_movable(self, op: ir.OpView) -> bool:
    """Returns whether the build may move the existing op `op`.

    These are the descendants of the node being replaced, whose old place is
    removed anyway: the ops that define its operands (transitively), and the
    ops nested, at any depth, in the regions of any of its ops. And the ops at
    the top level of the staging block, which the callback has just built.

    The ops nested in the regions of a node that the callback has just built
    are already in place, and cannot be moved elsewhere.

    Args:
      op: An op that the new nodes reference.

    Raises:
      ValueError: If `op` is nested in a node that the callback has built.
    """
    if op in self._movable or op.operation.block == self.block:
      return True
    parent = op.operation.parent
    while parent is not None:
      parent_op = parent.opview
      if parent_op in self._old_subtree:
        return True
      grandparent = parent.parent
      # An op without a parent (e.g. the module of the staging block) has no
      # block either.
      if grandparent is not None and parent.block == self.block:
        raise ValueError(
            f'The {type(op).__name__} is nested in a'
            f' {type(parent_op).__name__} built in the same build callback,'
            ' so it cannot be moved again; use `clone()` to copy it.'
        )
      parent = grandparent
    return False

  def move(
      self, ops: Sequence[ir.OpView], block: ir.Block, before: ir.OpView | None
  ) -> None:
    """Moves `ops`, in order, before `before`, or to the end of `block`."""
    old_block = ops[-1].operation.block
    if old_block != self.block:
      old_ops = _block_ops(old_block)
      last = next(
          i
          for i, op in enumerate(old_ops)
          if op.operation == ops[-1].operation
      )
      next_op = old_ops[last + 1] if last + 1 < len(old_ops) else None
      self._moves.append(_Move(list(ops), old_block, next_op))
      self.moved.extend(ops)
    for op in ops:
      if before is not None:
        op.operation.move_before(before.operation)
      else:
        _append(block, op)

  def discard(self) -> None:
    """Undoes a failed build.

    Moves the moved ops back to their old places, and drops the uses that the
    staged ops make of other values, so that the tree's values are used
    exactly once again. The staged ops are erased with the staging block.
    """
    for move in reversed(self._moves):
      for op in move.ops:
        if move.next_op is not None:
          op.operation.move_before(move.next_op.operation)
        else:
          _append(move.block, op)
    self._moves.clear()
    self.moved.clear()
    for op in self.staged_ops():
      _jsir_ext.drop_all_references(op.operation)

  def staged_ops(self) -> list[ir.OpView]:
    """Returns the top-level ops in the staging block, in order."""
    return [op.opview for op in self.block.operations]

  def replaced_ops(self) -> dict[ir.OpView, None]:
    """Returns the ops of the replaced node that are not moved (yet).

    See `_replaced_ops`.
    """
    return _replaced_ops(self, list(self._old_subtree))


# The active build, while a build callback runs (see `stage()`).
#
# How to use it: `stage()` sets it around the callback and always restores the
# previous value, and code that may run inside a callback reads it:
#
#     token = _active_build.set(build)
#     try:
#       ...  # Run the callback.
#     finally:
#       _active_build.reset(token)
#
#     build = _active_build.get()  # None outside a build callback.
#
# Use `_current_build()` to require a build (e.g. in `clone()`), and
# `check_not_building()` to forbid one (e.g. before mutating the tree).
#
# TODO(olatayo): Wrap this in a context manager, so that the set/reset pair
# cannot be mismatched, e.g.
#
#     with _activate(build):
#       ...  # Run the callback; `_current_build()` returns `build`.
#
# where `_activate()` is a `contextlib.contextmanager` that sets the variable,
# yields, and resets it in a `finally`.
_active_build: contextvars.ContextVar[_Build | None] = contextvars.ContextVar(
    '_active_build', default=None
)


def check_not_building() -> None:
  """Raises if a build callback is running.

  A callback that mutated the tree could invalidate the place where its result
  is about to be spliced, so mutation is not allowed while one runs.

  Raises:
    RuntimeError: If a build callback is running.
  """
  if _active_build.get() is not None:
    raise RuntimeError(
        'The tree cannot be mutated while a build callback runs.'
    )


def _current_build(helper: str) -> _Build:
  """Returns the active build, for the helper function `helper`.

  Args:
    helper: The name of the helper function, for the error message, e.g.
      `'clone'`.

  Raises:
    RuntimeError: If no build callback is running.
  """
  build = _active_build.get()
  if build is None:
    raise RuntimeError(
        f'`{helper}()` can only be called in a build callback, e.g.'
        f' `path.replace_with(lambda: {helper}(...))`.'
    )
  return build


def current_build_context(helper: str) -> ir.Context:
  """Returns the MLIR context of the active build, for a node-building helper.

  For helpers outside this module that build nodes in a build callback, like
  `clone()`, e.g. `ir_template.expression()`. They insert the nodes at the
  current insertion point, which the build sets.

  Args:
    helper: The name of the helper function, for the error message, e.g.
      `'expression'`.

  Returns:
    The MLIR context of the tree that the build mutates.

  Raises:
    RuntimeError: If no build callback is running.
  """
  return _current_build(helper).context


def _node_of(node: JsirNode | _HasNode) -> JsirNode:
  return node if isinstance(node, JsirNode) else node.node


def _append(block: ir.Block, op: ir.OpView) -> None:
  """Moves `op` to the end of `block`."""
  ir.InsertionPoint(block).insert(op.operation.detach_from_parent().operation)


def _is_unused(op: ir.OpView) -> bool:
  """Returns whether no op uses the results of `op`, ignoring buried ops."""
  for result in op.operation.results:
    if not all(is_buried(use.owner) for use in result.uses):
      return False
  return True


def _adopt_node(
    node: ir.OpView, block: ir.Block, before: ir.OpView | None
) -> None:
  """Moves the existing node `node` before `before`, or to the end of `block`.

  Args:
    node: An existing node op, which is moved with its subtree (see
      `subtree_ops`).
    block: The block to move `node` to.
    before: The op in `block` to move `node` before, or None to move it to the
      end of `block`.

  Raises:
    ValueError: If `node` is not a descendant of the node being replaced, or
      no build callback is running.
  """
  build = _active_build.get()
  if build is None:
    raise ValueError(
        f'The {type(node).__name__} is already in a tree. Outside a mutation'
        ' build, region arguments must build new nodes.'
    )
  # The callback may have moved `node` away from the ops that it uses, e.g.
  # into the region of a new op, before they were adopted: move them back
  # next to it first, so that they move with it.
  _adopt_operands(node)
  # Uses by the replaced node's remaining ops don't count, e.g. when `node` is
  # a new op around a descendant that the replaced node still uses.
  ops = subtree_ops(node, build.replaced_ops())
  if not all(build.is_movable(op) for op in ops):
    raise ValueError(
        f'The {type(node).__name__} is not a descendant of the node being'
        ' replaced, so it cannot be moved; use `clone()` to copy other nodes.'
    )
  build.move(ops, block, before)


def _adopt_operands(node: ir.OpView) -> None:
  """Moves the existing ops that the subtree of `node` uses next to it.

  Walks the ops that define the external operands of `node` (see
  `_external_operands`), transitively, and moves each one that is in another
  block than `node` right before `node`, with its subtree (see `_adopt_node`),
  so that `subtree_ops(node)` finds them in `node`'s block.

  E.g. a callback can build `neg = jsir.JsirUnaryExpressionOp(...)` around an
  existing operand, then return `neg` from a region argument: the operand is
  still in the tree when `neg` is moved into the region, and must move with
  it, as if `neg` had been built in the region.

  Args:
    node: An op that the build is about to move.

  Raises:
    ValueError: If a referenced op cannot be moved.
  """
  block = node.operation.block
  for value in _external_operands(node):
    owner = value.owner
    if not isinstance(owner, ir.OpView):
      # `subtree_ops` rejects block arguments.
      continue
    if owner.operation.block != block:
      _adopt_node(owner, block, before=node)
    else:
      _adopt_operands(owner)


def _adopt(block: ir.Block, nodes: Sequence[BuiltNode]) -> None:
  """Moves the existing ops that the new nodes in `block` reference into place.

  The new nodes are the ops that a build callback (or a region argument, see
  `fill_stmt_region`) built in `block`, and `nodes` are the nodes it returned.
  Each existing op that they reference, as an operand (also of the ops nested
  in their regions) or as a returned node, is moved with its subtree (see
  `subtree_ops`): an operand right before the new op that uses it first, a
  returned node to the end of `block`. Attributes are values, which need no
  moving.

  Only descendants of the node being replaced (and the ops at the top level of
  the staging block) can be moved, since their old place is removed anyway.

  Args:
    block: The block that the new nodes were built in.
    nodes: The nodes that the callback returned.

  Raises:
    ValueError: If a referenced op cannot be moved.
  """
  for op in _block_ops(block):
    for value in _external_operands(op):
      owner = value.owner
      if isinstance(owner, ir.OpView) and owner.operation.block != block:
        _adopt_node(owner, block, before=op)
  for node in nodes:
    if isinstance(node, JsirNodeOpInterface) and node.operation.block != block:
      _adopt_node(node, block, before=None)


def _reorder(block: ir.Block, nodes: Sequence[BuiltNode]) -> None:
  """Moves the built nodes to the end of `block`, in the order of `nodes`.

  So that statements are spliced in the order that the callback returned them,
  whether it built them or moved them.

  Args:
    block: The block that the nodes were built in.
    nodes: The nodes that the callback returned.
  """
  for node in nodes:
    # Moving an unused op later in its block keeps it after its operands.
    if isinstance(node, JsirNodeOpInterface) and _is_unused(node):
      _append(block, node)


def clone(node: JsirNode | _HasNode) -> BuiltNode:
  """Copies an existing node to the current insertion point, in a build.

  Unlike the nodes that a build callback references, which are moved, the
  copied node stays in place, so it can be any node of the tree:

      path.replace_with(lambda: jsir.JsirBinaryExpressionOp(
          '*', path.get('right').node, clone(path.get('right'))))

  Args:
    node: A node, or an `IrNodePath` to one.

  Returns:
    The copy. An attribute is returned as is, since attributes are
    immutable.

  Raises:
    RuntimeError: If no build callback is running.
  """
  _current_build('clone')
  node = _node_of(node)
  if isinstance(node, JsirNodeAttrInterface):
    return node
  copies: dict[ir.OpView, ir.OpView] = {}
  for op in subtree_ops(node):
    copy = op.operation.clone()
    _remap_operands(copy, copies)
    copies[op] = copy
  return copies[node]


def _remap_operands(
    copy: ir.OpView, copies: dict[ir.OpView, ir.OpView]
) -> None:
  """Makes `copy` (and its nested ops) use the copies of copied values."""

  def callback(nested: ir.Operation) -> ir.WalkResult:
    for i, value in enumerate(nested.operands):
      owner = value.owner
      if isinstance(owner, ir.OpView) and owner in copies:
        nested.operands[i] = copies[owner].results[value.result_number]
    return ir.WalkResult.ADVANCE

  copy.operation.walk(callback)


@dataclasses.dataclass
class Staged:
  """The validated result of a build callback, ready to be spliced.

  Attributes:
    build: The build that the callback ran in.
    results: The built nodes.
    old_subtree: The ops of the node being replaced, if any.
  """

  build: _Build
  results: list[BuiltNode]
  old_subtree: list[ir.OpView]

  def single_result(self) -> BuiltNode:
    if len(self.results) != 1:
      raise TypeError(f'Expected one node, got {len(self.results)}.')
    return self.results[0]

  def discard(self) -> None:
    """Undoes the build, e.g. if the staged nodes cannot be spliced."""
    self.build.discard()

  def buried(self) -> list[ir.OpView]:
    """Returns the ops of the replaced node that were not moved."""
    moved = dict.fromkeys(self.build.moved)
    return [op for op in self.old_subtree if op not in moved]

  def splice_before(self, anchor: ir.OpView) -> None:
    """Moves the staged ops, in order, before `anchor`."""
    for op in self.build.staged_ops():
      op.operation.move_before(anchor.operation)

  def splice_at_end(self, block: ir.Block) -> None:
    """Moves the staged ops, in order, to the end of `block`."""
    for op in self.build.staged_ops():
      _append(block, op)


def _normalize_result(result: BuildResult, allow_list: bool) -> list[BuiltNode]:
  """Returns the nodes that a build callback returned."""
  if isinstance(result, (list, tuple)):
    if not allow_list:
      raise TypeError('Expected the build callback to return one node.')
    items = list(result)
  else:
    items = [result]
  nodes: list[BuiltNode] = []
  for item in items:
    if isinstance(item, ir.Value):
      owner = item.owner
      if not isinstance(owner, JsirNodeOpInterface):
        raise TypeError(f'{item} is not defined by a node op.')
      nodes.append(owner)
    elif isinstance(item, (JsirNodeOpInterface, JsirNodeAttrInterface)):
      nodes.append(item)
    else:
      raise TypeError(
          'Expected a node op, value or attribute node, got'
          f' {type(item).__name__}.'
      )
  return nodes


def _wrap_expressions(block: ir.Block, nodes: list[BuiltNode]) -> None:
  """Wraps expressions in `JsirExpressionStatementOp`s, like Babel does."""
  for i, node in enumerate(nodes):
    if (
        isinstance(node, JsirNodeOpInterface)
        and 'Expression' in node.ALIASES
        and 'Statement' not in node.ALIASES
    ):
      with ir.InsertionPoint(block):
        nodes[i] = _jsir_ops_gen.JsirExpressionStatementOp(node.result)


def _replaced_ops(
    build: _Build, old_subtree: Sequence[ir.OpView]
) -> dict[ir.OpView, None]:
  """Returns the ops of the replaced node that `build` did not move.

  These are the ops in `old_subtree` and the ops nested in their regions. They
  still use the descendants that were moved out of them, but are about to be
  removed.

  Args:
    build: The build that may have moved some of the ops of `old_subtree`.
    old_subtree: The ops of the node being replaced (see `subtree_ops`).
  """
  moved = dict.fromkeys(build.moved)
  ops: dict[ir.OpView, None] = {}

  def callback(nested: ir.Operation) -> ir.WalkResult:
    ops[nested.opview] = None
    return ir.WalkResult.ADVANCE

  for op in old_subtree:
    if op not in moved:
      op.operation.walk(callback)
  return ops


def _validate(
    build: _Build,
    nodes: list[BuiltNode],
    storage: FieldStorage,
    old_subtree: Sequence[ir.OpView],
) -> None:
  """Checks the kind of each built node and that the build built only them.

  Args:
    build: The build that the callback ran in.
    nodes: The nodes that the callback returned.
    storage: How the field that receives `nodes` is held.
    old_subtree: The ops of the node being replaced, if any.

  Raises:
    TypeError: If a node has the wrong kind for `storage`.
    ValueError: If the staged ops are not exactly the ops of the built nodes.
  """
  expected = storage.expected
  names = ', '.join(t.__name__ for t in expected)
  # Uses by the replaced node's remaining ops don't count; uses by moved ops
  # count as usual.
  replaced_ops = _replaced_ops(build, old_subtree)
  built: dict[ir.OpView, None] = {}
  for node in nodes:
    if not isinstance(node, expected):
      raise TypeError(f'Expected {names}, got {type(node).__name__}.')
    if isinstance(node, JsirNodeAttrInterface):
      continue
    built.update(dict.fromkeys(subtree_ops(node, replaced_ops)))
  staged = build.staged_ops()
  if len(staged) != len(built) or any(op not in built for op in staged):
    raise ValueError(
        'Every op that the build callback creates must be part of the nodes it'
        ' returns.'
    )


def stage(
    build: BuildFn[BuildResult],
    storage: FieldStorage,
    *,
    loc: ir.Location,
    replaced: JsirNode | None = None,
    allow_list: bool = False,
) -> Staged:
  """Runs `build` in a fresh staging block and validates what it built.

  While `build` runs, the insertion point is the end of the staging block, and
  the existing nodes that the built nodes reference are moved into them (see
  `_adopt`).

  Args:
    build: The build callback.
    storage: How the field that receives the built nodes is held.
    loc: The location to build with.
    replaced: The node being replaced, whose descendants `build` may reuse.
    allow_list: Whether `build` may return several nodes.

  Returns:
    The staged nodes, ready to be spliced.

  Raises:
    TypeError, ValueError: If `build` returns nodes of the wrong kind, builds
      ops that are not part of them, or reuses nodes that are not descendants
      of `replaced`. The tree is left untouched.
  """
  check_not_building()
  old_subtree = (
      subtree_ops(replaced) if isinstance(replaced, JsirNodeOpInterface) else []
  )
  state = _Build(
      loc,
      movable=old_subtree[:-1],
      replaced=old_subtree[-1] if old_subtree else None,
  )
  token = _active_build.set(state)
  try:
    with state.context, ir.InsertionPoint(state.block), state.loc:
      nodes = _normalize_result(build(), allow_list)
      _adopt(state.block, nodes)
      if storage.wrap_statements:
        _wrap_expressions(state.block, nodes)
      _reorder(state.block, nodes)
    _validate(state, nodes, storage, old_subtree)
  except BaseException:
    state.discard()
    raise
  finally:
    _active_build.reset(token)
  return Staged(state, nodes, old_subtree)


# =============================================================================
# Region arguments
# =============================================================================


def _region_param_name(region: ir.Region) -> str:
  """Returns the name of the constructor argument that fills `region`.

  Only for error messages, e.g. `'consequent'`, the keyword-only argument of
  the generated constructor of the region's op whose accessor returns
  `region`. Falls back to the region's index.

  Args:
    region: A region of an op being constructed.
  """
  op = region.owner
  for param in inspect.signature(type(op).__init__).parameters.values():
    if param.kind is inspect.Parameter.KEYWORD_ONLY:
      value = getattr(op, param.name, None)
      if isinstance(value, ir.Region) and value == region:
        return param.name
  index = next(i for i, r in enumerate(op.operation.regions) if r == region)
  return f'region #{index}'


def _fill_region(
    region: ir.Region,
    build: BuildFn[RegionItem | Sequence[RegionItem | None]] | None,
    *,
    is_list: bool,
    end_op: type[ir.OpView] | None,
) -> None:
  """Fills `region` of an op that is being constructed.

  Calls `build` with the insertion point at the end of the region's block,
  moves the existing nodes that the built nodes reference into it (see
  `_adopt`), then appends `end_op`, which yields the returned expressions.
  Without an `end_op`, the region holds statements, and expressions returned
  for a statement list are wrapped in expression statements.

  Args:
    region: The region, e.g. `op.consequent`.
    build: Builds the region's contents. If None, the region is left empty.
    is_list: Whether `build` may return several nodes.
    end_op: The region's terminator, if any: `JsirExprRegionEndOp` or
      `JsirExprsRegionEndOp`.

  Raises:
    TypeError: If `build` is not callable, or returns the wrong kind of nodes.
    ValueError: If the built nodes reference existing nodes that cannot be
      moved (see `_adopt`).
  """
  if build is None:
    return
  if not callable(build):
    raise TypeError(
        'region arguments must be callables:'
        f' `{_region_param_name(region)}=lambda: ...`, got'
        f' {type(build).__name__}.'
    )
  block = _region_block(region)
  with ir.InsertionPoint(block), region.owner.location:
    result = build()
    # A list of expressions may have holes (e.g. `[a, , b]`), held by
    # `JsirNoneOp`s.
    holes: list[int] = []
    if end_op is _jsir_ops_gen.JsirExprsRegionEndOp and isinstance(
        result, (list, tuple)
    ):
      holes = [i for i, item in enumerate(result) if item is None]
      result = [item for item in result if item is not None]
    nodes = _normalize_result(result, allow_list=is_list)
    for node in nodes:
      if not isinstance(node, JsirNodeOpInterface):
        raise TypeError(
            f'Region `{_region_param_name(region)}` holds ops, got'
            f' {type(node).__name__}.'
        )
    _adopt(block, nodes)
    if end_op is None:
      if is_list:
        _wrap_expressions(block, nodes)
      _reorder(block, nodes)
      return
    _reorder(block, nodes)
    values = [_result(node) for node in nodes]
    for i in holes:
      values.insert(i, _jsir_ops_gen.JsirNoneOp().result)
    if is_list:
      end_op(values)
    else:
      (value,) = values
      end_op(value)


def fill_stmt_region(
    region: ir.Region, build: BuildFn[RegionItem] | None
) -> None:
  """Fills the `StmtRegion` `region` with the statement `build` returns.

  The generated op classes call this from their constructors, which take one
  keyword argument per region, e.g.
  `jshir.JshirIfStatementOp(test, consequent=lambda: statement)` calls
  `fill_stmt_region(self.consequent, consequent)`.

  Args:
    region: A region of the op being constructed, e.g. `op.consequent`. The
      tblgen accessor returns the region even while it has no block.
    build: A zero-argument callable that builds the region's contents. Like a
      build callback, it may return existing nodes, which are moved into the
      region (see `_adopt`). If None, the region is left empty.
  """
  _fill_region(region, build, is_list=False, end_op=None)


def fill_stmts_region(
    region: ir.Region,
    build: BuildFn[Sequence[RegionItem] | RegionItem] | None,
    *,
    default_empty: bool = False,
) -> None:
  """Like `fill_stmt_region`, for a `StmtsRegion`, which holds statements.

  Expressions are wrapped in expression statements, like Babel does.

  Args:
    region: A region of the op being constructed, e.g. `op.body`.
    build: Builds the region's statements, as a list (or a single statement);
      see `fill_stmt_region`.
    default_empty: Whether the region holds a required list, so that a None
      `build` fills it with an empty list instead of leaving it unset.
  """
  if build is None and default_empty:
    build = list
  _fill_region(region, build, is_list=True, end_op=None)


def fill_expr_region(
    region: ir.Region, build: BuildFn[RegionItem] | None
) -> None:
  """Like `fill_stmt_region`, for an `ExprRegion`, which yields an expression.

  The region is terminated with a `JsirExprRegionEndOp`.

  Args:
    region: A region of the op being constructed, e.g. `op.test`.
    build: Builds the region's expression; see `fill_stmt_region`.
  """
  _fill_region(
      region, build, is_list=False, end_op=_jsir_ops_gen.JsirExprRegionEndOp
  )


def fill_exprs_region(
    region: ir.Region,
    build: BuildFn[Sequence[RegionItem | None] | RegionItem] | None,
    *,
    default_empty: bool = False,
) -> None:
  """Like `fill_stmt_region`, for an `ExprsRegion`, which yields expressions.

  The region is terminated with a `JsirExprsRegionEndOp`. None elements are
  holes, e.g. in `[a, , b]`.

  Args:
    region: A region of the op being constructed, e.g. `op.params`.
    build: Builds the region's expressions, as a list (or a single
      expression); see `fill_stmt_region`.
    default_empty: Whether the region holds a required list, so that a None
      `build` fills it with an empty list (and its terminator) instead of
      leaving it unset.
  """
  if build is None and default_empty:
    build = list
  _fill_region(
      region, build, is_list=True, end_op=_jsir_ops_gen.JsirExprsRegionEndOp
  )


# =============================================================================
# Field storage
# =============================================================================


def _region_block(region: ir.Region) -> ir.Block:
  """Returns the block of a single-block region, creating it if needed."""
  if len(region.blocks) == 0:
    return region.blocks.append()
  return region.blocks[0]


def _block_ops(block: ir.Block) -> list[ir.OpView]:
  return [op.opview for op in block.operations]


def _result(node: BuiltNode) -> ir.Value:
  assert isinstance(node, JsirNodeOpInterface)
  return node.result


# The classes that a field can hold: a class, a tuple of classes, or a
# zero-argument callable that returns either, for classes that are not defined
# yet where the field storage is created (see `FieldStorage`).
ExpectedTypes = (
    type[BuiltNode]
    | tuple[type[BuiltNode], ...]
    | Callable[[], type[BuiltNode] | tuple[type[BuiltNode], ...]]
)


class FieldStorage(abc.ABC):
  """How a node holds one of its AST fields, and how to edit it.

  The generated op and attribute classes describe each field in their
  `VISITOR_KEYS` with one, passed in `VISITOR_KEYS` order to
  `register_jsir_operation` or `register_jsir_attr`, which set `VISITOR_KEYS`
  (the names, in order) and `FIELD_STORAGE` (keyed by name) from them:

      @register_jsir_operation('Directive', [
          OperandField('value', JsirDirectiveLiteralOp, optional=False),
      ])
      class JsirDirectiveOp(_jsir_ops_gen.JsirDirectiveOp, JsirNodeOpInterface):
        ...

  The decorator's arguments are evaluated before the class is defined, so
  `expected` can't name classes defined further down the module: astgen passes
  a zero-argument callable for those, e.g. `lambda:
  _jsir_ext.JsirIdentifierAttr` (which `register_jsir_attr` replaces with its
  extended class further down), and it is called on the first use of
  `expected`.

  `replace`, `insert` and `remove` return the new attribute of `owner` when
  `owner` is an attribute (attributes are immutable, so the caller must
  store the new attribute in place of the old one), and None otherwise.

  Attributes:
    name: The camelCase name of the field, e.g. `'superClass'`; for a slot of
      a `SplitField`, the Python name of the slot, e.g. `'init_declaration'`.
    expected: The op classes or attribute classes that the field can hold.
  """

  name: str
  # `expected` as passed in, resolved by `_resolve_expected` on first use.
  _expected: ExpectedTypes

  is_list: ClassVar[bool] = False
  # Whether a build callback's expressions are wrapped in statements.
  wrap_statements: ClassVar[bool] = False

  def __init__(self, name: str, expected: ExpectedTypes) -> None:
    self.name = name
    self._expected = expected

  @functools.cached_property
  def expected(self) -> tuple[type[BuiltNode], ...]:
    return self._resolve_expected()

  def _resolve_expected(self) -> tuple[type[BuiltNode], ...]:
    """Computes `expected`, on its first use."""
    expected = self._expected
    if not isinstance(expected, (type, tuple)):
      expected = expected()
    return expected if isinstance(expected, tuple) else (expected,)

  @abc.abstractmethod
  def replace(
      self,
      owner: JsirNode,
      index: int | None,
      old: JsirNode,
      staged: Staged,
      graveyard: Graveyard,
  ) -> JsirNodeAttrInterface | None:
    """Replaces the child `old` (at `index` of a list field) with `staged`."""

  def insert(
      self, owner: JsirNode, index: int, staged: Staged
  ) -> JsirNodeAttrInterface | None:
    """Inserts `staged` at `index` of a list field."""
    raise TypeError(f'{type(self).__name__} is not a list field.')

  @abc.abstractmethod
  def remove(
      self,
      owner: JsirNode,
      index: int | None,
      old: JsirNode,
      graveyard: Graveyard,
  ) -> JsirNodeAttrInterface | None:
    """Removes the child `old` (at `index` of a list field)."""

  def remove_entry(self, owner: JsirNode, index: int) -> None:
    """Removes the entry at `index` of a list field, without burying its ops.

    Used by `replace_with_multiple`, which buries the replaced node's ops
    itself, minus those the build callback moved.

    Args:
      owner: The node that holds the field.
      index: The index of the entry to remove.

    Raises:
      TypeError: If the field is not a list field.
    """
    raise TypeError(f'{type(self).__name__} is not a list field.')

  def length(self, owner: JsirNode) -> int:
    """Returns the number of entries of a list field, without changing it.

    Args:
      owner: The node that holds the field.

    Raises:
      TypeError: If the field is not a list field.
    """
    raise TypeError(f'{type(self).__name__} is not a list field.')


def _check_removable(storage: FieldStorage, optional: bool) -> None:
  if not optional:
    raise ValueError(
        f'Cannot remove a required field ({type(storage).__name__}).'
    )


class OperandField(FieldStorage):
  """A field held by a single, possibly optional, operand.

  Attributes:
    accessor: The Python name of the operand, e.g. `'super_class'`. Defaults
      to `name`.
    optional: Whether the field may be unset.
  """

  accessor: str
  optional: bool

  def __init__(
      self,
      name: str,
      expected: ExpectedTypes,
      *,
      optional: bool,
      accessor: str | None = None,
  ) -> None:
    super().__init__(name, expected)
    self.accessor = name if accessor is None else accessor
    self.optional = optional

  def replace(
      self,
      owner: JsirNode,
      index: int | None,
      old: JsirNode,
      staged: Staged,
      graveyard: Graveyard,
  ) -> JsirNodeAttrInterface | None:
    staged.splice_before(owner)
    old.result.replace_all_uses_with(_result(staged.single_result()))
    graveyard.bury(staged.buried())
    return None

  def remove(
      self,
      owner: JsirNode,
      index: int | None,
      old: JsirNode,
      graveyard: Graveyard,
  ) -> JsirNodeAttrInterface | None:
    _check_removable(self, self.optional)
    subtree = subtree_ops(old)
    _set_operand_group(owner, self.accessor, [])
    graveyard.bury(subtree)
    return None


class OperandListField(FieldStorage):
  """A list field held by a variadic operand group.

  Attributes:
    accessor: The Python name of the operand group. Defaults to `name`.
    nullable: Whether the list may have holes, e.g. `[a, , b]`.
  """

  is_list: ClassVar[bool] = True

  accessor: str
  nullable: bool

  def __init__(
      self,
      name: str,
      expected: ExpectedTypes,
      *,
      nullable: bool,
      accessor: str | None = None,
  ) -> None:
    super().__init__(name, expected)
    self.accessor = name if accessor is None else accessor
    self.nullable = nullable

  def replace(
      self,
      owner: JsirNode,
      index: int | None,
      old: JsirNode,
      staged: Staged,
      graveyard: Graveyard,
  ) -> JsirNodeAttrInterface | None:
    staged.splice_before(owner)
    old.result.replace_all_uses_with(_result(staged.single_result()))
    graveyard.bury(staged.buried())
    return None

  def insert(
      self, owner: JsirNode, index: int, staged: Staged
  ) -> JsirNodeAttrInterface | None:
    values = _operand_group(owner, self.accessor)
    new_values = [_result(node) for node in staged.results]
    staged.splice_before(owner)
    _set_operand_group(
        owner, self.accessor, values[:index] + new_values + values[index:]
    )
    return None

  def remove(
      self,
      owner: JsirNode,
      index: int | None,
      old: JsirNode,
      graveyard: Graveyard,
  ) -> JsirNodeAttrInterface | None:
    subtree = subtree_ops(old)
    self.remove_entry(owner, index)
    graveyard.bury(subtree)
    return None

  def remove_entry(self, owner: JsirNode, index: int) -> None:
    values = _operand_group(owner, self.accessor)
    del values[index]
    _set_operand_group(owner, self.accessor, values)

  def length(self, owner: JsirNode) -> int:
    return len(_operand_group(owner, self.accessor))


class _RegionField(FieldStorage):
  """A field held by a region of the owner op.

  Attributes:
    accessor: The Python name of the region, e.g. `'consequent'`. Defaults to
      `name`.
    optional: Whether the field may be unset.
  """

  accessor: str
  optional: bool

  def __init__(
      self,
      name: str,
      expected: ExpectedTypes,
      *,
      optional: bool,
      accessor: str | None = None,
  ) -> None:
    super().__init__(name, expected)
    self.accessor = name if accessor is None else accessor
    self.optional = optional

  def block(self, owner: JsirNode) -> ir.Block:
    return _region_block(getattr(owner, self.accessor))

  def remove(
      self,
      owner: JsirNode,
      index: int | None,
      old: JsirNode,
      graveyard: Graveyard,
  ) -> JsirNodeAttrInterface | None:
    _check_removable(self, self.optional)
    region = getattr(owner, self.accessor)
    graveyard.bury(_block_ops(_region_block(region)))
    # An unset optional region has no blocks.
    index = next(
        i for i, r in enumerate(owner.operation.regions) if r == region
    )
    _jsir_ext.clear_region(owner.operation, index)
    return None


class ExprRegionField(_RegionField):
  """A field held by an `ExprRegion`, which yields one expression."""

  def replace(
      self,
      owner: JsirNode,
      index: int | None,
      old: JsirNode,
      staged: Staged,
      graveyard: Graveyard,
  ) -> JsirNodeAttrInterface | None:
    terminator = _block_ops(self.block(owner))[-1]
    staged.splice_before(terminator)
    old.result.replace_all_uses_with(_result(staged.single_result()))
    graveyard.bury(staged.buried())
    return None


class ExprsRegionField(_RegionField):
  """A list field held by an `ExprsRegion`, which yields expressions.

  Attributes:
    nullable: Whether the list may have holes, e.g. `[a, , b]`.
  """

  is_list: ClassVar[bool] = True

  nullable: bool

  def __init__(
      self,
      name: str,
      expected: ExpectedTypes,
      *,
      nullable: bool,
      accessor: str | None = None,
  ) -> None:
    super().__init__(name, expected, optional=True, accessor=accessor)
    self.nullable = nullable

  def _terminator(self, owner: JsirNode) -> ir.OpView:
    block = self.block(owner)
    ops = _block_ops(block)
    if ops and isinstance(ops[-1], _jsir_ops_gen.JsirExprsRegionEndOp):
      return ops[-1]
    with ir.InsertionPoint(block), owner.location:
      return _jsir_ops_gen.JsirExprsRegionEndOp([])

  def replace(
      self,
      owner: JsirNode,
      index: int | None,
      old: JsirNode,
      staged: Staged,
      graveyard: Graveyard,
  ) -> JsirNodeAttrInterface | None:
    staged.splice_before(self._terminator(owner))
    old.result.replace_all_uses_with(_result(staged.single_result()))
    graveyard.bury(staged.buried())
    return None

  def insert(
      self, owner: JsirNode, index: int, staged: Staged
  ) -> JsirNodeAttrInterface | None:
    terminator = self._terminator(owner)
    values = list(terminator.operation.operands)
    new_values = [_result(node) for node in staged.results]
    staged.splice_before(terminator)
    _jsir_ext.set_operands(
        terminator.operation,
        0,
        len(values),
        values[:index] + new_values + values[index:],
    )
    return None

  def remove(
      self,
      owner: JsirNode,
      index: int | None,
      old: JsirNode,
      graveyard: Graveyard,
  ) -> JsirNodeAttrInterface | None:
    subtree = subtree_ops(old)
    self.remove_entry(owner, index)
    graveyard.bury(subtree)
    return None

  def remove_entry(self, owner: JsirNode, index: int) -> None:
    terminator = self._terminator(owner)
    values = list(terminator.operation.operands)
    length = len(values)
    del values[index]
    _jsir_ext.set_operands(terminator.operation, 0, length, values)

  def length(self, owner: JsirNode) -> int:
    # Unlike `_terminator`, doesn't create a missing block or terminator.
    region = getattr(owner, self.accessor)
    if len(region.blocks) == 0:
      return 0
    ops = _block_ops(region.blocks[0])
    if ops and isinstance(ops[-1], _jsir_ops_gen.JsirExprsRegionEndOp):
      return len(ops[-1].operation.operands)
    return 0


class StmtRegionField(_RegionField):
  """A field held by a `StmtRegion`, which holds one statement."""

  def replace(
      self,
      owner: JsirNode,
      index: int | None,
      old: JsirNode,
      staged: Staged,
      graveyard: Graveyard,
  ) -> JsirNodeAttrInterface | None:
    # Before `old`: its own subtree is removed anyway.
    staged.splice_before(old)
    graveyard.bury(staged.buried())
    return None


class StmtsRegionField(_RegionField):
  """A list field held by a `StmtsRegion`, which holds statements."""

  is_list: ClassVar[bool] = True
  wrap_statements: ClassVar[bool] = True

  def statements(self, owner: JsirNode) -> list[ir.OpView]:
    return [
        op
        for op in _block_ops(self.block(owner))
        if isinstance(op, self.expected)
    ]

  def replace(
      self,
      owner: JsirNode,
      index: int | None,
      old: JsirNode,
      staged: Staged,
      graveyard: Graveyard,
  ) -> JsirNodeAttrInterface | None:
    # Before `old`: its own subtree is removed anyway.
    staged.splice_before(old)
    graveyard.bury(staged.buried())
    return None

  def insert(
      self, owner: JsirNode, index: int, staged: Staged
  ) -> JsirNodeAttrInterface | None:
    statements = self.statements(owner)
    if index < len(statements):
      # Before the whole subtree of the statement now at `index`.
      staged.splice_before(subtree_ops(statements[index])[0])
      return None
    block = self.block(owner)
    ops = _block_ops(block)
    if statements:
      following = ops[ops.index(statements[-1]) + 1 :]
    else:
      following = ops
    if following:
      # E.g. a terminator.
      staged.splice_before(following[0])
    else:
      staged.splice_at_end(block)
    return None

  def remove(
      self,
      owner: JsirNode,
      index: int | None,
      old: JsirNode,
      graveyard: Graveyard,
  ) -> JsirNodeAttrInterface | None:
    graveyard.bury(subtree_ops(old))
    return None

  def remove_entry(self, owner: JsirNode, index: int) -> None:
    # Burying the statement removes it from the block.
    pass

  def length(self, owner: JsirNode) -> int:
    # Unlike `block`, doesn't create a missing block.
    if len(getattr(owner, self.accessor).blocks) == 0:
      return 0
    return len(self.statements(owner))


class AttrField(FieldStorage):
  """A field held by an attribute of the owner op.

  Attributes:
    accessor: The Python name of the attribute, e.g. `'async_'`. Defaults to
      `name`.
    optional: Whether the field may be unset.
  """

  accessor: str
  optional: bool

  def __init__(
      self,
      name: str,
      expected: ExpectedTypes,
      *,
      optional: bool,
      accessor: str | None = None,
  ) -> None:
    super().__init__(name, expected)
    self.accessor = name if accessor is None else accessor
    self.optional = optional

  def replace(
      self,
      owner: JsirNode,
      index: int | None,
      old: JsirNode,
      staged: Staged,
      graveyard: Graveyard,
  ) -> JsirNodeAttrInterface | None:
    setattr(owner, self.accessor, staged.single_result())
    return None

  def remove(
      self,
      owner: JsirNode,
      index: int | None,
      old: JsirNode,
      graveyard: Graveyard,
  ) -> JsirNodeAttrInterface | None:
    _check_removable(self, self.optional)
    delattr(owner, self.accessor)
    return None


class AttrListField(FieldStorage):
  """A list field held by an `ArrayAttr` of the owner op.

  Attributes:
    accessor: The Python name of the attribute. Defaults to `name`.
  """

  is_list: ClassVar[bool] = True

  accessor: str

  def __init__(
      self, name: str, expected: ExpectedTypes, *, accessor: str | None = None
  ) -> None:
    super().__init__(name, expected)
    self.accessor = name if accessor is None else accessor

  def _set(self, owner: JsirNode, attrs: list[ir.Attribute]) -> None:
    setattr(owner, self.accessor, ir.ArrayAttr.get(attrs, owner.context))

  def _get(self, owner: JsirNode) -> list[ir.Attribute]:
    array = getattr(owner, self.accessor)
    return [] if array is None else list(array)

  def replace(
      self,
      owner: JsirNode,
      index: int | None,
      old: JsirNode,
      staged: Staged,
      graveyard: Graveyard,
  ) -> JsirNodeAttrInterface | None:
    attrs = self._get(owner)
    attrs[index] = staged.single_result()
    self._set(owner, attrs)
    return None

  def insert(
      self, owner: JsirNode, index: int, staged: Staged
  ) -> JsirNodeAttrInterface | None:
    attrs = self._get(owner)
    attrs[index:index] = staged.results
    self._set(owner, attrs)
    return None

  def remove(
      self,
      owner: JsirNode,
      index: int | None,
      old: JsirNode,
      graveyard: Graveyard,
  ) -> JsirNodeAttrInterface | None:
    self.remove_entry(owner, index)
    return None

  def remove_entry(self, owner: JsirNode, index: int) -> None:
    attrs = self._get(owner)
    del attrs[index]
    self._set(owner, attrs)

  def length(self, owner: JsirNode) -> int:
    return len(self._get(owner))


class ComputedOrLiteralField(FieldStorage):
  """A field held by a computed operand or, if unset, a literal attribute.

  E.g. `a[b]` holds `b` in the `computed_property` operand, and `a.b` holds
  `b` in the `literal_property` attribute. Replacing a child keeps its form:
  switching between the two is not supported.
  """

  # The computed operand, e.g. `computed_property`.
  _operand: OperandField
  # The literal attribute, e.g. `literal_property`.
  _literal: AttrField

  def __init__(
      self,
      name: str,
      op_expected: ExpectedTypes,
      attr_expected: ExpectedTypes,
      *,
      operand: str,
      literal: str,
  ) -> None:
    """Initializes the field.

    Args:
      name: The camelCase name of the field, e.g. `'property'`.
      op_expected: The op classes that the computed operand can hold.
      attr_expected: The attribute classes that the literal attribute can
        hold.
      operand: The Python name of the computed operand.
      literal: The Python name of the literal attribute.
    """
    self._operand = OperandField(operand, op_expected, optional=True)
    self._literal = AttrField(literal, attr_expected, optional=True)
    super().__init__(name, ())

  def _resolve_expected(self) -> tuple[type[BuiltNode], ...]:
    return self._operand.expected + self._literal.expected

  def replace(
      self,
      owner: JsirNode,
      index: int | None,
      old: JsirNode,
      staged: Staged,
      graveyard: Graveyard,
  ) -> JsirNodeAttrInterface | None:
    new = staged.single_result()
    old_is_literal = isinstance(old, JsirNodeAttrInterface)
    if old_is_literal != isinstance(new, JsirNodeAttrInterface):
      staged.discard()
      raise NotImplementedError(
          'Switching a field between its computed and literal forms is not'
          ' supported.'
      )
    if isinstance(new, JsirNodeAttrInterface):
      return self._literal.replace(owner, index, old, staged, graveyard)
    return self._operand.replace(owner, index, old, staged, graveyard)

  def remove(
      self,
      owner: JsirNode,
      index: int | None,
      old: JsirNode,
      graveyard: Graveyard,
  ) -> JsirNodeAttrInterface | None:
    _check_removable(self, optional=False)
    return None


class SplitField(FieldStorage):
  """A field split across several operands/regions, at most one of them set.

  E.g. `ForStatement.init` is held in the `init_declaration` region if it is a
  `VariableDeclaration`, and in the `init_expression` region otherwise. Each
  slot is a `FieldStorage` of its own, named after its operand/region.
  Replacing a child keeps it in its slot: moving it to another slot is not
  supported, like switching a `ComputedOrLiteralField` between its forms.

  Attributes:
    optional: Whether the field may be unset.
  """

  optional: bool
  # The storage of each operand/region that can hold the field.
  _slots: tuple[OperandField | _RegionField, ...]

  def __init__(
      self,
      name: str,
      slots: Sequence[OperandField | _RegionField],
      *,
      optional: bool,
  ) -> None:
    self._slots = tuple(slots)
    self.optional = optional
    super().__init__(name, ())

  def _resolve_expected(self) -> tuple[type[BuiltNode], ...]:
    expected: list[type[BuiltNode]] = []
    for slot in self._slots:
      expected.extend(t for t in slot.expected if t not in expected)
    return tuple(expected)

  def _slot_of(
      self, owner: JsirNode, old: JsirNode
  ) -> OperandField | _RegionField:
    """Returns the slot of `owner` that holds `old`."""
    for slot in self._slots:
      if isinstance(slot, OperandField):
        if old.result in _operand_group(owner, slot.accessor):
          return slot
      else:
        region = getattr(owner, slot.accessor)
        if len(region.blocks) and old.operation.block == region.blocks[0]:
          return slot
    raise ValueError(f'{type(old).__name__} is not a child of the field.')

  def replace(
      self,
      owner: JsirNode,
      index: int | None,
      old: JsirNode,
      staged: Staged,
      graveyard: Graveyard,
  ) -> JsirNodeAttrInterface | None:
    slot = self._slot_of(owner, old)
    new = staged.single_result()
    if not isinstance(new, slot.expected):
      staged.discard()
      raise NotImplementedError(
          f'Replacing a {type(old).__name__} with a {type(new).__name__} would'
          ' move the field to another operand/region, which is not supported.'
      )
    return slot.replace(owner, index, old, staged, graveyard)

  def remove(
      self,
      owner: JsirNode,
      index: int | None,
      old: JsirNode,
      graveyard: Graveyard,
  ) -> JsirNodeAttrInterface | None:
    _check_removable(self, self.optional)
    return self._slot_of(owner, old).remove(owner, index, old, graveyard)


class AttrChildField(FieldStorage):
  """A field of an attribute that mirrors an AST node, held by a parameter.

  Its `name` is the camelCase key that the attribute's `with_field` takes.

  Attributes:
    optional: Whether the field may be unset.
  """

  optional: bool

  def __init__(
      self, name: str, expected: ExpectedTypes, *, optional: bool
  ) -> None:
    super().__init__(name, expected)
    self.optional = optional

  def replace(
      self,
      owner: JsirNode,
      index: int | None,
      old: JsirNode,
      staged: Staged,
      graveyard: Graveyard,
  ) -> JsirNodeAttrInterface | None:
    assert isinstance(owner, JsirNodeAttrInterface)
    return owner.with_field(self.name, staged.single_result())

  def remove(
      self,
      owner: JsirNode,
      index: int | None,
      old: JsirNode,
      graveyard: Graveyard,
  ) -> JsirNodeAttrInterface | None:
    _check_removable(self, self.optional)
    assert isinstance(owner, JsirNodeAttrInterface)
    return owner.with_field(self.name, None)


# =============================================================================
# Mutations
# =============================================================================


def _get_storage(owner: JsirNode, key: str) -> FieldStorage:
  """Returns how `owner` holds the field `key` (camelCase or snake_case)."""
  field = owner.FIELDS.get(key)
  json_key = field.name if field is not None else key
  storage = owner.FIELD_STORAGE.get(json_key)
  if storage is None:
    raise TypeError(f'{type(owner).__name__} has no child field {key!r}.')
  return storage


def _get_location(node: JsirNode) -> ir.Location:
  """Returns the location of `node`, or of the nearest op holding it."""
  return node.location if isinstance(node, ir.OpView) else ir.Location.unknown()


def replace_child(
    owner: JsirNode,
    key: str,
    index: int | None,
    old: JsirNode,
    build: BuildFn[BuildResult],
    graveyard: Graveyard,
    *,
    multiple: bool = False,
) -> tuple[list[BuiltNode], JsirNodeAttrInterface | None]:
  """Replaces the child `old` of `owner` with the node(s) that `build` builds.

  Args:
    owner: The parent node.
    key: The field of `owner` holding `old`.
    index: The index of `old` in a list field, or None.
    old: The child to replace.
    build: The build callback.
    graveyard: Receives the ops of `old`.
    multiple: Whether `build` may return several nodes (list fields only).

  Returns:
    The built nodes, and the new attribute of `owner` if it is an attribute
    (see `FieldStorage`).

  Raises:
    ValueError: If `multiple` is set for a field that is not a list, or
      `index` is not a valid index of a list field. The tree is left
      untouched.
  """
  storage = _get_storage(owner, key)
  if multiple and not storage.is_list:
    raise ValueError(f'Field {key!r} is not a list.')
  if multiple or (storage.is_list and index is not None):
    # Checked before `build` runs: a failed splice would leave the tree
    # half-mutated.
    length = storage.length(owner)
    if (
        not isinstance(index, int)
        or isinstance(index, bool)
        or not 0 <= index < length
    ):
      raise ValueError(
          f'Expected an index in [0, {length}) of field {key!r}, got'
          f' {index!r}.'
      )
  loc = (
      _get_location(old)
      if isinstance(old, ir.OpView)
      else _get_location(owner)
  )
  staged = stage(build, storage, loc=loc, replaced=old, allow_list=multiple)
  if (
      not multiple
      and isinstance(old, JsirNodeAttrInterface)
      and staged.results == [old]
  ):
    # Attributes are uniqued values, so an equal attribute is `old` itself:
    # there is nothing to replace.
    return staged.results, None
  try:
    if multiple:
      # Insert the new nodes after `old`, then remove `old`'s entry and bury
      # its ops, except those that `build` moved into the new nodes.
      storage.insert(owner, index + 1, staged)
      storage.remove_entry(owner, index)
      graveyard.bury(staged.buried())
      return staged.results, None
    return staged.results, storage.replace(
        owner, index, old, staged, graveyard
    )
  except BaseException:
    staged.discard()
    raise


def insert_children(
    owner: JsirNode,
    key: str,
    index: int,
    build: BuildFn[BuildResult],
) -> tuple[list[BuiltNode], JsirNodeAttrInterface | None]:
  """Inserts the node(s) that `build` builds at `index` of a list field.

  Args:
    owner: The parent node.
    key: The list field of `owner`.
    index: Where to insert the nodes.
    build: The build callback.

  Returns:
    The built nodes, and the new attribute of `owner` if it is an attribute
    (see `FieldStorage`).
  """
  storage = _get_storage(owner, key)
  if not storage.is_list:
    raise ValueError(f'Field {key!r} is not a list.')
  staged = stage(build, storage, loc=_get_location(owner), allow_list=True)
  return staged.results, storage.insert(owner, index, staged)


def remove_child(
    owner: JsirNode,
    key: str,
    index: int | None,
    old: JsirNode,
    graveyard: Graveyard,
) -> JsirNodeAttrInterface | None:
  """Removes the child `old` of `owner`.

  Args:
    owner: The parent node.
    key: The field of `owner` holding `old`.
    index: The index of `old` in a list field, or None.
    old: The child to remove.
    graveyard: Receives the ops of `old`.

  Returns:
    The new attribute of `owner` if it is an attribute (see `FieldStorage`).
  """
  check_not_building()
  return _get_storage(owner, key).remove(owner, index, old, graveyard)
