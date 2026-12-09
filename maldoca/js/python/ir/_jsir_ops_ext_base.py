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

"""Base classes, mixins, and helpers for JSIR/JSHIR Python operations."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
import re
import sys
from typing import ClassVar, Self, TYPE_CHECKING, TypeVar

from mlir import ir

from maldoca.js.python.ast import ast_base

# Also imported so its decorators populate `ast_base.AST_METADATA`.
from maldoca.js.python.ast import ast_generated
from . import _jsir_ops_gen
from ._ods_common import _cext as _ods_cext

if TYPE_CHECKING:
  # `_jsir_mutation` imports this module.
  from . import _jsir_mutation  # pylint: disable=g-bad-import-order,g-import-not-at-top

_CAMEL_TO_SNAKE_RE = re.compile(r'(?<!^)(?=[A-Z])')


def _camel_to_snake(name: str) -> str:
  return _CAMEL_TO_SNAKE_RE.sub('_', name).lower()


class JsirObject:
  """Base class for all generated JSIR and JSHIR op and attribute classes.

  The IR counterpart of `ast_base.AstNodeBase`: every class defined in
  ast_def.textproto that the IR represents, whether an AST node or a plain
  object (e.g. `JsirSymbolIdAttr`, a reference to a symbol),
  has a class that derives from it. Those that mirror AST nodes derive from
  `JsirNode`:

      JsirObject                  typed_<field>, get_field()
        |- JsirNode               NODE_TYPE, ALIASES, VISITOR_KEYS, node_type
        |    |- JsirNodeOpInterface     ops that mirror AST nodes
        |    |    |- Jsir*OpInterface   e.g. JsirExpressionOpInterface
        |    |- JsirNodeAttrInterface   attributes that mirror AST nodes
        |- plain objects          e.g. JsirSymbolIdAttr,
                                  JsirTemplateElementValueOp
  """

  # The fields of the AST class of the same type, keyed by both their camelCase
  # JSON name and their snake_case Python name. Set by `register_jsir_operation`
  # and `register_jsir_attr`.
  FIELDS: ClassVar[dict[str, ast_base.FieldMeta]] = {}
  # How the node holds each field in `VISITOR_KEYS`, keyed by camelCase name;
  # used for mutation. Set by `register_jsir_operation` and
  # `register_jsir_attr`, from the same field storages as `VISITOR_KEYS`.
  FIELD_STORAGE: ClassVar[Mapping[str, _jsir_mutation.FieldStorage]] = {}
  # The name and kind of each ODS operand definition of an op class, in ODS
  # order; used for mutation. Set by `register_jsir_operation`; empty for
  # attributes and ops without operands.
  OPERAND_GROUPS: ClassVar[_jsir_mutation.OperandGroups] = ()

  @classmethod
  def py_field_name(cls, key: str) -> str:
    """Returns the snake_case AST attribute name of field `key`.

    E.g. `'superClass'` -> `'super_class'` and `'async'` -> `'async_'`, the
    names that `AstNodePath.key` uses for the Python AST.

    Args:
      key: A camelCase JSON or snake_case Python field name.
    """
    field = cls.FIELDS.get(key)
    return field.py_name if field is not None else key

  def get_field(self, key: str) -> TypedFieldValue:
    """Returns the value of field `key`, like `AstNodeBase.get_field`.

    Reads the `typed_<field>` property of the field, so that
    `AbstractNodePath.is_type(**expected_props)` and traversal read fields of
    ops and attributes the same way they read fields of AST nodes.

    Args:
      key: A camelCase JSON field name (e.g. an entry of `VISITOR_KEYS`) or the
        snake_case Python name of the AST field (e.g. `'super_class'`).

    Returns:
      The field's child op(s) or attribute(s), its scalar value, or None if the
      field is unset or this class has no `typed_<field>` property for it.
    """
    field = self.FIELDS.get(key)
    json_key = field.name if field is not None else key
    typed_attr = f'typed_{_camel_to_snake(json_key)}'
    if hasattr(type(self), typed_attr):
      return getattr(self, typed_attr)
    return None


class JsirNode(JsirObject):
  """Base class for all JSIR and JSHIR classes that mirror AST nodes.

  The IR counterpart of the AST node interface that traversal relies on
  (`traverse_shared.TraversableNode`). Op classes that mirror AST nodes derive
  from it through `JsirNodeOpInterface`, and attribute classes that mirror AST
  nodes (e.g. `JsirIdentifierAttr`) through `JsirNodeAttrInterface`.
  """

  # Set by `register_jsir_operation` and `register_jsir_attr`. Unlike
  # `AstNodeBase.NODE_TYPE`, which keeps the raw spelling of node types missing
  # from the schema, every op and attribute represents a node type in the
  # schema, so this is always a `NodeType`.
  NODE_TYPE: ClassVar[ast_generated.NodeType] = ast_generated.NodeType.NODE
  ALIASES: ClassVar[frozenset[str]] = frozenset()
  VISITOR_KEYS: ClassVar[tuple[str, ...]] = ()

  # Not named `type`, which `ir.Attribute` already defines (the attribute's
  # MLIR type).
  @property
  def node_type(self) -> ast_generated.NodeType:
    return self.NODE_TYPE


class JsirNodeOpInterface(JsirNode):
  """Base class for all JSIR and JSHIR ops that mirror AST nodes.

  Every generated op class that mirrors an AST node (e.g.
  `JsirBinaryExpressionOp`) and every generated op interface (e.g.
  `JsirExpressionOpInterface`) derives from it, so `isinstance(x,
  JsirNodeOpInterface)` tells whether `x` is an op node, as opposed to an
  attribute node (`JsirNodeAttrInterface`), an op for a plain object (e.g.
  `JsirTemplateElementValueOp`), or an op that doesn't mirror an AST node at
  all (e.g. a region terminator). It stands for the root `Node` type, which has
  no op interface of its own.

  Op classes also derive from their tblgen class, an `ir.OpView`; see
  `register_jsir_operation`.
  """


class JsirNodeAttrInterface(JsirNode):
  """Base class for all JSIR attributes that mirror AST nodes.

  Some AST nodes map to attributes rather than ops, e.g. the `id` of a
  `FunctionDeclaration` (a `JsirIdentifierAttr`). Their attribute classes
  derive from it, so `isinstance(x, JsirNodeAttrInterface)` tells whether `x`
  is an attribute node, as opposed to an op node (`JsirNodeOpInterface`), a
  plain-object attribute (e.g. `JsirSymbolIdAttr`), or an attribute
  that doesn't mirror an AST node at all (e.g. an `ir.StringAttr`).

  Attribute classes also derive from their class bound in C++, an
  `ir.Attribute`; see `register_jsir_attr`. Unlike ops, attributes are
  immutable values, held by the ops or attributes that use them.
  """

  def with_field(self, key: str, value: JsirNodeAttrInterface | None) -> Self:
    """Returns a copy of this attribute with child field `key` set to `value`.

    Attributes are immutable, so mutation replaces a child of an attribute by
    building a copy of it (see `_jsir_mutation.AttrChildField`), which the
    caller then stores in place of the original. astgen overrides this in the
    attribute classes whose `FIELD_STORAGE` has entries.

    Args:
      key: The camelCase name of a field in `FIELD_STORAGE`.
      value: The new child, or None to unset an optional field.

    Raises:
      TypeError: If this attribute has no child field `key`.
    """
    raise TypeError(f'{type(self).__name__} has no child field {key!r}.')


# The value of a `typed_<field>` property, or None if the field is unset: a
# child op or attribute or a list of them, or a scalar. Every op or attribute
# that a `typed_<field>` property returns is a generated class, i.e. a
# `JsirObject`: a `JsirNodeOpInterface` or `JsirNodeAttrInterface` if it
# mirrors an AST node, and otherwise a plain object (e.g.
# `JsirTemplateElementOp.typed_value`, a `JsirTemplateElementValueOp`).
TypedFieldValue = (
    JsirObject | Sequence[JsirObject | None] | str | float | bool | None
)


def _field_metadata(node_type: str) -> dict[str, ast_base.FieldMeta]:
  """Returns the AST fields of `node_type`, keyed by JSON and Python name."""
  fields = ast_base.AST_METADATA[node_type].fields.values()
  return {f.name: f for f in fields} | {f.py_name: f for f in fields}


_OpT = TypeVar('_OpT', bound=JsirObject)
_OpViewT = TypeVar('_OpViewT', bound=ir.OpView)
_AttrT = TypeVar('_AttrT', bound=ir.Attribute)


def _tblgen_base(op_cls: type[ir.OpView]) -> type[ir.OpView]:
  """Returns the tblgen class that `op_cls` extends.

  tblgen classes are the only classes on the MRO that define `OPERATION_NAME`
  in their own body.

  Args:
    op_cls: An op class that extends a tblgen class.
  """
  for base in op_cls.__mro__[1:]:
    if issubclass(base, ir.OpView) and 'OPERATION_NAME' in vars(base):
      return base
  raise TypeError(f'{op_cls.__name__} does not extend a tblgen op class.')


def _set_node_fields(
    cls: type[JsirObject],
    node_type: str,
    fields: Sequence[_jsir_mutation.FieldStorage],
) -> None:
  """Sets the node metadata of a class that `register_jsir_*` decorates.

  Args:
    cls: An op or attribute class.
    node_type: The AST class that `cls` mirrors.
    fields: How `cls` holds each field in `VISITOR_KEYS`, in `VISITOR_KEYS`
      order.

  Raises:
    TypeError: If `cls` mirrors a plain object but `fields` is not empty.
    ValueError: If `node_type` is not in the schema.
  """
  if issubclass(cls, JsirNode):
    cls.NODE_TYPE = ast_generated.NodeType(node_type)
    cls.ALIASES = ast_base.AST_METADATA[cls.NODE_TYPE].aliases
    cls.VISITOR_KEYS = tuple(field.name for field in fields)
    cls.FIELD_STORAGE = {field.name: field for field in fields}
  elif fields:
    raise TypeError(f'{cls.__name__} mirrors a plain object, with no children.')
  cls.FIELDS = _field_metadata(node_type)


def register_jsir_operation(
    node_type: str,
    fields: Sequence[_jsir_mutation.FieldStorage],
    *,
    operands: Sequence[tuple[str, _jsir_mutation.OperandGroupKind]] = (),
) -> Callable[[type[_OpViewT]], type[_OpViewT]]:
  """Declares an op class that extends and replaces its tblgen class.

  The op class replaces its tblgen class:
  - in the MLIR op registry (`register_operation(replace=True)`), so ops
    wrapped by the bindings (e.g. `op.opview`) use it; and
  - in its tblgen module (e.g. `_jsir_ops_gen.<Op>`), so tblgen builder
    functions and other lookups by name use it too.

  It sets `OPERAND_GROUPS` from `operands`. For ops that mirror AST nodes
  (`JsirNodeOpInterface` subclasses), it also sets `NODE_TYPE` (from
  `node_type`), `ALIASES` (from the AST class of the same node type), and
  `VISITOR_KEYS` and `FIELD_STORAGE` (from `fields`):

      @register_jsir_operation('BinaryExpression', [
          OperandField('left', (JsirExpressionOpInterface, JsirPrivateNameOp),
                       optional=False),
          OperandField('right', JsirExpressionOpInterface, optional=False),
      ], operands=[('left', SINGLE), ('right', SINGLE)])
      class JsirBinaryExpressionOp(
          _jsir_ops_gen.JsirBinaryExpressionOp, JsirExpressionOpInterface
      ): ...

  Ops for plain objects (e.g. `JsirTemplateElementValueOp`) subclass
  `JsirObject` instead, and get no node metadata.

  Args:
    node_type: The AST class that the op mirrors, e.g. `'BinaryExpression'`;
      for a node, stored as the matching `NodeType` member.
    fields: How the op holds each field that traversal descends into (see
      `_jsir_mutation.FieldStorage`), in traversal order: `VISITOR_KEYS` lists
      their names in this order, and `FIELD_STORAGE` maps each name to its
      storage. Empty for a leaf node or an op that doesn't mirror an AST node.
    operands: The name and kind of each ODS operand definition of the op (an
      operand group, e.g. `('arguments', VARIADIC)`), in ODS order, which
      locate a field's operands among the op's operands. Unlike `fields`, they
      include the operands that traversal doesn't descend into, and list each
      operand of a field held by several (see `_jsir_mutation.SplitField`).

  Returns:
    A decorator that finishes setting up the class.
  """

  def decorate(op_cls: type[_OpViewT]) -> type[_OpViewT]:
    tblgen_cls = _tblgen_base(op_cls)
    tblgen_module = sys.modules[tblgen_cls.__module__]
    _ods_cext.register_operation(
        getattr(tblgen_module, '_Dialect'), replace=True
    )(op_cls)
    setattr(tblgen_module, tblgen_cls.__name__, op_cls)
    if issubclass(op_cls, JsirObject):
      # Raises ValueError if `node_type` is not in the schema.
      _set_node_fields(op_cls, node_type, fields)
      op_cls.OPERAND_GROUPS = tuple(operands)
    return op_cls

  return decorate


def _nanobind_attr_base(attr_cls: type[ir.Attribute]) -> type[ir.Attribute]:
  """Returns the attribute class bound in C++ that `attr_cls` extends.

  Bound attribute classes (`mlir_attribute_subclass`) are the only classes on
  the MRO that define `get_static_typeid` in their own body.

  Args:
    attr_cls: An attribute class that extends a bound attribute class.
  """
  for base in attr_cls.__mro__[1:]:
    if issubclass(base, ir.Attribute) and 'get_static_typeid' in vars(base):
      return base
  raise TypeError(f'{attr_cls.__name__} does not extend a bound attribute.')


def register_jsir_attr(
    node_type: str,
    fields: Sequence[_jsir_mutation.FieldStorage],
) -> Callable[[type[_AttrT]], type[_AttrT]]:
  """Declares an attribute class that extends and replaces its bound class.

  Some AST nodes map to attributes rather than ops, e.g. the `id` of a
  `FunctionDeclaration` (a `JsirIdentifierAttr`) or the non-computed `property`
  of a `MemberExpression`. Their attribute classes subclass
  `JsirNodeAttrInterface`, so that traversal visits them like ops. Plain
  objects such as a symbol reference (`JsirSymbolIdAttr`) also get attribute
  classes, which subclass `JsirObject` instead.

  Like `register_jsir_operation` for ops, the attribute class replaces the
  class bound in C++ (e.g. `_jsir_ext.JsirIdentifierAttr`):
  - in the MLIR type caster registry (`register_type_caster(replace=True)`),
    so attributes downcast by the bindings (e.g. `op.attributes[...]` or an
    attribute's own attribute-valued properties) are instances of it; and
  - in the extension module, so lookups by name (e.g. `_jsir_ext.<Attr>.get`)
    use it too.

  For attributes that mirror AST nodes, it also sets `NODE_TYPE` (from
  `node_type`), `ALIASES` (from the AST class of the same node type), and
  `VISITOR_KEYS` and `FIELD_STORAGE` (from `fields`):

      @register_jsir_attr('PrivateName', [
          AttrChildField('id', _jsir_ext.JsirIdentifierAttr, optional=False),
      ])
      class JsirPrivateNameAttr(
          _jsir_ext.JsirPrivateNameAttr, JsirNodeAttrInterface
      ): ...

  Args:
    node_type: The AST class that the attribute mirrors, e.g. `'Identifier'`;
      for a node, stored as the matching `NodeType` member.
    fields: How the attribute holds each field that traversal descends into
      (`_jsir_mutation.AttrChildField`s), in traversal order; see
      `register_jsir_operation`. Empty for a plain object.

  Returns:
    A decorator that finishes setting up the class.
  """

  def decorate(attr_cls: type[_AttrT]) -> type[_AttrT]:
    bound_cls = _nanobind_attr_base(attr_cls)

    def cast(attr: ir.Attribute) -> ir.Attribute:
      # The registry also downcasts the attribute of a location (see
      # `RegisterLocationSafeTypeCaster` in attr_binder.h); keep those as is.
      if isinstance(attr, ir.Location):
        return attr
      return attr_cls(attr)

    ir.register_type_caster(bound_cls.get_static_typeid(), replace=True)(cast)
    setattr(sys.modules[bound_cls.__module__], bound_cls.__name__, attr_cls)
    if issubclass(attr_cls, JsirObject):
      # Raises ValueError if `node_type` is not in the schema.
      _set_node_fields(attr_cls, node_type, fields)
    return attr_cls

  return decorate


def _defining_op(value: ir.Value) -> ir.OpView | None:
  """Returns the op that defines `value`, or None if the value is unset.

  A value is unset if it is a block argument or is defined by `JsirNoneOp`.

  Args:
    value: An SSA value, e.g. an operand or an `*_region_end` argument.
  """
  owner = value.owner
  if not isinstance(owner, ir.OpView) or isinstance(
      owner, _jsir_ops_gen.JsirNoneOp
  ):
    return None
  return owner


def _check_op_type(
    opview: ir.OpView | None,
    expected_types: type[_OpT] | tuple[type[_OpT], ...],
) -> _OpT:
  """Returns `opview`, checking that it is set and one of `expected_types`."""
  if opview is None:
    raise ValueError('Expected a defining operation, got None.')
  if not isinstance(opview, expected_types):
    raise TypeError(f'Expected {expected_types}, got {type(opview).__name__}.')
  return opview


# Optional fields and nullable list elements have separate `_extract_optional_*`
# and `_extract_nullable_*` helpers, so the `_extract_*` helpers used for
# required fields have non-None return types.
def _extract_value_op(
    value: ir.Value,
    expected_types: type[_OpT] | tuple[type[_OpT], ...],
) -> _OpT:
  """Like `_extract_optional_value_op`, but raises instead of returning None."""
  return _check_op_type(_defining_op(value), expected_types)


def _extract_optional_value_op(
    value: ir.Value | None,
    expected_types: type[_OpT] | tuple[type[_OpT], ...],
) -> _OpT | None:
  """Extracts and validates an SSA value's defining OpView, or None if unset."""
  opview = None if value is None else _defining_op(value)
  if opview is None:
    return None
  return _check_op_type(opview, expected_types)


def _extract_value_list_ops(
    values: Iterable[ir.Value] | None,
    expected_types: type[_OpT] | tuple[type[_OpT], ...],
) -> list[_OpT]:
  """Extracts and validates defining OpViews for a sequence of SSA values."""
  return [_extract_value_op(v, expected_types) for v in values or ()]


def _extract_nullable_value_list_ops(
    values: Iterable[ir.Value] | None,
    expected_types: type[_OpT] | tuple[type[_OpT], ...],
) -> list[_OpT | None]:
  """Like `_extract_value_list_ops`, but elements may be None."""
  return [_extract_optional_value_op(v, expected_types) for v in values or ()]


def _is_region_empty(region: ir.Region | None) -> bool:
  """Returns whether a region is None or has no ops in its first block."""
  return (
      region is None
      or len(region.blocks) == 0
      or len(region.blocks[0].operations) == 0
  )


def _get_region_block(region: ir.Region | None) -> ir.Block:
  """Returns a region's first block, which may be empty."""
  if region is None or len(region.blocks) == 0:
    raise ValueError('Region has no blocks.')
  return region.blocks[0]


def _get_region_last_op(region: ir.Region | None) -> ir.OpView:
  """Returns the last OpView in a region's first block."""
  operations = _get_region_block(region).operations
  if len(operations) == 0:
    raise ValueError('Region block is empty.')
  return operations[len(operations) - 1].opview


def _get_region_terminator(
    region: ir.Region | None, terminator_type: type[_OpViewT]
) -> _OpViewT:
  """Returns a region's last OpView, checking that it is a terminator_type."""
  last_op = _get_region_last_op(region)
  if not isinstance(last_op, terminator_type):
    raise TypeError(
        f'Expected {terminator_type.__name__} terminator, got '
        f'{type(last_op).__name__}.'
    )
  return last_op


def _get_expr_region_value(region: ir.Region | None) -> ir.Value:
  """Returns the expression value yielded by an ExprRegion."""
  end_op = _get_region_terminator(region, _jsir_ops_gen.JsirExprRegionEndOp)
  return end_op.argument


def _get_exprs_region_values(region: ir.Region | None) -> Sequence[ir.Value]:
  """Returns the expression values yielded by an ExprsRegion."""
  end_op = _get_region_terminator(region, _jsir_ops_gen.JsirExprsRegionEndOp)
  return end_op.arguments


def _get_stmt_region_op(region: ir.Region | None) -> ir.OpView | None:
  """Returns the statement or expression op held by a StmtRegion."""
  last_op = _get_region_last_op(region)
  if isinstance(last_op, _jsir_ops_gen.JsirExprRegionEndOp):
    return _defining_op(last_op.argument)
  return last_op


def _extract_expr_region_op(
    region: ir.Region | None,
    expected_types: type[_OpT] | tuple[type[_OpT], ...],
) -> _OpT:
  """Extracts the expression OpView yielded by a single-value ExprRegion."""
  return _extract_value_op(_get_expr_region_value(region), expected_types)


def _extract_optional_expr_region_op(
    region: ir.Region | None,
    expected_types: type[_OpT] | tuple[type[_OpT], ...],
) -> _OpT | None:
  """Like `_extract_expr_region_op`, but returns None if the field is unset."""
  if _is_region_empty(region):
    return None
  return _extract_optional_value_op(
      _get_expr_region_value(region), expected_types
  )


def _extract_exprs_region_ops(
    region: ir.Region | None,
    expected_types: type[_OpT] | tuple[type[_OpT], ...],
    *,
    optional: bool = False,
) -> list[_OpT]:
  """Extracts the expression OpViews yielded by a multi-value ExprsRegion."""
  if optional and _is_region_empty(region):
    return []
  return _extract_value_list_ops(
      _get_exprs_region_values(region), expected_types
  )


def _extract_nullable_exprs_region_ops(
    region: ir.Region | None,
    expected_types: type[_OpT] | tuple[type[_OpT], ...],
    *,
    optional: bool = False,
) -> list[_OpT | None]:
  """Like `_extract_exprs_region_ops`, but elements may be None."""
  if optional and _is_region_empty(region):
    return []
  return _extract_nullable_value_list_ops(
      _get_exprs_region_values(region), expected_types
  )


def _extract_stmt_region_op(
    region: ir.Region | None,
    expected_types: type[_OpT] | tuple[type[_OpT], ...],
) -> _OpT:
  """Extracts the statement or expression OpView from a single StmtRegion."""
  return _check_op_type(_get_stmt_region_op(region), expected_types)


def _extract_optional_stmt_region_op(
    region: ir.Region | None,
    expected_types: type[_OpT] | tuple[type[_OpT], ...],
) -> _OpT | None:
  """Like `_extract_stmt_region_op`, but returns None if the field is unset."""
  if _is_region_empty(region):
    return None
  opview = _get_stmt_region_op(region)
  if opview is None:
    return None
  return _check_op_type(opview, expected_types)


def _extract_stmts_region_ops(
    region: ir.Region | None,
    expected_types: type[_OpT] | tuple[type[_OpT], ...],
    *,
    optional: bool = False,
) -> list[_OpT]:
  """Extracts a region's top-level statement OpViews matching expected_types."""
  if optional and _is_region_empty(region):
    return []
  return [
      op.opview
      for op in _get_region_block(region).operations
      if isinstance(op.opview, expected_types)
  ]


# =============================================================================
# Helpers for fields described by `alternatives` in ast_def.textproto
# =============================================================================
#
# Most AST fields map one-to-one onto an operand or region of the same name.
# The fields of a few ops don't, so ast_def.textproto describes how they map
# (see `FieldDefPb.alternatives`), and `IrOpPythonPrinter` generates their
# `typed_<field>` properties from that.


def _check_optional_attr_type(
    attr: ir.Attribute | None,
    expected_types: type[_AttrT] | tuple[type[_AttrT], ...],
) -> _AttrT | None:
  """Returns `attr`, checking that it is unset or one of `expected_types`."""
  if attr is None:
    return None
  if not isinstance(attr, expected_types):
    raise TypeError(f'Expected {expected_types}, got {type(attr).__name__}.')
  return attr


def _check_attr_type(
    attr: ir.Attribute | None,
    expected_types: type[_AttrT] | tuple[type[_AttrT], ...],
) -> _AttrT:
  """Returns `attr`, checking that it is set and one of `expected_types`."""
  if attr is None:
    raise ValueError('Expected an attribute, got None.')
  return _check_optional_attr_type(attr, expected_types)


def _extract_attr_list(
    attr: ir.ArrayAttr | None,
    expected_types: type[_AttrT] | tuple[type[_AttrT], ...],
) -> list[_AttrT]:
  """Returns the elements of `attr` (none if unset), checking their types."""
  if attr is None:
    return []
  return [_check_attr_type(element, expected_types) for element in attr]


def _extract_computed_op_or_literal_attr(
    computed: ir.Value | None,
    computed_types: type[_OpT] | tuple[type[_OpT], ...],
    literal: ir.Attribute | None,
    literal_types: type[_AttrT] | tuple[type[_AttrT], ...],
) -> _OpT | _AttrT | None:
  """Extracts a field held by a computed operand or a literal attribute.

  E.g. an object property's key is held by its `computed_key` operand if the
  key is computed (`{[a]: 1}`), and otherwise by its `literal_key` attribute
  (`{a: 1}`).

  Args:
    computed: The computed operand, or None if unset.
    computed_types: The op types that `computed` can be defined by.
    literal: The literal attribute, or None if unset.
    literal_types: The attribute types that `literal` can be.

  Returns:
    The op defining `computed` if it is set, and otherwise `literal`.
  """
  if computed is not None:
    return _extract_optional_value_op(computed, computed_types)
  return _check_optional_attr_type(literal, literal_types)


def _extract_split_field(
    *slot_ops: _OpT | None,
    required: bool,
) -> _OpT | None:
  """Extracts a field held by whichever of several optional slots is set.

  E.g. a for statement's `init` is held by its `init_declaration` region if it
  is a `VariableDeclaration` (`for (let i = 0; ...)`), and otherwise by its
  `init_expression` region (`for (i = 0; ...)`). The op verifies that at most
  one slot is set (exactly one if the field is required).

  Args:
    *slot_ops: The op held by each slot, or None if the slot is unset.
    required: Whether the field is required, i.e. one slot must be set.

  Returns:
    The op held by the first slot that is set, or None if none is.

  Raises:
    ValueError: If `required` but no slot is set.
  """
  for op in slot_ops:
    if op is not None:
      return op
  if required:
    raise ValueError('None of the slots of a required field is set.')
  return None
