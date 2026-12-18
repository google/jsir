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

"""Runtime base classes, registries, and decorators for generated AST nodes."""

from __future__ import annotations

from collections.abc import Callable
import dataclasses
import enum
import types
import typing
from typing import Any, ClassVar, Self

# Registry mapping ESTree node 'type' -> concrete Python dataclass.
#
# Abstract bases (`Expression`, `Statement`, ...) are deliberately absent: no
# JSON node ever reports `"type": "Expression"`, so they can never be a
# deserialization target.
NODE_REGISTRY: dict[str, type[AstNodeBase]] = {}

# Registry mapping node class name -> NodeMeta. Unlike NODE_REGISTRY this also
# covers the abstract bases, so alias/visitor-key lookups work for them too.
AST_METADATA: dict[str, NodeMeta] = {}


class AstEnum(str, enum.Enum):
  """Base for the generated ESTree enums.

  Deriving from `str` means a member is usable anywhere its raw spelling is,
  so `node.operator == '+'` stays true and existing string-based code keeps
  working. The `__str__` / `__format__` overrides undo the Python 3.11 change
  that made `f'{SomeEnum.MEMBER}'` render as `'SomeEnum.MEMBER'` rather than
  the raw value.
  """

  def __str__(self) -> str:
    return str(self.value)

  def __format__(self, format_spec: str) -> str:
    return format(self.value, format_spec)


def _coerce_enum(value: Any, enum_cls: type[AstEnum]) -> Any:
  """Converts a raw ESTree spelling into its enum member.

  Args:
    value: The field value, typically a plain `str` straight out of JSON.
    enum_cls: The enum class declared for the field.

  Returns:
    The matching enum member, or `value` unchanged if it is not a string or
    not a spelling this enum knows about. Unknown spellings are kept verbatim
    for hand-written constructions; `from_json()` rejects them, like C++.
  """
  if isinstance(value, enum_cls) or not isinstance(value, str):
    return value
  try:
    return enum_cls(value)
  except ValueError:
    return value


def _unwrap_optional(tp: Any) -> tuple[tuple[Any, ...], bool]:
  """Splits a field type annotation into its non-None members and optionality."""
  if typing.get_origin(tp) in (types.UnionType, typing.Union):
    args = typing.get_args(tp)
    non_none = tuple(a for a in args if a is not types.NoneType)
    return non_none, (len(non_none) != len(args))
  return (tp,), False


@dataclasses.dataclass(frozen=True)
class FieldMeta:
  """Describes one field of a node, derived from its dataclass field."""

  name: str  # Key used in ESTree / Babel JSON.
  py_name: str  # Attribute name on the dataclass.
  is_child_node: bool  # Whether traverse() descends into this field.
  is_list: bool
  is_optional: bool


@dataclasses.dataclass(frozen=True)
class NodeMeta:
  """Describes a generated node class, derived at class-creation time."""

  type_name: str
  visitor_keys: tuple[str, ...]
  fields: dict[str, FieldMeta]
  aliases: frozenset[str]
  is_concrete: bool  # False for abstract bases such as `Expression`.


# Metadata keys produced by @babel/parser that have no AST fields in Python.
_IGNORED_JSON_KEYS: frozenset[str] = frozenset({
    'comments',
    'errors',
    'filename',
    'index',
    'innerComments',
    'leadingComments',
    'method',
    'range',
    'tokens',
    'trailingComments',
})


def _json_value(value: Any) -> Any:
  """Converts one field value to its JSON representation."""
  if isinstance(value, AstNodeBase):
    return value.to_json()
  if isinstance(value, AstEnum):
    # Export the raw ESTree spelling ('+'), not the member.
    return value.value
  if isinstance(value, list):
    return [_json_value(item) for item in value]
  return value


@dataclasses.dataclass(kw_only=True)
class AstNodeBase:
  """Runtime base class for all generated ESTree/Babel AST nodes.

  Provides metadata ClassVars, enum coercion, dynamic field accessors, and
  lossless `from_json` / `to_json` serialization. Generated AST nodes inherit
  from `Node(AstNodeBase)`, which adds the schema's root `Node` fields.

  Attributes and visitor keys are snake_case (`super_class`), while ESTree /
  Babel JSON keys are camelCase (`superClass`). Serialization translates
  between the two, and the JSON names also work as attribute aliases.
  """

  # pylint: disable=invalid-name
  NODE_TYPE: ClassVar[str] = 'Node'
  VISITOR_KEYS: ClassVar[tuple[str, ...]] = ()
  ALIASES: ClassVar[frozenset[str]] = frozenset({'Node'})
  JSON_TO_PY_FIELD: ClassVar[dict[str, str]] = {}
  PY_TO_JSON_FIELD: ClassVar[dict[str, str]] = {}
  ENUM_FIELDS: ClassVar[dict[str, type[AstEnum]]] = {}
  # Whether the JSON carries a `type` key. False only for helpers such as
  # `Position` or `SourceLocation`, which `from_json()` builds from the
  # annotation of the field that holds them.
  HAS_TYPE: ClassVar[bool] = True
  # pylint: enable=invalid-name

  def __post_init__(self) -> None:
    """Upgrades raw ESTree spellings to enum members.

    Runs for every subclass, since dataclasses call the inherited
    `__post_init__`. This is the single coercion point: it covers both
    `from_json()` and hand-written constructions such as
    `BinaryExpression(operator='+', ...)`.
    """
    for name, enum_cls in self.ENUM_FIELDS.items():
      value = getattr(self, name)
      coerced = _coerce_enum(value, enum_cls)
      if coerced is not value:
        setattr(self, name, coerced)

  @property
  def type(self) -> str:
    """ESTree discriminator. Mirrors `JsNode::node_type()` in the C++ header."""
    return self.NODE_TYPE

  def _resolve_py_key(self, key: str) -> str:
    return self.JSON_TO_PY_FIELD.get(key, key)

  def get_field(self, key: str) -> Any:
    """Returns the field value for the given JSON or Python field name."""
    return getattr(self, self._resolve_py_key(key), None)

  def set_field(self, key: str, value: Any) -> None:
    """Sets the field value for the given JSON or Python field name."""
    setattr(self, self._resolve_py_key(key), value)

  def replace_in_list(
      self, list_key: str, index: int, value: AstNodeBase | None
  ) -> None:
    """Replaces the element at `index` in the list field `list_key`."""
    getattr(self, self._resolve_py_key(list_key))[index] = value

  def remove_from_list(self, list_key: str, index: int) -> None:
    """Removes the element at `index` from the list field `list_key`."""
    del getattr(self, self._resolve_py_key(list_key))[index]

  def __getattr__(self, name: str) -> Any:
    """Allows reading a field by its JSON name.

    Attributes are snake_case and escape Python keywords, whereas the JSON keys
    are camelCase, so e.g. `node.superClass` reads `node.super_class` and
    `getattr(node, 'async')` reads `node.async_`. Only called when normal
    attribute lookup fails, so it costs nothing for the Python names.

    Args:
      name: The attribute that normal lookup did not find.

    Returns:
      The value of the field whose JSON name is `name`.

    Raises:
      AttributeError: `name` is not the JSON name of any field.
    """
    py_name = self.JSON_TO_PY_FIELD.get(name)
    if py_name and py_name != name:
      return getattr(self, py_name)
    raise AttributeError(
        f'{type(self).__name__!r} object has no attribute {name!r}'
    )

  def __setattr__(self, name: str, value: Any) -> None:
    """Allows writing a field by its JSON name, mirroring `__getattr__`.

    Without this, `node.superClass = x` would silently create a new attribute
    instead of updating `node.super_class`, and `to_json()` would ignore it.

    Args:
      name: The Python or JSON name of the attribute to set.
      value: The new value.
    """
    super().__setattr__(self.JSON_TO_PY_FIELD.get(name, name), value)

  @classmethod
  def from_json(cls, data: Any) -> Self:
    """Converts ESTree / Babel JSON into generated dataclasses.

    Like C++ `FromJson()` in `ast_from_json.generated.cc`, the conversion is
    driven by the declared type: `data` must be a `cls`, and each field is
    converted by its annotation. For example, `Node.from_json()` accepts any
    node, like `JsNode::FromJson()`.

    Args:
      data: A JSON object.

    Returns:
      The converted node.

    Raises:
      ValueError: If `data` contains an unknown AST node type, an unmodeled AST
        field, a node where the field type does not allow it, or a JSON value
        of the wrong kind (e.g. a number in a `str` field).
    """
    return _convert_node(data, (cls,), cls.__name__)

  def to_json(self) -> dict[str, Any]:
    """Recursively converts this node back into ESTree / Babel JSON."""
    result: dict[str, Any] = {'type': self.type} if self.HAS_TYPE else {}
    py_to_json = self.PY_TO_JSON_FIELD
    for f in dataclasses.fields(self):
      value = getattr(self, f.name)
      if value is None:
        continue
      result[py_to_json.get(f.name, f.name)] = _json_value(value)
    return result


def _type_names(types_: tuple[type[AstNodeBase], ...]) -> str:
  return ' | '.join(tp.__name__ for tp in types_)


def _convert_value(value: Any, annotation: Any, where: str) -> Any:
  """Converts one JSON value by its declared type, like the C++ converters.

  Args:
    value: The JSON value.
    annotation: The resolved type annotation of the field (or list element).
    where: The location of `value`, for error messages (e.g. `Program.body`).

  Returns:
    The converted value.

  Raises:
    ValueError: If `value` does not match `annotation`.
  """
  member_types, is_optional = _unwrap_optional(annotation)
  if value is None:
    if is_optional or annotation is Any:
      return None
    raise ValueError(f'{where}: JSON is null.')

  node_types = tuple(
      tp
      for tp in member_types
      if isinstance(tp, type) and issubclass(tp, AstNodeBase)
  )
  if node_types:
    if len(node_types) != len(member_types):
      raise TypeError(f'{where}: unsupported annotation {annotation!r}.')
    return _convert_node(value, node_types, where)

  if len(member_types) != 1:
    raise TypeError(f'{where}: unsupported annotation {annotation!r}.')
  member_type = member_types[0]

  if typing.get_origin(member_type) is list:
    if not isinstance(value, list):
      raise ValueError(f'{where}: JSON is not an array.')
    (element_type,) = typing.get_args(member_type) or (Any,)
    return [
        _convert_value(item, element_type, f'{where}[{index}]')
        for index, item in enumerate(value)
    ]
  return _convert_scalar(value, member_type, where)


# JSON has no literal for non-finite numbers, so the AST bridges spell them as
# strings. Mirrors `JsonToDouble()` in `ast_from_json_utils.h`.
_NON_FINITE_NUMBER_SPELLINGS = frozenset({'Infinity', '-Infinity', 'NaN'})


def _convert_scalar(value: Any, annotation: Any, where: str) -> Any:
  """Checks the JSON kind of a non-node value, like `ast_from_json_utils.h`.

  Args:
    value: The JSON value. It is not None.
    annotation: The resolved type of the field, without `None` and `list`.
    where: The location of `value`, for error messages.

  Returns:
    `value`, or the enum member for an `AstEnum` field.

  Raises:
    ValueError: If `value` has the wrong JSON kind, or is not a member of the
      enum.
    TypeError: If `annotation` is not a supported field type.
  """
  if annotation is Any:
    return value
  if annotation is str:
    if not isinstance(value, str):
      raise ValueError(f'{where}: JSON is not a string.')
    return value
  if annotation is bool:
    if not isinstance(value, bool):
      raise ValueError(f'{where}: JSON is not a boolean.')
    return value
  if annotation is int:
    if isinstance(value, bool) or not isinstance(value, int):
      raise ValueError(f'{where}: JSON is not an integer.')
    return value
  if annotation is float:
    if isinstance(value, str):
      if value not in _NON_FINITE_NUMBER_SPELLINGS:
        raise ValueError(f'{where}: JSON is not a number: {value!r}.')
      return value
    if isinstance(value, bool) or not isinstance(value, (int, float)):
      raise ValueError(f'{where}: JSON is not a number.')
    return value
  if isinstance(annotation, type) and issubclass(annotation, AstEnum):
    if not isinstance(value, str):
      raise ValueError(f'{where}: JSON is not a string.')
    try:
      return annotation(value)
    except ValueError:
      raise ValueError(
          f'{where}: {value!r} is not a valid {annotation.__name__}.'
      ) from None
  if typing.get_origin(annotation) is dict:
    if not isinstance(value, dict):
      raise ValueError(f'{where}: JSON is not an object.')
    return value
  raise TypeError(f'{where}: unsupported annotation {annotation!r}.')


def _convert_node(
    value: Any, node_types: tuple[type[AstNodeBase], ...], where: str
) -> Any:
  """Converts a JSON object into one of `node_types`, like `JsX::FromJson()`.

  Args:
    value: The JSON value. It is not None.
    node_types: The AST classes that the field allows.
    where: The location of `value`, for error messages.

  Returns:
    The converted node.

  Raises:
    ValueError: If `value` is not an object of one of `node_types`.
  """
  if not isinstance(value, dict):
    raise ValueError(
        f'{where}: expected {_type_names(node_types)}, got a JSON'
        f' {type(value).__name__}.'
    )
  node_type = value.get('type')
  if isinstance(node_type, str):
    target_cls = NODE_REGISTRY.get(node_type)
    if target_cls is None:
      raise ValueError(f'{where}: Unknown AST node type: {node_type!r}.')
    if not issubclass(target_cls, node_types):
      raise ValueError(
          f'{where}: expected {_type_names(node_types)}, got {node_type}.'
      )
  else:
    # Helpers such as `Position` have no `type` key. Like C++, the field type
    # names the class to build.
    typeless_types = [tp for tp in node_types if not tp.HAS_TYPE]
    if len(typeless_types) != 1:
      raise ValueError(
          f'{where}: expected {_type_names(node_types)}, got a JSON object'
          ' without a `type`.'
      )
    target_cls = typeless_types[0]

  # `localns={}` resolves the string annotations of `ast_base` in the module
  # globals only. With the class namespace, `type` would be the `type` property.
  field_types = typing.get_type_hints(target_cls, localns={})
  fields = {f.name: f for f in dataclasses.fields(target_cls)}
  init_kwargs: dict[str, Any] = {}
  for key, item in value.items():
    if key == 'type' and target_cls.HAS_TYPE:
      continue
    py_key = target_cls.JSON_TO_PY_FIELD.get(key, key)
    if py_key in fields:
      init_kwargs[py_key] = _convert_value(
          item, field_types[py_key], f'{target_cls.NODE_TYPE}.{key}'
      )
    elif key not in _IGNORED_JSON_KEYS:
      raise ValueError(f'Unmodeled AST field: {target_cls.NODE_TYPE}.{key}')

  # Tolerate partial ASTs: a required field missing from the JSON falls back to
  # an empty list or None rather than raising from the constructor.
  for name, f in fields.items():
    if name in init_kwargs:
      continue
    if (
        f.default is dataclasses.MISSING
        and f.default_factory is dataclasses.MISSING
    ):
      member_types, _ = _unwrap_optional(field_types[name])
      is_list = any(typing.get_origin(tp) is list for tp in member_types)
      init_kwargs[name] = [] if is_list else None

  return target_cls(**init_kwargs)


def _derive_node_metadata(cls: type[AstNodeBase], is_concrete: bool) -> None:
  """Fills in everything a generated class body would otherwise spell out.

  A class body therefore never declares `NODE_TYPE` (always the class name),
  `ALIASES` (every AST class on the MRO), the JSON field-name maps (recovered
  from each field's `json_name` metadata) or `ENUM_FIELDS` (recovered by
  inspecting each field's type annotation for `AstEnum` subclasses).

  Args:
    cls: The freshly created AST dataclass.
    is_concrete: Whether the node has a concrete ESTree `type` string.
  """
  cls.NODE_TYPE = cls.__name__
  cls.ALIASES = frozenset(
      base.__name__
      for base in cls.__mro__
      if base not in (object, AstNodeBase) and issubclass(base, AstNodeBase)
  )

  json_to_py: dict[str, str] = {}
  py_to_json: dict[str, str] = {}
  enum_fields: dict[str, type[AstEnum]] = {}
  field_metas: dict[str, FieldMeta] = {}
  for f in dataclasses.fields(cls):
    json_name = f.metadata.get('json_name', f.name)
    if json_name != f.name:
      json_to_py[json_name] = f.name
      py_to_json[f.name] = json_name
    non_none_types, is_optional = _unwrap_optional(f.type)
    enum_cls = next(
        (
            tp
            for tp in non_none_types
            if isinstance(tp, type) and issubclass(tp, AstEnum)
        ),
        None,
    )
    if enum_cls is not None:
      enum_fields[f.name] = enum_cls
    field_metas[json_name] = FieldMeta(
        name=json_name,
        py_name=f.name,
        is_child_node=f.name in cls.VISITOR_KEYS,
        is_list=any(typing.get_origin(tp) is list for tp in non_none_types),
        is_optional=is_optional,
    )
  cls.JSON_TO_PY_FIELD = json_to_py
  cls.PY_TO_JSON_FIELD = py_to_json
  cls.ENUM_FIELDS = enum_fields

  AST_METADATA[cls.NODE_TYPE] = NodeMeta(
      type_name=cls.NODE_TYPE,
      visitor_keys=cls.VISITOR_KEYS,
      fields=field_metas,
      aliases=cls.ALIASES,
      is_concrete=is_concrete,
  )


def register_ast_node(
    *visitor_keys: str,
    has_type: bool = True,
) -> Callable[[type[AstNodeBase]], type[AstNodeBase]]:
  """Declares a concrete node: sets its visitor keys and registers it.

  Usage mirrors Babel's `VISITOR_KEYS` table, with the traversal order given
  by the argument order:

      @register_ast_node('left', 'right')
      @dataclass(kw_only=True)
      class BinaryExpression(Expression): ...

  Args:
    *visitor_keys: Python attribute names that `traverse()` descends into, in
      traversal order. Pass none for a leaf node.
    has_type: Whether the JSON carries a `type` key. False for helpers such as
      `Position`, which are then left out of NODE_REGISTRY.

  Returns:
    A decorator that finishes setting up the class.
  """

  def decorate(cls: type[AstNodeBase]) -> type[AstNodeBase]:
    cls.VISITOR_KEYS = visitor_keys
    cls.HAS_TYPE = has_type
    _derive_node_metadata(cls, is_concrete=True)
    if has_type:
      NODE_REGISTRY[cls.NODE_TYPE] = cls
    return cls

  return decorate


def register_abstract_ast_node(
    *visitor_keys: str,
) -> Callable[[type[AstNodeBase]], type[AstNodeBase]]:
  """Declares an abstract base, deliberately leaving it out of NODE_REGISTRY.

  `Expression`, `Statement`, `Pattern` and friends exist only to group nodes
  and to supply `ALIASES` entries. They have no ESTree `type` string of their
  own, so they must never be reachable by `from_json()`.

  Args:
    *visitor_keys: Python attribute names that `traverse()` descends into, in
      traversal order. Pass none for a pure grouping class.

  Returns:
    A decorator that finishes setting up the class.
  """

  def decorate(cls: type[AstNodeBase]) -> type[AstNodeBase]:
    cls.VISITOR_KEYS = visitor_keys
    _derive_node_metadata(cls, is_concrete=False)
    return cls

  return decorate
