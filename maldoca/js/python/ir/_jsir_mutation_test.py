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

"""Tests for the JSIR mutation building blocks."""

import collections.abc
import inspect
import re
import typing

from absl.testing import absltest
from mlir import ir
from maldoca.js.python.ir import _jsir_ext
from maldoca.js.python.ir import _jsir_mutation as mutation
from maldoca.js.python.ir import _jsir_ops_ext_base as base
from maldoca.js.python.ir import conversion
from maldoca.js.python.ir import jshir
from maldoca.js.python.ir import jsir

# How the tblgen `__init__` adds each operand group to the op, in ODS order:
# `operands.append(x)`, `operands.extend(_get_op_results_or_values(x))`, or,
# for `AttrSizedOperandSegments` ops,
# `operands.append(_get_op_results_or_values(x))`.
_OPERAND_APPEND_RE = re.compile(
    r'operands\.(?:append|extend)\((?:_get_op_results?_or_values?\()?(\w+)'
)

_OpT = typing.TypeVar('_OpT', bound=ir.OpView)


def _tblgen_operand_kind(
    annotation: object,
) -> mutation.OperandGroupKind | None:
  """Returns the operand kind of a tblgen `__init__` parameter annotation.

  tblgen annotates operand parameters as `Value`, `Optional[Value]` or
  `Sequence[Value]`, and attribute parameters with attribute types.

  Args:
    annotation: The annotation of a tblgen `__init__` parameter.
  """
  if annotation is ir.Value:
    return mutation.SINGLE
  origin = typing.get_origin(annotation)
  args = typing.get_args(annotation)
  if origin is typing.Union and set(args) == {ir.Value, type(None)}:
    return mutation.OPTIONAL
  if origin is collections.abc.Sequence and args == (ir.Value,):
    return mutation.VARIADIC
  return None


def _tblgen_operand_groups(op_cls: type[ir.OpView]) -> mutation.OperandGroups:
  """Reads the operand groups of `op_cls` from its tblgen constructor.

  The kinds come from the annotations of the `__init__` parameters. The order
  comes from the order in which `__init__` adds them to the op, since tblgen
  makes optional operands keyword-only, which moves them in the signature.

  Args:
    op_cls: An op class that extends a tblgen class.

  Returns:
    The `(name, kind)` pairs of the operand groups of `op_cls`, in ODS order.
  """
  init = base._tblgen_base(op_cls).__init__  # pylint: disable=protected-access
  kinds = {}
  for param in inspect.signature(init).parameters.values():
    kind = _tblgen_operand_kind(param.annotation)
    if kind is not None:
      kinds[param.name] = kind
  names = _OPERAND_APPEND_RE.findall(inspect.getsource(init))
  if sorted(names) != sorted(kinds):
    raise AssertionError(
        f'Cannot read the operands of {op_cls.__name__}: {names} vs'
        f' {sorted(kinds)}.'
    )
  return tuple((name, kinds[name]) for name in names)


class JsirMutationTest(absltest.TestCase):

  ctx: ir.Context
  # Receives the ops that mutations remove, which `_print` erases. Erasing
  # them right away would leave the Python objects that still wrap them (e.g.
  # `binary.typed_left`) dangling; see `mutation.Graveyard`.
  graveyard: mutation.Graveyard

  def setUp(self) -> None:
    super().setUp()
    self.ctx = ir.Context()
    self.ctx.allow_unregistered_dialects = True
    jsir.register_dialects(self.ctx)
    self.enterContext(self.ctx)
    self.graveyard = mutation.Graveyard()

  def _parse(self, source: str) -> jsir.JsirFileOp:
    return conversion.parse_js_to_file_op(source, context=self.ctx)

  def _ops(self, file_op: jsir.JsirFileOp, op_type: type[_OpT]) -> list[_OpT]:
    ops: list[_OpT] = []

    def callback(op: ir.Operation) -> ir.WalkResult:
      if isinstance(op.opview, op_type):
        ops.append(op.opview)
      return ir.WalkResult.ADVANCE

    file_op.walk(callback)
    return ops

  def _single_op(self, file_op: jsir.JsirFileOp, op_type: type[_OpT]) -> _OpT:
    ops = self._ops(file_op, op_type)
    self.assertLen(ops, 1)
    return ops[0]

  def _print(self, file_op: jsir.JsirFileOp) -> str:
    """Flushes the graveyard, verifies `file_op` and prints it."""
    self.graveyard.flush()
    self.assertTrue(file_op.verify())
    return _jsir_ext.print_js(file_op.operation)

  # ===========================================================================
  # Operand groups and subtrees
  # ===========================================================================

  def test_operand_groups(self):
    groups = mutation._operand_groups  # pylint: disable=protected-access
    self.assertEqual(
        groups(jsir.JsirCallExpressionOp),
        (('callee', mutation.SINGLE), ('arguments', mutation.VARIADIC)),
    )
    self.assertEqual(
        groups(jsir.JsirReturnStatementOp), (('argument', mutation.OPTIONAL),)
    )
    self.assertEqual(groups(jsir.JsirIdentifierOp), ())
    # Ops that astgen doesn't generate a class for declare none.
    self.assertEqual(groups(jsir.JsirNoneOp), ())
    self.assertEqual(groups(jsir.JsirExprsRegionEndOp), ())

    # The groups that astgen declares match the tblgen constructors.
    num_checked = 0
    for module in (jsir, jshir):
      for name in dir(module):
        op_cls = getattr(module, name)
        if (
            isinstance(op_cls, type)
            and issubclass(op_cls, ir.OpView)
            and issubclass(op_cls, base.JsirObject)
        ):
          with self.subTest(op=name):
            self.assertEqual(groups(op_cls), _tblgen_operand_groups(op_cls))
          num_checked += 1
    self.assertGreater(num_checked, 100)

    file_op = self._parse('f(a, b); `x${a}y${b}z`;')
    operand_range = mutation._operand_range  # pylint: disable=protected-access
    range_cls = mutation._OperandRange  # pylint: disable=protected-access
    call = self._single_op(file_op, jsir.JsirCallExpressionOp)
    self.assertEqual(
        operand_range(call, 'arguments'),
        range_cls(start=1, length=2, segment=None),
    )
    template = self._single_op(file_op, jsir.JsirTemplateLiteralOp)
    self.assertEqual(
        operand_range(template, 'expressions'),
        range_cls(start=3, length=2, segment=1),
    )
    operand_group = mutation._operand_group  # pylint: disable=protected-access
    self.assertEqual(
        operand_group(template, 'expressions'),
        list(template.expressions),
    )

  def test_subtree_ops(self):
    file_op = self._parse('x + f(y);')
    statement = self._single_op(file_op, jsir.JsirExpressionStatementOp)
    self.assertEqual(
        [type(op).__name__ for op in mutation.subtree_ops(statement)],
        [
            'JsirIdentifierOp',
            'JsirIdentifierOp',
            'JsirIdentifierOp',
            'JsirCallExpressionOp',
            'JsirBinaryExpressionOp',
            'JsirExpressionStatementOp',
        ],
    )

  def test_subtree_ops_rejects_shared_values(self):
    module = ir.Module.create(ir.Location.unknown())
    with ir.InsertionPoint(module.body), ir.Location.unknown():
      a = jsir.JsirIdentifierOp('a')
      binary = jsir.JsirBinaryExpressionOp('+', a, a)
    with self.assertRaisesRegex(NotImplementedError, 'used 2 times'):
      mutation.subtree_ops(binary)

  # ===========================================================================
  # Operands
  # ===========================================================================

  def test_replace_operand(self):
    file_op = self._parse('a + b;')
    binary = self._single_op(file_op, jsir.JsirBinaryExpressionOp)
    nodes, _ = mutation.replace_child(
        binary,
        'left',
        None,
        binary.typed_left,
        lambda: jsir.JsirNumericLiteralOp(1.0),
        self.graveyard,
    )
    self.assertIsInstance(nodes[0], jsir.JsirNumericLiteralOp)
    self.assertEqual(self._print(file_op), '1 + b;')

  def test_replace_moves_and_clones_descendants(self):
    file_op = self._parse('a + b;')
    statement = self._single_op(file_op, jsir.JsirExpressionStatementOp)
    binary = statement.typed_expression
    mutation.replace_child(
        statement,
        'expression',
        None,
        binary,
        lambda: jsir.JsirBinaryExpressionOp(
            '*', binary.typed_right, mutation.clone(binary.typed_right)
        ),
        self.graveyard,
    )
    self.assertEqual(self._print(file_op), 'b * b;')

  def test_replace_moves_nested_descendants(self):
    # The moved call still uses `g` and `b`, which must count as their uses.
    file_op = self._parse('a - g(b);')
    statement = self._single_op(file_op, jsir.JsirExpressionStatementOp)
    binary = statement.typed_expression
    mutation.replace_child(
        statement,
        'expression',
        None,
        binary,
        lambda: jsir.JsirBinaryExpressionOp(
            '+', binary.typed_right, binary.typed_left
        ),
        self.graveyard,
    )
    self.assertEqual(self._print(file_op), 'g(b) + a;')

  def test_remove_optional_operand(self):
    file_op = self._parse('function f() { return a; }')
    ret = self._single_op(file_op, jsir.JsirReturnStatementOp)
    mutation.remove_child(
        ret, 'argument', None, ret.typed_argument, self.graveyard
    )
    self.assertEqual(self._print(file_op), 'function f() {\n  return;\n}')

    binary = self._single_op(
        self._parse('a + b;'), jsir.JsirBinaryExpressionOp
    )
    with self.assertRaisesRegex(ValueError, 'required field'):
      mutation.remove_child(
          binary, 'left', None, binary.typed_left, self.graveyard
      )

  def test_operand_list(self):
    file_op = self._parse('f(a, b);')
    call = self._single_op(file_op, jsir.JsirCallExpressionOp)

    mutation.insert_children(
        call, 'arguments', 1, lambda: jsir.JsirIdentifierOp('c')
    )
    self.assertEqual(self._print(file_op), 'f(a, c, b);')

    mutation.remove_child(
        call, 'arguments', 0, call.typed_arguments[0], self.graveyard
    )
    self.assertEqual(self._print(file_op), 'f(c, b);')

    mutation.replace_child(
        call,
        'arguments',
        0,
        call.typed_arguments[0],
        lambda: [jsir.JsirIdentifierOp('x'), jsir.JsirIdentifierOp('y')],
        self.graveyard,
        multiple=True,
    )
    self.assertEqual(self._print(file_op), 'f(x, y, b);')

  def test_replace_multiple_checks_the_index(self):
    file_op = self._parse('f(a, b);')
    call = self._single_op(file_op, jsir.JsirCallExpressionOp)
    built = []

    def build() -> list[ir.OpView]:
      built.append(True)
      return [jsir.JsirIdentifierOp('x'), jsir.JsirIdentifierOp('y')]

    for index in (None, -1, 2, True):
      with self.subTest(index=index):
        with self.assertRaisesRegex(ValueError, 'Expected an index in'):
          mutation.replace_child(
              call,
              'arguments',
              index,
              call.typed_arguments[0],
              build,
              self.graveyard,
              multiple=True,
          )
    # The same check applies to a single replacement in a list field.
    with self.assertRaisesRegex(ValueError, 'Expected an index in'):
      mutation.replace_child(
          call,
          'arguments',
          5,
          call.typed_arguments[0],
          lambda: jsir.JsirIdentifierOp('x'),
          self.graveyard,
      )
    # The build callback did not run, and the tree is unchanged.
    self.assertEmpty(built)
    self.assertEqual(self._print(file_op), 'f(a, b);')

  # ===========================================================================
  # Regions
  # ===========================================================================

  def test_replace_in_expr_region(self):
    file_op = self._parse('a && b;')
    logical = self._single_op(file_op, jshir.JshirLogicalExpressionOp)
    mutation.replace_child(
        logical,
        'right',
        None,
        logical.typed_right,
        lambda: jsir.JsirIdentifierOp('c'),
        self.graveyard,
    )
    self.assertEqual(self._print(file_op), 'a && c;')

  def test_exprs_region(self):
    file_op = self._parse('var a = 1, b = 2;')
    declaration = self._single_op(file_op, jsir.JsirVariableDeclarationOp)

    mutation.remove_child(
        declaration,
        'declarations',
        0,
        declaration.typed_declarations[0],
        self.graveyard,
    )
    self.assertEqual(self._print(file_op), 'var b = 2;')

    mutation.insert_children(
        declaration,
        'declarations',
        0,
        lambda: jsir.JsirVariableDeclaratorOp(
            id=jsir.JsirIdentifierRefOp('c'),
            init=jsir.JsirNumericLiteralOp(3.0),
        ),
    )
    self.assertEqual(self._print(file_op), 'var c = 3,\n  b = 2;')

  def test_stmts_region(self):
    file_op = self._parse('a;\nb;')
    program = file_op.typed_program

    # An expression is wrapped in an expression statement, like Babel does.
    nodes, _ = mutation.insert_children(
        program, 'body', 1, lambda: jsir.JsirIdentifierOp('c')
    )
    self.assertIsInstance(nodes[0], jsir.JsirExpressionStatementOp)
    self.assertEqual(self._print(file_op), 'a;\nc;\nb;')

    mutation.insert_children(
        program, 'body', 3, lambda: jsir.JsirIdentifierOp('d')
    )
    self.assertEqual(self._print(file_op), 'a;\nc;\nb;\nd;')

    mutation.remove_child(
        program, 'body', 0, program.typed_body[0], self.graveyard
    )
    self.assertEqual(self._print(file_op), 'c;\nb;\nd;')

    mutation.replace_child(
        program,
        'body',
        1,
        program.typed_body[1],
        jsir.JsirDebuggerStatementOp,
        self.graveyard,
    )
    self.assertEqual(self._print(file_op), 'c;\ndebugger;\nd;')

  def test_stmt_region(self):
    file_op = self._parse('if (a) b;\nelse c;')
    if_op = self._single_op(file_op, jshir.JshirIfStatementOp)

    mutation.replace_child(
        if_op,
        'consequent',
        None,
        if_op.typed_consequent,
        jshir.JshirBlockStatementOp,
        self.graveyard,
    )
    self.assertEqual(self._print(file_op), 'if (a) {} else c;')

    mutation.remove_child(
        if_op, 'alternate', None, if_op.typed_alternate, self.graveyard
    )
    self.assertEqual(self._print(file_op), 'if (a) {}')

  def test_split_field(self):
    # `ForStatement.init` is held in `init_expression` here.
    file_op = self._parse('for (i = 0; ; ) {}')
    for_op = self._single_op(file_op, jshir.JshirForStatementOp)
    mutation.replace_child(
        for_op,
        'init',
        None,
        for_op.typed_init,
        lambda: jsir.JsirIdentifierOp('j'),
        self.graveyard,
    )
    self.assertEqual(self._print(file_op), 'for (j;;) {}')

    mutation.remove_child(
        for_op, 'init', None, for_op.typed_init, self.graveyard
    )
    self.assertEqual(self._print(file_op), 'for (;;) {}')

    # `ForInStatement.left` is held in the `left_lval` operand here.
    file_op = self._parse('for (k in o) {}')
    for_in_op = self._single_op(file_op, jshir.JshirForInStatementOp)
    mutation.replace_child(
        for_in_op,
        'left',
        None,
        for_in_op.typed_left,
        lambda: jsir.JsirIdentifierRefOp('j'),
        self.graveyard,
    )
    self.assertEqual(self._print(file_op), 'for (j in o) {}')

  def test_split_field_cannot_switch_slots(self):
    # `ForStatement.init` is held in `init_declaration` here, and an expression
    # would be held in `init_expression`.
    file_op = self._parse('for (var i = 0; ; ) {}')
    for_op = self._single_op(file_op, jshir.JshirForStatementOp)
    with self.assertRaisesRegex(NotImplementedError, 'another operand/region'):
      mutation.replace_child(
          for_op,
          'init',
          None,
          for_op.typed_init,
          lambda: jsir.JsirIdentifierOp('j'),
          self.graveyard,
      )
    self.assertEqual(self._print(file_op), 'for (var i = 0;;) {}')

  # ===========================================================================
  # Attributes
  # ===========================================================================

  def test_attr_field(self):
    file_op = self._parse('(function f() {});')
    function = self._single_op(file_op, jsir.JsirFunctionExpressionOp)
    mutation.replace_child(
        function,
        'id',
        None,
        function.typed_id,
        lambda: jsir.JsirIdentifierAttr.get('g'),
        self.graveyard,
    )
    self.assertEqual(self._print(file_op), '(function g() {});')

    mutation.remove_child(
        function, 'id', None, function.typed_id, self.graveyard
    )
    self.assertEqual(self._print(file_op), '(function () {});')

  def test_attr_list_field(self):
    file_op = self._parse("import a, { b } from 'm';")
    declaration = self._single_op(file_op, jsir.JsirImportDeclarationOp)
    mutation.remove_child(
        declaration,
        'specifiers',
        1,
        declaration.typed_specifiers[1],
        self.graveyard,
    )
    self.assertEqual(self._print(file_op), "import a from 'm';")

  def test_computed_or_literal_field(self):
    file_op = self._parse('a.b;\na[b];')
    members = self._ops(file_op, jsir.JsirMemberExpressionOp)
    self.assertLen(members, 2)
    literal = members[0]
    computed = members[1]
    mutation.replace_child(
        literal,
        'property',
        None,
        literal.typed_property,
        lambda: jsir.JsirIdentifierAttr.get('c'),
        self.graveyard,
    )
    mutation.replace_child(
        computed,
        'property',
        None,
        computed.typed_property,
        lambda: jsir.JsirIdentifierOp('c'),
        self.graveyard,
    )
    self.assertEqual(self._print(file_op), 'a.c;\na[c];')

    with self.assertRaisesRegex(NotImplementedError, 'computed and literal'):
      mutation.replace_child(
          literal,
          'property',
          None,
          literal.typed_property,
          lambda: jsir.JsirIdentifierOp('d'),
          self.graveyard,
      )

  def test_attr_child_field(self):
    file_op = self._parse('class C {\n  #p;\n  m() {\n    this.#p;\n  }\n}')
    member = self._single_op(file_op, jsir.JsirMemberExpressionOp)
    private_name = member.typed_property
    self.assertIsInstance(private_name, jsir.JsirPrivateNameAttr)
    _, new_attr = mutation.replace_child(
        private_name,
        'id',
        None,
        private_name.typed_id,
        lambda: jsir.JsirIdentifierAttr.get('q'),
        self.graveyard,
    )
    self.assertIsInstance(new_attr, jsir.JsirPrivateNameAttr)
    # The caller stores the new attribute in place of the old one.
    mutation.replace_child(
        member,
        'property',
        None,
        member.typed_property,
        lambda: new_attr,
        self.graveyard,
    )
    self.assertIn('this.#q;', self._print(file_op))

  def test_attr_with_field(self):
    file_op = self._parse('class C {\n  #p;\n  m() {\n    this.#p;\n  }\n}')
    member = self._single_op(file_op, jsir.JsirMemberExpressionOp)
    private_name = member.typed_property
    self.assertIsInstance(private_name, jsir.JsirPrivateNameAttr)
    new_attr = private_name.with_field('id', jsir.JsirIdentifierAttr.get('q'))
    self.assertEqual(new_attr.typed_id.typed_name, 'q')
    # The base class raises for keys that are not child fields, instead of
    # returning an unchanged copy.
    with self.assertRaisesRegex(TypeError, "has no child field 'name'"):
      private_name.with_field('name', jsir.JsirIdentifierAttr.get('q'))

    # `with_field` compares `key` with the camelCase keys of `FIELD_STORAGE`.
    num_checked = 0
    for name in dir(jsir):
      attr_cls = getattr(jsir, name)
      if (
          isinstance(attr_cls, type)
          and issubclass(attr_cls, base.JsirNodeAttrInterface)
          and attr_cls.FIELD_STORAGE
      ):
        source = inspect.getsource(attr_cls.with_field)
        for key in attr_cls.FIELD_STORAGE:
          with self.subTest(attr=name, key=key):
            self.assertIn(f"key == '{key}'", source)
        num_checked += 1
    self.assertGreater(num_checked, 0)

  # ===========================================================================
  # Builds
  # ===========================================================================

  def test_wrong_kind_leaves_the_tree_untouched(self):
    file_op = self._parse('a + b;')
    binary = self._single_op(file_op, jsir.JsirBinaryExpressionOp)
    with self.assertRaisesRegex(TypeError, 'Expected'):
      mutation.replace_child(
          binary,
          'left',
          None,
          binary.typed_left,
          jsir.JsirDebuggerStatementOp,
          self.graveyard,
      )
    self.assertEqual(self._print(file_op), 'a + b;')

  def test_attributes_that_are_not_nodes_are_rejected(self):
    file_op = self._parse("(function f() {});\ns = 'x';")
    function = self._single_op(file_op, jsir.JsirFunctionExpressionOp)
    # A plain-object attribute and a builtin attribute are attributes, but
    # don't mirror AST nodes.
    for attr in (jsir.JsirSymbolIdAttr.get('g', 0), ir.StringAttr.get('g')):
      with self.subTest(attr=type(attr).__name__):
        with self.assertRaisesRegex(TypeError, 'Expected a node op'):
          mutation.replace_child(
              function,
              'id',
              None,
              function.typed_id,
              lambda attr=attr: attr,
              self.graveyard,
          )
    self.assertEqual(self._print(file_op), "(function f() {});\ns = 'x';")

  def test_ops_outside_the_staging_block_are_rejected(self):
    file_op = self._parse('a + b;')
    binary = self._single_op(file_op, jsir.JsirBinaryExpressionOp)
    scratch = ir.Module.create(ir.Location.unknown())

    # An op built at another insertion point is an existing op, which is not a
    # descendant of the replaced node.
    with self.assertRaisesRegex(ValueError, 'use `clone\\(\\)`'):
      mutation.replace_child(
          binary,
          'left',
          None,
          binary.typed_left,
          lambda: jsir.JsirIdentifierOp(
              'c', ip=ir.InsertionPoint(scratch.body)
          ),
          self.graveyard,
      )

    def build_with_extra_op() -> ir.OpView:
      jsir.JsirIdentifierOp('unused')
      return jsir.JsirIdentifierOp('c')

    with self.assertRaisesRegex(ValueError, 'must be part of the nodes'):
      mutation.replace_child(
          binary,
          'left',
          None,
          binary.typed_left,
          build_with_extra_op,
          self.graveyard,
      )
    self.assertEqual(self._print(file_op), 'a + b;')

  def test_no_mutation_while_building(self):
    file_op = self._parse('f(a, b);')
    call = self._single_op(file_op, jsir.JsirCallExpressionOp)

    def build() -> ir.OpView:
      mutation.remove_child(
          call, 'arguments', 1, call.typed_arguments[1], self.graveyard
      )
      return jsir.JsirIdentifierOp('c')

    with self.assertRaisesRegex(RuntimeError, 'build callback'):
      mutation.replace_child(
          call,
          'arguments',
          0,
          call.typed_arguments[0],
          build,
          self.graveyard,
      )
    self.assertEqual(self._print(file_op), 'f(a, b);')

  # ===========================================================================
  # Implicit adoption
  # ===========================================================================

  def test_adopts_operands_in_regions(self):
    # `b` is held in the `right` region of the logical expression.
    file_op = self._parse('a && b;')
    statement = self._single_op(file_op, jsir.JsirExpressionStatementOp)
    logical = statement.typed_expression
    mutation.replace_child(
        statement,
        'expression',
        None,
        logical,
        lambda: jsir.JsirBinaryExpressionOp(
            '+', logical.typed_right, logical.typed_left
        ),
        self.graveyard,
    )
    self.assertEqual(self._print(file_op), 'b + a;')

  def test_adopts_returned_nodes(self):
    file_op = self._parse('if (a) b;\nelse c;\nd;')
    program = file_op.typed_program
    if_op = self._single_op(file_op, jshir.JshirIfStatementOp)
    mutation.replace_child(
        program,
        'body',
        0,
        if_op,
        lambda: [if_op.typed_alternate, if_op.typed_consequent],
        self.graveyard,
        multiple=True,
    )
    # The returned nodes are spliced in the order they are returned.
    self.assertEqual(self._print(file_op), 'c;\nb;\nd;')

  def test_adopts_region_contents(self):
    file_op = self._parse('if (a) b;\nelse c;')
    program = file_op.typed_program
    if_op = self._single_op(file_op, jshir.JshirIfStatementOp)
    mutation.replace_child(
        program,
        'body',
        0,
        if_op,
        lambda: jshir.JshirBlockStatementOp(
            body=lambda: [if_op.typed_consequent, if_op.typed_test]
        ),
        self.graveyard,
    )
    self.assertEqual(self._print(file_op), '{\n  b;\n  a;\n}')

  def test_only_descendants_are_adopted(self):
    file_op = self._parse('a + b;\nc;')
    binary = self._single_op(file_op, jsir.JsirBinaryExpressionOp)
    program = file_op.typed_program
    other = program.typed_body[1].typed_expression
    cases = [
        (
            'operand',
            lambda: jsir.JsirBinaryExpressionOp(
                '+', other, jsir.JsirIdentifierOp('x')
            ),
        ),
        ('returned node', lambda: other),
    ]
    for name, build in cases:
      with self.subTest(name):
        with self.assertRaisesRegex(ValueError, 'use `clone\\(\\)`'):
          mutation.replace_child(
              binary, 'left', None, binary.typed_left, build, self.graveyard
          )
    with self.subTest('region contents'):
      with self.assertRaisesRegex(ValueError, 'use `clone\\(\\)`'):
        mutation.insert_children(
            program,
            'body',
            0,
            lambda: jshir.JshirBlockStatementOp(
                body=lambda: [program.typed_body[1]]
            ),
        )
    self.assertEqual(self._print(file_op), 'a + b;\nc;')

  def test_adopts_nested_descendants_of_operands(self):
    # `b` and `c` are held in the regions of the conditional expression, which
    # is an operand of the replaced return statement.
    file_op = self._parse('function f() {\n  return a ? b : c;\n}')
    ret = self._single_op(file_op, jsir.JsirReturnStatementOp)
    block = self._single_op(file_op, jshir.JshirBlockStatementOp)
    conditional = ret.typed_argument
    mutation.replace_child(
        block,
        'body',
        0,
        ret,
        lambda: jsir.JsirReturnStatementOp(
            argument=jsir.JsirBinaryExpressionOp(
                '+', conditional.typed_consequent, conditional.typed_alternate
            )
        ),
        self.graveyard,
    )
    self.assertEqual(
        self._print(file_op), 'function f() {\n  return b + c;\n}'
    )

    # `b` is held in the `right` region of the logical expression, which is an
    # operand (of the parenthesized expression) of the replaced binary
    # expression.
    file_op = self._parse('(a && b) + c;')
    statement = self._single_op(file_op, jsir.JsirExpressionStatementOp)
    binary = statement.typed_expression
    logical = self._single_op(file_op, jshir.JshirLogicalExpressionOp)
    mutation.replace_child(
        statement,
        'expression',
        None,
        binary,
        lambda: jsir.JsirBinaryExpressionOp(
            '*', logical.typed_right, logical.typed_left
        ),
        self.graveyard,
    )
    self.assertEqual(self._print(file_op), 'b * a;')

  def test_nodes_nested_in_built_nodes_are_not_adopted(self):
    file_op = self._parse('a;')
    program = file_op.typed_program
    statement = program.typed_body[0]

    def build() -> ir.OpView:
      if_op = jshir.JshirIfStatementOp(
          jsir.JsirIdentifierOp('t'),
          consequent=jsir.JsirDebuggerStatementOp,
      )
      # The `debugger` statement is already in place, in the new `if`.
      return if_op.typed_consequent

    with self.assertRaisesRegex(
        ValueError, 'built in the same build callback.*use `clone\\(\\)`'
    ):
      mutation.replace_child(
          program, 'body', 0, statement, build, self.graveyard
      )
    self.assertEqual(self._print(file_op), 'a;')

  def test_adopts_operands_of_moved_built_nodes(self):
    # A node built in the callback around an existing operand, then returned
    # from a region argument, moves into the region with its operand.
    def replace(
        make_consequent: collections.abc.Callable[
            [jsir.JsirBinaryExpressionOp], mutation.BuildFn[ir.OpView]
        ],
    ) -> str:
      file_op = self._parse('a + b;')
      program = file_op.typed_program
      statement = self._single_op(file_op, jsir.JsirExpressionStatementOp)
      binary = statement.typed_expression
      mutation.replace_child(
          program,
          'body',
          0,
          statement,
          lambda: jshir.JshirIfStatementOp(
              binary.typed_right, consequent=make_consequent(binary)
          ),
          self.graveyard,
      )
      self.graveyard.flush()
      self.assertTrue(file_op.verify())
      return str(file_op)

    def neg(binary: jsir.JsirBinaryExpressionOp) -> ir.OpView:
      return jsir.JsirUnaryExpressionOp(
          operator_='-', prefix=True, argument=binary.typed_left
      )

    # `neg` is built before the `if`, outside its region.
    moved = replace(lambda binary: (lambda node: lambda: node)(neg(binary)))
    # The same as building the node in the region.
    built_in_region = replace(lambda binary: lambda: neg(binary))
    self.assertEqual(moved, built_in_region)
    self.assertRegex(
        moved,
        r'"jshir.if_statement"\(%\d+\) \(\{\n *%\d+ = "jsir.identifier"\(\)'
        r' <\{name = "a"\}>.*\n *%\d+ = "jsir.unary_expression"',
    )

    # Also when the moved node is the operand of a node built in the region.
    file_op = self._parse('a + b;')
    program = file_op.typed_program
    statement = self._single_op(file_op, jsir.JsirExpressionStatementOp)
    binary = statement.typed_expression

    def build() -> ir.OpView:
      node = neg(binary)
      return jshir.JshirIfStatementOp(
          binary.typed_right,
          consequent=lambda: jsir.JsirExpressionStatementOp(node),
      )

    mutation.replace_child(program, 'body', 0, statement, build, self.graveyard)
    self.assertEqual(self._print(file_op), 'if (b) -a;')

  def test_failed_build_restores_moved_nodes(self):
    file_op = self._parse('a + b;')
    statement = self._single_op(file_op, jsir.JsirExpressionStatementOp)
    binary = statement.typed_expression
    with self.assertRaisesRegex(TypeError, 'Expected'):
      mutation.replace_child(
          statement,
          'expression',
          None,
          binary,
          # A statement where an expression is expected.
          lambda: jsir.JsirExpressionStatementOp(binary.typed_left),
          self.graveyard,
      )
    self.assertEqual(self._print(file_op), 'a + b;')

    file_op = self._parse('if (a) { b; }')
    program = file_op.typed_program
    if_op = self._single_op(file_op, jshir.JshirIfStatementOp)

    def build() -> ir.OpView:
      block = jshir.JshirBlockStatementOp(
          body=lambda: [if_op.typed_consequent]
      )
      raise RuntimeError(f'boom {type(block).__name__}')

    with self.assertRaisesRegex(RuntimeError, 'boom'):
      mutation.replace_child(
          program, 'body', 0, if_op, build, self.graveyard
      )
    self.assertEqual(self._print(file_op), 'if (a) {\n  b;\n}')

  # ===========================================================================
  # Region arguments
  # ===========================================================================

  def test_region_arguments(self):
    file_op = self._parse('x;')
    program = file_op.typed_program
    mutation.insert_children(
        program,
        'body',
        0,
        lambda: [
            # An expression region and a statement region.
            jshir.JshirWhileStatementOp(
                test=lambda: jsir.JsirIdentifierOp('a'),
                # A statement list region, whose expressions are wrapped.
                body=lambda: jshir.JshirBlockStatementOp(
                    body=lambda: [
                        jsir.JsirIdentifierOp('b'),
                        jsir.JsirDebuggerStatementOp(),
                    ],
                ),
            ),
            # An expression list region.
            jsir.JsirVariableDeclarationOp(
                'let',
                declarations=lambda: [
                    jsir.JsirVariableDeclaratorOp(
                        jsir.JsirIdentifierRefOp('c'),
                        init=jsir.JsirNumericLiteralOp(1.0),
                    ),
                    jsir.JsirVariableDeclaratorOp(
                        jsir.JsirIdentifierRefOp('d')
                    ),
                ],
            ),
        ],
    )
    self.assertEqual(
        self._print(file_op),
        'while (a) {\n  b;\n  debugger;\n}\nlet c = 1,\n  d;\nx;',
    )

  def test_region_arguments_outside_a_build(self):
    scratch = ir.Module.create(ir.Location.unknown())
    with ir.InsertionPoint(scratch.body), ir.Location.unknown():
      if_op = jshir.JshirIfStatementOp(
          jsir.JsirIdentifierOp('a'),
          consequent=jsir.JsirDebuggerStatementOp,
      )
    self.assertIsInstance(if_op.typed_consequent, jsir.JsirDebuggerStatementOp)
    # An omitted region is left empty.
    self.assertIsNone(if_op.typed_alternate)
    self.assertEmpty(if_op.alternate.blocks)

    # Existing nodes can only be reused in a mutation.
    file_op = self._parse('a;')
    statement = file_op.typed_program.typed_body[0]
    with ir.InsertionPoint(scratch.body), ir.Location.unknown():
      with self.assertRaisesRegex(ValueError, 'Outside a mutation build'):
        jshir.JshirBlockStatementOp(body=lambda: [statement])
    self.assertEqual(self._print(file_op), 'a;')

  def test_omitted_region_arguments(self):
    # An omitted required list region (`directives`) holds an empty list.
    file_op = self._parse('a;')
    mutation.insert_children(
        file_op.typed_program,
        'body',
        1,
        lambda: jshir.JshirBlockStatementOp(
            body=lambda: [jsir.JsirIdentifierOp('b')]
        ),
    )
    block = self._single_op(file_op, jshir.JshirBlockStatementOp)
    self.assertEmpty(block.typed_directives)
    self.assertEqual(self._print(file_op), 'a;\n{\n  b;\n}')

    # An omitted required single region stays empty: the op is incomplete.
    scratch = ir.Module.create(ir.Location.unknown())
    with ir.InsertionPoint(scratch.body), ir.Location.unknown():
      if_op = jshir.JshirIfStatementOp(jsir.JsirIdentifierOp('a'))
    self.assertEmpty(if_op.consequent.blocks)
    with self.assertRaisesRegex(ValueError, 'Region has no blocks'):
      _ = if_op.typed_consequent

  def test_region_arguments_must_be_callables(self):
    scratch = ir.Module.create(ir.Location.unknown())
    with ir.InsertionPoint(scratch.body), ir.Location.unknown():
      with self.assertRaisesRegex(
          TypeError, 'region arguments must be callables: `body=lambda: ...`'
      ):
        jshir.JshirBlockStatementOp(body=[jsir.JsirDebuggerStatementOp()])

  def test_region_constructors_take_the_tblgen_arguments(self):
    scratch = ir.Module.create(ir.Location.unknown())
    with ir.InsertionPoint(scratch.body), ir.Location.unknown():
      # A positional operand.
      test = jsir.JsirIdentifierOp('a')
      if_op = jshir.JshirIfStatementOp(
          test, consequent=jsir.JsirDebuggerStatementOp
      )
      # A positional attribute, and an omitted keyword-only attribute.
      program = jsir.JsirProgramOp(
          'script', body=lambda: [jsir.JsirDebuggerStatementOp()]
      )
      # Positional attributes, and a keyword-only attribute.
      function = jsir.JsirFunctionDeclarationOp(
          False,
          True,
          id=jsir.JsirIdentifierAttr.get('f'),
          body=jshir.JshirBlockStatementOp,
      )
      # A keyword-only operand.
      for_in = jshir.JshirForInStatementOp(
          jsir.JsirIdentifierOp('o'),
          left_lval=jsir.JsirIdentifierRefOp('k'),
          body=jshir.JshirBlockStatementOp,
      )
      # The result type of an expression, and a positional operand.
      conditional = jshir.JshirConditionalExpressionOp(
          test.result.type,
          jsir.JsirIdentifierOp('t'),
          consequent=lambda: jsir.JsirIdentifierOp('b'),
          alternate=lambda: jsir.JsirIdentifierOp('c'),
      )

    self.assertEqual(if_op.typed_test.typed_name, 'a')
    self.assertIsInstance(if_op.typed_consequent, jsir.JsirDebuggerStatementOp)
    self.assertIsNone(if_op.typed_alternate)

    self.assertEqual(program.typed_source_type, 'script')
    self.assertIsNone(program.typed_interpreter)
    self.assertLen(program.typed_body, 1)
    self.assertEmpty(program.typed_directives)

    self.assertFalse(function.typed_generator)
    self.assertTrue(function.typed_async)
    self.assertEqual(function.typed_id.typed_name, 'f')
    self.assertEmpty(function.typed_params)
    self.assertIsInstance(function.typed_body, jshir.JshirBlockStatementOp)

    self.assertIsInstance(for_in.typed_left, jsir.JsirIdentifierRefOp)
    self.assertIsInstance(for_in.typed_right, jsir.JsirIdentifierOp)

    self.assertEqual(conditional.result.type, test.result.type)
    self.assertEqual(conditional.typed_test.typed_name, 't')
    self.assertEqual(conditional.typed_consequent.typed_name, 'b')
    self.assertEqual(conditional.typed_alternate.typed_name, 'c')

  def test_region_constructors_match_tblgen(self):
    """Checks the constructors that take region arguments.

    They take the parameters of the tblgen constructor, with the same names,
    kinds and defaults, followed by one keyword-only argument per region.
    """
    op_classes = set()
    for module in (jsir, jshir):
      op_classes.update(
          op_cls
          for op_cls in vars(module).values()
          if isinstance(op_cls, type)
          and issubclass(op_cls, ir.OpView)
          and issubclass(op_cls, base.JsirObject)
          and '__init__' in vars(op_cls)
      )
    for op_cls in op_classes:
      with self.subTest(op=op_cls.__name__):
        tblgen_cls = base._tblgen_base(op_cls)  # pylint: disable=protected-access
        params = list(inspect.signature(op_cls.__init__).parameters.values())
        tblgen_params = list(
            inspect.signature(tblgen_cls.__init__).parameters.values()
        )
        self.assertEqual(
            [(p.name, p.kind, p.default) for p in params[: len(tblgen_params)]],
            [(p.name, p.kind, p.default) for p in tblgen_params],
        )
        region_params = params[len(tblgen_params) :]
        self.assertCountEqual(
            [p.name for p in region_params],
            [
                name
                for name, value in vars(tblgen_cls).items()
                if isinstance(value, property)
                and inspect.signature(value.fget).return_annotation
                is ir.Region
            ],
        )
        for param in region_params:
          self.assertEqual(param.kind, inspect.Parameter.KEYWORD_ONLY)
          self.assertIsNone(param.default)
    self.assertGreater(len(op_classes), 30)

  def test_helpers_outside_a_build(self):
    file_op = self._parse('a;')
    with self.assertRaisesRegex(
        RuntimeError, '`clone\\(\\)` can only be called in a build callback'
    ):
      mutation.clone(file_op.typed_program.typed_body[0])


if __name__ == '__main__':
  absltest.main()
