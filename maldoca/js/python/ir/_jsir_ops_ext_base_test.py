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

"""Unit tests for the helpers in `_jsir_ops_ext_base`.

`dialects_test` covers these helpers through the `typed_<field>` properties of
ops parsed from JavaScript. Parsed IR is always well-formed, so these tests
build IR by hand to also cover the unset, empty and mistyped cases.
"""

# pylint: disable=protected-access

from absl.testing import absltest
from mlir import ir

from maldoca.js.python.ast import ast_generated
from maldoca.js.python.ir import _jshir_ops_gen
from maldoca.js.python.ir import _jsir_ops_ext_base as base
from maldoca.js.python.ir import _jsir_ops_gen
from maldoca.js.python.ir import jshir
from maldoca.js.python.ir import jsir


class JsirOpsExtBaseTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.ctx = ir.Context()
    # Allows the `test.container` op that holds the regions under test.
    self.ctx.allow_unregistered_dialects = True
    jsir.register_dialects(self.ctx)
    self.enterContext(self.ctx)
    self.enterContext(ir.Location.unknown())
    self.module = ir.Module.create()
    self.enterContext(ir.InsertionPoint(self.module.body))
    self.any_type = ir.Type.parse('!jsir.any')

  def _new_region(self) -> ir.Region:
    """Returns the region of a new op, with no blocks."""
    return ir.Operation.create('test.container', regions=1).regions[0]

  def _new_block(self, *arg_types: ir.Type) -> ir.Block:
    """Returns the only block of a new op's region."""
    return self._new_region().blocks.append(*arg_types)

  def _region_with(self, *build_ops) -> ir.Region:
    """Returns a region whose block holds the ops that `build_ops` create."""
    block = self._new_block()
    with ir.InsertionPoint(block):
      for build in build_ops:
        build()
    return block.region

  def _expr_region(self, build_value) -> ir.Region:
    """Returns an ExprRegion yielding the value that `build_value()` returns."""
    block = self._new_block()
    with ir.InsertionPoint(block):
      jsir.JsirExprRegionEndOp(build_value())
    return block.region

  def _exprs_region(self, *build_values) -> ir.Region:
    """Returns an ExprsRegion yielding the values that `build_values` return."""
    block = self._new_block()
    with ir.InsertionPoint(block):
      jsir.JsirExprsRegionEndOp([build() for build in build_values])
    return block.region

  def _identifier(self) -> ir.Value:
    return jsir.JsirIdentifierOp('a').result

  def _none(self) -> ir.Value:
    return jsir.JsirNoneOp().result

  def _numeric_literal(self) -> ir.Value:
    return jsir.JsirNumericLiteralOp(1.0).result

  # ===========================================================================
  # register_jsir_operation
  # ===========================================================================

  def test_tblgen_base(self):
    tblgen_cls = base._tblgen_base(jsir.JsirIdentifierOp)
    self.assertIsNot(tblgen_cls, jsir.JsirIdentifierOp)
    self.assertTrue(issubclass(jsir.JsirIdentifierOp, tblgen_cls))
    self.assertEqual(tblgen_cls.OPERATION_NAME, 'jsir.identifier')

  def test_tblgen_base_raises_without_tblgen_class(self):
    with self.assertRaisesRegex(TypeError, 'does not extend a tblgen op'):
      base._tblgen_base(ir.OpView)

  def test_register_jsir_operation_replaces_tblgen_class(self):
    self.assertIs(_jsir_ops_gen.JsirIdentifierOp, jsir.JsirIdentifierOp)
    self.assertIs(_jshir_ops_gen.JshirIfStatementOp, jshir.JshirIfStatementOp)

    # Ops created without the extended class are still wrapped in it.
    op = ir.Operation.create(
        'jsir.identifier',
        results=[self.any_type],
        attributes={'name': ir.StringAttr.get('a')},
    )
    self.assertIsInstance(op.opview, jsir.JsirIdentifierOp)

  def test_register_jsir_operation_sets_node_type(self):
    self.assertIs(
        jsir.JsirIdentifierOp.NODE_TYPE, ast_generated.NodeType.IDENTIFIER
    )
    self.assertIs(
        jshir.JshirIfStatementOp.NODE_TYPE, ast_generated.NodeType.IF_STATEMENT
    )
    # `NodeType` is a `str` enum, so it still compares equal to the raw name.
    self.assertEqual(jsir.JsirIdentifierOp.NODE_TYPE, 'Identifier')

  def test_register_jsir_operation_rejects_unknown_node_type(self):
    with self.assertRaisesRegex(ValueError, 'NotANodeType'):
      base.register_jsir_operation('NotANodeType', [])(jsir.JsirIdentifierOp)

  def test_register_jsir_operation_skips_metadata_for_non_node_ops(self):
    self.assertFalse(issubclass(jsir.JsirTemplateElementValueOp, jsir.JsirNode))
    self.assertFalse(hasattr(jsir.JsirTemplateElementValueOp, 'NODE_TYPE'))
    self.assertEqual(jsir.JsirTemplateElementValueOp.FIELD_STORAGE, {})

  def test_register_jsir_operation_sets_fields(self):
    # The decorators take the field storages in `VISITOR_KEYS` order (Babel's,
    # here not the ODS order), and key `FIELD_STORAGE` by their names.
    for cls in (
        jsir.JsirClassDeclarationOp,
        jshir.JshirConditionalExpressionOp,
        jsir.JsirPrivateNameAttr,
    ):
      with self.subTest(cls=cls.__name__):
        self.assertEqual(tuple(cls.FIELD_STORAGE), cls.VISITOR_KEYS)
        for key, storage in cls.FIELD_STORAGE.items():
          self.assertEqual(storage.name, key)
    self.assertEqual(
        jsir.JsirClassDeclarationOp.VISITOR_KEYS, ('id', 'superClass', 'body')
    )
    # The operand is named after the snake_case field.
    super_class = jsir.JsirClassDeclarationOp.FIELD_STORAGE['superClass']
    self.assertEqual(super_class.accessor, 'super_class')

  def test_field_storage_resolves_later_classes_lazily(self):
    # `JsirIdentifierAttr` is defined after the op classes, so the decorator of
    # `JsirFunctionExpressionOp` refers to it through a lambda.
    storage = jsir.JsirFunctionExpressionOp.FIELD_STORAGE['id']
    self.assertEqual(storage.expected, (jsir.JsirIdentifierAttr,))
    member = jsir.JsirMemberExpressionOp.FIELD_STORAGE['property']
    self.assertEqual(
        member.expected,
        (
            jsir.JsirExpressionOpInterface,
            jsir.JsirPrivateNameOp,
            jsir.JsirIdentifierAttr,
            jsir.JsirPrivateNameAttr,
        ),
    )

  def test_register_jsir_operation_rejects_fields_of_plain_objects(self):
    field = jsir.JsirDirectiveOp.FIELD_STORAGE['value']
    with self.assertRaisesRegex(TypeError, 'plain object'):
      base.register_jsir_operation('TemplateElement', [field])(
          jsir.JsirTemplateElementValueOp
      )

  def test_node_class_hierarchy(self):
    self.assertTrue(issubclass(base.JsirNode, base.JsirObject))
    self.assertTrue(issubclass(base.JsirNodeOpInterface, base.JsirNode))
    self.assertTrue(issubclass(base.JsirNodeAttrInterface, base.JsirNode))
    self.assertFalse(
        issubclass(base.JsirNodeOpInterface, base.JsirNodeAttrInterface)
    )
    self.assertTrue(
        issubclass(jsir.JsirExpressionOpInterface, jsir.JsirNodeOpInterface)
    )
    self.assertTrue(
        issubclass(jsir.JsirIdentifierAttr, jsir.JsirNodeAttrInterface)
    )
    # Plain objects derive from `JsirObject` directly.
    self.assertFalse(issubclass(jsir.JsirCommentOpInterface, jsir.JsirNode))
    self.assertFalse(issubclass(jsir.JsirSymbolIdAttr, jsir.JsirNode))

  def test_with_field_raises_without_child_fields(self):
    identifier = jsir.JsirIdentifierAttr.get('a')
    with self.assertRaisesRegex(TypeError, 'has no child field'):
      identifier.with_field('name', None)
    # Plain-object attributes have no `with_field`: they hold no nodes.
    self.assertFalse(hasattr(jsir.JsirSymbolIdAttr, 'with_field'))

  # ===========================================================================
  # SSA value helpers
  # ===========================================================================

  def test_defining_op(self):
    opview = base._defining_op(self._identifier())
    self.assertIsInstance(opview, jsir.JsirIdentifierOp)

  def test_defining_op_is_none_for_none_op(self):
    self.assertIsNone(base._defining_op(self._none()))

  def test_defining_op_is_none_for_block_argument(self):
    block = self._new_block(self.any_type)
    self.assertIsNone(base._defining_op(block.arguments[0]))

  def test_check_op_type(self):
    opview = jsir.JsirIdentifierOp('a')
    self.assertIs(base._check_op_type(opview, jsir.JsirIdentifierOp), opview)
    self.assertIs(
        base._check_op_type(
            opview, (jsir.JsirNumericLiteralOp, jsir.JsirExpressionOpInterface)
        ),
        opview,
    )

  def test_check_op_type_raises_for_none(self):
    with self.assertRaisesRegex(ValueError, 'Expected a defining operation'):
      base._check_op_type(None, jsir.JsirIdentifierOp)

  def test_check_op_type_raises_for_wrong_type(self):
    with self.assertRaisesRegex(TypeError, 'got JsirIdentifierOp'):
      base._check_op_type(jsir.JsirIdentifierOp('a'), jsir.JsirNumericLiteralOp)

  def test_extract_value_op(self):
    self.assertIsInstance(
        base._extract_value_op(self._identifier(), jsir.JsirIdentifierOp),
        jsir.JsirIdentifierOp,
    )

  def test_extract_value_op_raises_for_unset_value(self):
    with self.assertRaises(ValueError):
      base._extract_value_op(self._none(), jsir.JsirIdentifierOp)

  def test_extract_optional_value_op(self):
    self.assertIsInstance(
        base._extract_optional_value_op(
            self._identifier(), jsir.JsirIdentifierOp
        ),
        jsir.JsirIdentifierOp,
    )
    self.assertIsNone(
        base._extract_optional_value_op(None, jsir.JsirIdentifierOp)
    )
    self.assertIsNone(
        base._extract_optional_value_op(self._none(), jsir.JsirIdentifierOp)
    )

  def test_extract_optional_value_op_raises_for_wrong_type(self):
    with self.assertRaises(TypeError):
      base._extract_optional_value_op(
          self._identifier(), jsir.JsirNumericLiteralOp
      )

  def test_extract_value_list_ops(self):
    ops = base._extract_value_list_ops(
        [self._identifier(), self._numeric_literal()],
        jsir.JsirExpressionOpInterface,
    )
    self.assertEqual(
        [type(op) for op in ops],
        [jsir.JsirIdentifierOp, jsir.JsirNumericLiteralOp],
    )
    self.assertEqual(
        base._extract_value_list_ops(None, jsir.JsirIdentifierOp), []
    )

  def test_extract_value_list_ops_raises_for_unset_element(self):
    with self.assertRaises(ValueError):
      base._extract_value_list_ops(
          [self._identifier(), self._none()], jsir.JsirIdentifierOp
      )

  def test_extract_nullable_value_list_ops(self):
    ops = base._extract_nullable_value_list_ops(
        [self._identifier(), self._none()], jsir.JsirIdentifierOp
    )
    self.assertLen(ops, 2)
    self.assertIsInstance(ops[0], jsir.JsirIdentifierOp)
    self.assertIsNone(ops[1])

  # ===========================================================================
  # Region helpers
  # ===========================================================================

  def test_is_region_empty(self):
    self.assertTrue(base._is_region_empty(None))
    self.assertTrue(base._is_region_empty(self._new_region()))
    self.assertTrue(base._is_region_empty(self._new_block().region))
    self.assertFalse(base._is_region_empty(self._region_with(self._identifier)))

  def test_get_region_block(self):
    block = self._new_block()
    self.assertEqual(base._get_region_block(block.region), block)

  def test_get_region_block_raises_without_blocks(self):
    with self.assertRaisesRegex(ValueError, 'Region has no blocks'):
      base._get_region_block(self._new_region())
    with self.assertRaisesRegex(ValueError, 'Region has no blocks'):
      base._get_region_block(None)

  def test_get_region_last_op(self):
    region = self._region_with(self._identifier, self._numeric_literal)
    self.assertIsInstance(
        base._get_region_last_op(region), jsir.JsirNumericLiteralOp
    )

  def test_get_region_last_op_raises_for_empty_block(self):
    with self.assertRaisesRegex(ValueError, 'Region block is empty'):
      base._get_region_last_op(self._new_block().region)

  def test_get_region_terminator(self):
    region = self._expr_region(self._identifier)
    self.assertIsInstance(
        base._get_region_terminator(region, jsir.JsirExprRegionEndOp),
        jsir.JsirExprRegionEndOp,
    )

  def test_get_region_terminator_raises_for_wrong_terminator(self):
    region = self._region_with(self._identifier)
    with self.assertRaisesRegex(
        TypeError, 'Expected JsirExprRegionEndOp terminator'
    ):
      base._get_region_terminator(region, jsir.JsirExprRegionEndOp)

  def test_get_expr_region_value(self):
    value = base._get_expr_region_value(self._expr_region(self._identifier))
    self.assertIsInstance(value.owner, jsir.JsirIdentifierOp)

  def test_get_exprs_region_values(self):
    values = base._get_exprs_region_values(
        self._exprs_region(self._identifier, self._numeric_literal)
    )
    self.assertEqual(
        [type(value.owner) for value in values],
        [jsir.JsirIdentifierOp, jsir.JsirNumericLiteralOp],
    )

  def test_get_stmt_region_op_for_statement(self):
    block = self._new_block()
    with ir.InsertionPoint(block):
      jsir.JsirExpressionStatementOp(self._identifier())
    self.assertIsInstance(
        base._get_stmt_region_op(block.region), jsir.JsirExpressionStatementOp
    )

  def test_get_stmt_region_op_for_expression(self):
    region = self._expr_region(self._identifier)
    self.assertIsInstance(
        base._get_stmt_region_op(region), jsir.JsirIdentifierOp
    )

  def test_get_stmt_region_op_is_none_for_unset_expression(self):
    self.assertIsNone(base._get_stmt_region_op(self._expr_region(self._none)))

  def test_extract_expr_region_op(self):
    region = self._expr_region(self._identifier)
    self.assertIsInstance(
        base._extract_expr_region_op(region, jsir.JsirIdentifierOp),
        jsir.JsirIdentifierOp,
    )

  def test_extract_optional_expr_region_op(self):
    self.assertIsInstance(
        base._extract_optional_expr_region_op(
            self._expr_region(self._identifier), jsir.JsirIdentifierOp
        ),
        jsir.JsirIdentifierOp,
    )
    self.assertIsNone(
        base._extract_optional_expr_region_op(
            self._new_block().region, jsir.JsirIdentifierOp
        )
    )
    self.assertIsNone(
        base._extract_optional_expr_region_op(
            self._expr_region(self._none), jsir.JsirIdentifierOp
        )
    )

  def test_extract_exprs_region_ops(self):
    ops = base._extract_exprs_region_ops(
        self._exprs_region(self._identifier, self._numeric_literal),
        jsir.JsirExpressionOpInterface,
    )
    self.assertEqual(
        [type(op) for op in ops],
        [jsir.JsirIdentifierOp, jsir.JsirNumericLiteralOp],
    )

  def test_extract_exprs_region_ops_optional_empty_region(self):
    self.assertEqual(
        base._extract_exprs_region_ops(
            self._new_block().region, jsir.JsirIdentifierOp, optional=True
        ),
        [],
    )

  def test_extract_exprs_region_ops_raises_for_required_empty_region(self):
    with self.assertRaises(ValueError):
      base._extract_exprs_region_ops(
          self._new_block().region, jsir.JsirIdentifierOp
      )

  def test_extract_nullable_exprs_region_ops(self):
    ops = base._extract_nullable_exprs_region_ops(
        self._exprs_region(self._identifier, self._none),
        jsir.JsirIdentifierOp,
    )
    self.assertLen(ops, 2)
    self.assertIsInstance(ops[0], jsir.JsirIdentifierOp)
    self.assertIsNone(ops[1])
    self.assertEqual(
        base._extract_nullable_exprs_region_ops(
            self._new_block().region, jsir.JsirIdentifierOp, optional=True
        ),
        [],
    )

  def test_extract_stmt_region_op(self):
    region = self._expr_region(self._identifier)
    self.assertIsInstance(
        base._extract_stmt_region_op(region, jsir.JsirIdentifierOp),
        jsir.JsirIdentifierOp,
    )

  def test_extract_stmt_region_op_raises_for_unset_expression(self):
    with self.assertRaises(ValueError):
      base._extract_stmt_region_op(
          self._expr_region(self._none), jsir.JsirIdentifierOp
      )

  def test_extract_optional_stmt_region_op(self):
    self.assertIsInstance(
        base._extract_optional_stmt_region_op(
            self._expr_region(self._identifier), jsir.JsirIdentifierOp
        ),
        jsir.JsirIdentifierOp,
    )
    self.assertIsNone(
        base._extract_optional_stmt_region_op(
            self._new_block().region, jsir.JsirIdentifierOp
        )
    )
    self.assertIsNone(
        base._extract_optional_stmt_region_op(
            self._expr_region(self._none), jsir.JsirIdentifierOp
        )
    )

  def test_extract_stmts_region_ops_filters_by_type(self):
    region = self._region_with(
        self._identifier, self._numeric_literal, self._identifier
    )
    ops = base._extract_stmts_region_ops(region, jsir.JsirIdentifierOp)
    self.assertEqual([type(op) for op in ops], [jsir.JsirIdentifierOp] * 2)

  def test_extract_stmts_region_ops_optional_empty_region(self):
    self.assertEqual(
        base._extract_stmts_region_ops(
            self._new_region(), jsir.JsirIdentifierOp, optional=True
        ),
        [],
    )

  # ===========================================================================
  # `alternatives` helpers
  # ===========================================================================

  def test_check_optional_attr_type(self):
    attr = jsir.JsirIdentifierAttr.get('a')
    self.assertEqual(
        base._check_optional_attr_type(attr, jsir.JsirIdentifierAttr), attr
    )
    self.assertIsNone(
        base._check_optional_attr_type(None, jsir.JsirIdentifierAttr)
    )

  def test_check_optional_attr_type_raises_for_wrong_type(self):
    with self.assertRaisesRegex(TypeError, 'got StringAttr'):
      base._check_optional_attr_type(
          ir.StringAttr.get('a'), jsir.JsirIdentifierAttr
      )

  def test_extract_computed_op_or_literal_attr_prefers_computed(self):
    self.assertIsInstance(
        base._extract_computed_op_or_literal_attr(
            self._identifier(),
            jsir.JsirExpressionOpInterface,
            jsir.JsirIdentifierAttr.get('a'),
            jsir.JsirIdentifierAttr,
        ),
        jsir.JsirIdentifierOp,
    )

  def test_extract_computed_op_or_literal_attr_falls_back_to_literal(self):
    attr = jsir.JsirIdentifierAttr.get('a')
    self.assertEqual(
        base._extract_computed_op_or_literal_attr(
            None, jsir.JsirExpressionOpInterface, attr, jsir.JsirIdentifierAttr
        ),
        attr,
    )
    self.assertIsNone(
        base._extract_computed_op_or_literal_attr(
            None, jsir.JsirExpressionOpInterface, None, jsir.JsirIdentifierAttr
        )
    )

  def test_extract_computed_op_or_literal_attr_raises_for_wrong_types(self):
    with self.assertRaises(TypeError):
      base._extract_computed_op_or_literal_attr(
          jsir.JsirIdentifierRefOp('a').result,
          jsir.JsirExpressionOpInterface,
          None,
          jsir.JsirIdentifierAttr,
      )
    with self.assertRaisesRegex(TypeError, 'got StringAttr'):
      base._extract_computed_op_or_literal_attr(
          None,
          jsir.JsirExpressionOpInterface,
          ir.StringAttr.get('a'),
          jsir.JsirIdentifierAttr,
      )

  def test_extract_split_field_returns_first_set_slot(self):
    identifier = jsir.JsirIdentifierOp('a')
    self.assertIs(
        base._extract_split_field(None, identifier, required=True), identifier
    )

  def test_extract_split_field_returns_none_if_optional_and_unset(self):
    self.assertIsNone(base._extract_split_field(None, None, required=False))

  def test_extract_split_field_raises_if_required_and_unset(self):
    with self.assertRaises(ValueError):
      base._extract_split_field(None, None, required=True)


if __name__ == '__main__':
  absltest.main()
