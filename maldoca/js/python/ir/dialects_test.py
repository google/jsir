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

"""Tests showcasing how to create JSIR and JSHIR operations in Python."""

from typing import TypeVar

from absl.testing import absltest
from mlir import ir

from maldoca.js.python.ir import _jsir_ext
from maldoca.js.python.ir import conversion
from maldoca.js.python.ir import jshir
from maldoca.js.python.ir import jsir

_OpT = TypeVar('_OpT', bound=ir.OpView)


class DialectsTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.ctx = ir.Context()
    self.ctx.allow_unregistered_dialects = True
    jsir.register_dialects(self.ctx)
    self.ctx_manager = self.ctx.__enter__()
    self.loc = ir.Location.unknown()
    self.loc_manager = self.loc.__enter__()

  def tearDown(self):
    self.loc_manager.__exit__(None, None, None)
    self.ctx_manager.__exit__(None, None, None)
    super().tearDown()

  def test_create_jsir_expressions_and_statements(self):
    """Showcase creating expressions and statements without regions in JSIR."""
    module = ir.Module.create()
    with ir.InsertionPoint(module.body):
      # a + b;
      stmt_op = jsir.JsirExpressionStatementOp(
          expression=jsir.JsirBinaryExpressionOp(
              operator_='+',
              left=jsir.JsirIdentifierOp('a'),
              right=jsir.JsirIdentifierOp('b'),
          )
      )
      self.assertIsNotNone(stmt_op)

      # return -a;
      ret_op = jsir.JsirReturnStatementOp(
          argument=jsir.JsirUnaryExpressionOp(
              operator_='-',
              prefix=True,
              argument=jsir.JsirIdentifierOp('a'),
          )
      )
      self.assertIsNotNone(ret_op)

    self.assertTrue(module.operation.verify())
    self.assertEqual(
        str(module),
        """module {
  %0 = "jsir.identifier"() <{name = "a"}> : () -> !jsir.any
  %1 = "jsir.identifier"() <{name = "b"}> : () -> !jsir.any
  %2 = "jsir.binary_expression"(%0, %1) <{operator_ = "+"}> : (!jsir.any, !jsir.any) -> !jsir.any
  "jsir.expression_statement"(%2) : (!jsir.any) -> ()
  %3 = "jsir.identifier"() <{name = "a"}> : () -> !jsir.any
  %4 = "jsir.unary_expression"(%3) <{operator_ = "-", prefix = true}> : (!jsir.any) -> !jsir.any
  "jsir.return_statement"(%4) : (!jsir.any) -> ()
}
""",
    )

  def test_create_complex_js_computation(self):
    """Showcase a complete JavaScript computation built with JSIR and JSHIR ops."""
    # Equivalent to:
    # const x = 10;
    # const y = 20;
    # if (true) {
    #   return x * y;
    # }
    module = ir.Module.create()
    with ir.InsertionPoint(module.body):
      # 1. Variable declaration: const x = 10. The constructor fills the
      # `declarations` region and terminates it with `JsirExprsRegionEndOp`.
      jsir.JsirVariableDeclarationOp(
          kind='const',
          declarations=lambda: [
              jsir.JsirVariableDeclaratorOp(
                  id=jsir.JsirIdentifierRefOp('x'),
                  init=jsir.JsirNumericLiteralOp(10.0),
              )
          ],
      )

      # 2. Variable declaration: const y = 20
      jsir.JsirVariableDeclarationOp(
          kind='const',
          declarations=lambda: [
              jsir.JsirVariableDeclaratorOp(
                  id=jsir.JsirIdentifierRefOp('y'),
                  init=jsir.JsirNumericLiteralOp(20.0),
              )
          ],
      )

      # 3. If statement: if (true) { return x * y; }
      if_op = jshir.JshirIfStatementOp(test=jsir.JsirBooleanLiteralOp(True))
      with ir.InsertionPoint(if_op.consequent.blocks.append()):
        jsir.JsirReturnStatementOp(
            argument=jsir.JsirBinaryExpressionOp(
                operator_='*',
                left=jsir.JsirIdentifierOp('x'),
                right=jsir.JsirIdentifierOp('y'),
            )
        )

    self.assertTrue(module.operation.verify())
    self.assertEqual(
        str(module),
        """module {
  "jsir.variable_declaration"() <{kind = "const"}> ({
    %1 = "jsir.identifier_ref"() <{name = "x"}> : () -> !jsir.any
    %2 = "jsir.numeric_literal"() <{value = 1.000000e+01 : f64}> : () -> !jsir.any
    %3 = "jsir.variable_declarator"(%1, %2) : (!jsir.any, !jsir.any) -> !jsir.any
    "jsir.exprs_region_end"(%3) : (!jsir.any) -> ()
  }) : () -> ()
  "jsir.variable_declaration"() <{kind = "const"}> ({
    %1 = "jsir.identifier_ref"() <{name = "y"}> : () -> !jsir.any
    %2 = "jsir.numeric_literal"() <{value = 2.000000e+01 : f64}> : () -> !jsir.any
    %3 = "jsir.variable_declarator"(%1, %2) : (!jsir.any, !jsir.any) -> !jsir.any
    "jsir.exprs_region_end"(%3) : (!jsir.any) -> ()
  }) : () -> ()
  %0 = "jsir.boolean_literal"() <{value = true}> : () -> !jsir.any
  "jshir.if_statement"(%0) ({
    %1 = "jsir.identifier"() <{name = "x"}> : () -> !jsir.any
    %2 = "jsir.identifier"() <{name = "y"}> : () -> !jsir.any
    %3 = "jsir.binary_expression"(%1, %2) <{operator_ = "*"}> : (!jsir.any, !jsir.any) -> !jsir.any
    "jsir.return_statement"(%3) : (!jsir.any) -> ()
  }, {
  }) : (!jsir.any) -> ()
}
""",
    )

  def test_parse_js_to_file_op(self):
    """Showcase parsing JS source directly to JsirFileOp and traversing/manipulating it."""
    source = """
      const ws = new WebSocket("wss://example.com");
      console.log(ws);
    """
    file_op = conversion.parse_js_to_file_op(source, context=self.ctx)
    self.assertEqual(
        str(file_op),
        """#loc = #jsir<trivia <L 3 C 14>, <L 3 C 17>, "log", 68, 71, 0>
"jsir.file"() <{comments = []}> ({
  "jsir.program"() <{source_type = "script"}> ({
    "jsir.variable_declaration"() <{kind = "const"}> ({
      %4 = "jsir.identifier_ref"() <{name = "ws"}> : () -> !jsir.any
      %5 = "jsir.identifier"() <{name = "WebSocket"}> : () -> !jsir.any
      %6 = "jsir.string_literal"() <{value = "wss://example.com"}> : () -> !jsir.any
      %7 = "jsir.new_expression"(%5, %6) : (!jsir.any, !jsir.any) -> !jsir.any
      %8 = "jsir.variable_declarator"(%4, %7) : (!jsir.any, !jsir.any) -> !jsir.any
      "jsir.exprs_region_end"(%8) : (!jsir.any) -> ()
    }) : () -> ()
    %0 = "jsir.identifier"() <{name = "console"}> : () -> !jsir.any
    %1 = "jsir.member_expression"(%0) <{literal_property = #jsir<identifier #loc, "log">}> : (!jsir.any) -> !jsir.any
    %2 = "jsir.identifier"() <{name = "ws"}> : () -> !jsir.any
    %3 = "jsir.call_expression"(%1, %2) : (!jsir.any, !jsir.any) -> !jsir.any
    "jsir.expression_statement"(%3) : (!jsir.any) -> ()
  }, {
  ^bb0:
  }) : () -> ()
}) : () -> ()
""",
    )

    # 1. Direct typed downcasting and isinstance checks on the op hierarchy:
    self.assertIsInstance(file_op, jsir.JsirFileOp)
    file_op: jsir.JsirFileOp

    # Downcast the top-level operation in file_op to JsirProgramOp
    assert len(file_op.program.blocks) == 1
    first_op = file_op.program.blocks[0].operations[0]
    self.assertIsInstance(first_op.opview, jsir.JsirProgramOp)
    program_op: jsir.JsirProgramOp = first_op.opview
    self.assertEqual(program_op.source_type.value, 'script')

    # Downcast the first statement in program_op to JsirVariableDeclarationOp
    assert len(program_op.body.blocks) == 1
    var_decl_raw = program_op.body.blocks[0].operations[0]
    self.assertIsInstance(var_decl_raw.opview, jsir.JsirVariableDeclarationOp)
    var_decl: jsir.JsirVariableDeclarationOp = var_decl_raw.opview
    self.assertEqual(var_decl.kind.value, 'const')

    # 2. Programmatic traversal using walk and isinstance() downcasting:
    all_ops: list[ir.Operation] = []
    identifiers: list[jsir.JsirIdentifierOp] = []
    identifier_refs: list[jsir.JsirIdentifierRefOp] = []
    member_exprs: list[jsir.JsirMemberExpressionOp] = []
    new_exprs: list[jsir.JsirNewExpressionOp] = []
    call_exprs: list[jsir.JsirCallExpressionOp] = []

    def callback(op: ir.Operation) -> ir.WalkResult:
      all_ops.append(op)

      # Cast generic ir.Operation to concrete typed Jsir**Op
      typed_op = op.opview
      if isinstance(typed_op, jsir.JsirIdentifierOp):
        identifiers.append(typed_op)
      elif isinstance(typed_op, jsir.JsirIdentifierRefOp):
        identifier_refs.append(typed_op)
      elif isinstance(typed_op, jsir.JsirMemberExpressionOp):
        member_exprs.append(typed_op)
      elif isinstance(typed_op, jsir.JsirNewExpressionOp):
        new_exprs.append(typed_op)
      elif isinstance(typed_op, jsir.JsirCallExpressionOp):
        call_exprs.append(typed_op)
      return ir.WalkResult.ADVANCE

    file_op.walk(callback)

    # Verify extracted typed operations
    id_names = [id_op.name.value for id_op in identifiers]
    self.assertEqual(id_names, ['WebSocket', 'console', 'ws'])

    id_ref_names = [ref_op.name.value for ref_op in identifier_refs]
    self.assertEqual(id_ref_names, ['ws'])

    self.assertLen(member_exprs, 1)
    self.assertLen(new_exprs, 1)
    self.assertLen(call_exprs, 1)

    # 3. Programmatic manipulation:
    # a) Rename identifier 'WebSocket' -> 'SecureSocket'
    for id_op in identifiers:
      if id_op.name.value == 'WebSocket':
        id_op.name = ir.StringAttr.get('SecureSocket')
        # Note - can't do this since value is read-only:
        #   id_op.name.value = 'SecureSocket'

    # b) Insert a debugger statement after the call expression statement
    for op in all_ops:
      if op.name == 'jsir.expression_statement':
        with ir.InsertionPoint.after(op):
          jsir.JsirDebuggerStatementOp()

    # Verify modified IR
    self.assertTrue(file_op.operation.verify())
    self.assertEqual(
        str(file_op),
        """#loc = #jsir<trivia <L 3 C 14>, <L 3 C 17>, "log", 68, 71, 0>
"jsir.file"() <{comments = []}> ({
  "jsir.program"() <{source_type = "script"}> ({
    "jsir.variable_declaration"() <{kind = "const"}> ({
      %4 = "jsir.identifier_ref"() <{name = "ws"}> : () -> !jsir.any
      %5 = "jsir.identifier"() <{name = "SecureSocket"}> : () -> !jsir.any
      %6 = "jsir.string_literal"() <{value = "wss://example.com"}> : () -> !jsir.any
      %7 = "jsir.new_expression"(%5, %6) : (!jsir.any, !jsir.any) -> !jsir.any
      %8 = "jsir.variable_declarator"(%4, %7) : (!jsir.any, !jsir.any) -> !jsir.any
      "jsir.exprs_region_end"(%8) : (!jsir.any) -> ()
    }) : () -> ()
    %0 = "jsir.identifier"() <{name = "console"}> : () -> !jsir.any
    %1 = "jsir.member_expression"(%0) <{literal_property = #jsir<identifier #loc, "log">}> : (!jsir.any) -> !jsir.any
    %2 = "jsir.identifier"() <{name = "ws"}> : () -> !jsir.any
    %3 = "jsir.call_expression"(%1, %2) : (!jsir.any, !jsir.any) -> !jsir.any
    "jsir.expression_statement"(%3) : (!jsir.any) -> ()
    "jsir.debugger_statement"() : () -> ()
  }, {
  ^bb0:
  }) : () -> ()
}) : () -> ()
""",
    )

    # 4. Typed attribute access and verification on AST operations:
    self.assertIsInstance(
        member_exprs[0].literal_property, jsir.JsirIdentifierAttr
    )
    literal_prop: jsir.JsirIdentifierAttr = member_exprs[0].literal_property
    self.assertEqual(literal_prop.name.value, 'log')
    self.assertIsInstance(literal_prop.loc, jsir.JsirTriviaAttr)
    self.assertIsInstance(literal_prop.loc.loc, jsir.JsirLocationAttr)
    self.assertEqual(literal_prop.loc.loc.start.line, 3)
    self.assertEqual(literal_prop.loc.loc.start.column, 14)
    self.assertEqual(literal_prop.loc.loc.end.line, 3)
    self.assertEqual(literal_prop.loc.loc.end.column, 17)
    self.assertEqual(literal_prop.loc.loc.identifier_name.value, 'log')
    self.assertEqual(literal_prop.loc.loc.start_index, 68)
    self.assertEqual(literal_prop.loc.loc.end_index, 71)

  def test_op_location_stays_a_location(self):
    """`op.location` must remain an ir.Location for ops carrying trivia.

    JsirTriviaAttr is a LocationAttr, so binding it registers a type caster
    keyed on its TypeID. PyLocation.maybeDownCast() consults that same registry
    but invokes the caster with an ir.Location, so a caster that assumes an
    ir.Attribute makes `op.location` raise for every op that carries trivia.
    """
    source = 'console.log("hello");'
    file_op = conversion.parse_js_to_file_op(source, context=self.ctx)

    call_exprs: list[jsir.JsirCallExpressionOp] = []

    def callback(op: ir.Operation) -> ir.WalkResult:
      if isinstance(op.opview, jsir.JsirCallExpressionOp):
        call_exprs.append(op.opview)
      return ir.WalkResult.ADVANCE

    file_op.walk(callback)
    self.assertLen(call_exprs, 1)

    loc = call_exprs[0].location
    self.assertIsInstance(loc, ir.Location)

    # The attribute itself still downcasts, so line/col are directly readable.
    trivia = loc.attr.maybe_downcast()
    self.assertIsInstance(trivia, jsir.JsirTriviaAttr)
    self.assertEqual(trivia.loc.start.line, 1)
    self.assertEqual(trivia.loc.start.column, 0)

  def test_jsir_attributes_creation_and_properties(self):
    """Verify factory creation, downcasting, and properties of JSIR attributes."""
    # 1. PositionAttr
    pos_start = jsir.PositionAttr.get(line=1, column=2)
    pos_end = jsir.PositionAttr.get(line=1, column=10)
    self.assertIsInstance(pos_start, ir.Attribute)
    self.assertIsInstance(pos_start, jsir.JsirPositionAttr)
    self.assertEqual(pos_start.line, 1)
    self.assertEqual(pos_start.column, 2)
    self.assertEqual(str(pos_start), '#jsir.position<L 1 C 2>')

    # Casting constructor from generic ir.Attribute
    raw_attr = ir.Attribute.parse(str(pos_start))
    downcasted_pos = jsir.PositionAttr(raw_attr)
    self.assertEqual(downcasted_pos.line, 1)

    # 2. LocationAttr
    loc = jsir.LocationAttr.get(
        start=pos_start,
        end=pos_end,
        identifier_name='my_var',
        start_index=10,
        end_index=18,
        scope_uid=1,
    )
    self.assertIsInstance(loc, jsir.JsirLocationAttr)
    self.assertEqual(loc.start.line, 1)
    self.assertEqual(loc.end.column, 10)
    self.assertEqual(loc.identifier_name.value, 'my_var')
    self.assertEqual(loc.start_index, 10)
    self.assertEqual(loc.end_index, 18)
    self.assertEqual(loc.scope_uid, 1)

    # 3. SymbolIdAttr
    sym = jsir.SymbolIdAttr.get('sym1', binding_uid=42)
    self.assertIsInstance(sym, jsir.JsirSymbolIdAttr)
    self.assertEqual(sym.name.value, 'sym1')
    self.assertEqual(sym.binding_uid, 42)

    # 4. TriviaAttr
    trivia = jsir.TriviaAttr.get(
        loc=loc,
        leading_comment_uids=[101, 102],
        trailing_comment_uids=[103],
        referenced_symbol=sym,
        defined_symbols=[sym],
    )
    self.assertIsInstance(trivia, jsir.JsirTriviaAttr)
    self.assertEqual(trivia.loc.start.line, 1)
    self.assertEqual(trivia.leading_comment_uids, [101, 102])
    self.assertEqual(trivia.trailing_comment_uids, [103])
    self.assertEqual(trivia.inner_comment_uids, [])
    self.assertEqual(trivia.referenced_symbol.name.value, 'sym1')
    self.assertLen(trivia.defined_symbols, 1)
    self.assertIsInstance(trivia.as_location, ir.Location)
    rec_trivia = jsir.JsirTriviaAttr(trivia.as_location.attr)
    self.assertIsInstance(rec_trivia, jsir.JsirTriviaAttr)
    self.assertEqual(rec_trivia.loc.start.line, 1)
    self.assertIsNone(trivia.extra)

    # Babel's `extra` is a generic dictionary in the trivia.
    extra_trivia = jsir.TriviaAttr.get(
        loc=loc,
        extra=ir.DictAttr.get({
            'raw': ir.StringAttr.get('"sample_string"'),
            'rawValue': ir.StringAttr.get('sample_string'),
        }),
    )
    self.assertIsInstance(extra_trivia.extra, ir.DictAttr)
    self.assertEqual(extra_trivia.extra['raw'].value, '"sample_string"')
    self.assertEqual(extra_trivia.extra['rawValue'].value, 'sample_string')

    # 5. Comments
    cb = jsir.CommentBlockAttr.get(loc=loc, value='/* hello */')
    self.assertEqual(cb.value.value, '/* hello */')
    self.assertEqual(cb.loc.start.line, 1)

    cl = jsir.CommentLineAttr.get(loc=loc, value='// line')
    self.assertEqual(cl.value.value, '// line')

    # 6. IdentifierAttr and PrivateNameAttr
    id_attr = jsir.IdentifierAttr.get('myIdentifier', loc=trivia)
    self.assertIsInstance(id_attr, jsir.JsirIdentifierAttr)
    self.assertEqual(id_attr.name.value, 'myIdentifier')
    self.assertEqual(id_attr.loc.loc.start.line, 1)

    pname_attr = jsir.PrivateNameAttr.get(id=id_attr, loc=trivia)
    self.assertIsInstance(pname_attr, jsir.JsirPrivateNameAttr)
    self.assertEqual(pname_attr.id.name.value, 'myIdentifier')

    # 7. StringLiteralAttr: the `extra` is in the `loc` trivia.
    str_lit = jsir.StringLiteralAttr.get('sample_string', loc=extra_trivia)
    self.assertIsInstance(str_lit, jsir.JsirStringLiteralAttr)
    self.assertEqual(str_lit.value.value, 'sample_string')
    self.assertEqual(str_lit.loc.extra['raw'].value, '"sample_string"')
    self.assertEqual(str_lit.loc.extra['rawValue'].value, 'sample_string')

    # 8. NumericLiteralAttr
    num_trivia = jsir.TriviaAttr.get(
        extra=ir.DictAttr.get({
            'raw': ir.StringAttr.get('42.5'),
            'rawValue': ir.FloatAttr.get_f64(42.5),
        }),
    )
    num_lit = jsir.NumericLiteralAttr.get(42.5, loc=num_trivia)
    self.assertIsInstance(num_lit, jsir.JsirNumericLiteralAttr)
    self.assertAlmostEqual(num_lit.value.value, 42.5)
    self.assertEqual(num_lit.loc.extra['raw'].value, '42.5')
    self.assertAlmostEqual(num_lit.loc.extra['rawValue'].value, 42.5)

    # 9. BigIntLiteralAttr
    bigint_lit = jsir.BigIntLiteralAttr.get('9007199254740993', loc=trivia)
    self.assertIsInstance(bigint_lit, jsir.JsirBigIntLiteralAttr)
    self.assertEqual(bigint_lit.value.value, '9007199254740993')
    self.assertIsNone(bigint_lit.loc.extra)
    self.assertEqual(bigint_lit.loc.loc.start.line, 1)
    self.assertEqual(bigint_lit.loc.leading_comment_uids, [101, 102])

    # 10. RegExpLiteralAttr
    regexp_lit = jsir.RegExpLiteralAttr.get('abc+', 'gi')
    self.assertIsInstance(regexp_lit, jsir.JsirRegExpLiteralAttr)
    self.assertEqual(regexp_lit.pattern.value, 'abc+')
    self.assertEqual(regexp_lit.flags.value, 'gi')

    # 11. NullLiteralAttr
    null_lit = jsir.NullLiteralAttr.get()
    self.assertIsInstance(null_lit, jsir.JsirNullLiteralAttr)

    # 13. Import/Export specifiers
    imp_spec = jsir.ImportSpecifierAttr.get(local=id_attr, imported=id_attr)
    self.assertIsInstance(imp_spec, jsir.JsirImportSpecifierAttr)
    self.assertEqual(imp_spec.local.name.value, 'myIdentifier')

    imp_default = jsir.ImportDefaultSpecifierAttr.get(local=id_attr)
    self.assertIsInstance(imp_default, jsir.JsirImportDefaultSpecifierAttr)
    self.assertEqual(imp_default.local.name.value, 'myIdentifier')

    imp_ns = jsir.ImportNamespaceSpecifierAttr.get(local=id_attr)
    self.assertIsInstance(imp_ns, jsir.JsirImportNamespaceSpecifierAttr)
    self.assertEqual(imp_ns.local.name.value, 'myIdentifier')

    imp_attr = jsir.ImportAttributeAttr.get(
        key=id_attr, value=str_lit, loc=trivia
    )
    self.assertIsInstance(imp_attr, jsir.JsirImportAttributeAttr)
    self.assertEqual(imp_attr.key.name.value, 'myIdentifier')
    self.assertEqual(imp_attr.value.value.value, 'sample_string')
    self.assertEqual(imp_attr.loc.loc.start.line, 1)
    self.assertEqual(imp_attr.loc.leading_comment_uids, [101, 102])

    # 14. Directives
    interp_dir = jsir.InterpreterDirectiveAttr.get(value='#!/usr/bin/env node')
    self.assertIsInstance(interp_dir, jsir.JsirInterpreterDirectiveAttr)
    self.assertEqual(interp_dir.value.value, '#!/usr/bin/env node')

  def test_jsir_enums(self):
    """Verify loop kind enum in Python."""
    self.assertEqual(jsir.ForInOfKind.ForIn.name, 'ForIn')
    self.assertEqual(jsir.ForInOfKind.ForOf.name, 'ForOf')

  def test_create_op_with_custom_attribute(self):
    """Verify passing typed attributes when constructing JSIR operations."""
    module = ir.Module.create()
    with ir.InsertionPoint(module.body):
      base_id = jsir.JsirIdentifierOp('console')
      member_op = jsir.JsirMemberExpressionOp(
          object=base_id,
          literal_property=jsir.IdentifierAttr.get('log'),
      )
      self.assertIsNotNone(member_op)
      self.assertEqual(member_op.literal_property.name.value, 'log')

    self.assertTrue(module.operation.verify())
    self.assertIn('literal_property = #jsir<identifier', str(module))

  def test_op_interfaces_and_child_op_extractors(self):
    """Verify `typed_<field>` properties and `Jsir*OpInterface` checks."""
    source = """
      function f(a) {
        const x = 10;
        if (x > 0) {
          return x + a;
        }
        return;
      }
    """
    file_op = conversion.parse_js_to_file_op(source, context=self.ctx)
    self.assertIsInstance(file_op, jsir.JsirNodeOpInterface)

    program_op = file_op.typed_program
    self.assertIsInstance(program_op, jsir.JsirProgramOp)
    self.assertIsInstance(program_op, jsir.JsirNodeOpInterface)
    self.assertIsInstance(program_op, jsir.JsirNode)
    self.assertNotIsInstance(program_op, jsir.JsirNodeAttrInterface)

    top_stmts = program_op.typed_body
    self.assertLen(top_stmts, 1)
    fn_decl = top_stmts[0]
    self.assertIsInstance(fn_decl, jsir.JsirFunctionDeclarationOp)
    self.assertIsInstance(fn_decl, jsir.JsirDeclarationOpInterface)
    self.assertIsInstance(fn_decl, jsir.JsirFunctionOpInterface)
    params = fn_decl.typed_params
    self.assertLen(params, 1)
    self.assertIsInstance(params[0], jsir.JsirIdentifierRefOp)
    self.assertIsInstance(params[0], jsir.JsirPatternRefOpInterface)
    self.assertEqual(params[0].name.value, 'a')

    fn_body = fn_decl.typed_body
    self.assertIsInstance(fn_body, jshir.JshirBlockStatementOp)
    stmts = fn_body.typed_body
    self.assertLen(stmts, 3)
    for stmt in stmts:
      self.assertIsInstance(stmt, jsir.JsirProgramBodyElementOpInterface)
      self.assertIsInstance(stmt, jsir.JsirStatementOpInterface)

    # 1. VariableDeclaration -> typed_declarations -> [VariableDeclarator]
    var_decl = stmts[0]
    self.assertIsInstance(var_decl, jsir.JsirVariableDeclarationOp)
    self.assertIsInstance(var_decl, jsir.JsirDeclarationOpInterface)
    declarators = var_decl.typed_declarations
    self.assertLen(declarators, 1)
    declarator = declarators[0]
    self.assertIsInstance(declarator, jsir.JsirVariableDeclaratorOp)
    self.assertIsInstance(declarator.typed_id, jsir.JsirIdentifierRefOp)
    self.assertIsInstance(declarator.typed_id, jsir.JsirLValRefOpInterface)
    self.assertIsInstance(declarator.typed_id, jsir.JsirPatternRefOpInterface)
    self.assertEqual(declarator.typed_id.name.value, 'x')
    self.assertIsInstance(declarator.typed_init, jsir.JsirNumericLiteralOp)
    self.assertIsInstance(declarator.typed_init, jsir.JsirExpressionOpInterface)
    self.assertIsInstance(declarator.typed_init, jsir.JsirLiteralOpInterface)

    # 2. IfStatement -> typed_test, typed_consequent, typed_alternate
    if_op = stmts[1]
    self.assertIsInstance(if_op, jshir.JshirIfStatementOp)
    test_op = if_op.typed_test
    self.assertIsInstance(test_op, jsir.JsirBinaryExpressionOp)
    self.assertIsInstance(test_op, jsir.JsirExpressionOpInterface)
    self.assertEqual(test_op.operator_.value, '>')
    self.assertIsInstance(test_op.typed_left, jsir.JsirIdentifierOp)
    self.assertIsInstance(test_op.typed_left, jsir.JsirExpressionOpInterface)
    self.assertEqual(test_op.typed_left.name.value, 'x')
    self.assertIsInstance(test_op.typed_right, jsir.JsirNumericLiteralOp)
    self.assertIsInstance(test_op.typed_right, jsir.JsirLiteralOpInterface)

    consequent_op = if_op.typed_consequent
    self.assertIsInstance(consequent_op, jshir.JshirBlockStatementOp)
    self.assertIsInstance(consequent_op, jsir.JsirStatementOpInterface)
    self.assertIsNone(if_op.typed_alternate)

    block_stmts = consequent_op.typed_body
    self.assertLen(block_stmts, 1)
    ret_with_arg = block_stmts[0]
    self.assertIsInstance(ret_with_arg, jsir.JsirReturnStatementOp)
    ret_arg = ret_with_arg.typed_argument
    self.assertIsInstance(ret_arg, jsir.JsirBinaryExpressionOp)
    self.assertIsInstance(ret_arg, jsir.JsirExpressionOpInterface)
    self.assertEqual(ret_arg.typed_left.name.value, 'x')
    self.assertIsInstance(ret_arg.typed_right, jsir.JsirIdentifierOp)
    self.assertEqual(ret_arg.typed_right.name.value, 'a')

    # 3. ReturnStatement without argument -> typed_argument is None
    bare_ret = stmts[2]
    self.assertIsInstance(bare_ret, jsir.JsirReturnStatementOp)
    self.assertIsNone(bare_ret.typed_argument)

  def test_function_ops_typed_params(self):
    """Verify `typed_params` reads the `params` region of function ops."""
    source = """
      (a, b) => a;
      ({ m(a, b) {} });
      class C {
        m(a, b) {}
        #p(a, b) {}
      }
    """
    file_op = conversion.parse_js_to_file_op(source, context=self.ctx)
    op_types = (
        jsir.JsirArrowFunctionExpressionOp,
        jsir.JsirObjectMethodOp,
        jsir.JsirClassMethodOp,
        jsir.JsirClassPrivateMethodOp,
    )
    function_ops: list[ir.OpView] = []

    def callback(op: ir.Operation) -> ir.WalkResult:
      if isinstance(op.opview, op_types):
        function_ops.append(op.opview)
      return ir.WalkResult.ADVANCE

    file_op.walk(callback)
    self.assertCountEqual([type(op) for op in function_ops], op_types)

    for function_op in function_ops:
      with self.subTest(type(function_op).__name__):
        params = function_op.typed_params
        self.assertLen(params, 2)
        for param, name in zip(params, ('a', 'b')):
          self.assertIsInstance(param, jsir.JsirIdentifierRefOp)
          self.assertEqual(param.name.value, name)

  def test_export_specifier_typed_local(self):
    """Verify `typed_local` accepts each op kind a specifier's `local` has."""
    # An Identifier `local` lowers to `jsir.identifier_ref`, but a StringLiteral
    # `local` (only valid with a `from` clause) to `jsir.string_literal`.
    source = """
      const a = 1;
      export { a as b };
      export { 'c' as d } from 'm';
    """
    file_op = conversion.parse_js_to_file_op(source, context=self.ctx)
    specifiers: list[jsir.JsirExportSpecifierOp] = []

    def callback(op: ir.Operation) -> ir.WalkResult:
      if isinstance(op.opview, jsir.JsirExportSpecifierOp):
        specifiers.append(op.opview)
      return ir.WalkResult.ADVANCE

    file_op.walk(callback)
    self.assertLen(specifiers, 2)
    self.assertIsInstance(specifiers[0].typed_local, jsir.JsirIdentifierRefOp)
    self.assertEqual(specifiers[0].typed_local.name.value, 'a')
    self.assertIsInstance(specifiers[1].typed_local, jsir.JsirStringLiteralOp)
    self.assertEqual(specifiers[1].typed_local.value.value, 'c')

  def _collect_ops(self, file_op: ir.OpView, op_type: type[_OpT]) -> list[_OpT]:
    ops: list[_OpT] = []

    def callback(op: ir.Operation) -> ir.WalkResult:
      if isinstance(op.opview, op_type):
        ops.append(op.opview)
      return ir.WalkResult.ADVANCE

    file_op.walk(callback)
    return ops

  def _single_op(self, file_op: ir.OpView, op_type: type[_OpT]) -> _OpT:
    ops = self._collect_ops(file_op, op_type)
    self.assertLen(ops, 1)
    return ops[0]

  def test_split_fields_typed_properties(self):
    """Verify `typed_<field>` of fields split across several op slots."""
    source = """
      for (let i = 0; i < 1; i++) {}
      for (i = 0; ; ) {}
      for (;;) {}
      for (const k in o) {}
      for (k in o) {}
      for (const v of xs) {}
      for (v of xs) {}
      (a) => { return a; };
      (a) => a;
    """
    file_op = conversion.parse_js_to_file_op(source, context=self.ctx)

    # ForStatement.init: `init_declaration` or `init_expression`, or neither.
    for_ops = self._collect_ops(file_op, jshir.JshirForStatementOp)
    self.assertLen(for_ops, 3)
    self.assertIsInstance(for_ops[0].typed_init, jsir.JsirVariableDeclarationOp)
    self.assertIsInstance(
        for_ops[1].typed_init, jsir.JsirAssignmentExpressionOp
    )
    self.assertIsNone(for_ops[2].typed_init)
    self.assertIn('init', type(for_ops[0]).VISITOR_KEYS)
    self.assertEqual(
        for_ops[0].get_field('init').operation,
        for_ops[0].typed_init.operation,
    )

    # For{In,Of}Statement.left: `left_declaration` or `left_lval`.
    for op_type, name in (
        (jshir.JshirForInStatementOp, 'k'),
        (jshir.JshirForOfStatementOp, 'v'),
    ):
      with self.subTest(op_type.__name__):
        ops = self._collect_ops(file_op, op_type)
        self.assertLen(ops, 2)
        declaration = ops[0].typed_left
        self.assertIsInstance(declaration, jsir.JsirVariableDeclarationOp)
        self.assertEqual(declaration.kind.value, 'const')
        (declarator,) = declaration.typed_declarations
        self.assertEqual(declarator.typed_id.name.value, name)
        self.assertIsInstance(ops[1].typed_left, jsir.JsirIdentifierRefOp)
        self.assertEqual(ops[1].typed_left.name.value, name)

    # ArrowFunctionExpression.body: `body_statement` or `body_expression`.
    arrow_ops = self._collect_ops(file_op, jsir.JsirArrowFunctionExpressionOp)
    self.assertLen(arrow_ops, 2)
    self.assertIsInstance(arrow_ops[0].typed_body, jshir.JshirBlockStatementOp)
    self.assertIsInstance(arrow_ops[1].typed_body, jsir.JsirIdentifierOp)
    self.assertEqual(arrow_ops[1].typed_body.name.value, 'a')

  def test_plain_object_typed_properties(self):
    """Verify `typed_<field>` of fields holding plain objects."""
    source = """#!/usr/bin/env node
      s = 'x';
      `a${b}`;
    """
    file_op = conversion.parse_js_to_file_op(source, context=self.ctx)

    # A literal's `extra` is a generic dictionary in the op's trivia location,
    # not a field of the op, so traversal doesn't visit it.
    string_op = self._single_op(file_op, jsir.JsirStringLiteralOp)
    trivia = string_op.location.attr.maybe_downcast()
    self.assertIsInstance(trivia, jsir.JsirTriviaAttr)
    self.assertIsInstance(trivia.extra, ir.DictAttr)
    self.assertEqual(trivia.extra['raw'].value, "'x'")
    self.assertEqual(trivia.extra['rawValue'].value, 'x')
    self.assertNotIn('extra', type(string_op).VISITOR_KEYS)

    # Ops for plain objects are `JsirObject`s too.
    element_op = self._collect_ops(file_op, jsir.JsirTemplateElementOp)[0]
    value = element_op.typed_value
    self.assertIsInstance(value, jsir.JsirTemplateElementValueOp)
    self.assertIsInstance(value, jsir.JsirObject)
    self.assertNotIsInstance(value, jsir.JsirNode)
    self.assertEqual(value.typed_raw, 'a')
    self.assertEqual(value.typed_cooked, 'a')

    # `InterpreterDirective` is a node, but `Program.interpreter` is
    # `skip_traversal`, like in Babel.
    program_op = self._single_op(file_op, jsir.JsirProgramOp)
    interpreter = program_op.typed_interpreter
    self.assertIsInstance(interpreter, jsir.JsirInterpreterDirectiveAttr)
    self.assertIsInstance(interpreter, jsir.JsirNodeAttrInterface)
    self.assertEqual(interpreter.typed_value, '/usr/bin/env node')
    self.assertNotIn('interpreter', type(program_op).VISITOR_KEYS)

  def test_export_default_typed_declaration(self):
    """Verify `typed_declaration` reads either region of the declaration."""
    for source, expected_type in (
        ('export default function f() {}', jsir.JsirFunctionDeclarationOp),
        ('export default class C {}', jsir.JsirClassDeclarationOp),
        ('export default 1 + 2;', jsir.JsirBinaryExpressionOp),
    ):
      with self.subTest(source):
        file_op = conversion.parse_js_to_file_op(source, context=self.ctx)
        export_ops = self._collect_ops(
            file_op, jsir.JsirExportDefaultDeclarationOp
        )
        self.assertLen(export_ops, 1)
        self.assertIsInstance(export_ops[0].typed_declaration, expected_type)

  def test_babel_traverse_protocol_compatibility(self):
    """Verify `node_type`, `ALIASES`, `VISITOR_KEYS` and `get_field`."""
    source = """
      const x = 10;
      if (x > 0) {
        x + 1;
      }
    """
    file_op = conversion.parse_js_to_file_op(source, context=self.ctx)

    visited_types: list[str] = []
    expression_types: list[str] = []

    def walk_ast(node):
      if not isinstance(node, jsir.JsirNode):
        return
      visited_types.append(node.node_type)
      if 'Expression' in node.ALIASES and not isinstance(
          node, jsir.JsirLValRefOpInterface
      ):
        expression_types.append(node.node_type)
      for key in node.VISITOR_KEYS:
        child = node.get_field(key)
        if isinstance(child, list):
          for item in child:
            walk_ast(item)
        elif child is not None:
          walk_ast(child)

    walk_ast(file_op)

    self.assertEqual(
        visited_types,
        [
            'File',
            'Program',
            'VariableDeclaration',
            'VariableDeclarator',
            'Identifier',
            'NumericLiteral',
            'IfStatement',
            'BinaryExpression',
            'Identifier',
            'NumericLiteral',
            'BlockStatement',
            'ExpressionStatement',
            'BinaryExpression',
            'Identifier',
            'NumericLiteral',
        ],
    )
    self.assertEqual(
        expression_types,
        [
            'NumericLiteral',
            'BinaryExpression',
            'Identifier',
            'NumericLiteral',
            'BinaryExpression',
            'Identifier',
            'NumericLiteral',
        ],
    )

  def test_attr_child_fields_are_visitor_keys(self):
    """Verify children held in attributes are visitor keys, as on the AST."""
    source = """
      function f() {}
      a.b;
      L: for (;;) { break L; }
    """
    file_op = conversion.parse_js_to_file_op(source, context=self.ctx)

    function_op = self._single_op(file_op, jsir.JsirFunctionDeclarationOp)
    self.assertEqual(function_op.VISITOR_KEYS, ('id', 'params', 'body'))
    self.assertIsInstance(function_op.typed_id, jsir.JsirIdentifierAttr)
    self.assertEqual(function_op.typed_id.name.value, 'f')

    member_op = self._single_op(file_op, jsir.JsirMemberExpressionOp)
    self.assertIsInstance(member_op.typed_property, jsir.JsirIdentifierAttr)

    break_op = self._single_op(file_op, jshir.JshirBreakStatementOp)
    self.assertEqual(break_op.VISITOR_KEYS, ('label',))
    self.assertEqual(break_op.typed_label.name.value, 'L')

  def test_attributes_that_mirror_ast_nodes_are_jsir_nodes(self):
    """Verify attributes that mirror AST nodes are `JsirNode` instances."""
    source = 'class C { #b; m() { this.#b; } }'
    file_op = conversion.parse_js_to_file_op(source, context=self.ctx)
    member_op = self._single_op(file_op, jsir.JsirMemberExpressionOp)

    node = member_op.typed_property
    self.assertIsInstance(node, jsir.JsirPrivateNameAttr)
    self.assertIsInstance(node, jsir.JsirNodeAttrInterface)
    self.assertIsInstance(node, jsir.JsirNode)
    self.assertNotIsInstance(node, jsir.JsirNodeOpInterface)
    self.assertIsInstance(node, ir.Attribute)
    self.assertEqual(node.node_type, 'PrivateName')
    self.assertEqual(node.VISITOR_KEYS, ('id',))
    identifier = node.get_field('id')
    self.assertIsInstance(identifier, jsir.JsirIdentifierAttr)
    self.assertEqual(identifier.typed_name, 'b')
    self.assertIn('Expression', identifier.ALIASES)
    # The registered subclasses are what the bindings return, including for
    # attributes created through the bindings.
    self.assertIsInstance(
        jsir.JsirIdentifierAttr.get('b'), jsir.JsirIdentifierAttr
    )
    # `node_type` doesn't shadow the attribute's MLIR type.
    self.assertIsInstance(node.type, ir.Type)
    self.assertNotIsInstance(ir.StringAttr.get('b'), jsir.JsirNodeAttrInterface)

  def test_get_field_accepts_json_and_python_names(self):
    """Verify `get_field` resolves camelCase, snake_case and escaped names."""
    source = """
      class A extends B {}
      async function f() {}
      x + 1;
    """
    file_op = conversion.parse_js_to_file_op(source, context=self.ctx)

    class_op = self._single_op(file_op, jsir.JsirClassDeclarationOp)
    super_class = class_op.get_field('superClass')
    self.assertIsInstance(super_class, jsir.JsirIdentifierOp)
    self.assertEqual(class_op.get_field('super_class'), super_class)
    self.assertEqual(class_op.py_field_name('superClass'), 'super_class')

    function_op = self._single_op(file_op, jsir.JsirFunctionDeclarationOp)
    self.assertIs(function_op.get_field('async'), True)
    self.assertIs(function_op.get_field('async_'), True)
    self.assertEqual(function_op.py_field_name('async'), 'async_')

    binary_op = self._single_op(file_op, jsir.JsirBinaryExpressionOp)
    self.assertEqual(binary_op.get_field('operator'), '+')
    self.assertIsNone(binary_op.get_field('notAField'))

  def test_typed_properties_resolve_on_parsed_source(self):
    """Verify every generated `typed_<field>` property resolves on real ops."""
    source = """
      'use strict';
      label: for (const [a, , ...b] of c) { if (a) continue label; else break; }
      for (var k in o) {}
      for (let i = 0; i < 1; i++) {}
      while (x) {} do {} while (y);
      switch (x) { case 1: break; default: }
      try { throw e; } catch ({ m }) {} finally {}
      async function* f(p = 1, { q }, ...r) { yield await p; }
      const g = (a) => a ?? b?.c?.[d]?.(e);
      class C extends D {
        #p = 1; static s; static { this.#p; }
        constructor() { super(); }
        get x() { return this.#p; }
        #m() {} [k]() {}
      }
      new C()`t${1}`;
      ({ a, b: 2, [c]: 3, ...d, m() {}, get n() {}, 'q': 1, 4: 2, 5n: 3 });
      x = y || z && !w; x += typeof y; delete x.y; void 0;
      a ? b : c; (a, b); /re/g; null; true; 1.5; 10n;
      function h() { new.target; }
    """
    file_op = conversion.parse_js_to_file_op(source, context=self.ctx)
    seen_types: set[str] = set()

    def check(node: jsir.JsirNode) -> None:
      seen_types.add(type(node).__name__)
      for name in dir(type(node)):
        if not name.startswith('typed_'):
          continue
        with self.subTest(op=type(node).__name__, property=name):
          getattr(node, name)
      for key in node.VISITOR_KEYS:
        child = node.get_field(key)
        children = child if isinstance(child, list) else [child]
        for item in children:
          if item is not None:
            check(item)

    check(file_op)
    self.assertContainsSubset(
        {
            'JsirIdentifierAttr',
            'JsirPrivateNameAttr',
            'JsirStringLiteralAttr',
            'JsirNumericLiteralAttr',
            'JsirBigIntLiteralAttr',
            'JshirLabeledStatementOp',
            'JsirClassPrivatePropertyOp',
            'JsirMetaPropertyOp',
        },
        seen_types,
    )

  def test_print_js(self):
    """Verify `print_js` prints the JavaScript source of a jsir.file op."""
    file_op = conversion.parse_js_to_file_op(
        'const x = 1;\nf(x);', context=self.ctx
    )
    self.assertEqual(
        _jsir_ext.print_js(file_op.operation), 'const x = 1;\nf(x);'
    )

    program = self._single_op(file_op, jsir.JsirProgramOp)
    with self.assertRaisesRegex(TypeError, 'Expected a jsir.file op'):
      _jsir_ext.print_js(program.operation)

  def test_set_operands_changes_the_number_of_operands(self):
    """Verify `set_operands` can grow and shrink a variadic operand group."""
    file_op = conversion.parse_js_to_file_op('f(a, b);', context=self.ctx)
    call = self._single_op(file_op, jsir.JsirCallExpressionOp)
    a, b = call.arguments

    # Grow: f(a, b, c). `c` must be defined before the call.
    with ir.InsertionPoint(call), ir.Location.unknown():
      c = jsir.JsirIdentifierOp('c').result
    _jsir_ext.set_operands(call.operation, 1, 2, [a, b, c])
    self.assertLen(call.arguments, 3)
    self.assertTrue(call.verify())
    self.assertEqual(_jsir_ext.print_js(file_op.operation), 'f(a, b, c);')

    # Shrink: f(a). The ops that defined the removed operands are now unused.
    _jsir_ext.set_operands(call.operation, 1, 3, [a])
    b.owner.erase()
    c.owner.erase()
    self.assertLen(call.arguments, 1)
    self.assertTrue(call.verify())
    self.assertEqual(_jsir_ext.print_js(file_op.operation), 'f(a);')

    with self.assertRaises(IndexError):
      _jsir_ext.set_operands(call.operation, 1, 5, [])

  def test_set_operands_updates_operand_segment_sizes(self):
    """Verify `set_operands` keeps `operandSegmentSizes` in sync."""
    file_op = conversion.parse_js_to_file_op('`x${a}y`;', context=self.ctx)
    template = self._single_op(file_op, jsir.JsirTemplateLiteralOp)
    self.assertEqual(
        _jsir_ext.operand_segment_sizes(template.operation), [2, 1]
    )
    call = self._single_op(
        conversion.parse_js_to_file_op('f();', context=self.ctx),
        jsir.JsirCallExpressionOp,
    )
    self.assertIsNone(_jsir_ext.operand_segment_sizes(call.operation))

    (a,) = template.expressions
    with self.assertRaisesRegex(ValueError, 'requires `segment`'):
      _jsir_ext.set_operands(template.operation, 2, 1, [a, a])
    with self.assertRaisesRegex(ValueError, 'exactly the operand segment'):
      _jsir_ext.set_operands(template.operation, 1, 2, [a], segment=1)

    _jsir_ext.set_operands(template.operation, 2, 1, [a, a], segment=1)
    self.assertEqual(
        _jsir_ext.operand_segment_sizes(template.operation), [2, 2]
    )
    self.assertLen(template.expressions, 2)
    _jsir_ext.set_operands(template.operation, 2, 2, [a], segment=1)
    self.assertEqual(
        _jsir_ext.operand_segment_sizes(template.operation), [2, 1]
    )
    self.assertEqual(_jsir_ext.print_js(file_op.operation), '`x${a}y`;')

  def test_drop_all_references(self):
    """Verify `drop_all_references` releases the operands of a detached op."""
    file_op = conversion.parse_js_to_file_op('f(a);', context=self.ctx)
    call = self._single_op(file_op, jsir.JsirCallExpressionOp)
    (a,) = call.arguments
    statement = self._single_op(file_op, jsir.JsirExpressionStatementOp)
    statement.detach_from_parent()
    call.detach_from_parent()
    self.assertLen(list(a.uses), 1)
    _jsir_ext.drop_all_references(call.operation)
    self.assertEmpty(list(a.uses))
    # Once every detached op has dropped its references, they can be erased in
    # any order. The dropped operands are null, so the ops must not be used
    # except to erase them.
    _jsir_ext.drop_all_references(statement.operation)
    call.erase()
    statement.erase()


if __name__ == '__main__':
  absltest.main()
