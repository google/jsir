# Copyright 2026 Google LLC
#
# AUTO-GENERATED FILE. DO NOT EDIT DIRECTLY.
# Generated from maldoca/js/ast/ast_def.textproto.

"""Auto-generated AST traversal options, node props, and AstNodePath type guards."""

# The `isX` guard aliases mirror the camelCase @babel/traverse API verbatim, and
# the re-exported `NodeT_co` TypeVar keeps its variance suffix.
# pylint: disable=line-too-long,invalid-name,missing-class-docstring,missing-function-docstring,g-import-not-at-top

from __future__ import annotations

import dataclasses
from typing import Any, Generic, TYPE_CHECKING, TypeGuard, Unpack

from maldoca.js.python.ast import ast_generated as ast
from maldoca.js.python.traverse import props_generated as props
from maldoca.js.python.traverse import shared as traverse_shared

# `AstNodePath`, `NodeHook` and `VisitorCallback` are only needed in
# annotations, which `from __future__ import annotations` keeps unevaluated, so
# `ast_traverse` is imported only for type checkers: importing it at runtime
# would be circular.
if TYPE_CHECKING:
  from maldoca.js.python.traverse import ast as ast_traverse

  AstNodePath = ast_traverse.AstNodePath
  NodeHook = ast_traverse.NodeHook
  VisitorCallback = ast_traverse.VisitorCallback

AbstractNodePath = traverse_shared.AbstractNodePath
NodeT_co = traverse_shared.NodeT_co
NodeVisitor = traverse_shared.NodeVisitor
StateT = traverse_shared.StateT


# =====================================================================
# AST Node Expected Props
# =====================================================================
#
# One `TypedDict` per AST node class, listing the fields that the matching
# `AstNodePathTypeGuards.is_<node_type>()` guard accepts as `**expected_props`.
# The Python counterpart of the `opts?: Partial<t.NodeType>` parameter of
# `@babel/types`' `is<NodeType>(node, opts)`: every key is optional, and the
# inheritance mirrors that of the AST node classes. The scalar fields that the
# IR also holds come from the matching `props.<NodeType>Props`, which the IR
# guards share; each class here adds only the AST-only fields (child nodes,
# `extra`, and the `Node` fields).


class NodeProps(props.NodeProps, total=False):
  loc: ast.SourceLocation | None
  start: int | None
  end: int | None
  leading_comment_uids: list[int] | None
  trailing_comment_uids: list[int] | None
  inner_comment_uids: list[int] | None
  scope_uid: int | None
  referenced_symbol: ast.SymbolId | None
  defined_symbols: list[ast.SymbolId] | None
  extra: dict[str, Any] | None


class InterpreterDirectiveProps(NodeProps, props.InterpreterDirectiveProps, total=False):
  pass


class ProgramBodyElementProps(NodeProps, props.ProgramBodyElementProps, total=False):
  pass


class DirectiveLiteralProps(NodeProps, props.DirectiveLiteralProps, total=False):
  pass


class DirectiveProps(NodeProps, props.DirectiveProps, total=False):
  value: ast.DirectiveLiteral


class ProgramProps(NodeProps, props.ProgramProps, total=False):
  interpreter: ast.InterpreterDirective | None
  body: list[ast.ProgramBodyElement]
  directives: list[ast.Directive]


class FileProps(NodeProps, props.FileProps, total=False):
  program: ast.Program
  comments: list[ast.Comment] | None
  errors: list[Any] | None


class ExpressionProps(NodeProps, props.ExpressionProps, total=False):
  pass


class PatternProps(NodeProps, props.PatternProps, total=False):
  pass


class LValProps(NodeProps, props.LValProps, total=False):
  pass


class IdentifierProps(ExpressionProps, PatternProps, LValProps, props.IdentifierProps, total=False):
  pass


class PrivateNameProps(NodeProps, props.PrivateNameProps, total=False):
  id: ast.Identifier


class LiteralProps(ExpressionProps, props.LiteralProps, total=False):
  pass


class RegExpLiteralProps(LiteralProps, props.RegExpLiteralProps, total=False):
  pass


class NullLiteralProps(LiteralProps, props.NullLiteralProps, total=False):
  pass


class StringLiteralProps(LiteralProps, props.StringLiteralProps, total=False):
  pass


class BooleanLiteralProps(LiteralProps, props.BooleanLiteralProps, total=False):
  pass


class NumericLiteralProps(LiteralProps, props.NumericLiteralProps, total=False):
  pass


class BigIntLiteralProps(LiteralProps, props.BigIntLiteralProps, total=False):
  pass


class FunctionProps(NodeProps, props.FunctionProps, total=False):
  id: ast.Identifier | None
  params: list[ast.Pattern]


class StatementProps(ProgramBodyElementProps, props.StatementProps, total=False):
  pass


class BlockStatementProps(StatementProps, props.BlockStatementProps, total=False):
  body: list[ast.Statement]
  directives: list[ast.Directive]


class BlockStatementFunctionProps(FunctionProps, props.BlockStatementFunctionProps, total=False):
  body: ast.BlockStatement


class ExpressionStatementProps(StatementProps, props.ExpressionStatementProps, total=False):
  expression: ast.Expression


class EmptyStatementProps(StatementProps, props.EmptyStatementProps, total=False):
  pass


class DebuggerStatementProps(StatementProps, props.DebuggerStatementProps, total=False):
  pass


class WithStatementProps(StatementProps, props.WithStatementProps, total=False):
  object: ast.Expression
  body: ast.Statement


class ReturnStatementProps(StatementProps, props.ReturnStatementProps, total=False):
  argument: ast.Expression | None


class LabeledStatementProps(StatementProps, props.LabeledStatementProps, total=False):
  label: ast.Identifier
  body: ast.Statement


class BreakStatementProps(StatementProps, props.BreakStatementProps, total=False):
  label: ast.Identifier | None


class ContinueStatementProps(StatementProps, props.ContinueStatementProps, total=False):
  label: ast.Identifier | None


class IfStatementProps(StatementProps, props.IfStatementProps, total=False):
  test: ast.Expression
  consequent: ast.Statement
  alternate: ast.Statement | None


class SwitchCaseProps(NodeProps, props.SwitchCaseProps, total=False):
  test: ast.Expression | None
  consequent: list[ast.Statement]


class SwitchStatementProps(StatementProps, props.SwitchStatementProps, total=False):
  discriminant: ast.Expression
  cases: list[ast.SwitchCase]


class ThrowStatementProps(StatementProps, props.ThrowStatementProps, total=False):
  argument: ast.Expression


class CatchClauseProps(NodeProps, props.CatchClauseProps, total=False):
  param: ast.Pattern | None
  body: ast.BlockStatement


class TryStatementProps(StatementProps, props.TryStatementProps, total=False):
  block: ast.BlockStatement
  handler: ast.CatchClause | None
  finalizer: ast.BlockStatement | None


class WhileStatementProps(StatementProps, props.WhileStatementProps, total=False):
  test: ast.Expression
  body: ast.Statement


class DoWhileStatementProps(StatementProps, props.DoWhileStatementProps, total=False):
  body: ast.Statement
  test: ast.Expression


class DeclarationProps(StatementProps, props.DeclarationProps, total=False):
  pass


class VariableDeclaratorProps(NodeProps, props.VariableDeclaratorProps, total=False):
  id: ast.LVal
  init: ast.Expression | None


class VariableDeclarationProps(DeclarationProps, props.VariableDeclarationProps, total=False):
  declarations: list[ast.VariableDeclarator]


class ForStatementProps(StatementProps, props.ForStatementProps, total=False):
  init: ast.VariableDeclaration | ast.Expression | None
  test: ast.Expression | None
  update: ast.Expression | None
  body: ast.Statement


class ForInStatementProps(StatementProps, props.ForInStatementProps, total=False):
  left: ast.VariableDeclaration | ast.LVal
  right: ast.Expression
  body: ast.Statement


class ForOfStatementProps(StatementProps, props.ForOfStatementProps, total=False):
  left: ast.VariableDeclaration | ast.LVal
  right: ast.Expression
  body: ast.Statement


class FunctionDeclarationProps(BlockStatementFunctionProps, DeclarationProps, props.FunctionDeclarationProps, total=False):
  pass


class SuperProps(NodeProps, props.SuperProps, total=False):
  pass


class ImportProps(NodeProps, props.ImportProps, total=False):
  pass


class ThisExpressionProps(ExpressionProps, props.ThisExpressionProps, total=False):
  pass


class ArrowFunctionExpressionProps(FunctionProps, ExpressionProps, props.ArrowFunctionExpressionProps, total=False):
  body: ast.BlockStatement | ast.Expression


class YieldExpressionProps(ExpressionProps, props.YieldExpressionProps, total=False):
  argument: ast.Expression | None


class AwaitExpressionProps(ExpressionProps, props.AwaitExpressionProps, total=False):
  argument: ast.Expression | None


class SpreadElementProps(NodeProps, props.SpreadElementProps, total=False):
  argument: ast.Expression


class ArrayExpressionProps(ExpressionProps, props.ArrayExpressionProps, total=False):
  elements: list[ast.Expression | ast.SpreadElement | None]


class ObjectMemberProps(NodeProps, props.ObjectMemberProps, total=False):
  key: ast.Expression


class ObjectPropertyProps(ObjectMemberProps, props.ObjectPropertyProps, total=False):
  value: ast.Expression | ast.Pattern


class ObjectMethodProps(ObjectMemberProps, BlockStatementFunctionProps, props.ObjectMethodProps, total=False):
  pass


class ObjectExpressionProps(ExpressionProps, props.ObjectExpressionProps, total=False):
  properties: list[ast.ObjectProperty | ast.ObjectMethod | ast.SpreadElement]


class FunctionExpressionProps(BlockStatementFunctionProps, ExpressionProps, props.FunctionExpressionProps, total=False):
  pass


class UnaryExpressionProps(ExpressionProps, props.UnaryExpressionProps, total=False):
  argument: ast.Expression


class UpdateExpressionProps(ExpressionProps, props.UpdateExpressionProps, total=False):
  argument: ast.LVal


class BinaryExpressionProps(ExpressionProps, props.BinaryExpressionProps, total=False):
  left: ast.Expression | ast.PrivateName
  right: ast.Expression


class AssignmentExpressionProps(ExpressionProps, props.AssignmentExpressionProps, total=False):
  left: ast.LVal
  right: ast.Expression


class LogicalExpressionProps(ExpressionProps, props.LogicalExpressionProps, total=False):
  left: ast.Expression
  right: ast.Expression


class MemberExpressionProps(ExpressionProps, PatternProps, LValProps, props.MemberExpressionProps, total=False):
  object: ast.Expression | ast.Super
  property: ast.Expression | ast.PrivateName


class OptionalMemberExpressionProps(ExpressionProps, props.OptionalMemberExpressionProps, total=False):
  object: ast.Expression
  property: ast.Expression | ast.PrivateName


class ConditionalExpressionProps(ExpressionProps, props.ConditionalExpressionProps, total=False):
  test: ast.Expression
  alternate: ast.Expression
  consequent: ast.Expression


class CallExpressionProps(ExpressionProps, props.CallExpressionProps, total=False):
  callee: ast.Expression | ast.Super | ast.Import
  arguments: list[ast.Expression | ast.SpreadElement]


class OptionalCallExpressionProps(ExpressionProps, props.OptionalCallExpressionProps, total=False):
  callee: ast.Expression
  arguments: list[ast.Expression | ast.SpreadElement]


class NewExpressionProps(ExpressionProps, props.NewExpressionProps, total=False):
  callee: ast.Expression | ast.Super | ast.Import
  arguments: list[ast.Expression | ast.SpreadElement]


class SequenceExpressionProps(ExpressionProps, props.SequenceExpressionProps, total=False):
  expressions: list[ast.Expression]


class ParenthesizedExpressionProps(ExpressionProps, PatternProps, LValProps, props.ParenthesizedExpressionProps, total=False):
  expression: ast.Expression


class TemplateElementProps(NodeProps, props.TemplateElementProps, total=False):
  value: ast.TemplateElementValue


class TemplateLiteralProps(ExpressionProps, props.TemplateLiteralProps, total=False):
  quasis: list[ast.TemplateElement]
  expressions: list[ast.Expression]


class TaggedTemplateExpressionProps(ExpressionProps, props.TaggedTemplateExpressionProps, total=False):
  tag: ast.Expression
  quasi: ast.TemplateLiteral


class RestElementProps(PatternProps, LValProps, props.RestElementProps, total=False):
  argument: ast.LVal


class ObjectPatternProps(PatternProps, LValProps, props.ObjectPatternProps, total=False):
  properties: list[ast.ObjectProperty | ast.RestElement]


class ArrayPatternProps(PatternProps, LValProps, props.ArrayPatternProps, total=False):
  elements: list[ast.Pattern | None]


class AssignmentPatternProps(PatternProps, LValProps, props.AssignmentPatternProps, total=False):
  left: ast.Pattern
  right: ast.Expression


class ClassMethodProps(BlockStatementFunctionProps, props.ClassMethodProps, total=False):
  key: ast.Expression


class ClassPrivateMethodProps(BlockStatementFunctionProps, props.ClassPrivateMethodProps, total=False):
  key: ast.PrivateName


class ClassPropertyProps(NodeProps, props.ClassPropertyProps, total=False):
  key: ast.Expression
  value: ast.Expression | None


class ClassPrivatePropertyProps(NodeProps, props.ClassPrivatePropertyProps, total=False):
  key: ast.PrivateName
  value: ast.Expression | None


class StaticBlockProps(NodeProps, props.StaticBlockProps, total=False):
  body: list[ast.Statement]


class ClassBodyProps(NodeProps, props.ClassBodyProps, total=False):
  body: list[ast.ClassMethod | ast.ClassPrivateMethod | ast.ClassProperty | ast.ClassPrivateProperty | ast.StaticBlock]


class ClassProps(NodeProps, props.ClassProps, total=False):
  super_class: ast.Expression | None
  body: ast.ClassBody


class ClassDeclarationProps(ClassProps, DeclarationProps, props.ClassDeclarationProps, total=False):
  id: ast.Identifier | None


class ClassExpressionProps(ClassProps, ExpressionProps, props.ClassExpressionProps, total=False):
  id: ast.Identifier | None


class MetaPropertyProps(ExpressionProps, props.MetaPropertyProps, total=False):
  meta: ast.Identifier
  property: ast.Identifier


class ModuleDeclarationProps(StatementProps, ProgramBodyElementProps, props.ModuleDeclarationProps, total=False):
  pass


class ModuleSpecifierProps(NodeProps, props.ModuleSpecifierProps, total=False):
  pass


class ImportSpecifierProps(ModuleSpecifierProps, props.ImportSpecifierProps, total=False):
  imported: ast.Identifier | ast.StringLiteral
  local: ast.Identifier


class ImportDefaultSpecifierProps(ModuleSpecifierProps, props.ImportDefaultSpecifierProps, total=False):
  local: ast.Identifier


class ImportNamespaceSpecifierProps(ModuleSpecifierProps, props.ImportNamespaceSpecifierProps, total=False):
  local: ast.Identifier


class ImportAttributeProps(NodeProps, props.ImportAttributeProps, total=False):
  key: ast.Identifier
  value: ast.StringLiteral


class ImportDeclarationProps(ModuleDeclarationProps, props.ImportDeclarationProps, total=False):
  specifiers: list[ast.ImportSpecifier | ast.ImportDefaultSpecifier | ast.ImportNamespaceSpecifier]
  source: ast.StringLiteral
  assertions: ast.ImportAttribute | None


class ExportSpecifierProps(ModuleSpecifierProps, props.ExportSpecifierProps, total=False):
  exported: ast.Identifier | ast.StringLiteral
  local: ast.Identifier | ast.StringLiteral | None


class ExportNamespaceSpecifierProps(ModuleSpecifierProps, props.ExportNamespaceSpecifierProps, total=False):
  exported: ast.Identifier | ast.StringLiteral


class ExportDefaultSpecifierProps(ModuleSpecifierProps, props.ExportDefaultSpecifierProps, total=False):
  exported: ast.Identifier


class ExportNamedDeclarationProps(ModuleDeclarationProps, props.ExportNamedDeclarationProps, total=False):
  declaration: ast.Declaration | None
  specifiers: list[ast.ExportSpecifier | ast.ExportNamespaceSpecifier | ast.ExportDefaultSpecifier]
  source: ast.StringLiteral | None
  assertions: list[ast.ImportAttribute] | None


class ExportDefaultDeclarationProps(ModuleDeclarationProps, props.ExportDefaultDeclarationProps, total=False):
  declaration: ast.FunctionDeclaration | ast.ClassDeclaration | ast.Expression


class ExportAllDeclarationProps(ModuleDeclarationProps, props.ExportAllDeclarationProps, total=False):
  source: ast.StringLiteral
  assertions: list[ast.ImportAttribute] | None


# =====================================================================
# AstNodePath Base Type Guards
# =====================================================================


class AstNodePathTypeGuards(AbstractNodePath[NodeT_co]):
  """Generated `is_<node_type>` and `is<NodeType>` type-guard methods for `AstNodePath`."""

  def is_node(self, **expected_props: Unpack[NodeProps]) -> TypeGuard[AstNodePath[ast.Node]]:
    return self.is_type(ast.Node, **expected_props)

  isNode = is_node

  def is_interpreter_directive(self, **expected_props: Unpack[InterpreterDirectiveProps]) -> TypeGuard[AstNodePath[ast.InterpreterDirective]]:
    return self.is_type(ast.InterpreterDirective, **expected_props)

  isInterpreterDirective = is_interpreter_directive

  def is_program_body_element(self, **expected_props: Unpack[ProgramBodyElementProps]) -> TypeGuard[AstNodePath[ast.ProgramBodyElement]]:
    return self.is_type(ast.ProgramBodyElement, **expected_props)

  isProgramBodyElement = is_program_body_element

  def is_directive_literal(self, **expected_props: Unpack[DirectiveLiteralProps]) -> TypeGuard[AstNodePath[ast.DirectiveLiteral]]:
    return self.is_type(ast.DirectiveLiteral, **expected_props)

  isDirectiveLiteral = is_directive_literal

  def is_directive(self, **expected_props: Unpack[DirectiveProps]) -> TypeGuard[AstNodePath[ast.Directive]]:
    return self.is_type(ast.Directive, **expected_props)

  isDirective = is_directive

  def is_program(self, **expected_props: Unpack[ProgramProps]) -> TypeGuard[AstNodePath[ast.Program]]:
    return self.is_type(ast.Program, **expected_props)

  isProgram = is_program

  def is_file(self, **expected_props: Unpack[FileProps]) -> TypeGuard[AstNodePath[ast.File]]:
    return self.is_type(ast.File, **expected_props)

  isFile = is_file

  def is_expression(self, **expected_props: Unpack[ExpressionProps]) -> TypeGuard[AstNodePath[ast.Expression]]:
    return self.is_type(ast.Expression, **expected_props)

  isExpression = is_expression

  def is_pattern(self, **expected_props: Unpack[PatternProps]) -> TypeGuard[AstNodePath[ast.Pattern]]:
    return self.is_type(ast.Pattern, **expected_props)

  isPattern = is_pattern

  def is_l_val(self, **expected_props: Unpack[LValProps]) -> TypeGuard[AstNodePath[ast.LVal]]:
    return self.is_type(ast.LVal, **expected_props)

  isLVal = is_l_val

  def is_identifier(self, **expected_props: Unpack[IdentifierProps]) -> TypeGuard[AstNodePath[ast.Identifier]]:
    return self.is_type(ast.Identifier, **expected_props)

  isIdentifier = is_identifier

  def is_private_name(self, **expected_props: Unpack[PrivateNameProps]) -> TypeGuard[AstNodePath[ast.PrivateName]]:
    return self.is_type(ast.PrivateName, **expected_props)

  isPrivateName = is_private_name

  def is_literal(self, **expected_props: Unpack[LiteralProps]) -> TypeGuard[AstNodePath[ast.Literal]]:
    return self.is_type(ast.Literal, **expected_props)

  isLiteral = is_literal

  def is_reg_exp_literal(self, **expected_props: Unpack[RegExpLiteralProps]) -> TypeGuard[AstNodePath[ast.RegExpLiteral]]:
    return self.is_type(ast.RegExpLiteral, **expected_props)

  isRegExpLiteral = is_reg_exp_literal

  def is_null_literal(self, **expected_props: Unpack[NullLiteralProps]) -> TypeGuard[AstNodePath[ast.NullLiteral]]:
    return self.is_type(ast.NullLiteral, **expected_props)

  isNullLiteral = is_null_literal

  def is_string_literal(self, **expected_props: Unpack[StringLiteralProps]) -> TypeGuard[AstNodePath[ast.StringLiteral]]:
    return self.is_type(ast.StringLiteral, **expected_props)

  isStringLiteral = is_string_literal

  def is_boolean_literal(self, **expected_props: Unpack[BooleanLiteralProps]) -> TypeGuard[AstNodePath[ast.BooleanLiteral]]:
    return self.is_type(ast.BooleanLiteral, **expected_props)

  isBooleanLiteral = is_boolean_literal

  def is_numeric_literal(self, **expected_props: Unpack[NumericLiteralProps]) -> TypeGuard[AstNodePath[ast.NumericLiteral]]:
    return self.is_type(ast.NumericLiteral, **expected_props)

  isNumericLiteral = is_numeric_literal

  def is_big_int_literal(self, **expected_props: Unpack[BigIntLiteralProps]) -> TypeGuard[AstNodePath[ast.BigIntLiteral]]:
    return self.is_type(ast.BigIntLiteral, **expected_props)

  isBigIntLiteral = is_big_int_literal

  def is_function(self, **expected_props: Unpack[FunctionProps]) -> TypeGuard[AstNodePath[ast.Function]]:
    return self.is_type(ast.Function, **expected_props)

  isFunction = is_function

  def is_statement(self, **expected_props: Unpack[StatementProps]) -> TypeGuard[AstNodePath[ast.Statement]]:
    return self.is_type(ast.Statement, **expected_props)

  isStatement = is_statement

  def is_block_statement(self, **expected_props: Unpack[BlockStatementProps]) -> TypeGuard[AstNodePath[ast.BlockStatement]]:
    return self.is_type(ast.BlockStatement, **expected_props)

  isBlockStatement = is_block_statement

  def is_block_statement_function(self, **expected_props: Unpack[BlockStatementFunctionProps]) -> TypeGuard[AstNodePath[ast.BlockStatementFunction]]:
    return self.is_type(ast.BlockStatementFunction, **expected_props)

  isBlockStatementFunction = is_block_statement_function

  def is_expression_statement(self, **expected_props: Unpack[ExpressionStatementProps]) -> TypeGuard[AstNodePath[ast.ExpressionStatement]]:
    return self.is_type(ast.ExpressionStatement, **expected_props)

  isExpressionStatement = is_expression_statement

  def is_empty_statement(self, **expected_props: Unpack[EmptyStatementProps]) -> TypeGuard[AstNodePath[ast.EmptyStatement]]:
    return self.is_type(ast.EmptyStatement, **expected_props)

  isEmptyStatement = is_empty_statement

  def is_debugger_statement(self, **expected_props: Unpack[DebuggerStatementProps]) -> TypeGuard[AstNodePath[ast.DebuggerStatement]]:
    return self.is_type(ast.DebuggerStatement, **expected_props)

  isDebuggerStatement = is_debugger_statement

  def is_with_statement(self, **expected_props: Unpack[WithStatementProps]) -> TypeGuard[AstNodePath[ast.WithStatement]]:
    return self.is_type(ast.WithStatement, **expected_props)

  isWithStatement = is_with_statement

  def is_return_statement(self, **expected_props: Unpack[ReturnStatementProps]) -> TypeGuard[AstNodePath[ast.ReturnStatement]]:
    return self.is_type(ast.ReturnStatement, **expected_props)

  isReturnStatement = is_return_statement

  def is_labeled_statement(self, **expected_props: Unpack[LabeledStatementProps]) -> TypeGuard[AstNodePath[ast.LabeledStatement]]:
    return self.is_type(ast.LabeledStatement, **expected_props)

  isLabeledStatement = is_labeled_statement

  def is_break_statement(self, **expected_props: Unpack[BreakStatementProps]) -> TypeGuard[AstNodePath[ast.BreakStatement]]:
    return self.is_type(ast.BreakStatement, **expected_props)

  isBreakStatement = is_break_statement

  def is_continue_statement(self, **expected_props: Unpack[ContinueStatementProps]) -> TypeGuard[AstNodePath[ast.ContinueStatement]]:
    return self.is_type(ast.ContinueStatement, **expected_props)

  isContinueStatement = is_continue_statement

  def is_if_statement(self, **expected_props: Unpack[IfStatementProps]) -> TypeGuard[AstNodePath[ast.IfStatement]]:
    return self.is_type(ast.IfStatement, **expected_props)

  isIfStatement = is_if_statement

  def is_switch_case(self, **expected_props: Unpack[SwitchCaseProps]) -> TypeGuard[AstNodePath[ast.SwitchCase]]:
    return self.is_type(ast.SwitchCase, **expected_props)

  isSwitchCase = is_switch_case

  def is_switch_statement(self, **expected_props: Unpack[SwitchStatementProps]) -> TypeGuard[AstNodePath[ast.SwitchStatement]]:
    return self.is_type(ast.SwitchStatement, **expected_props)

  isSwitchStatement = is_switch_statement

  def is_throw_statement(self, **expected_props: Unpack[ThrowStatementProps]) -> TypeGuard[AstNodePath[ast.ThrowStatement]]:
    return self.is_type(ast.ThrowStatement, **expected_props)

  isThrowStatement = is_throw_statement

  def is_catch_clause(self, **expected_props: Unpack[CatchClauseProps]) -> TypeGuard[AstNodePath[ast.CatchClause]]:
    return self.is_type(ast.CatchClause, **expected_props)

  isCatchClause = is_catch_clause

  def is_try_statement(self, **expected_props: Unpack[TryStatementProps]) -> TypeGuard[AstNodePath[ast.TryStatement]]:
    return self.is_type(ast.TryStatement, **expected_props)

  isTryStatement = is_try_statement

  def is_while_statement(self, **expected_props: Unpack[WhileStatementProps]) -> TypeGuard[AstNodePath[ast.WhileStatement]]:
    return self.is_type(ast.WhileStatement, **expected_props)

  isWhileStatement = is_while_statement

  def is_do_while_statement(self, **expected_props: Unpack[DoWhileStatementProps]) -> TypeGuard[AstNodePath[ast.DoWhileStatement]]:
    return self.is_type(ast.DoWhileStatement, **expected_props)

  isDoWhileStatement = is_do_while_statement

  def is_declaration(self, **expected_props: Unpack[DeclarationProps]) -> TypeGuard[AstNodePath[ast.Declaration]]:
    return self.is_type(ast.Declaration, **expected_props)

  isDeclaration = is_declaration

  def is_variable_declarator(self, **expected_props: Unpack[VariableDeclaratorProps]) -> TypeGuard[AstNodePath[ast.VariableDeclarator]]:
    return self.is_type(ast.VariableDeclarator, **expected_props)

  isVariableDeclarator = is_variable_declarator

  def is_variable_declaration(self, **expected_props: Unpack[VariableDeclarationProps]) -> TypeGuard[AstNodePath[ast.VariableDeclaration]]:
    return self.is_type(ast.VariableDeclaration, **expected_props)

  isVariableDeclaration = is_variable_declaration

  def is_for_statement(self, **expected_props: Unpack[ForStatementProps]) -> TypeGuard[AstNodePath[ast.ForStatement]]:
    return self.is_type(ast.ForStatement, **expected_props)

  isForStatement = is_for_statement

  def is_for_in_statement(self, **expected_props: Unpack[ForInStatementProps]) -> TypeGuard[AstNodePath[ast.ForInStatement]]:
    return self.is_type(ast.ForInStatement, **expected_props)

  isForInStatement = is_for_in_statement

  def is_for_of_statement(self, **expected_props: Unpack[ForOfStatementProps]) -> TypeGuard[AstNodePath[ast.ForOfStatement]]:
    return self.is_type(ast.ForOfStatement, **expected_props)

  isForOfStatement = is_for_of_statement

  def is_function_declaration(self, **expected_props: Unpack[FunctionDeclarationProps]) -> TypeGuard[AstNodePath[ast.FunctionDeclaration]]:
    return self.is_type(ast.FunctionDeclaration, **expected_props)

  isFunctionDeclaration = is_function_declaration

  def is_super(self, **expected_props: Unpack[SuperProps]) -> TypeGuard[AstNodePath[ast.Super]]:
    return self.is_type(ast.Super, **expected_props)

  isSuper = is_super

  def is_import(self, **expected_props: Unpack[ImportProps]) -> TypeGuard[AstNodePath[ast.Import]]:
    return self.is_type(ast.Import, **expected_props)

  isImport = is_import

  def is_this_expression(self, **expected_props: Unpack[ThisExpressionProps]) -> TypeGuard[AstNodePath[ast.ThisExpression]]:
    return self.is_type(ast.ThisExpression, **expected_props)

  isThisExpression = is_this_expression

  def is_arrow_function_expression(self, **expected_props: Unpack[ArrowFunctionExpressionProps]) -> TypeGuard[AstNodePath[ast.ArrowFunctionExpression]]:
    return self.is_type(ast.ArrowFunctionExpression, **expected_props)

  isArrowFunctionExpression = is_arrow_function_expression

  def is_yield_expression(self, **expected_props: Unpack[YieldExpressionProps]) -> TypeGuard[AstNodePath[ast.YieldExpression]]:
    return self.is_type(ast.YieldExpression, **expected_props)

  isYieldExpression = is_yield_expression

  def is_await_expression(self, **expected_props: Unpack[AwaitExpressionProps]) -> TypeGuard[AstNodePath[ast.AwaitExpression]]:
    return self.is_type(ast.AwaitExpression, **expected_props)

  isAwaitExpression = is_await_expression

  def is_spread_element(self, **expected_props: Unpack[SpreadElementProps]) -> TypeGuard[AstNodePath[ast.SpreadElement]]:
    return self.is_type(ast.SpreadElement, **expected_props)

  isSpreadElement = is_spread_element

  def is_array_expression(self, **expected_props: Unpack[ArrayExpressionProps]) -> TypeGuard[AstNodePath[ast.ArrayExpression]]:
    return self.is_type(ast.ArrayExpression, **expected_props)

  isArrayExpression = is_array_expression

  def is_object_member(self, **expected_props: Unpack[ObjectMemberProps]) -> TypeGuard[AstNodePath[ast.ObjectMember]]:
    return self.is_type(ast.ObjectMember, **expected_props)

  isObjectMember = is_object_member

  def is_object_property(self, **expected_props: Unpack[ObjectPropertyProps]) -> TypeGuard[AstNodePath[ast.ObjectProperty]]:
    return self.is_type(ast.ObjectProperty, **expected_props)

  isObjectProperty = is_object_property

  def is_object_method(self, **expected_props: Unpack[ObjectMethodProps]) -> TypeGuard[AstNodePath[ast.ObjectMethod]]:
    return self.is_type(ast.ObjectMethod, **expected_props)

  isObjectMethod = is_object_method

  def is_object_expression(self, **expected_props: Unpack[ObjectExpressionProps]) -> TypeGuard[AstNodePath[ast.ObjectExpression]]:
    return self.is_type(ast.ObjectExpression, **expected_props)

  isObjectExpression = is_object_expression

  def is_function_expression(self, **expected_props: Unpack[FunctionExpressionProps]) -> TypeGuard[AstNodePath[ast.FunctionExpression]]:
    return self.is_type(ast.FunctionExpression, **expected_props)

  isFunctionExpression = is_function_expression

  def is_unary_expression(self, **expected_props: Unpack[UnaryExpressionProps]) -> TypeGuard[AstNodePath[ast.UnaryExpression]]:
    return self.is_type(ast.UnaryExpression, **expected_props)

  isUnaryExpression = is_unary_expression

  def is_update_expression(self, **expected_props: Unpack[UpdateExpressionProps]) -> TypeGuard[AstNodePath[ast.UpdateExpression]]:
    return self.is_type(ast.UpdateExpression, **expected_props)

  isUpdateExpression = is_update_expression

  def is_binary_expression(self, **expected_props: Unpack[BinaryExpressionProps]) -> TypeGuard[AstNodePath[ast.BinaryExpression]]:
    return self.is_type(ast.BinaryExpression, **expected_props)

  isBinaryExpression = is_binary_expression

  def is_assignment_expression(self, **expected_props: Unpack[AssignmentExpressionProps]) -> TypeGuard[AstNodePath[ast.AssignmentExpression]]:
    return self.is_type(ast.AssignmentExpression, **expected_props)

  isAssignmentExpression = is_assignment_expression

  def is_logical_expression(self, **expected_props: Unpack[LogicalExpressionProps]) -> TypeGuard[AstNodePath[ast.LogicalExpression]]:
    return self.is_type(ast.LogicalExpression, **expected_props)

  isLogicalExpression = is_logical_expression

  def is_member_expression(self, **expected_props: Unpack[MemberExpressionProps]) -> TypeGuard[AstNodePath[ast.MemberExpression]]:
    return self.is_type(ast.MemberExpression, **expected_props)

  isMemberExpression = is_member_expression

  def is_optional_member_expression(self, **expected_props: Unpack[OptionalMemberExpressionProps]) -> TypeGuard[AstNodePath[ast.OptionalMemberExpression]]:
    return self.is_type(ast.OptionalMemberExpression, **expected_props)

  isOptionalMemberExpression = is_optional_member_expression

  def is_conditional_expression(self, **expected_props: Unpack[ConditionalExpressionProps]) -> TypeGuard[AstNodePath[ast.ConditionalExpression]]:
    return self.is_type(ast.ConditionalExpression, **expected_props)

  isConditionalExpression = is_conditional_expression

  def is_call_expression(self, **expected_props: Unpack[CallExpressionProps]) -> TypeGuard[AstNodePath[ast.CallExpression]]:
    return self.is_type(ast.CallExpression, **expected_props)

  isCallExpression = is_call_expression

  def is_optional_call_expression(self, **expected_props: Unpack[OptionalCallExpressionProps]) -> TypeGuard[AstNodePath[ast.OptionalCallExpression]]:
    return self.is_type(ast.OptionalCallExpression, **expected_props)

  isOptionalCallExpression = is_optional_call_expression

  def is_new_expression(self, **expected_props: Unpack[NewExpressionProps]) -> TypeGuard[AstNodePath[ast.NewExpression]]:
    return self.is_type(ast.NewExpression, **expected_props)

  isNewExpression = is_new_expression

  def is_sequence_expression(self, **expected_props: Unpack[SequenceExpressionProps]) -> TypeGuard[AstNodePath[ast.SequenceExpression]]:
    return self.is_type(ast.SequenceExpression, **expected_props)

  isSequenceExpression = is_sequence_expression

  def is_parenthesized_expression(self, **expected_props: Unpack[ParenthesizedExpressionProps]) -> TypeGuard[AstNodePath[ast.ParenthesizedExpression]]:
    return self.is_type(ast.ParenthesizedExpression, **expected_props)

  isParenthesizedExpression = is_parenthesized_expression

  def is_template_element(self, **expected_props: Unpack[TemplateElementProps]) -> TypeGuard[AstNodePath[ast.TemplateElement]]:
    return self.is_type(ast.TemplateElement, **expected_props)

  isTemplateElement = is_template_element

  def is_template_literal(self, **expected_props: Unpack[TemplateLiteralProps]) -> TypeGuard[AstNodePath[ast.TemplateLiteral]]:
    return self.is_type(ast.TemplateLiteral, **expected_props)

  isTemplateLiteral = is_template_literal

  def is_tagged_template_expression(self, **expected_props: Unpack[TaggedTemplateExpressionProps]) -> TypeGuard[AstNodePath[ast.TaggedTemplateExpression]]:
    return self.is_type(ast.TaggedTemplateExpression, **expected_props)

  isTaggedTemplateExpression = is_tagged_template_expression

  def is_rest_element(self, **expected_props: Unpack[RestElementProps]) -> TypeGuard[AstNodePath[ast.RestElement]]:
    return self.is_type(ast.RestElement, **expected_props)

  isRestElement = is_rest_element

  def is_object_pattern(self, **expected_props: Unpack[ObjectPatternProps]) -> TypeGuard[AstNodePath[ast.ObjectPattern]]:
    return self.is_type(ast.ObjectPattern, **expected_props)

  isObjectPattern = is_object_pattern

  def is_array_pattern(self, **expected_props: Unpack[ArrayPatternProps]) -> TypeGuard[AstNodePath[ast.ArrayPattern]]:
    return self.is_type(ast.ArrayPattern, **expected_props)

  isArrayPattern = is_array_pattern

  def is_assignment_pattern(self, **expected_props: Unpack[AssignmentPatternProps]) -> TypeGuard[AstNodePath[ast.AssignmentPattern]]:
    return self.is_type(ast.AssignmentPattern, **expected_props)

  isAssignmentPattern = is_assignment_pattern

  def is_class_method(self, **expected_props: Unpack[ClassMethodProps]) -> TypeGuard[AstNodePath[ast.ClassMethod]]:
    return self.is_type(ast.ClassMethod, **expected_props)

  isClassMethod = is_class_method

  def is_class_private_method(self, **expected_props: Unpack[ClassPrivateMethodProps]) -> TypeGuard[AstNodePath[ast.ClassPrivateMethod]]:
    return self.is_type(ast.ClassPrivateMethod, **expected_props)

  isClassPrivateMethod = is_class_private_method

  def is_class_property(self, **expected_props: Unpack[ClassPropertyProps]) -> TypeGuard[AstNodePath[ast.ClassProperty]]:
    return self.is_type(ast.ClassProperty, **expected_props)

  isClassProperty = is_class_property

  def is_class_private_property(self, **expected_props: Unpack[ClassPrivatePropertyProps]) -> TypeGuard[AstNodePath[ast.ClassPrivateProperty]]:
    return self.is_type(ast.ClassPrivateProperty, **expected_props)

  isClassPrivateProperty = is_class_private_property

  def is_static_block(self, **expected_props: Unpack[StaticBlockProps]) -> TypeGuard[AstNodePath[ast.StaticBlock]]:
    return self.is_type(ast.StaticBlock, **expected_props)

  isStaticBlock = is_static_block

  def is_class_body(self, **expected_props: Unpack[ClassBodyProps]) -> TypeGuard[AstNodePath[ast.ClassBody]]:
    return self.is_type(ast.ClassBody, **expected_props)

  isClassBody = is_class_body

  def is_class(self, **expected_props: Unpack[ClassProps]) -> TypeGuard[AstNodePath[ast.Class]]:
    return self.is_type(ast.Class, **expected_props)

  isClass = is_class

  def is_class_declaration(self, **expected_props: Unpack[ClassDeclarationProps]) -> TypeGuard[AstNodePath[ast.ClassDeclaration]]:
    return self.is_type(ast.ClassDeclaration, **expected_props)

  isClassDeclaration = is_class_declaration

  def is_class_expression(self, **expected_props: Unpack[ClassExpressionProps]) -> TypeGuard[AstNodePath[ast.ClassExpression]]:
    return self.is_type(ast.ClassExpression, **expected_props)

  isClassExpression = is_class_expression

  def is_meta_property(self, **expected_props: Unpack[MetaPropertyProps]) -> TypeGuard[AstNodePath[ast.MetaProperty]]:
    return self.is_type(ast.MetaProperty, **expected_props)

  isMetaProperty = is_meta_property

  def is_module_declaration(self, **expected_props: Unpack[ModuleDeclarationProps]) -> TypeGuard[AstNodePath[ast.ModuleDeclaration]]:
    return self.is_type(ast.ModuleDeclaration, **expected_props)

  isModuleDeclaration = is_module_declaration

  def is_module_specifier(self, **expected_props: Unpack[ModuleSpecifierProps]) -> TypeGuard[AstNodePath[ast.ModuleSpecifier]]:
    return self.is_type(ast.ModuleSpecifier, **expected_props)

  isModuleSpecifier = is_module_specifier

  def is_import_specifier(self, **expected_props: Unpack[ImportSpecifierProps]) -> TypeGuard[AstNodePath[ast.ImportSpecifier]]:
    return self.is_type(ast.ImportSpecifier, **expected_props)

  isImportSpecifier = is_import_specifier

  def is_import_default_specifier(self, **expected_props: Unpack[ImportDefaultSpecifierProps]) -> TypeGuard[AstNodePath[ast.ImportDefaultSpecifier]]:
    return self.is_type(ast.ImportDefaultSpecifier, **expected_props)

  isImportDefaultSpecifier = is_import_default_specifier

  def is_import_namespace_specifier(self, **expected_props: Unpack[ImportNamespaceSpecifierProps]) -> TypeGuard[AstNodePath[ast.ImportNamespaceSpecifier]]:
    return self.is_type(ast.ImportNamespaceSpecifier, **expected_props)

  isImportNamespaceSpecifier = is_import_namespace_specifier

  def is_import_attribute(self, **expected_props: Unpack[ImportAttributeProps]) -> TypeGuard[AstNodePath[ast.ImportAttribute]]:
    return self.is_type(ast.ImportAttribute, **expected_props)

  isImportAttribute = is_import_attribute

  def is_import_declaration(self, **expected_props: Unpack[ImportDeclarationProps]) -> TypeGuard[AstNodePath[ast.ImportDeclaration]]:
    return self.is_type(ast.ImportDeclaration, **expected_props)

  isImportDeclaration = is_import_declaration

  def is_export_specifier(self, **expected_props: Unpack[ExportSpecifierProps]) -> TypeGuard[AstNodePath[ast.ExportSpecifier]]:
    return self.is_type(ast.ExportSpecifier, **expected_props)

  isExportSpecifier = is_export_specifier

  def is_export_namespace_specifier(self, **expected_props: Unpack[ExportNamespaceSpecifierProps]) -> TypeGuard[AstNodePath[ast.ExportNamespaceSpecifier]]:
    return self.is_type(ast.ExportNamespaceSpecifier, **expected_props)

  isExportNamespaceSpecifier = is_export_namespace_specifier

  def is_export_default_specifier(self, **expected_props: Unpack[ExportDefaultSpecifierProps]) -> TypeGuard[AstNodePath[ast.ExportDefaultSpecifier]]:
    return self.is_type(ast.ExportDefaultSpecifier, **expected_props)

  isExportDefaultSpecifier = is_export_default_specifier

  def is_export_named_declaration(self, **expected_props: Unpack[ExportNamedDeclarationProps]) -> TypeGuard[AstNodePath[ast.ExportNamedDeclaration]]:
    return self.is_type(ast.ExportNamedDeclaration, **expected_props)

  isExportNamedDeclaration = is_export_named_declaration

  def is_export_default_declaration(self, **expected_props: Unpack[ExportDefaultDeclarationProps]) -> TypeGuard[AstNodePath[ast.ExportDefaultDeclaration]]:
    return self.is_type(ast.ExportDefaultDeclaration, **expected_props)

  isExportDefaultDeclaration = is_export_default_declaration

  def is_export_all_declaration(self, **expected_props: Unpack[ExportAllDeclarationProps]) -> TypeGuard[AstNodePath[ast.ExportAllDeclaration]]:
    return self.is_type(ast.ExportAllDeclaration, **expected_props)

  isExportAllDeclaration = is_export_all_declaration


# =====================================================================
# AST Traversal Options
# =====================================================================


@dataclasses.dataclass(kw_only=True)
class Options(NodeVisitor[ast.Node, StateT], Generic[StateT]):
  """Visitor options for AST traversal."""

  # Redeclared from `NodeVisitor` so that callbacks take the `AstNodePath`.
  enter: VisitorCallback[ast.Node, StateT] | None = None
  exit: VisitorCallback[ast.Node, StateT] | None = None
  Node: NodeHook[ast.Node, StateT] | None = None
  InterpreterDirective: NodeHook[ast.InterpreterDirective, StateT] | None = None
  ProgramBodyElement: NodeHook[ast.ProgramBodyElement, StateT] | None = None
  DirectiveLiteral: NodeHook[ast.DirectiveLiteral, StateT] | None = None
  Directive: NodeHook[ast.Directive, StateT] | None = None
  Program: NodeHook[ast.Program, StateT] | None = None
  File: NodeHook[ast.File, StateT] | None = None
  Expression: NodeHook[ast.Expression, StateT] | None = None
  Pattern: NodeHook[ast.Pattern, StateT] | None = None
  LVal: NodeHook[ast.LVal, StateT] | None = None
  Identifier: NodeHook[ast.Identifier, StateT] | None = None
  PrivateName: NodeHook[ast.PrivateName, StateT] | None = None
  Literal: NodeHook[ast.Literal, StateT] | None = None
  RegExpLiteral: NodeHook[ast.RegExpLiteral, StateT] | None = None
  NullLiteral: NodeHook[ast.NullLiteral, StateT] | None = None
  StringLiteral: NodeHook[ast.StringLiteral, StateT] | None = None
  BooleanLiteral: NodeHook[ast.BooleanLiteral, StateT] | None = None
  NumericLiteral: NodeHook[ast.NumericLiteral, StateT] | None = None
  BigIntLiteral: NodeHook[ast.BigIntLiteral, StateT] | None = None
  Function: NodeHook[ast.Function, StateT] | None = None
  Statement: NodeHook[ast.Statement, StateT] | None = None
  BlockStatement: NodeHook[ast.BlockStatement, StateT] | None = None
  BlockStatementFunction: NodeHook[ast.BlockStatementFunction, StateT] | None = None
  ExpressionStatement: NodeHook[ast.ExpressionStatement, StateT] | None = None
  EmptyStatement: NodeHook[ast.EmptyStatement, StateT] | None = None
  DebuggerStatement: NodeHook[ast.DebuggerStatement, StateT] | None = None
  WithStatement: NodeHook[ast.WithStatement, StateT] | None = None
  ReturnStatement: NodeHook[ast.ReturnStatement, StateT] | None = None
  LabeledStatement: NodeHook[ast.LabeledStatement, StateT] | None = None
  BreakStatement: NodeHook[ast.BreakStatement, StateT] | None = None
  ContinueStatement: NodeHook[ast.ContinueStatement, StateT] | None = None
  IfStatement: NodeHook[ast.IfStatement, StateT] | None = None
  SwitchCase: NodeHook[ast.SwitchCase, StateT] | None = None
  SwitchStatement: NodeHook[ast.SwitchStatement, StateT] | None = None
  ThrowStatement: NodeHook[ast.ThrowStatement, StateT] | None = None
  CatchClause: NodeHook[ast.CatchClause, StateT] | None = None
  TryStatement: NodeHook[ast.TryStatement, StateT] | None = None
  WhileStatement: NodeHook[ast.WhileStatement, StateT] | None = None
  DoWhileStatement: NodeHook[ast.DoWhileStatement, StateT] | None = None
  Declaration: NodeHook[ast.Declaration, StateT] | None = None
  VariableDeclarator: NodeHook[ast.VariableDeclarator, StateT] | None = None
  VariableDeclaration: NodeHook[ast.VariableDeclaration, StateT] | None = None
  ForStatement: NodeHook[ast.ForStatement, StateT] | None = None
  ForInStatement: NodeHook[ast.ForInStatement, StateT] | None = None
  ForOfStatement: NodeHook[ast.ForOfStatement, StateT] | None = None
  FunctionDeclaration: NodeHook[ast.FunctionDeclaration, StateT] | None = None
  Super: NodeHook[ast.Super, StateT] | None = None
  Import: NodeHook[ast.Import, StateT] | None = None
  ThisExpression: NodeHook[ast.ThisExpression, StateT] | None = None
  ArrowFunctionExpression: NodeHook[ast.ArrowFunctionExpression, StateT] | None = None
  YieldExpression: NodeHook[ast.YieldExpression, StateT] | None = None
  AwaitExpression: NodeHook[ast.AwaitExpression, StateT] | None = None
  SpreadElement: NodeHook[ast.SpreadElement, StateT] | None = None
  ArrayExpression: NodeHook[ast.ArrayExpression, StateT] | None = None
  ObjectMember: NodeHook[ast.ObjectMember, StateT] | None = None
  ObjectProperty: NodeHook[ast.ObjectProperty, StateT] | None = None
  ObjectMethod: NodeHook[ast.ObjectMethod, StateT] | None = None
  ObjectExpression: NodeHook[ast.ObjectExpression, StateT] | None = None
  FunctionExpression: NodeHook[ast.FunctionExpression, StateT] | None = None
  UnaryExpression: NodeHook[ast.UnaryExpression, StateT] | None = None
  UpdateExpression: NodeHook[ast.UpdateExpression, StateT] | None = None
  BinaryExpression: NodeHook[ast.BinaryExpression, StateT] | None = None
  AssignmentExpression: NodeHook[ast.AssignmentExpression, StateT] | None = None
  LogicalExpression: NodeHook[ast.LogicalExpression, StateT] | None = None
  MemberExpression: NodeHook[ast.MemberExpression, StateT] | None = None
  OptionalMemberExpression: NodeHook[ast.OptionalMemberExpression, StateT] | None = None
  ConditionalExpression: NodeHook[ast.ConditionalExpression, StateT] | None = None
  CallExpression: NodeHook[ast.CallExpression, StateT] | None = None
  OptionalCallExpression: NodeHook[ast.OptionalCallExpression, StateT] | None = None
  NewExpression: NodeHook[ast.NewExpression, StateT] | None = None
  SequenceExpression: NodeHook[ast.SequenceExpression, StateT] | None = None
  ParenthesizedExpression: NodeHook[ast.ParenthesizedExpression, StateT] | None = None
  TemplateElement: NodeHook[ast.TemplateElement, StateT] | None = None
  TemplateLiteral: NodeHook[ast.TemplateLiteral, StateT] | None = None
  TaggedTemplateExpression: NodeHook[ast.TaggedTemplateExpression, StateT] | None = None
  RestElement: NodeHook[ast.RestElement, StateT] | None = None
  ObjectPattern: NodeHook[ast.ObjectPattern, StateT] | None = None
  ArrayPattern: NodeHook[ast.ArrayPattern, StateT] | None = None
  AssignmentPattern: NodeHook[ast.AssignmentPattern, StateT] | None = None
  ClassMethod: NodeHook[ast.ClassMethod, StateT] | None = None
  ClassPrivateMethod: NodeHook[ast.ClassPrivateMethod, StateT] | None = None
  ClassProperty: NodeHook[ast.ClassProperty, StateT] | None = None
  ClassPrivateProperty: NodeHook[ast.ClassPrivateProperty, StateT] | None = None
  StaticBlock: NodeHook[ast.StaticBlock, StateT] | None = None
  ClassBody: NodeHook[ast.ClassBody, StateT] | None = None
  Class: NodeHook[ast.Class, StateT] | None = None
  ClassDeclaration: NodeHook[ast.ClassDeclaration, StateT] | None = None
  ClassExpression: NodeHook[ast.ClassExpression, StateT] | None = None
  MetaProperty: NodeHook[ast.MetaProperty, StateT] | None = None
  ModuleDeclaration: NodeHook[ast.ModuleDeclaration, StateT] | None = None
  ModuleSpecifier: NodeHook[ast.ModuleSpecifier, StateT] | None = None
  ImportSpecifier: NodeHook[ast.ImportSpecifier, StateT] | None = None
  ImportDefaultSpecifier: NodeHook[ast.ImportDefaultSpecifier, StateT] | None = None
  ImportNamespaceSpecifier: NodeHook[ast.ImportNamespaceSpecifier, StateT] | None = None
  ImportAttribute: NodeHook[ast.ImportAttribute, StateT] | None = None
  ImportDeclaration: NodeHook[ast.ImportDeclaration, StateT] | None = None
  ExportSpecifier: NodeHook[ast.ExportSpecifier, StateT] | None = None
  ExportNamespaceSpecifier: NodeHook[ast.ExportNamespaceSpecifier, StateT] | None = None
  ExportDefaultSpecifier: NodeHook[ast.ExportDefaultSpecifier, StateT] | None = None
  ExportNamedDeclaration: NodeHook[ast.ExportNamedDeclaration, StateT] | None = None
  ExportDefaultDeclaration: NodeHook[ast.ExportDefaultDeclaration, StateT] | None = None
  ExportAllDeclaration: NodeHook[ast.ExportAllDeclaration, StateT] | None = None
