# Copyright 2026 Google LLC
#
# AUTO-GENERATED FILE. DO NOT EDIT DIRECTLY.
# Generated from maldoca/js/ast/ast_def.textproto.

"""Auto-generated node props shared by the AST and IR traversals.

One `TypedDict` per AST node class, listing the scalar fields (strings,
numbers, booleans and enums) that both the AST nodes and the JSIR/JSHIR ops and
attributes that mirror them hold. They type the `**expected_props` of the
`is_<node_type>()` type guards of both traversals:

* js/python/traverse/ast_generated.py derives its `<NodeType>Props` from
  them and adds the AST-only fields: child nodes, `extra`, and the `Node`
  fields (`loc`, `start`, ...).
* js/python/traverse/ir_generated.py uses them directly.

Every key is optional, and the inheritance mirrors that of the AST node
classes. Enum fields are typed with the AST enums (e.g. `ast.BinaryOperator`),
which the `typed_<field>` properties of the ops return too. `AstEnum` derives
from `str`, so a plain string such as `'+'` matches as well.

A key means the same field on both sides, but an op may hold it differently
than the AST: e.g. a member expression's `computed` reads as None on the IR
side, so a guard that expects it never matches an IR node.
"""

# pylint: disable=line-too-long,invalid-name,missing-class-docstring

from __future__ import annotations

from typing import TypedDict

from maldoca.js.python.ast import ast_generated as ast


class NodeProps(TypedDict, total=False):
  pass


class InterpreterDirectiveProps(NodeProps, total=False):
  value: str


class ProgramBodyElementProps(NodeProps, total=False):
  pass


class DirectiveLiteralProps(NodeProps, total=False):
  value: str


class DirectiveProps(NodeProps, total=False):
  pass


class ProgramProps(NodeProps, total=False):
  source_type: str


class FileProps(NodeProps, total=False):
  pass


class ExpressionProps(NodeProps, total=False):
  pass


class PatternProps(NodeProps, total=False):
  pass


class LValProps(NodeProps, total=False):
  pass


class IdentifierProps(ExpressionProps, PatternProps, LValProps, total=False):
  name: str


class PrivateNameProps(NodeProps, total=False):
  pass


class LiteralProps(ExpressionProps, total=False):
  pass


class RegExpLiteralProps(LiteralProps, total=False):
  pattern: str
  flags: str


class NullLiteralProps(LiteralProps, total=False):
  pass


class StringLiteralProps(LiteralProps, total=False):
  value: str


class BooleanLiteralProps(LiteralProps, total=False):
  value: bool


class NumericLiteralProps(LiteralProps, total=False):
  value: float


class BigIntLiteralProps(LiteralProps, total=False):
  value: str


class FunctionProps(NodeProps, total=False):
  generator: bool
  async_: bool


class StatementProps(ProgramBodyElementProps, total=False):
  pass


class BlockStatementProps(StatementProps, total=False):
  pass


class BlockStatementFunctionProps(FunctionProps, total=False):
  pass


class ExpressionStatementProps(StatementProps, total=False):
  pass


class EmptyStatementProps(StatementProps, total=False):
  pass


class DebuggerStatementProps(StatementProps, total=False):
  pass


class WithStatementProps(StatementProps, total=False):
  pass


class ReturnStatementProps(StatementProps, total=False):
  pass


class LabeledStatementProps(StatementProps, total=False):
  pass


class BreakStatementProps(StatementProps, total=False):
  pass


class ContinueStatementProps(StatementProps, total=False):
  pass


class IfStatementProps(StatementProps, total=False):
  pass


class SwitchCaseProps(NodeProps, total=False):
  pass


class SwitchStatementProps(StatementProps, total=False):
  pass


class ThrowStatementProps(StatementProps, total=False):
  pass


class CatchClauseProps(NodeProps, total=False):
  pass


class TryStatementProps(StatementProps, total=False):
  pass


class WhileStatementProps(StatementProps, total=False):
  pass


class DoWhileStatementProps(StatementProps, total=False):
  pass


class DeclarationProps(StatementProps, total=False):
  pass


class VariableDeclaratorProps(NodeProps, total=False):
  pass


class VariableDeclarationProps(DeclarationProps, total=False):
  kind: str


class ForStatementProps(StatementProps, total=False):
  pass


class ForInStatementProps(StatementProps, total=False):
  pass


class ForOfStatementProps(StatementProps, total=False):
  await_: bool


class FunctionDeclarationProps(BlockStatementFunctionProps, DeclarationProps, total=False):
  pass


class SuperProps(NodeProps, total=False):
  pass


class ImportProps(NodeProps, total=False):
  pass


class ThisExpressionProps(ExpressionProps, total=False):
  pass


class ArrowFunctionExpressionProps(FunctionProps, ExpressionProps, total=False):
  pass


class YieldExpressionProps(ExpressionProps, total=False):
  delegate: bool


class AwaitExpressionProps(ExpressionProps, total=False):
  pass


class SpreadElementProps(NodeProps, total=False):
  pass


class ArrayExpressionProps(ExpressionProps, total=False):
  pass


class ObjectMemberProps(NodeProps, total=False):
  computed: bool


class ObjectPropertyProps(ObjectMemberProps, total=False):
  shorthand: bool


class ObjectMethodProps(ObjectMemberProps, BlockStatementFunctionProps, total=False):
  kind: str


class ObjectExpressionProps(ExpressionProps, total=False):
  pass


class FunctionExpressionProps(BlockStatementFunctionProps, ExpressionProps, total=False):
  pass


class UnaryExpressionProps(ExpressionProps, total=False):
  operator: ast.UnaryOperator
  prefix: bool


class UpdateExpressionProps(ExpressionProps, total=False):
  operator: ast.UpdateOperator
  prefix: bool


class BinaryExpressionProps(ExpressionProps, total=False):
  operator: ast.BinaryOperator


class AssignmentExpressionProps(ExpressionProps, total=False):
  operator: ast.AssignmentOperator


class LogicalExpressionProps(ExpressionProps, total=False):
  operator: ast.LogicalOperator


class MemberExpressionProps(ExpressionProps, PatternProps, LValProps, total=False):
  computed: bool


class OptionalMemberExpressionProps(ExpressionProps, total=False):
  computed: bool
  optional: bool


class ConditionalExpressionProps(ExpressionProps, total=False):
  pass


class CallExpressionProps(ExpressionProps, total=False):
  pass


class OptionalCallExpressionProps(ExpressionProps, total=False):
  optional: bool


class NewExpressionProps(ExpressionProps, total=False):
  pass


class SequenceExpressionProps(ExpressionProps, total=False):
  pass


class ParenthesizedExpressionProps(ExpressionProps, PatternProps, LValProps, total=False):
  pass


class TemplateElementProps(NodeProps, total=False):
  tail: bool


class TemplateLiteralProps(ExpressionProps, total=False):
  pass


class TaggedTemplateExpressionProps(ExpressionProps, total=False):
  pass


class RestElementProps(PatternProps, LValProps, total=False):
  pass


class ObjectPatternProps(PatternProps, LValProps, total=False):
  pass


class ArrayPatternProps(PatternProps, LValProps, total=False):
  pass


class AssignmentPatternProps(PatternProps, LValProps, total=False):
  pass


class ClassMethodProps(BlockStatementFunctionProps, total=False):
  kind: str
  computed: bool
  static: bool


class ClassPrivateMethodProps(BlockStatementFunctionProps, total=False):
  kind: str
  static: bool
  computed: bool | None


class ClassPropertyProps(NodeProps, total=False):
  static: bool
  computed: bool


class ClassPrivatePropertyProps(NodeProps, total=False):
  static: bool


class StaticBlockProps(NodeProps, total=False):
  pass


class ClassBodyProps(NodeProps, total=False):
  pass


class ClassProps(NodeProps, total=False):
  pass


class ClassDeclarationProps(ClassProps, DeclarationProps, total=False):
  pass


class ClassExpressionProps(ClassProps, ExpressionProps, total=False):
  pass


class MetaPropertyProps(ExpressionProps, total=False):
  pass


class ModuleDeclarationProps(StatementProps, ProgramBodyElementProps, total=False):
  pass


class ModuleSpecifierProps(NodeProps, total=False):
  pass


class ImportSpecifierProps(ModuleSpecifierProps, total=False):
  pass


class ImportDefaultSpecifierProps(ModuleSpecifierProps, total=False):
  pass


class ImportNamespaceSpecifierProps(ModuleSpecifierProps, total=False):
  pass


class ImportAttributeProps(NodeProps, total=False):
  pass


class ImportDeclarationProps(ModuleDeclarationProps, total=False):
  pass


class ExportSpecifierProps(ModuleSpecifierProps, total=False):
  pass


class ExportNamespaceSpecifierProps(ModuleSpecifierProps, total=False):
  pass


class ExportDefaultSpecifierProps(ModuleSpecifierProps, total=False):
  pass


class ExportNamedDeclarationProps(ModuleDeclarationProps, total=False):
  pass


class ExportDefaultDeclarationProps(ModuleDeclarationProps, total=False):
  pass


class ExportAllDeclarationProps(ModuleDeclarationProps, total=False):
  pass
