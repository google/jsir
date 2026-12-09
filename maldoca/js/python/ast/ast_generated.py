# Copyright 2026 Google LLC
#
# AUTO-GENERATED FILE. DO NOT EDIT DIRECTLY.
# Generated from maldoca/js/ast/ast_def.textproto.

"""Auto-generated ESTree / Babel AST dataclasses and metadata."""

# The module-level aliases of `ast_base` names are not UPPER_CASE constants,
# and the schema carries no documentation for generated node/enum classes. The
# file is checked in unformatted, so lines may exceed the column limit.
# pylint: disable=invalid-name,line-too-long,missing-class-docstring

import dataclasses
from typing import Any

from maldoca.js.python.ast import ast_base

AST_METADATA = ast_base.AST_METADATA
AstEnum = ast_base.AstEnum
AstNodeBase = ast_base.AstNodeBase
FieldMeta = ast_base.FieldMeta
NODE_REGISTRY = ast_base.NODE_REGISTRY
NodeMeta = ast_base.NodeMeta
register_abstract_ast_node = ast_base.register_abstract_ast_node
register_ast_node = ast_base.register_ast_node


@register_ast_node(has_type=False)
@dataclasses.dataclass(kw_only=True)
class Position(AstNodeBase):
  line: int = 0
  column: int = 0


@register_ast_node(has_type=False)
@dataclasses.dataclass(kw_only=True)
class SourceLocation(AstNodeBase):
  start: Position
  end: Position
  identifier_name: str | None = dataclasses.field(default=None, metadata={'json_name': 'identifierName'})


@register_ast_node(has_type=False)
@dataclasses.dataclass(kw_only=True)
class Comment(AstNodeBase):
  value: str = ''
  loc: SourceLocation | None = None
  start: int | None = None
  end: int | None = None


@register_ast_node()
@dataclasses.dataclass(kw_only=True)
class CommentBlock(Comment):
  pass


@register_ast_node()
@dataclasses.dataclass(kw_only=True)
class CommentLine(Comment):
  pass


@register_ast_node(has_type=False)
@dataclasses.dataclass(kw_only=True)
class SymbolId(AstNodeBase):
  name: str = ''
  binding_uid: int | None = dataclasses.field(default=None, metadata={'json_name': 'bindingUid'})


@register_ast_node(has_type=False)
@dataclasses.dataclass(kw_only=True)
class TemplateElementValue(AstNodeBase):
  raw: str = ''
  cooked: str | None = None


@dataclasses.dataclass(kw_only=True)
class Node(AstNodeBase):
  """Base class for all generated ESTree/Babel AST nodes.

  Holds the fields that `JsNode` declares in ast.generated.h, so no
  subclass has to redeclare them.
  """

  loc: SourceLocation | None = None
  start: int | None = None
  end: int | None = None
  leading_comment_uids: list[int] | None = dataclasses.field(default=None, metadata={'json_name': 'leadingCommentUids'})
  trailing_comment_uids: list[int] | None = dataclasses.field(default=None, metadata={'json_name': 'trailingCommentUids'})
  inner_comment_uids: list[int] | None = dataclasses.field(default=None, metadata={'json_name': 'innerCommentUids'})
  scope_uid: int | None = dataclasses.field(default=None, metadata={'json_name': 'scopeUid'})
  referenced_symbol: SymbolId | None = dataclasses.field(default=None, metadata={'json_name': 'referencedSymbol'})
  defined_symbols: list[SymbolId] | None = dataclasses.field(default=None, metadata={'json_name': 'definedSymbols'})
  extra: dict[str, Any] | None = None


# =====================================================================
# Generated Enums
# =====================================================================


class UnaryOperator(AstEnum):
  MINUS = '-'
  PLUS = '+'
  NOT = '!'
  BITWISENOT = '~'
  TYPEOF = 'typeof'
  VOID = 'void'
  DELETE = 'delete'
  THROW = 'throw'


class UpdateOperator(AstEnum):
  INCREMENT = '++'
  DECREMENT = '--'


class BinaryOperator(AstEnum):
  EQUAL = '=='
  NOTEQUAL = '!='
  STRICTEQUAL = '==='
  STRICTNOTEQUAL = '!=='
  LESSTHAN = '<'
  LESSEQUAL = '<='
  GREATERTHAN = '>'
  GREATEREQUAL = '>='
  LEFTSHIFT = '<<'
  RIGHTSHIFT = '>>'
  UNSIGNEDRIGHTSHIFT = '>>>'
  ADD = '+'
  SUBTRACT = '-'
  MULTIPLY = '*'
  DIVIDE = '/'
  MOD = '%'
  EXP = '**'
  BITWISEOR = '|'
  BITWISEXOR = '^'
  BITWISEAND = '&'
  IN = 'in'
  INSTANCEOF = 'instanceof'
  PIPELINE = '|>'


class AssignmentOperator(AstEnum):
  ASSIGN = '='
  ADDASSIGN = '+='
  SUBTRACTASSIGN = '-='
  MULTIPLYASSIGN = '*='
  DIVIDEASSIGN = '/='
  MODASSIGN = '%='
  EXPASSIGN = '**='
  LEFTSHIFTASSIGN = '<<='
  RIGHTSHIFTASSIGN = '>>='
  UNSIGNEDRIGHTSHIFTASSIGN = '>>>='
  BITWISEORASSIGN = '|='
  BITWISEXORASSIGN = '^='
  BITWISEANDASSIGN = '&='
  ORASSIGN = '||='
  ANDASSIGN = '&&='
  NULLISHCOALESCEASSIGN = '??='


class LogicalOperator(AstEnum):
  OR = '||'
  AND = '&&'
  NULLISHCOALESCE = '??'


# =====================================================================
# Generated AST NodeType Enum
# =====================================================================


class NodeType(AstEnum):
  """ESTree / Babel AST node type names, including abstract aliases."""

  NODE = 'Node'
  INTERPRETER_DIRECTIVE = 'InterpreterDirective'
  PROGRAM_BODY_ELEMENT = 'ProgramBodyElement'
  DIRECTIVE_LITERAL = 'DirectiveLiteral'
  DIRECTIVE = 'Directive'
  PROGRAM = 'Program'
  FILE = 'File'
  EXPRESSION = 'Expression'
  PATTERN = 'Pattern'
  L_VAL = 'LVal'
  IDENTIFIER = 'Identifier'
  PRIVATE_NAME = 'PrivateName'
  LITERAL = 'Literal'
  REG_EXP_LITERAL = 'RegExpLiteral'
  NULL_LITERAL = 'NullLiteral'
  STRING_LITERAL = 'StringLiteral'
  BOOLEAN_LITERAL = 'BooleanLiteral'
  NUMERIC_LITERAL = 'NumericLiteral'
  BIG_INT_LITERAL = 'BigIntLiteral'
  FUNCTION = 'Function'
  STATEMENT = 'Statement'
  BLOCK_STATEMENT = 'BlockStatement'
  BLOCK_STATEMENT_FUNCTION = 'BlockStatementFunction'
  EXPRESSION_STATEMENT = 'ExpressionStatement'
  EMPTY_STATEMENT = 'EmptyStatement'
  DEBUGGER_STATEMENT = 'DebuggerStatement'
  WITH_STATEMENT = 'WithStatement'
  RETURN_STATEMENT = 'ReturnStatement'
  LABELED_STATEMENT = 'LabeledStatement'
  BREAK_STATEMENT = 'BreakStatement'
  CONTINUE_STATEMENT = 'ContinueStatement'
  IF_STATEMENT = 'IfStatement'
  SWITCH_CASE = 'SwitchCase'
  SWITCH_STATEMENT = 'SwitchStatement'
  THROW_STATEMENT = 'ThrowStatement'
  CATCH_CLAUSE = 'CatchClause'
  TRY_STATEMENT = 'TryStatement'
  WHILE_STATEMENT = 'WhileStatement'
  DO_WHILE_STATEMENT = 'DoWhileStatement'
  DECLARATION = 'Declaration'
  VARIABLE_DECLARATOR = 'VariableDeclarator'
  VARIABLE_DECLARATION = 'VariableDeclaration'
  FOR_STATEMENT = 'ForStatement'
  FOR_IN_STATEMENT = 'ForInStatement'
  FOR_OF_STATEMENT = 'ForOfStatement'
  FUNCTION_DECLARATION = 'FunctionDeclaration'
  SUPER = 'Super'
  IMPORT = 'Import'
  THIS_EXPRESSION = 'ThisExpression'
  ARROW_FUNCTION_EXPRESSION = 'ArrowFunctionExpression'
  YIELD_EXPRESSION = 'YieldExpression'
  AWAIT_EXPRESSION = 'AwaitExpression'
  SPREAD_ELEMENT = 'SpreadElement'
  ARRAY_EXPRESSION = 'ArrayExpression'
  OBJECT_MEMBER = 'ObjectMember'
  OBJECT_PROPERTY = 'ObjectProperty'
  OBJECT_METHOD = 'ObjectMethod'
  OBJECT_EXPRESSION = 'ObjectExpression'
  FUNCTION_EXPRESSION = 'FunctionExpression'
  UNARY_EXPRESSION = 'UnaryExpression'
  UPDATE_EXPRESSION = 'UpdateExpression'
  BINARY_EXPRESSION = 'BinaryExpression'
  ASSIGNMENT_EXPRESSION = 'AssignmentExpression'
  LOGICAL_EXPRESSION = 'LogicalExpression'
  MEMBER_EXPRESSION = 'MemberExpression'
  OPTIONAL_MEMBER_EXPRESSION = 'OptionalMemberExpression'
  CONDITIONAL_EXPRESSION = 'ConditionalExpression'
  CALL_EXPRESSION = 'CallExpression'
  OPTIONAL_CALL_EXPRESSION = 'OptionalCallExpression'
  NEW_EXPRESSION = 'NewExpression'
  SEQUENCE_EXPRESSION = 'SequenceExpression'
  PARENTHESIZED_EXPRESSION = 'ParenthesizedExpression'
  TEMPLATE_ELEMENT = 'TemplateElement'
  TEMPLATE_LITERAL = 'TemplateLiteral'
  TAGGED_TEMPLATE_EXPRESSION = 'TaggedTemplateExpression'
  REST_ELEMENT = 'RestElement'
  OBJECT_PATTERN = 'ObjectPattern'
  ARRAY_PATTERN = 'ArrayPattern'
  ASSIGNMENT_PATTERN = 'AssignmentPattern'
  CLASS_METHOD = 'ClassMethod'
  CLASS_PRIVATE_METHOD = 'ClassPrivateMethod'
  CLASS_PROPERTY = 'ClassProperty'
  CLASS_PRIVATE_PROPERTY = 'ClassPrivateProperty'
  STATIC_BLOCK = 'StaticBlock'
  CLASS_BODY = 'ClassBody'
  CLASS = 'Class'
  CLASS_DECLARATION = 'ClassDeclaration'
  CLASS_EXPRESSION = 'ClassExpression'
  META_PROPERTY = 'MetaProperty'
  MODULE_DECLARATION = 'ModuleDeclaration'
  MODULE_SPECIFIER = 'ModuleSpecifier'
  IMPORT_SPECIFIER = 'ImportSpecifier'
  IMPORT_DEFAULT_SPECIFIER = 'ImportDefaultSpecifier'
  IMPORT_NAMESPACE_SPECIFIER = 'ImportNamespaceSpecifier'
  IMPORT_ATTRIBUTE = 'ImportAttribute'
  IMPORT_DECLARATION = 'ImportDeclaration'
  EXPORT_SPECIFIER = 'ExportSpecifier'
  EXPORT_NAMESPACE_SPECIFIER = 'ExportNamespaceSpecifier'
  EXPORT_DEFAULT_SPECIFIER = 'ExportDefaultSpecifier'
  EXPORT_NAMED_DECLARATION = 'ExportNamedDeclaration'
  EXPORT_DEFAULT_DECLARATION = 'ExportDefaultDeclaration'
  EXPORT_ALL_DECLARATION = 'ExportAllDeclaration'


# =====================================================================
# Generated AST Node Dataclasses
# =====================================================================


@register_ast_node()
@dataclasses.dataclass(kw_only=True)
class InterpreterDirective(Node):
  value: str = ''


@register_abstract_ast_node()
@dataclasses.dataclass(kw_only=True)
class ProgramBodyElement(Node):
  pass


@register_ast_node()
@dataclasses.dataclass(kw_only=True)
class DirectiveLiteral(Node):
  value: str = ''


@register_ast_node('value')
@dataclasses.dataclass(kw_only=True)
class Directive(Node):
  value: DirectiveLiteral


@register_ast_node('directives', 'body')
@dataclasses.dataclass(kw_only=True)
class Program(Node):
  source_type: str = dataclasses.field(default='', metadata={'json_name': 'sourceType'})
  body: list[ProgramBodyElement] = dataclasses.field(default_factory=list)
  directives: list[Directive] = dataclasses.field(default_factory=list)
  interpreter: InterpreterDirective | None = None


@register_ast_node('program')
@dataclasses.dataclass(kw_only=True)
class File(Node):
  program: Program
  comments: list[Comment] | None = None
  errors: list[Any] | None = None


@register_abstract_ast_node()
@dataclasses.dataclass(kw_only=True)
class Expression(Node):
  pass


@register_abstract_ast_node()
@dataclasses.dataclass(kw_only=True)
class Pattern(Node):
  pass


@register_abstract_ast_node()
@dataclasses.dataclass(kw_only=True)
class LVal(Node):
  pass


@register_ast_node()
@dataclasses.dataclass(kw_only=True)
class Identifier(Expression, Pattern, LVal):
  name: str = ''


@register_ast_node('id')
@dataclasses.dataclass(kw_only=True)
class PrivateName(Node):
  id: Identifier


@register_abstract_ast_node()
@dataclasses.dataclass(kw_only=True)
class Literal(Expression):
  pass


@register_ast_node()
@dataclasses.dataclass(kw_only=True)
class RegExpLiteral(Literal):
  pattern: str = ''
  flags: str = ''


@register_ast_node()
@dataclasses.dataclass(kw_only=True)
class NullLiteral(Literal):
  pass


@register_ast_node()
@dataclasses.dataclass(kw_only=True)
class StringLiteral(Literal):
  value: str = ''


@register_ast_node()
@dataclasses.dataclass(kw_only=True)
class BooleanLiteral(Literal):
  value: bool = False


@register_ast_node()
@dataclasses.dataclass(kw_only=True)
class NumericLiteral(Literal):
  value: float = 0.0


@register_ast_node()
@dataclasses.dataclass(kw_only=True)
class BigIntLiteral(Literal):
  value: str = ''


@register_abstract_ast_node('id', 'params')
@dataclasses.dataclass(kw_only=True)
class Function(Node):
  params: list[Pattern] = dataclasses.field(default_factory=list)
  generator: bool = False
  async_: bool = dataclasses.field(default=False, metadata={'json_name': 'async'})
  id: Identifier | None = None


@register_abstract_ast_node()
@dataclasses.dataclass(kw_only=True)
class Statement(ProgramBodyElement):
  pass


@register_ast_node('directives', 'body')
@dataclasses.dataclass(kw_only=True)
class BlockStatement(Statement):
  body: list[Statement] = dataclasses.field(default_factory=list)
  directives: list[Directive] = dataclasses.field(default_factory=list)


@register_abstract_ast_node('id', 'params', 'body')
@dataclasses.dataclass(kw_only=True)
class BlockStatementFunction(Function):
  body: BlockStatement


@register_ast_node('expression')
@dataclasses.dataclass(kw_only=True)
class ExpressionStatement(Statement):
  expression: Expression


@register_ast_node()
@dataclasses.dataclass(kw_only=True)
class EmptyStatement(Statement):
  pass


@register_ast_node()
@dataclasses.dataclass(kw_only=True)
class DebuggerStatement(Statement):
  pass


@register_ast_node('object', 'body')
@dataclasses.dataclass(kw_only=True)
class WithStatement(Statement):
  object: Expression
  body: Statement


@register_ast_node('argument')
@dataclasses.dataclass(kw_only=True)
class ReturnStatement(Statement):
  argument: Expression | None = None


@register_ast_node('label', 'body')
@dataclasses.dataclass(kw_only=True)
class LabeledStatement(Statement):
  label: Identifier
  body: Statement


@register_ast_node('label')
@dataclasses.dataclass(kw_only=True)
class BreakStatement(Statement):
  label: Identifier | None = None


@register_ast_node('label')
@dataclasses.dataclass(kw_only=True)
class ContinueStatement(Statement):
  label: Identifier | None = None


@register_ast_node('test', 'consequent', 'alternate')
@dataclasses.dataclass(kw_only=True)
class IfStatement(Statement):
  test: Expression
  consequent: Statement
  alternate: Statement | None = None


@register_ast_node('test', 'consequent')
@dataclasses.dataclass(kw_only=True)
class SwitchCase(Node):
  consequent: list[Statement] = dataclasses.field(default_factory=list)
  test: Expression | None = None


@register_ast_node('discriminant', 'cases')
@dataclasses.dataclass(kw_only=True)
class SwitchStatement(Statement):
  discriminant: Expression
  cases: list[SwitchCase] = dataclasses.field(default_factory=list)


@register_ast_node('argument')
@dataclasses.dataclass(kw_only=True)
class ThrowStatement(Statement):
  argument: Expression


@register_ast_node('param', 'body')
@dataclasses.dataclass(kw_only=True)
class CatchClause(Node):
  body: BlockStatement
  param: Pattern | None = None


@register_ast_node('block', 'handler', 'finalizer')
@dataclasses.dataclass(kw_only=True)
class TryStatement(Statement):
  block: BlockStatement
  handler: CatchClause | None = None
  finalizer: BlockStatement | None = None


@register_ast_node('test', 'body')
@dataclasses.dataclass(kw_only=True)
class WhileStatement(Statement):
  test: Expression
  body: Statement


@register_ast_node('body', 'test')
@dataclasses.dataclass(kw_only=True)
class DoWhileStatement(Statement):
  body: Statement
  test: Expression


@register_abstract_ast_node()
@dataclasses.dataclass(kw_only=True)
class Declaration(Statement):
  pass


@register_ast_node('id', 'init')
@dataclasses.dataclass(kw_only=True)
class VariableDeclarator(Node):
  id: LVal
  init: Expression | None = None


@register_ast_node('declarations')
@dataclasses.dataclass(kw_only=True)
class VariableDeclaration(Declaration):
  declarations: list[VariableDeclarator] = dataclasses.field(default_factory=list)
  kind: str = ''


@register_ast_node('init', 'test', 'update', 'body')
@dataclasses.dataclass(kw_only=True)
class ForStatement(Statement):
  body: Statement
  init: VariableDeclaration | Expression | None = None
  test: Expression | None = None
  update: Expression | None = None


@register_ast_node('left', 'right', 'body')
@dataclasses.dataclass(kw_only=True)
class ForInStatement(Statement):
  left: VariableDeclaration | LVal
  right: Expression
  body: Statement


@register_ast_node('left', 'right', 'body')
@dataclasses.dataclass(kw_only=True)
class ForOfStatement(Statement):
  left: VariableDeclaration | LVal
  right: Expression
  body: Statement
  await_: bool = dataclasses.field(default=False, metadata={'json_name': 'await'})


@register_ast_node('id', 'params', 'body')
@dataclasses.dataclass(kw_only=True)
class FunctionDeclaration(BlockStatementFunction, Declaration):
  pass


@register_ast_node()
@dataclasses.dataclass(kw_only=True)
class Super(Node):
  pass


@register_ast_node()
@dataclasses.dataclass(kw_only=True)
class Import(Node):
  pass


@register_ast_node()
@dataclasses.dataclass(kw_only=True)
class ThisExpression(Expression):
  pass


@register_ast_node('id', 'params', 'body')
@dataclasses.dataclass(kw_only=True)
class ArrowFunctionExpression(Function, Expression):
  body: BlockStatement | Expression


@register_ast_node('argument')
@dataclasses.dataclass(kw_only=True)
class YieldExpression(Expression):
  delegate: bool = False
  argument: Expression | None = None


@register_ast_node('argument')
@dataclasses.dataclass(kw_only=True)
class AwaitExpression(Expression):
  argument: Expression | None = None


@register_ast_node('argument')
@dataclasses.dataclass(kw_only=True)
class SpreadElement(Node):
  argument: Expression


@register_ast_node('elements')
@dataclasses.dataclass(kw_only=True)
class ArrayExpression(Expression):
  elements: list[Expression | SpreadElement | None] = dataclasses.field(default_factory=list)


@register_abstract_ast_node('key')
@dataclasses.dataclass(kw_only=True)
class ObjectMember(Node):
  key: Expression
  computed: bool = False


@register_ast_node('key', 'value')
@dataclasses.dataclass(kw_only=True)
class ObjectProperty(ObjectMember):
  shorthand: bool = False
  value: Expression | Pattern


@register_ast_node('key', 'id', 'params', 'body')
@dataclasses.dataclass(kw_only=True)
class ObjectMethod(ObjectMember, BlockStatementFunction):
  kind: str = ''


@register_ast_node('properties')
@dataclasses.dataclass(kw_only=True)
class ObjectExpression(Expression):
  properties: list[ObjectProperty | ObjectMethod | SpreadElement] = dataclasses.field(default_factory=list)


@register_ast_node('id', 'params', 'body')
@dataclasses.dataclass(kw_only=True)
class FunctionExpression(BlockStatementFunction, Expression):
  pass


@register_ast_node('argument')
@dataclasses.dataclass(kw_only=True)
class UnaryExpression(Expression):
  operator: UnaryOperator
  prefix: bool = False
  argument: Expression


@register_ast_node('argument')
@dataclasses.dataclass(kw_only=True)
class UpdateExpression(Expression):
  operator: UpdateOperator
  argument: LVal
  prefix: bool = False


@register_ast_node('left', 'right')
@dataclasses.dataclass(kw_only=True)
class BinaryExpression(Expression):
  operator: BinaryOperator
  left: Expression | PrivateName
  right: Expression


@register_ast_node('left', 'right')
@dataclasses.dataclass(kw_only=True)
class AssignmentExpression(Expression):
  operator: AssignmentOperator
  left: LVal
  right: Expression


@register_ast_node('left', 'right')
@dataclasses.dataclass(kw_only=True)
class LogicalExpression(Expression):
  operator: LogicalOperator
  left: Expression
  right: Expression


@register_ast_node('object', 'property')
@dataclasses.dataclass(kw_only=True)
class MemberExpression(Expression, Pattern, LVal):
  object: Expression | Super
  property: Expression | PrivateName
  computed: bool = False


@register_ast_node('object', 'property')
@dataclasses.dataclass(kw_only=True)
class OptionalMemberExpression(Expression):
  object: Expression
  property: Expression | PrivateName
  computed: bool = False
  optional: bool = False


@register_ast_node('test', 'consequent', 'alternate')
@dataclasses.dataclass(kw_only=True)
class ConditionalExpression(Expression):
  test: Expression
  alternate: Expression
  consequent: Expression


@register_ast_node('callee', 'arguments')
@dataclasses.dataclass(kw_only=True)
class CallExpression(Expression):
  callee: Expression | Super | Import
  arguments: list[Expression | SpreadElement] = dataclasses.field(default_factory=list)


@register_ast_node('callee', 'arguments')
@dataclasses.dataclass(kw_only=True)
class OptionalCallExpression(Expression):
  callee: Expression
  arguments: list[Expression | SpreadElement] = dataclasses.field(default_factory=list)
  optional: bool = False


@register_ast_node('callee', 'arguments')
@dataclasses.dataclass(kw_only=True)
class NewExpression(Expression):
  callee: Expression | Super | Import
  arguments: list[Expression | SpreadElement] = dataclasses.field(default_factory=list)


@register_ast_node('expressions')
@dataclasses.dataclass(kw_only=True)
class SequenceExpression(Expression):
  expressions: list[Expression] = dataclasses.field(default_factory=list)


@register_ast_node('expression')
@dataclasses.dataclass(kw_only=True)
class ParenthesizedExpression(Expression, Pattern, LVal):
  expression: Expression


@register_ast_node()
@dataclasses.dataclass(kw_only=True)
class TemplateElement(Node):
  tail: bool = False
  value: TemplateElementValue


@register_ast_node('quasis', 'expressions')
@dataclasses.dataclass(kw_only=True)
class TemplateLiteral(Expression):
  quasis: list[TemplateElement] = dataclasses.field(default_factory=list)
  expressions: list[Expression] = dataclasses.field(default_factory=list)


@register_ast_node('tag', 'quasi')
@dataclasses.dataclass(kw_only=True)
class TaggedTemplateExpression(Expression):
  tag: Expression
  quasi: TemplateLiteral


@register_ast_node('argument')
@dataclasses.dataclass(kw_only=True)
class RestElement(Pattern, LVal):
  argument: LVal


@register_ast_node('properties')
@dataclasses.dataclass(kw_only=True)
class ObjectPattern(Pattern, LVal):
  properties: list[ObjectProperty | RestElement] = dataclasses.field(default_factory=list)


@register_ast_node('elements')
@dataclasses.dataclass(kw_only=True)
class ArrayPattern(Pattern, LVal):
  elements: list[Pattern | None] = dataclasses.field(default_factory=list)


@register_ast_node('left', 'right')
@dataclasses.dataclass(kw_only=True)
class AssignmentPattern(Pattern, LVal):
  left: Pattern
  right: Expression


@register_ast_node('key', 'id', 'params', 'body')
@dataclasses.dataclass(kw_only=True)
class ClassMethod(BlockStatementFunction):
  key: Expression
  kind: str = ''
  computed: bool = False
  static: bool = False


@register_ast_node('key', 'id', 'params', 'body')
@dataclasses.dataclass(kw_only=True)
class ClassPrivateMethod(BlockStatementFunction):
  key: PrivateName
  kind: str = ''
  static: bool = False
  computed: bool | None = None


@register_ast_node('key', 'value')
@dataclasses.dataclass(kw_only=True)
class ClassProperty(Node):
  key: Expression
  static: bool = False
  computed: bool = False
  value: Expression | None = None


@register_ast_node('key', 'value')
@dataclasses.dataclass(kw_only=True)
class ClassPrivateProperty(Node):
  key: PrivateName
  static: bool = False
  value: Expression | None = None


@register_ast_node('body')
@dataclasses.dataclass(kw_only=True)
class StaticBlock(Node):
  body: list[Statement] = dataclasses.field(default_factory=list)


@register_ast_node('body')
@dataclasses.dataclass(kw_only=True)
class ClassBody(Node):
  body: list[ClassMethod | ClassPrivateMethod | ClassProperty | ClassPrivateProperty | StaticBlock] = dataclasses.field(default_factory=list)


@register_abstract_ast_node('super_class', 'body')
@dataclasses.dataclass(kw_only=True)
class Class(Node):
  body: ClassBody
  super_class: Expression | None = dataclasses.field(default=None, metadata={'json_name': 'superClass'})


@register_ast_node('id', 'super_class', 'body')
@dataclasses.dataclass(kw_only=True)
class ClassDeclaration(Class, Declaration):
  id: Identifier | None = None


@register_ast_node('id', 'super_class', 'body')
@dataclasses.dataclass(kw_only=True)
class ClassExpression(Class, Expression):
  id: Identifier | None = None


@register_ast_node('meta', 'property')
@dataclasses.dataclass(kw_only=True)
class MetaProperty(Expression):
  meta: Identifier
  property: Identifier


@register_abstract_ast_node()
@dataclasses.dataclass(kw_only=True)
class ModuleDeclaration(Statement, ProgramBodyElement):
  pass


@register_abstract_ast_node()
@dataclasses.dataclass(kw_only=True)
class ModuleSpecifier(Node):
  pass


@register_ast_node('imported', 'local')
@dataclasses.dataclass(kw_only=True)
class ImportSpecifier(ModuleSpecifier):
  imported: Identifier | StringLiteral
  local: Identifier


@register_ast_node('local')
@dataclasses.dataclass(kw_only=True)
class ImportDefaultSpecifier(ModuleSpecifier):
  local: Identifier


@register_ast_node('local')
@dataclasses.dataclass(kw_only=True)
class ImportNamespaceSpecifier(ModuleSpecifier):
  local: Identifier


@register_ast_node('key', 'value')
@dataclasses.dataclass(kw_only=True)
class ImportAttribute(Node):
  key: Identifier
  value: StringLiteral


@register_ast_node('specifiers', 'source', 'assertions')
@dataclasses.dataclass(kw_only=True)
class ImportDeclaration(ModuleDeclaration):
  specifiers: list[ImportSpecifier | ImportDefaultSpecifier | ImportNamespaceSpecifier] = dataclasses.field(default_factory=list)
  source: StringLiteral
  assertions: ImportAttribute | None = None


@register_ast_node('local', 'exported')
@dataclasses.dataclass(kw_only=True)
class ExportSpecifier(ModuleSpecifier):
  exported: Identifier | StringLiteral
  local: Identifier | StringLiteral | None = None


@register_ast_node('exported')
@dataclasses.dataclass(kw_only=True)
class ExportNamespaceSpecifier(ModuleSpecifier):
  exported: Identifier | StringLiteral


@register_ast_node('exported')
@dataclasses.dataclass(kw_only=True)
class ExportDefaultSpecifier(ModuleSpecifier):
  exported: Identifier


@register_ast_node('declaration', 'specifiers', 'source', 'assertions')
@dataclasses.dataclass(kw_only=True)
class ExportNamedDeclaration(ModuleDeclaration):
  specifiers: list[ExportSpecifier | ExportNamespaceSpecifier | ExportDefaultSpecifier] = dataclasses.field(default_factory=list)
  declaration: Declaration | None = None
  source: StringLiteral | None = None
  assertions: list[ImportAttribute] | None = None


@register_ast_node('declaration')
@dataclasses.dataclass(kw_only=True)
class ExportDefaultDeclaration(ModuleDeclaration):
  declaration: FunctionDeclaration | ClassDeclaration | Expression


@register_ast_node('source', 'assertions')
@dataclasses.dataclass(kw_only=True)
class ExportAllDeclaration(ModuleDeclaration):
  source: StringLiteral
  assertions: list[ImportAttribute] | None = None
