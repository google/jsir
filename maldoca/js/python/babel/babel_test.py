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

from collections.abc import Callable
from concurrent import futures
import dataclasses
import datetime
import time

from absl.testing import absltest
from absl.testing import parameterized

from maldoca.js.babel import babel_pb2
from maldoca.js.python import babel_source_map
from maldoca.js.python.ast import ast_generated
from maldoca.js.python.babel import _babel_ext
from maldoca.js.python.babel import babel

_BACKENDS = (
    ('quickjs', babel.Backend.QUICKJS),
)


# (name, source, options): each option makes Babel accept input that it rejects
# by default.
_PERMISSIVE_OPTION_CASES = (
    (
        'allow_return_outside_function',
        'return 1;',
        babel.ParserOptions(
            source_type='script', allow_return_outside_function=True
        ),
    ),
    (
        'allow_await_outside_function',
        'await x;',
        babel.ParserOptions(
            source_type='script', allow_await_outside_function=True
        ),
    ),
    (
        'allow_import_export_everywhere',
        'function f() { import a from "a"; }',
        babel.ParserOptions(
            source_type='module', allow_import_export_everywhere=True
        ),
    ),
    (
        'allow_super_outside_method',
        'super.x;',
        babel.ParserOptions(
            source_type='script', allow_super_outside_method=True
        ),
    ),
    (
        'allow_undeclared_exports',
        'export { a };',
        babel.ParserOptions(
            source_type='module', allow_undeclared_exports=True
        ),
    ),
)

# (plugin, source, source type): each plugin makes Babel accept the input.
_PLUGIN_CASES = (
    (
        babel.ParserPlugin.PARSER_PLUGIN_EXPORT_DEFAULT_FROM,
        'export x from "m";',
        'module',
    ),
)


@parameterized.named_parameters(*_BACKENDS)
class BabelTest(parameterized.TestCase):

  _instances: dict[babel.Backend, babel.Babel]

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    # Creating an instance takes about a second, so reuse one per backend.
    cls._instances = {backend: babel.Babel(backend) for _, backend in _BACKENDS}

  def test_parse_returns_dataclasses(self, backend):
    instance = self._instances[backend]
    result = instance.parse('const a = 1 + b;')

    self.assertIsInstance(result.ast, ast_generated.File)
    self.assertEmpty(result.errors)
    (decl,) = result.ast.program.body
    self.assertIsInstance(decl, ast_generated.VariableDeclaration)
    self.assertEqual(decl.kind, 'const')
    (declarator,) = decl.declarations
    self.assertIsInstance(declarator.init, ast_generated.BinaryExpression)
    self.assertEqual(declarator.init.operator, ast_generated.BinaryOperator.ADD)
    self.assertEqual(declarator.init.left.value, 1)

  def test_parse_source_type(self, backend):
    instance = self._instances[backend]
    module = instance.parse('import a from "a";').ast
    script = instance.parse('a;', babel.ParserOptions(source_type='script')).ast

    self.assertEqual(module.program.source_type, 'module')
    self.assertEqual(script.program.source_type, 'script')

  def test_parse_error_raises(self, backend):
    instance = self._instances[backend]
    with self.assertRaisesRegex(
        babel.BabelParseError, r'^Unexpected token \(1:8\)$'
    ) as cm:
      instance.parse('let a = ;')

    self.assertIsInstance(cm.exception, SyntaxError)
    self.assertEqual(cm.exception.name, 'SyntaxError')

  def test_parse_strict_mode(self, backend):
    instance = self._instances[backend]
    # `with` is a syntax error in strict mode, which modules default to.
    source = 'with (x) {}'
    with self.assertRaisesRegex(babel.BabelParseError, "'with' in strict mode"):
      instance.parse(source, babel.ParserOptions(source_type='module'))

    # `strict_mode=False` turns it off, even for a module.
    result = instance.parse(
        source,
        babel.ParserOptions(source_type='module', strict_mode=False),
    )

    self.assertIsInstance(
        result.ast.program.body[0], ast_generated.WithStatement
    )

  def test_explicit_timeout(self, backend):
    instance = self._instances[backend]
    timeout = datetime.timedelta(seconds=30)

    ast = instance.parse('a;', timeout=timeout).ast

    self.assertEqual(instance.generate(ast, timeout=timeout).code, 'a;')

  def test_parse_error_recovery(self, backend):
    instance = self._instances[backend]
    result = instance.parse(
        'let a = 1; let a = 2;',
        babel.ParserOptions(error_recovery=True),
    )

    self.assertLen(result.ast.program.body, 2)
    # Like @babel/parser, recovered errors are recorded on the File node.
    self.assertEmpty(result.errors)
    self.assertNotEmpty(result.ast.errors)
    # Scopes are not computed for ASTs with errors.
    self.assertEmpty(result.scopes.scopes)

  def test_parse_computes_scopes(self, backend):
    instance = self._instances[backend]
    result = instance.parse('function f(x) { return x; }')

    self.assertNotEmpty(result.scopes.scopes)
    self.assertNotEmpty(result.scopes.bindings)
    self.assertIsNotNone(result.ast.program.scope_uid)

  def test_parse_without_scopes(self, backend):
    instance = self._instances[backend]
    result = instance.parse('var x;', babel.ParserOptions(compute_scopes=False))

    self.assertEmpty(result.scopes.scopes)
    self.assertIsNone(result.ast.program.scope_uid)

  def test_round_trip(self, backend):
    instance = self._instances[backend]
    source = '// Leading.\nfunction f(a, b) {\n  return a + b;\n}'

    ast = instance.parse(source).ast
    result = instance.generate(ast)

    self.assertEqual(result.code, source)
    self.assertIsNone(result.map)

  def test_generate_after_modifying_ast(self, backend):
    instance = self._instances[backend]
    ast = instance.parse('x = 1;').ast
    assignment = ast.program.body[0].expression
    assignment.right = ast_generated.StringLiteral(value='hello')

    self.assertEqual(instance.generate(ast).code, 'x = "hello";')

  def test_generate_from_constructed_ast(self, backend):
    instance = self._instances[backend]
    ast = ast_generated.File(
        program=ast_generated.Program(
            source_type='script',
            body=[
                ast_generated.ExpressionStatement(
                    expression=ast_generated.Identifier(name='x')
                )
            ],
        )
    )

    self.assertEqual(instance.generate(ast).code, 'x;')

  def test_generate_options(self, backend):
    instance = self._instances[backend]
    ast = instance.parse('/* c */ if (a) { b(); }').ast

    self.assertEqual(
        instance.generate(
            ast,
            babel.GeneratorOptions(comments=False, compact=True),
        ).code,
        'if(a){b();}',
    )

  def test_generate_source_map(self, backend):
    instance = self._instances[backend]
    ast = instance.parse('a;\nb;').ast

    result = instance.generate(ast, babel.GeneratorOptions(source_maps=True))

    self.assertIsInstance(result.map, babel_source_map.SourceMap)
    self.assertEqual(result.map.version, 3)
    self.assertEqual(result.map.sources, ['source.js'])
    self.assertNotEmpty(result.map.mappings)

  def test_generate_error_raises(self, backend):
    instance = self._instances[backend]
    # A node type @babel/generator does not know how to print.
    ast = ast_generated.ProgramBodyElement()

    with self.assertRaisesRegex(babel.BabelGenerateError, 'ProgramBodyElement'):
      instance.generate(ast)

  def test_non_bmp_and_lone_surrogates_round_trip(self, backend):
    instance = self._instances[backend]
    source = 'x = "\U0001F600 \\uD800";'

    ast = instance.parse(source).ast
    literal = ast.program.body[0].expression.right

    self.assertEqual(literal.value, '\U0001F600 \ud800')
    self.assertEqual(instance.generate(ast).code, source)

  def test_ordinary_code_parses_across_all_backends(self, backend):
    instance = self._instances[backend]
    source = r"""#!/usr/bin/env node
// Comment.
class C extends B { #x = 1; static { f(); } m() { return this.#x; } }
const {a, ...rest} = obj ?? {};
label: for (const [k, v] of Object.entries(o)) { continue label; }
async function* g() { yield* await import("m"); }
x ||= `t${y}`;
"""

    result = instance.parse(source)

    self.assertNotEmpty(result.ast.program.body)

  def test_permissive_options(self, backend):
    instance = self._instances[backend]
    for option, source, options in _PERMISSIVE_OPTION_CASES:
      with self.subTest(option=option):
        default_options = babel.ParserOptions(source_type=options.source_type)

        with self.assertRaises(babel.BabelParseError):
          instance.parse(source, default_options)
        result = instance.parse(source, options)

        self.assertLen(result.ast.program.body, 1)

  def test_create_parenthesized_expressions(self, backend):
    instance = self._instances[backend]

    default = instance.parse('(a);').ast.program.body[0].expression
    without = (
        instance.parse(
            '(a);', babel.ParserOptions(create_parenthesized_expressions=False)
        )
        .ast.program.body[0]
        .expression
    )

    self.assertIsInstance(default, ast_generated.ParenthesizedExpression)
    self.assertIsInstance(without, ast_generated.Identifier)
    self.assertTrue((without.extra or {}).get('parenthesized'))

  def test_default_on_plugins_are_accepted(self, backend):
    instance = self._instances[backend]
    plugins = (
        babel.ParserPlugin.PARSER_PLUGIN_BIG_INT,
        babel.ParserPlugin.PARSER_PLUGIN_CLASS_PROPERTIES,
        babel.ParserPlugin.PARSER_PLUGIN_CLASS_PRIVATE_PROPERTIES,
        babel.ParserPlugin.PARSER_PLUGIN_CLASS_PRIVATE_METHODS,
        babel.ParserPlugin.PARSER_PLUGIN_CLASS_STATIC_BLOCK,
        babel.ParserPlugin.PARSER_PLUGIN_DYNAMIC_IMPORT,
        babel.ParserPlugin.PARSER_PLUGIN_EXPORT_NAMESPACE_FROM,
        babel.ParserPlugin.PARSER_PLUGIN_IMPORT_META,
        babel.ParserPlugin.PARSER_PLUGIN_LOGICAL_ASSIGNMENT,
        babel.ParserPlugin.PARSER_PLUGIN_NULLISH_COALESCING_OPERATOR,
        babel.ParserPlugin.PARSER_PLUGIN_NUMERIC_SEPARATOR,
        babel.ParserPlugin.PARSER_PLUGIN_OBJECT_REST_SPREAD,
        babel.ParserPlugin.PARSER_PLUGIN_OPTIONAL_CATCH_BINDING,
        babel.ParserPlugin.PARSER_PLUGIN_OPTIONAL_CHAINING,
        babel.ParserPlugin.PARSER_PLUGIN_PRIVATE_IN,
        babel.ParserPlugin.PARSER_PLUGIN_TOP_LEVEL_AWAIT,
    )

    result = instance.parse(
        'a ??= 1_000n?.b;', babel.ParserOptions(plugins=plugins)
    )

    self.assertLen(result.ast.program.body, 1)

  def test_plugins(self, backend):
    instance = self._instances[backend]
    for plugin, source, source_type in _PLUGIN_CASES:
      with self.subTest(plugin=plugin):
        default_options = babel.ParserOptions(source_type=source_type)
        options = dataclasses.replace(default_options, plugins=(plugin,))

        with self.assertRaises(babel.BabelParseError):
          instance.parse(source, default_options)
        result = instance.parse(source, options)

        self.assertLen(result.ast.program.body, 1)
        # The generator prints the syntax too.
        self.assertNotEmpty(instance.generate(result.ast).code)

  def test_export_namespace_from_round_trips(self, backend):
    instance = self._instances[backend]
    source = 'export * as ns from "m";'

    result = instance.parse(source)

    self.assertEqual(instance.generate(result.ast).code, source)


class BabelInstanceTest(absltest.TestCase):

  def test_module_functions(self):
    for _, backend in _BACKENDS:
      with self.subTest(backend=backend):
        ast = babel.parse('a;', backend=backend).ast

        self.assertEqual(babel.generate(ast, backend=backend).code, 'a;')

  def test_explicit_instance(self):
    _, backend = _BACKENDS[0]
    instance = babel.Babel(backend)
    self.assertIs(instance.backend, backend)

    ast = instance.parse('a;').ast

    self.assertEqual(instance.generate(ast).code, 'a;')

  def test_timeout_values(self):
    # None means no limit (absl::InfiniteDuration); `datetime.timedelta.max`
    # is a long, finite timeout.
    instance = babel.Babel()
    for timeout in (
        None,
        datetime.timedelta.max,
        datetime.timedelta(seconds=30),
    ):
      with self.subTest(timeout=timeout):
        ast = instance.parse('a;', timeout=timeout).ast
        self.assertEqual(instance.generate(ast, timeout=timeout).code, 'a;')


@parameterized.named_parameters(*_BACKENDS)
class BabelThreadTest(parameterized.TestCase):

  def test_module_functions_from_thread_pool(self, backend):
    sources = [f'const a{i} = {i};' for i in range(4)]

    def round_trip(code: str) -> str:
      ast = babel.parse(code, backend=backend).ast
      return babel.generate(ast, backend=backend).code

    with futures.ThreadPoolExecutor(max_workers=4) as executor:
      codes = list(executor.map(round_trip, sources))

    self.assertEqual(codes, sources)

  def test_shared_instance_from_threads(self, backend):
    if backend is babel.Backend.QUICKJS:
      self.skipTest('A QuickJS instance only works on its creating thread.')
    instance = babel.Babel(backend)
    sources = [f'const a{i} = {i};' for i in range(16)]

    def round_trip(code: str) -> str:
      return instance.generate(instance.parse(code).ast).code

    with futures.ThreadPoolExecutor(max_workers=4) as executor:
      codes = list(executor.map(round_trip, sources))

    self.assertEqual(codes, sources)


class BabelExtGilTest(parameterized.TestCase):
  """Checks that the bindings release the GIL during slow calls.

  The tests call the bindings directly: `babel.Babel.parse` also converts the
  AST in Python, which holds the GIL.
  """

  def _count_ticks_during(
      self, work: Callable[[], tuple[float, float]]
  ) -> tuple[float, int]:
    """Runs `work` on another thread while this thread ticks.

    This thread records a tick about every millisecond. If the call that `work`
    measures holds the GIL, no tick falls inside it.

    Args:
      work: Makes the call to check, and returns its (start, end) times.

    Returns:
      The duration of the call, and the number of ticks inside it.
    """
    ticks = []
    with futures.ThreadPoolExecutor(max_workers=1) as executor:
      future = executor.submit(work)
      while not future.done():
        ticks.append(time.monotonic())
        time.sleep(0.001)
      # Raises here, with the traceback, if `work` failed.
      start, end = future.result()
    return end - start, sum(1 for tick in ticks if start < tick < end)

  @parameterized.named_parameters(
      ('quickjs', _babel_ext.QuickJsBabel),
  )
  def test_parse_releases_gil(self, make_instance):
    source = 'a + b;\n' * 20_000
    request = babel_pb2.BabelParseRequest(compute_scopes=False)

    def parse() -> tuple[float, float]:
      # QuickJS needs the instance on the thread that calls it.
      instance = make_instance()
      start = time.monotonic()
      instance.parse(source, request, None)
      return start, time.monotonic()

    duration, ticks = self._count_ticks_during(parse)

    self.assertGreater(duration, 0.05, 'The input is too small to measure.')
    self.assertGreaterEqual(ticks, 5)

  @parameterized.named_parameters(
      ('quickjs', _babel_ext.QuickJsBabel),
  )
  def test_startup_releases_gil(self, make_instance):
    def start_up() -> tuple[float, float]:
      start = time.monotonic()
      make_instance()
      return start, time.monotonic()

    duration, ticks = self._count_ticks_during(start_up)

    self.assertGreater(duration, 0.05, 'Startup is too fast to measure.')
    self.assertGreaterEqual(ticks, 5)


if __name__ == '__main__':
  absltest.main()
