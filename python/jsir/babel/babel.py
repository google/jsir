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

"""Babel-style `parse()` / `generate()` for Python.

This is not a reimplementation of Babel. Like the C++ `maldoca::Babel`
interface (//maldoca/js/babel/babel.h), it runs the real
`@babel/parser` and `@babel/generator` inside a JavaScript engine (see
`Backend`), and converts the resulting AST to and from the generated
dataclasses in //python/jsir/ast.

    from jsir.babel import babel

    result = babel.parse('const a = 1 + 2;')
    result.ast.program.body[0]  # ast_generated.VariableDeclaration
    babel.generate(result.ast).code  # 'const a = 1 + 2;'
"""

from __future__ import annotations

from collections.abc import Mapping
import dataclasses
import datetime
import enum
import json
import threading
from typing import Literal

import dacite

from jsir.proto import babel_pb2
from jsir import babel_source_map
from jsir.ast import ast_generated
from jsir.babel import babel_pybind
from jsir.babel import parser_plugins
from jsir._pybind11_abseil import status

SourceType = Literal['script', 'module', 'unambiguous']

_SOURCE_TYPES: Mapping[SourceType, babel_pb2.BabelParseRequest.SourceType] = {
    'script': babel_pb2.BabelParseRequest.SOURCE_TYPE_SCRIPT,
    'module': babel_pb2.BabelParseRequest.SOURCE_TYPE_MODULE,
    'unambiguous': babel_pb2.BabelParseRequest.SOURCE_TYPE_UNAMBIGUOUS,
}

# `datetime.timedelta.max` is mapped to `absl::InfiniteDuration()`.
_NO_TIMEOUT = datetime.timedelta.max


class Backend(enum.Enum):
  """The JavaScript engine that hosts Babel."""

  # `maldoca::QuickJsBabel`: QuickJS in this process. Smaller and slower. An
  # instance only works on the OS thread that created it: QuickJS records that
  # thread's stack at construction, so calls from another thread fail with a
  # false stack overflow (`StatusNotOk`: "Result is not an object.").
  QUICKJS = 'quickjs'


# The backend of `Babel`, `parse()` and `generate()` if none is given.
_DEFAULT_BACKEND = Backend.QUICKJS

# The @babel/parser syntax plugins that `ParserOptions.plugins` allows: the
# proto enum `BabelParseRequest.ParserPlugin`, e.g.
# `ParserPlugin.PARSER_PLUGIN_EXPORT_DEFAULT_FROM`. These plugins produce only
# node types and child fields that `ast_generated` models. Plugins that add
# other syntax (e.g. `jsx`, `typescript`, `flow`, `decorators`, `estree`) are
# deliberately absent. `parser_plugins` maps them to their @babel/parser names.
ParserPlugin = parser_plugins.ParserPlugin


class BabelParseError(SyntaxError):
  """Babel rejected the source code. Mirrors the SyntaxError Babel throws.

  The message is Babel's own, which ends with the position, e.g.
  "Unexpected token (1:8)". The C++ backends report only the message, so the
  position is not available separately.

  Attributes:
    name: The JavaScript error class, e.g. "SyntaxError".
  """

  def __init__(self, message: str, *, name: str = 'SyntaxError'):
    """Initializes the instance.

    Args:
      message: Babel's error message.
      name: The JavaScript error class.
    """
    super().__init__(message)
    self.name = name


class BabelGenerateError(RuntimeError):
  """Babel failed to print the AST, e.g. because the AST is malformed.

  Attributes:
    name: The JavaScript error class, e.g. "TypeError".
  """

  def __init__(self, message: str, *, name: str = 'Error'):
    """Initializes the instance.

    Args:
      message: Babel's error message.
      name: The JavaScript error class.
    """
    super().__init__(message)
    self.name = name


@dataclasses.dataclass(frozen=True)
class ParseResult:
  """The result of `parse()`. Mirrors `maldoca::BabelParseResult`.

  Attributes:
    ast: The Babel `File` node. With `error_recovery=True`, errors Babel
      recovered from are recorded on `ast.errors`, exactly as @babel/parser
      does.
    errors: Errors reported by the C++ backend alongside a usable AST. Fatal
      errors are raised as `BabelParseError` instead.
    scopes: Scope and binding tables, keyed by the `scopeUid` /
      `referencedSymbol.bindingUid` / `definedSymbols[].bindingUid` fields on
      the AST. Empty unless `compute_scopes=True` and there are no errors. Scope
      UIDs come from a counter in @babel/traverse that lives as long as the
      `Babel` instance, so they are unique per instance but do not restart at 0
      for each parse.
  """

  ast: ast_generated.File
  errors: list[babel_pb2.BabelError]
  scopes: babel_pb2.BabelScopes


@dataclasses.dataclass(frozen=True)
class GenerateResult:
  """The result of `generate()`. Mirrors @babel/generator's `{code, map}`.

  Attributes:
    code: The generated JavaScript source.
    map: The source map (format version 3), if `source_maps=True`.
  """

  code: str
  map: babel_source_map.SourceMap | None = None


@dataclasses.dataclass(frozen=True, kw_only=True)
class ParserOptions:
  """Options for `parse()`. Mirrors @babel/parser's `ParserOptions`.

  Only the options the C++ `BabelParseRequest` supports are exposed, and only
  those that keep the AST within what `ast_generated` models.

  Attributes:
    source_type: Babel's `sourceType`. 'unambiguous' guesses from the presence
      of `import` / `export`.
    strict_mode: Babel's `strictMode`. None lets `source_type` decide.
    error_recovery: Babel's `errorRecovery`. If True, errors Babel recovers from
      are recorded on `ParseResult.ast.errors` instead of raised.
    compute_scopes: maldoca extension. Whether to run @babel/traverse to
      populate `scope_uid`, `referenced_symbol`, `defined_symbols` and
      `ParseResult.scopes`.
    replace_invalid_surrogate_pairs: maldoca extension. Whether to replace lone
      surrogates in string values with U+FFFD.
    create_parenthesized_expressions: Babel's `createParenthesizedExpressions`.
      If True, parentheses become `ParenthesizedExpression` nodes; if False,
      Babel sets `extra['parenthesized']` on the inner expression.
    allow_return_outside_function: Babel's `allowReturnOutsideFunction`.
    allow_await_outside_function: Babel's `allowAwaitOutsideFunction`.
    allow_import_export_everywhere: Babel's `allowImportExportEverywhere`.
    allow_super_outside_method: Babel's `allowSuperOutsideMethod`.
    allow_undeclared_exports: Babel's `allowUndeclaredExports`.
    plugins: Babel's `plugins`, limited to the allowlist in `ParserPlugin`.
  """

  source_type: SourceType = 'unambiguous'
  strict_mode: bool | None = None
  error_recovery: bool = False
  compute_scopes: bool = True
  replace_invalid_surrogate_pairs: bool = False
  create_parenthesized_expressions: bool = True
  allow_return_outside_function: bool = False
  allow_await_outside_function: bool = False
  allow_import_export_everywhere: bool = False
  allow_super_outside_method: bool = False
  allow_undeclared_exports: bool = False
  plugins: tuple[ParserPlugin, ...] = ()


@dataclasses.dataclass(frozen=True, kw_only=True)
class GeneratorOptions:
  """Options for `generate()`. Mirrors @babel/generator's `GeneratorOptions`.

  Only the options the C++ `BabelGenerateOptions` supports are exposed.

  Attributes:
    comments: Babel's `comments`: whether to print comments.
    compact: Babel's `compact`: whether to omit superfluous whitespace.
    source_maps: Babel's `sourceMaps`: whether to also produce a source map. The
      original source is named 'source.js' in the map.
  """

  comments: bool = True
  compact: bool = False
  source_maps: bool = False


def _timeout(timeout: datetime.timedelta | None) -> datetime.timedelta:
  return _NO_TIMEOUT if timeout is None else timeout


class Babel:
  """A Babel instance hosted in a JavaScript engine.

  Creating one boots a JavaScript engine (or starts a process) and evaluates
  the Babel bundle, which takes about a second. The module-level `parse()` /
  `generate()` create a new instance for each call; to process many inputs,
  create one `Babel` and reuse it.

  Threads: the JavaScript engine runs without the GIL, so calls on different
  instances run in parallel. An instance can be shared by threads, but it runs
  one call at a time (it holds a lock during each call). A `Backend.QUICKJS`
  instance only works on the thread that created it.
  """

  def __init__(self, backend: Backend = _DEFAULT_BACKEND):
    """Starts Babel on `backend`.

    Args:
      backend: The JavaScript engine to run Babel in.

    Raises:
      ValueError: An unknown backend.
    """
    self._backend = backend
    # `_impl` releases the GIL, so serialize the calls on this instance.
    self._lock = threading.Lock()
    if backend is Backend.QUICKJS:
      self._impl = babel_pybind.QuickJsBabel()
    else:
      raise ValueError(f'Unknown backend: {backend!r}')

  @property
  def backend(self) -> Backend:
    """The JavaScript engine that hosts this instance."""
    return self._backend

  def parse(
      self,
      code: str,
      options: ParserOptions | None = None,
      *,
      timeout: datetime.timedelta | None = None,
  ) -> ParseResult:
    """Parses JavaScript with @babel/parser.

    Args:
      code: The JavaScript source.
      options: Parser options. None means the defaults.
      timeout: Timeout. None means no limit. Some backends ignore it, so a call
        on them is not bounded in time.

    Returns:
      The AST, any errors reported alongside it, and the scope tables.

    Raises:
      BabelParseError: Babel could not parse `code`.
      ValueError: `options` asks for a feature this backend lacks, or the parsed
        AST contains unmodeled syntax.
      status.StatusNotOk: The JavaScript engine itself failed.
    """
    options = options or ParserOptions()
    request = babel_pb2.BabelParseRequest(
        source_type=_SOURCE_TYPES[options.source_type],
        error_recovery=options.error_recovery,
        compute_scopes=options.compute_scopes,
        replace_invalid_surrogate_pairs=options.replace_invalid_surrogate_pairs,
        # String values are only base64-encoded to work around nlohmann::json
        # rejecting lone surrogates; Python's json module handles them.
        base64_encode_string_values=False,
        create_parenthesized_expressions=(
            options.create_parenthesized_expressions
        ),
        allow_return_outside_function=options.allow_return_outside_function,
        allow_await_outside_function=options.allow_await_outside_function,
        allow_import_export_everywhere=options.allow_import_export_everywhere,
        allow_super_outside_method=options.allow_super_outside_method,
        allow_undeclared_exports=options.allow_undeclared_exports,
        plugins=options.plugins,
    )
    if options.strict_mode is not None:
      request.strict_mode = (
          babel_pb2.BabelParseRequest.STRICT_MODE_YES
          if options.strict_mode
          else babel_pb2.BabelParseRequest.STRICT_MODE_NO
      )

    try:
      with self._lock:
        result = self._impl.parse(code, request, _timeout(timeout))
    except status.StatusNotOk as e:
      # The C++ backends turn a fatal Babel error into INVALID_ARGUMENT whose
      # message is Babel's own error message.
      if e.status.code() == status.StatusCode.INVALID_ARGUMENT:
        raise BabelParseError(e.message) from e
      raise

    errors = list(result.errors.errors)
    if not result.ast_string.value:
      # Defensive: the C++ backends report fatal errors as a status (above).
      raise BabelParseError(
          errors[0].message if errors else 'Babel returned no AST.'
      )

    ast = ast_generated.Node.from_json(json.loads(result.ast_string.value))
    if not isinstance(ast, ast_generated.File):
      raise TypeError(f'Expected a File node, got {type(ast).__name__}.')
    return ParseResult(
        ast=ast,
        errors=errors,
        scopes=result.ast_string.scopes,
    )

  def generate(
      self,
      ast: ast_generated.Node,
      options: GeneratorOptions | None = None,
      *,
      timeout: datetime.timedelta | None = None,
  ) -> GenerateResult:
    """Prints an AST back to JavaScript with @babel/generator.

    Args:
      ast: A node from `ast_generated`, typically `ParseResult.ast`.
      options: Generator options. None means the defaults.
      timeout: Timeout. None means no limit. Some backends ignore it, so a call
        on them is not bounded in time.

    Returns:
      The generated code and, if requested, the source map.

    Raises:
      BabelGenerateError: Babel could not print `ast`.
      status.StatusNotOk: The JavaScript engine itself failed.
    """
    options = options or GeneratorOptions()
    ast_string = babel_pb2.BabelAstString(
        # ASCII-only output keeps lone surrogates as `\uXXXX` escapes, which
        # survive the trip through UTF-8 into the JavaScript engine.
        value=json.dumps(ast.to_json(), ensure_ascii=True),
        string_values_base64_encoded=False,
    )
    request = babel_pb2.BabelGenerateOptions(
        include_comments=options.comments,
        compact=options.compact,
        source_maps=options.source_maps,
    )

    with self._lock:
      result = self._impl.generate(ast_string, request, _timeout(timeout))
    if result.error is not None:
      raise BabelGenerateError(
          result.error.message, name=result.error.name or 'Error'
      )

    source_map = None
    if result.source_map is not None:
      # dacite ignores the fields `SourceMap` does not model, e.g. `file` /
      # `sourceRoot` / `sourcesContent`, which @babel/generator may also emit.
      source_map = dacite.from_dict(
          data_class=babel_source_map.SourceMap,
          data=json.loads(result.source_map),
      )
    return GenerateResult(code=result.source_code, map=source_map)


def parse(
    code: str,
    options: ParserOptions | None = None,
    *,
    backend: Backend = _DEFAULT_BACKEND,
    timeout: datetime.timedelta | None = None,
) -> ParseResult:
  """Parses JavaScript in a new `Babel`. See `Babel.parse`."""
  return Babel(backend).parse(code, options, timeout=timeout)


def generate(
    ast: ast_generated.Node,
    options: GeneratorOptions | None = None,
    *,
    backend: Backend = _DEFAULT_BACKEND,
    timeout: datetime.timedelta | None = None,
) -> GenerateResult:
  """Prints an AST to JavaScript in a new `Babel`. See `Babel.generate`."""
  return Babel(backend).generate(ast, options, timeout=timeout)
