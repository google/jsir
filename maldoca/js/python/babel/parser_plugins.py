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

"""The @babel/parser plugin names of `BabelParseRequest.ParserPlugin`.

`BabelParseRequest.ParserPlugin` (`babel.proto`) is the allowlist of the
@babel/parser syntax plugins whose output the maldoca AST models. Each value
name is the plugin name in SCREAMING_SNAKE_CASE with a `PARSER_PLUGIN_` prefix,
so this module derives the plugin names from the enum instead of listing them
again:

    plugin_name(ParserPlugin.PARSER_PLUGIN_BIG_INT)  # 'bigInt'
    PLUGINS_BY_NAME['bigInt']  # ParserPlugin.PARSER_PLUGIN_BIG_INT

This module depends only on the proto, so that test utilities can use it
without the JavaScript engines of `babel.py`.
"""

from collections.abc import Mapping
import types

from maldoca.js.babel import babel_pb2

ParserPlugin = babel_pb2.BabelParseRequest.ParserPlugin

_ENUM_VALUE_PREFIX = 'PARSER_PLUGIN_'


def plugin_name(plugin: ParserPlugin) -> str:
  """Returns the @babel/parser name of `plugin` (e.g. 'bigInt').

  Args:
    plugin: A `BabelParseRequest.ParserPlugin` value.

  Returns:
    The camelCase plugin name, derived from the enum value name
    (`PARSER_PLUGIN_BIG_INT` -> `bigInt`).

  Raises:
    ValueError: `plugin` is `PARSER_PLUGIN_UNSPECIFIED` or not an enum value.
  """
  if plugin == ParserPlugin.PARSER_PLUGIN_UNSPECIFIED:
    raise ValueError('PARSER_PLUGIN_UNSPECIFIED has no plugin name.')
  first_word, *other_words = (
      ParserPlugin.Name(plugin).removeprefix(_ENUM_VALUE_PREFIX).lower()
  ).split('_')
  return first_word + ''.join(word.capitalize() for word in other_words)


# Maps each @babel/parser plugin name to its `BabelParseRequest.ParserPlugin`
# value.
PLUGINS_BY_NAME: Mapping[str, ParserPlugin] = types.MappingProxyType({
    plugin_name(plugin): plugin
    for plugin in ParserPlugin.values()
    if plugin != ParserPlugin.PARSER_PLUGIN_UNSPECIFIED
})
