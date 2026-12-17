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

from absl.testing import absltest
from absl.testing import parameterized

from maldoca.js.python.babel import parser_plugins

ParserPlugin = parser_plugins.ParserPlugin


class ParserPluginsTest(parameterized.TestCase):

  @parameterized.parameters(
      (ParserPlugin.PARSER_PLUGIN_BIG_INT, 'bigInt'),
      (ParserPlugin.PARSER_PLUGIN_IMPORT_META, 'importMeta'),
      (
          ParserPlugin.PARSER_PLUGIN_NULLISH_COALESCING_OPERATOR,
          'nullishCoalescingOperator',
      ),
      (ParserPlugin.PARSER_PLUGIN_EXPORT_DEFAULT_FROM, 'exportDefaultFrom'),
  )
  def test_plugin_name(self, plugin, expected_name):
    self.assertEqual(parser_plugins.plugin_name(plugin), expected_name)
    self.assertEqual(parser_plugins.PLUGINS_BY_NAME[expected_name], plugin)

  def test_plugins_by_name_has_every_plugin(self):
    self.assertCountEqual(
        parser_plugins.PLUGINS_BY_NAME.values(),
        [
            plugin
            for plugin in ParserPlugin.values()
            if plugin != ParserPlugin.PARSER_PLUGIN_UNSPECIFIED
        ],
    )

  def test_unspecified_has_no_name(self):
    with self.assertRaises(ValueError):
      parser_plugins.plugin_name(ParserPlugin.PARSER_PLUGIN_UNSPECIFIED)


if __name__ == '__main__':
  absltest.main()
