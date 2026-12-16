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

"""Smoke test for an installed JSIR wheel. build_wheel.sh runs it.

Uses only the standard library and the wheel, so that it shows that the wheel
and its declared dependencies are enough.
"""

from jsir.babel import babel
from jsir.ir import conversion
from jsir.ir import jsir
from jsir.mlir import ir

_SOURCE = 'const x = 1 + 2; console.log(x);'


def main() -> None:
  parse_result = babel.parse(_SOURCE)
  if type(parse_result.ast).__name__ != 'File':
    raise AssertionError(f'Unexpected AST: {parse_result.ast!r}')

  file_op = conversion.parse_js_to_file_op(_SOURCE)
  if not isinstance(file_op, jsir.JsirFileOp):
    raise AssertionError(f'Unexpected op: {file_op!r}')
  if 'jsir.binary_expression' not in str(file_op):
    raise AssertionError(f'Unexpected JSIR:\n{file_op}')

  if not isinstance(file_op.operation.context, ir.Context):
    raise AssertionError('Unexpected MLIR context.')

  print('The JSIR wheel works.')


if __name__ == '__main__':
  main()
