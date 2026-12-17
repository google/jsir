# Copyright 2024 Google LLC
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

"""A demonstrative test for the jsir_gen python API."""

from absl.testing import absltest

from maldoca.js.driver import driver_pb2
from maldoca.js.python.ir import jsir_gen_lib


class JsirGenTest(absltest.TestCase):

  def test_run_jsir(self):
    source = """
      a = 1;
      b = a + 2;
      console.log(b);
    """

    pass_kinds = [
        jsir_gen_lib.JsirPassKind.SOURCE_TO_AST,
        jsir_gen_lib.JsirPassKind.AST_TO_JSHIR,
        jsir_gen_lib.JsirPassKind.CONSTANT_PROPAGATION,
        jsir_gen_lib.JsirPassKind.JSHIR_TO_AST,
        jsir_gen_lib.JsirPassKind.AST_TO_SOURCE,
    ]
    analysis_config = driver_pb2.JsirAnalysisConfig()
    transform_configs = [driver_pb2.JsirTransformConfig()]
    output = jsir_gen_lib.JsirGenHermetic(
        source, pass_kinds, analysis_config, transform_configs
    )

    expected_output = """
      a = 1;
      b = 3;
      console.log(3);
    """

    self.assertEqual(
        output.repr,
        "\n".join(
            [line.strip() for line in expected_output.strip().splitlines()]
        ),
    )


if __name__ == "__main__":
  absltest.main()
