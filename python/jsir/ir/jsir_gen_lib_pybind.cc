// Copyright 2026 Google LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     https://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// Python bindings for JsirGenHermetic()
// (//maldoca/js/ir:jsir_gen_lib).

#include <string>
#include <vector>

#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "maldoca/js/driver/driver.pb.h"
#include "maldoca/js/ir/jsir_gen_lib.h"
#include "pybind11/pybind11.h"
#include "pybind11/stl.h"
#include "pybind11_abseil/absl_casters.h"
#include "pybind11_abseil/status_casters.h"
#include "pybind11_protobuf/native_proto_caster.h"

namespace maldoca {
namespace {

namespace py = ::pybind11;

PYBIND11_MODULE(jsir_gen_lib, m) {
  py::google::ImportStatusModule();
  pybind11_protobuf::ImportNativeProtoCasters();

  m.doc() = "Python bindings for JsirGenHermetic().";

  py::enum_<JsirPassKind> pass_kind(m, "JsirPassKind");
  pass_kind
      // Conversion
      .value("SOURCE_TO_AST", JsirPassKind::kSourceToAst)
      .value("AST_TO_JSHIR", JsirPassKind::kAstToJshir)
      .value("JSHIR_TO_AST", JsirPassKind::kJshirToAst)
      .value("AST_TO_SOURCE", JsirPassKind::kAstToSource)
      // Transform
      .value("CONSTANT_PROPAGATION", JsirPassKind::kConstantPropagation)
      .value("DYNAMIC_CONSTANT_PROPAGATION",
             JsirPassKind::kDynamicConstantPropagation)
      .value("MOVE_NAMED_FUNCTIONS", JsirPassKind::kMoveNamedFunctions)
      .value("NORMALIZE_OBJECT_PROPERTIES",
             JsirPassKind::kNormalizeObjectProperties)
      .value("PEEL_PARENTHESES", JsirPassKind::kPeelParentheses)
      .value("SPLIT_SEQUENCE_EXPRESSIONS",
             JsirPassKind::kSplitSequenceExpressions)
      .value("SPLIT_DECLARATION_STATEMENTS",
             JsirPassKind::kSplitDeclarationStatements)
      .value("ERASE_COMMENTS", JsirPassKind::kEraseComments)
      .value("EXTRACT_PRELUDE", JsirPassKind::kExtractPrelude)
      .value("REMOVE_DIRECTIVES", JsirPassKind::kRemoveDirectives)
      .value("DEAD_CODE_ELIMINATION", JsirPassKind::kDeadCodeElimination);

  py::class_<JsirGenOutput>(m, "JsirGenOutput")
      .def_readonly("repr", &JsirGenOutput::repr)
      .def_readonly("analysis_outputs", &JsirGenOutput::analysis_outputs);

  m.def(
      "JsirGenHermetic",
      [](absl::string_view source, const std::vector<JsirPassKind>& passes,
         const JsirAnalysisConfig& analysis_config,
         const std::vector<JsirTransformConfig>& transform_configs)
          -> absl::StatusOr<JsirGenOutput> {
        return JsirGenHermetic(source, passes, analysis_config,
                               transform_configs);
      },
      py::call_guard<py::gil_scoped_release>(), py::arg("source"),
      py::arg("passes"), py::arg("analysis_config"),
      py::arg("transform_configs"),
      "Converts `source` to JSIR, runs `passes` on it, and returns the "
      "result. Runs Babel in this process, without a sandbox.");
}

}  // namespace
}  // namespace maldoca
