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
// (//maldoca/js/ir:jsir_gen_lib). Protos and `absl::Status` use the
// casters in nanobind_proto_caster.h and nanobind_status_caster.h.

#include "maldoca/js/ir/jsir_gen_lib.h"

#include "maldoca/base/nanobind_proto_caster.h"
#include "maldoca/base/nanobind_status_caster.h"
#include "maldoca/js/driver/driver.pb.h"
#include "nanobind/nanobind.h"
#include "nanobind/stl/string.h"
#include "nanobind/stl/string_view.h"
#include "nanobind/stl/vector.h"

namespace maldoca {
namespace {

namespace nb = ::nanobind;

NB_MODULE(jsir_gen_lib, m) {
  m.doc() = "Python bindings for JsirGenHermetic().";

  nb::enum_<JsirPassKind> pass_kind(m, "JsirPassKind");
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

  nb::class_<JsirGenOutput>(m, "JsirGenOutput")
      .def_ro("repr", &JsirGenOutput::repr)
      .def_ro("analysis_outputs", &JsirGenOutput::analysis_outputs);

  // nanobind converts the arguments before it releases the GIL and converts the
  // result after it takes the GIL again.
  m.def("JsirGenHermetic", &JsirGenHermetic,
        nb::call_guard<nb::gil_scoped_release>(), nb::arg("source"),
        nb::arg("passes"), nb::arg("analysis_config"),
        nb::arg("transform_configs"),
        "Converts `source` to JSIR, runs `passes` on it, and returns the "
        "result. Runs Babel in this process, without a sandbox.");
}

}  // namespace
}  // namespace maldoca
