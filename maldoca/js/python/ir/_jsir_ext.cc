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

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/Casting.h"
#include "mlir-c/Bindings/Python/Interop.h"
#include "mlir/Bindings/Python/NanobindAdaptors.h"
#include "mlir/CAPI/IR.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/OperationSupport.h"
#include "mlir/IR/Region.h"
#include "mlir/IR/Value.h"
#include "absl/time/time.h"
#include "maldoca/js/ast/ast.generated.h"
#include "maldoca/js/ast/ast_util.h"
#include "maldoca/js/babel/babel.h"
#include "maldoca/js/babel/babel.pb.h"
#include "maldoca/js/ir/conversion/utils.h"
#include "maldoca/js/ir/ir.h"
#include "maldoca/js/python/ir/jsir_attrs.h"
#include "maldoca/js/quickjs_babel/quickjs_babel.h"
#include "nanobind/nanobind.h"
#include "nanobind/stl/optional.h"
#include "nanobind/stl/string.h"
#include "nanobind/stl/vector.h"

namespace nb = nanobind;

namespace {

// The inherent attribute that `AttrSizedOperandSegments` ops store the sizes of
// their operand groups in.
constexpr std::string_view kOperandSegmentSizes = "operandSegmentSizes";

// Returns the `operandSegmentSizes` of `operation`, or nullptr if it has none.
mlir::DenseI32ArrayAttr GetOperandSegmentSizes(mlir::Operation* operation) {
  std::optional<mlir::Attribute> attr =
      operation->getInherentAttr(kOperandSegmentSizes);
  if (!attr.has_value()) {
    return nullptr;
  }
  return llvm::dyn_cast_or_null<mlir::DenseI32ArrayAttr>(*attr);
}

// Replaces the operands [start, start + length) of `op` with `values`, which
// may change the number of operands. See `set_operands` below.
void SetOperands(MlirOperation op, unsigned start, unsigned length,
                 const std::vector<MlirValue>& values,
                 std::optional<unsigned> segment) {
  mlir::Operation* operation = unwrap(op);
  if (start + length > operation->getNumOperands()) {
    throw nb::index_error("Operand range is out of bounds.");
  }
  llvm::SmallVector<mlir::Value> new_values;
  new_values.reserve(values.size());
  for (MlirValue value : values) {
    new_values.push_back(unwrap(value));
  }

  llvm::SmallVector<mlir::MutableOperandRange::OperandSegment, 1> segments;
  if (segment.has_value()) {
    mlir::DenseI32ArrayAttr sizes = GetOperandSegmentSizes(operation);
    if (sizes == nullptr) {
      throw nb::value_error("The op has no operandSegmentSizes.");
    }
    if (*segment >= sizes.size()) {
      throw nb::index_error("Operand segment is out of bounds.");
    }
    int64_t segment_start = 0;
    for (unsigned i = 0; i < *segment; ++i) {
      segment_start += sizes[i];
    }
    if (segment_start != start || sizes[*segment] != length) {
      throw nb::value_error(
          "The operand range must be exactly the operand segment.");
    }
    segments.push_back(
        {*segment,
         mlir::NamedAttribute(mlir::StringAttr::get(operation->getContext(),
                                                    kOperandSegmentSizes),
                              sizes)});
  } else if (GetOperandSegmentSizes(operation) != nullptr &&
             length != new_values.size()) {
    throw nb::value_error(
        "Changing the number of operands of an op with operandSegmentSizes "
        "requires `segment`.");
  }

  mlir::MutableOperandRange(operation, start, length, segments)
      .assign(new_values);
}

// Runs @babel/generator on `ast_string`.
std::string GenerateJs(const maldoca::BabelAstString& ast_string) {
  maldoca::QuickJsBabel babel;
  auto result_or = babel.Generate(ast_string, maldoca::BabelGenerateOptions(),
                                  absl::InfiniteDuration());
  if (!result_or.ok()) {
    throw nb::value_error(std::string(result_or.status().message()).c_str());
  }
  if (result_or->error.has_value()) {
    throw nb::value_error(result_or->error->message().c_str());
  }
  return std::move(result_or->source_code);
}

// Prints the JavaScript source of a `jsir.file` op. See `print_js` below.
std::string PrintJs(MlirOperation op) {
  auto file_op = llvm::dyn_cast<maldoca::JsirFileOp>(unwrap(op));
  if (!file_op) {
    throw nb::type_error("Expected a jsir.file op.");
  }
  auto ast_or = maldoca::JshirFileToAst(file_op);
  if (!ast_or.ok()) {
    throw nb::value_error(std::string(ast_or.status().message()).c_str());
  }
  return GenerateJs(maldoca::GetAstStringFromFileAst(**ast_or));
}

// Parses JavaScript source into the JSON of its Babel AST. See
// `parse_js_to_ast_json` below.
std::string ParseJsToAstJson(std::string_view source) {
  maldoca::QuickJsBabel babel;
  auto ast_or =
      maldoca::GetFileAstFromSource(babel, source, absl::InfiniteDuration());
  if (!ast_or.ok()) {
    throw nb::value_error(std::string(ast_or.status().message()).c_str());
  }
  const auto& ast = std::get<0>(*ast_or);
  return maldoca::GetAstStringFromFileAst(*ast).value();
}

// Prints the JavaScript source of the JSON of a Babel `File` AST. See
// `generate_js` below.
std::string GenerateJsFromAstJson(std::string ast_json) {
  maldoca::BabelAstString ast_string;
  ast_string.set_value(std::move(ast_json));
  ast_string.set_string_values_base64_encoded(false);
  return GenerateJs(ast_string);
}

}  // namespace

NB_MODULE(_jsir_ext, m) {
  maldoca::PopulateJsirAttrs(m);

  m.def(
      "register_dialects",
      [](MlirContext context) {
        maldoca::LoadNecessaryDialects(*unwrap(context));
      },
      nb::arg("context"),
      "Load JSIR and JSHIR dialects into the MLIR context.");

  // TODO(tzx): Expose the full conversion API to Python.
  m.def(
      "parse_js_to_file_op",
      [](std::string_view source, MlirContext context) -> MlirOperation {
        auto* mlir_context = unwrap(context);
        maldoca::LoadNecessaryDialects(*mlir_context);

        maldoca::QuickJsBabel babel;
        auto ast_or = maldoca::GetFileAstFromSource(babel, source,
                                                    absl::InfiniteDuration());
        if (!ast_or.ok()) {
          throw nb::value_error(std::string(ast_or.status().message()).c_str());
        }

        auto& [ast, scopes] = ast_or.value();
        auto file_op_or = maldoca::AstToJshirFile(*ast, *mlir_context);
        if (!file_op_or.ok()) {
          throw nb::value_error(
              std::string(file_op_or.status().message()).c_str());
        }

        return wrap(file_op_or.value().release().getOperation());
      },
      nb::arg("source"), nb::arg("context"),
      "Parses JavaScript source code into a maldoca::JsirFileOp preserving "
      "location info.");

  m.def("set_operands", &SetOperands, nb::arg("op"), nb::arg("start"),
        nb::arg("length"), nb::arg("values"), nb::arg("segment") = nb::none(),
        "Replaces the operands [start, start + length) of `op` with `values`, "
        "which may change the number of operands. For an op with "
        "`operandSegmentSizes`, `segment` names the operand group that the "
        "range covers, whose size is then updated.");

  m.def(
      "operand_segment_sizes",
      [](MlirOperation op) -> std::optional<std::vector<int32_t>> {
        mlir::DenseI32ArrayAttr sizes = GetOperandSegmentSizes(unwrap(op));
        if (sizes == nullptr) {
          return std::nullopt;
        }
        return std::vector<int32_t>(sizes.asArrayRef().begin(),
                                    sizes.asArrayRef().end());
      },
      nb::arg("op"),
      "Returns the sizes of the operand groups of an "
      "`AttrSizedOperandSegments` op, or None for other ops.");

  m.def("parse_js_to_ast_json", &ParseJsToAstJson, nb::arg("source"),
        "Parses JavaScript source into the JSON of its Babel `File` AST, as "
        "`parse_js_to_file_op` sees it.");

  m.def("generate_js", &GenerateJsFromAstJson, nb::arg("ast_json"),
        "Prints the JavaScript source of the JSON of a Babel `File` AST, by "
        "running @babel/generator.");

  m.def("print_js", &PrintJs, nb::arg("op"),
        "Prints the JavaScript source of a jsir.file op, by converting it to "
        "an AST and running @babel/generator.");

  m.def(
      "clear_region",
      [](MlirOperation op, unsigned index) {
        mlir::Operation* operation = unwrap(op);
        if (index >= operation->getNumRegions()) {
          throw nb::index_error("Region index is out of bounds.");
        }
        mlir::Region& region = operation->getRegion(index);
        region.dropAllReferences();
        region.getBlocks().clear();
      },
      nb::arg("op"), nb::arg("index"),
      "Erases all blocks of region `index` of `op`, e.g. to unset an optional "
      "region. Python references to the erased ops become invalid.");

  m.def(
      "drop_all_references",
      [](MlirOperation op) { unwrap(op)->dropAllReferences(); }, nb::arg("op"),
      "Drops the uses that `op` and the ops nested in it make of other "
      "values, so that they can be erased in any order. The dropped "
      "operands become null: afterwards, `op` must only be erased.");
}
