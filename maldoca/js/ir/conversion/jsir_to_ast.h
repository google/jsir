// Copyright 2024 Google LLC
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

#ifndef MALDOCA_JS_IR_CONVERSION_JSIR_TO_AST_H_
#define MALDOCA_JS_IR_CONVERSION_JSIR_TO_AST_H_

#include <cstddef>
#include <memory>
#include <optional>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include "llvm/Support/Casting.h"
#include "mlir/IR/AsmState.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/Region.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/ValueRange.h"
#include "absl/base/attributes.h"
#include "absl/log/absl_check.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/memory/memory.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/types/optional.h"
#include "maldoca/astgen/ir_to_ast_util.h"
#include "maldoca/js/ast/ast.generated.h"
#include "maldoca/js/ir/ir.h"
#include "maldoca/js/ir/trivia.h"

namespace maldoca {

class JsirToAst : public IrToAst {
 public:
  using IrToAst::IrToAst;

// Example:
//
// absl::StatusOr<std::unique_ptr<JsFile>> VisitFile(JsirFileOp op,
//                                                   size_t current_depth = 0)
//                                                   const;
//
// Leaf visitors are marked ABSL_ATTRIBUTE_NOINLINE so ThinLTO does not inline
// multiple visitors (and their stack temporaries) into dispatchers like
// `VisitExpression`, which would multiply per-level stack usage on deeply
// nested IR trees.
#define DECLARE_CIR_OP_VISIT_FUNCTION(TYPE)                         \
  ABSL_ATTRIBUTE_NOINLINE absl::StatusOr<std::unique_ptr<Js##TYPE>> \
  Visit##TYPE(Jsir##TYPE##Op op, size_t current_depth = 0) const;

// Example:
//
// absl::StatusOr<std::unique_ptr<JsBlockStatement>>
// VisitBlockStatement(JshirBlockStatementOp op,
//                     size_t current_depth = 0) const;
#define DECLARE_HIR_OP_VISIT_FUNCTION(TYPE)                         \
  ABSL_ATTRIBUTE_NOINLINE absl::StatusOr<std::unique_ptr<Js##TYPE>> \
  Visit##TYPE(Jshir##TYPE##Op op, size_t current_depth = 0) const;

// Example:
//
// absl::StatusOr<std::unique_ptr<JsIdentifier>>
// VisitIdentifierRef(JsirIdentifierRefOp op, size_t current_depth = 0) const;
#define DECLARE_REF_OP_VISIT_FUNCTION(TYPE)                         \
  ABSL_ATTRIBUTE_NOINLINE absl::StatusOr<std::unique_ptr<Js##TYPE>> \
  Visit##TYPE##Ref(Jsir##TYPE##RefOp op, size_t current_depth = 0) const;

// Example:
//
// absl::StatusOr<std::unique_ptr<JsIdentifier>>
// VisitIdentifierAttr(JsirIdentifierAttr attr) const;
#define DECLARE_ATTRIB_VISIT_FUNCTION(TYPE)                         \
  ABSL_ATTRIBUTE_NOINLINE absl::StatusOr<std::unique_ptr<Js##TYPE>> \
  Visit##TYPE##Attr(Jsir##TYPE##Attr attr) const;

  FOR_EACH_JSIR_CLASS(DECLARE_CIR_OP_VISIT_FUNCTION,
                      DECLARE_HIR_OP_VISIT_FUNCTION,
                      DECLARE_REF_OP_VISIT_FUNCTION,
                      DECLARE_ATTRIB_VISIT_FUNCTION)

#undef DECLARE_CIR_OP_VISIT_FUNCTION
#undef DECLARE_REF_OP_VISIT_FUNCTION
#undef DECLARE_HIR_OP_VISIT_FUNCTION
#undef DECLARE_ATTRIB_VISIT_FUNCTION

  absl::StatusOr<std::unique_ptr<JsProgramBodyElement>> VisitProgramBodyElement(
      JsirProgramBodyElementOpInterface op, size_t current_depth = 0) const;

  absl::StatusOr<std::unique_ptr<JsStatement>> VisitStatement(
      JsirStatementOpInterface op, size_t current_depth = 0) const;

  absl::StatusOr<std::unique_ptr<JsModuleDeclaration>> VisitModuleDeclaration(
      JsirModuleDeclarationOpInterface op, size_t current_depth = 0) const;

  absl::StatusOr<std::unique_ptr<JsExpression>> VisitExpression(
      JsirExpressionOpInterface op, size_t current_depth = 0) const;

  absl::StatusOr<std::unique_ptr<JsPattern>> VisitPatternRef(
      JsirPatternRefOpInterface op, size_t current_depth = 0) const;

  absl::StatusOr<std::unique_ptr<JsLVal>> VisitLValRef(
      JsirLValRefOpInterface op, size_t current_depth = 0) const;

  absl::StatusOr<std::unique_ptr<JsLiteral>> VisitLiteral(
      JsirLiteralOpInterface op, size_t current_depth = 0) const;

  absl::StatusOr<std::unique_ptr<JsDeclaration>> VisitDeclaration(
      JsirDeclarationOpInterface op, size_t current_depth = 0) const;

  absl::StatusOr<std::unique_ptr<JsComment>> VisitCommentAttr(
      JsirCommentAttrInterface attr) const;

 private:
  // Marked ABSL_ATTRIBUTE_NOINLINE so `JsTrivia` (which holds several
  // `std::optional` vectors and `nlohmann::json`) is not kept on the stack
  // frames of recursive `Visit*` callers.
  template <typename NodeT, typename IrT,
            typename = std::enable_if_t<std::is_base_of_v<JsNode, NodeT>>,
            typename... Args>
  ABSL_ATTRIBUTE_NOINLINE static std::unique_ptr<NodeT> Create(IrT op,
                                                               Args&&... args) {
    ABSL_CHECK(op != nullptr) << "Op cannot be null.";
    JsTrivia trivia = GetJsTrivia(op);
    return CreateJsNodeWithTrivia<NodeT>(std::move(trivia),
                                         std::forward<Args>(args)...);
  }

  template <typename NodeT, typename IrT,
            typename = std::enable_if_t<!std::is_base_of_v<JsNode, NodeT>>,
            typename = void,  // deduplication
            typename... Args>
  ABSL_ATTRIBUTE_NOINLINE static std::unique_ptr<NodeT> Create(IrT op,
                                                               Args&&... args) {
    ABSL_CHECK(op != nullptr) << "Op cannot be null.";
    return absl::make_unique<NodeT>(std::forward<Args>(args)...);
  }

  absl::StatusOr<std::vector<std::unique_ptr<JsStatement>>>
  VisitStatementRegion(mlir::Region& region, size_t current_depth = 0) const {
    if (!region.hasOneBlock()) {
      return absl::InvalidArgumentError(
          "Region should have exactly one block.");
    }

    mlir::Block& block = region.getBlocks().front();
    std::vector<std::unique_ptr<JsStatement>> statements;
    for (mlir::Operation& op : block) {
      if (!llvm::isa<JsirStatementOpInterface>(op)) {
        continue;
      }
      auto statement_op = llvm::cast<JsirStatementOpInterface>(op);
      ABSL_ASSIGN_OR_RETURN(auto statement,
                            VisitStatement(statement_op, current_depth + 1));
      statements.push_back(std::move(statement));
    }

    return statements;
  }

  absl::StatusOr<std::variant<std::unique_ptr<JsIdentifier>,
                              std::unique_ptr<JsStringLiteral>>>
  GetIdentifierOrStringLiteral(mlir::Attribute attr) const;

  template <typename NodeType, typename OpType>
  using VisitFunc = absl::StatusOr<std::unique_ptr<NodeType>> (*)(OpType);

  template <typename NodeT, typename OpT>
  static absl::StatusOr<std::unique_ptr<NodeT>> VisitExprRegion(
      mlir::Region& region, VisitFunc<NodeT, OpT> visit) {
    ABSL_ASSIGN_OR_RETURN(mlir::Value mlir_value, GetExprRegionValue(region));
    auto mlir_op = llvm::dyn_cast<OpT>(mlir_value.getDefiningOp());
    if (mlir_op == nullptr) {
      return absl::InvalidArgumentError(
          absl::StrCat("Must be ", __PRETTY_FUNCTION__));
    }
    return visit(mlir_op);
  }

  static absl::StatusOr<mlir::Value> GetExprRegionValue(mlir::Region& region) {
    if (!region.hasOneBlock()) {
      return absl::InvalidArgumentError(
          "Region should have exactly one block.");
    }
    mlir::Block& block = region.front();
    if (block.empty()) {
      return absl::InvalidArgumentError("Block cannot be empty.");
    }
    auto expr_region_end = llvm::dyn_cast<JsirExprRegionEndOp>(block.back());
    if (expr_region_end == nullptr) {
      return absl::InvalidArgumentError(
          "Block should end with JsirExprRegionEndOp.");
    }
    return expr_region_end.getArgument();
  }

  static absl::StatusOr<mlir::ValueRange> GetExprsRegionValues(
      mlir::Region& region) {
    if (!region.hasOneBlock()) {
      return absl::InvalidArgumentError(
          "Region should have exactly one block.");
    }
    mlir::Block& block = region.front();
    if (block.empty()) {
      return absl::InvalidArgumentError("Block cannot be empty.");
    }
    auto exprs_region_end = llvm::dyn_cast<JsirExprsRegionEndOp>(block.back());
    if (exprs_region_end == nullptr) {
      return absl::InvalidArgumentError(
          "Block should end with JsirExprsRegionEndOp.");
    }
    return exprs_region_end.getArguments();
  }

  static absl::StatusOr<mlir::Operation*> GetStmtRegionOperation(
      mlir::Region& region) {
    if (!region.hasOneBlock()) {
      return absl::InvalidArgumentError(
          "Region should have exactly one block.");
    }
    mlir::Block& block = region.front();
    if (block.empty()) {
      return absl::InvalidArgumentError("Block cannot be empty.");
    }
    return &block.back();
  }

  template <typename NodeT, typename OpT>
  static absl::StatusOr<std::unique_ptr<NodeT>> VisitStmtRegion(
      mlir::Region& region, VisitFunc<NodeT, OpT> visit) {
    ABSL_ASSIGN_OR_RETURN(mlir::Operation * mlir_operation,
                          GetStmtRegionOperation(region));
    auto mlir_op = llvm::dyn_cast<OpT>(mlir_operation);
    if (mlir_op == nullptr) {
      return absl::InvalidArgumentError(
          absl::StrCat("Must be ", __PRETTY_FUNCTION__));
    }
    return visit(mlir_op);
  }

  static absl::StatusOr<mlir::Block*> GetStmtsRegionBlock(
      mlir::Region& region) {
    if (!region.hasOneBlock()) {
      return absl::InvalidArgumentError(
          "Region should have exactly one block.");
    }
    mlir::Block& block = region.front();
    return &block;
  }
};

}  // namespace maldoca

#endif  // MALDOCA_JS_IR_CONVERSION_JSIR_TO_AST_H_
