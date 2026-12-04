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

#ifndef MALDOCA_JS_IR_CONVERSION_UTILS_H_
#define MALDOCA_JS_IR_CONVERSION_UTILS_H_

#include <memory>
#include <optional>

#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"
#include "absl/status/statusor.h"
#include "maldoca/js/ast/ast.generated.h"
#include "maldoca/js/ir/ir.h"

namespace maldoca {

// context must contain the dialects
//  - JsirDialect
//  - JshirDialect
//  - mlir::func::FuncDialect
absl::StatusOr<mlir::OwningOpRef<JsirFileOp>> AstToJshirFile(
    const JsFile &ast, mlir::MLIRContext &context);

// Default maximum nesting depth allowed by `JshirFileToAst`. Prevents stack
// overflow on deeply nested IR trees even with ~1 KiB per-level stack frames.
inline constexpr int kDefaultMaxJshirToAstRecursionDepth = 4096;

// Converts a JSHIR `JsirFileOp` back to a `JsFile` AST. If
// `max_recursion_depth` is set and the IR nesting depth exceeds it, returns an
// `absl::ResourceExhaustedError` during traversal.
absl::StatusOr<std::unique_ptr<JsFile>> JshirFileToAst(
    JsirFileOp hir_file,
    std::optional<int> max_recursion_depth =
        kDefaultMaxJshirToAstRecursionDepth);

void LoadNecessaryDialects(mlir::MLIRContext &context);

}  // namespace maldoca

#endif  // MALDOCA_JS_IR_CONVERSION_UTILS_H_
