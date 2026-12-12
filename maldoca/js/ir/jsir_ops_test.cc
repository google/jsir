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

#include <memory>
#include <optional>

#include "mlir/IR/Attributes.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/Support/LLVM.h"
#include "gtest/gtest.h"
#include "absl/strings/string_view.h"
#include "maldoca/js/ir/ir.h"
#include "maldoca/js/quickjs/quickjs.h"
#include "quickjs/quickjs.h"

namespace maldoca {
namespace {

class QuickJsValueToMlirAttributeTest : public ::testing::Test {
 protected:
  QuickJsValueToMlirAttributeTest()
      : qjs_runtime_(JS_NewRuntime()),
        qjs_context_(JS_NewContext(qjs_runtime_.get())) {
    mlir_context_.loadDialect<JsirDialect>();
  }

  // Evaluates `source` (a null-terminated JavaScript expression).
  QjsValue Eval(absl::string_view source) {
    return QjsValue{qjs_context_.get(),
                    JS_Eval(qjs_context_.get(), source.data(), source.size(),
                            "<test>", JS_EVAL_TYPE_GLOBAL)};
  }

  std::unique_ptr<JSRuntime, QjsRuntimeDeleter> qjs_runtime_;
  std::unique_ptr<JSContext, QjsContextDeleter> qjs_context_;
  mlir::MLIRContext mlir_context_;
};

TEST_F(QuickJsValueToMlirAttributeTest, ConvertsString) {
  QjsValue value = Eval("'ab' + 'cd'");

  std::optional<mlir::Attribute> attr = QuickJsValueToMlirAttribute(
      qjs_context_.get(), &mlir_context_, value.get());

  ASSERT_TRUE(attr.has_value());
  auto string_attr = mlir::dyn_cast<mlir::StringAttr>(*attr);
  ASSERT_TRUE(string_attr);
  EXPECT_EQ(string_attr.getValue(), "abcd");
}

// Regression test for b/583872751. When the QuickJS memory limit is reached,
// the conversion must fail. Before the fix, the value was folded to "".
//
// The test uses a BigInt, because the string branch leaks the string when the
// conversion runs out of memory: QuickJS 2025-09-13 does not free its
// reference in JS_ToCStringLen2() on failure. Upstream QuickJS fixed this
// later. Both branches use the same `nullptr` check.
TEST_F(QuickJsValueToMlirAttributeTest, ReturnsNulloptWhenOutOfMemory) {
  // The decimal form of this BigInt has about 60,000 digits.
  QjsValue value = Eval("1n << 200000n");
  ASSERT_TRUE(JS_IsBigInt(qjs_context_.get(), value.get()));

  // Allow only 8 KiB more than the current usage.
  JSMemoryUsage usage;
  JS_ComputeMemoryUsage(qjs_runtime_.get(), &usage);
  JS_SetMemoryLimit(qjs_runtime_.get(), usage.malloc_size + 8 * 1024);

  std::optional<mlir::Attribute> attr = QuickJsValueToMlirAttribute(
      qjs_context_.get(), &mlir_context_, value.get());

  EXPECT_EQ(attr, std::nullopt);
  // The conversion clears the out-of-memory exception.
  EXPECT_FALSE(JS_HasException(qjs_context_.get()));
}

}  // namespace
}  // namespace maldoca
