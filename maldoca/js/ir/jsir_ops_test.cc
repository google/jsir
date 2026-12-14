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

// Tests for the QuickJS-based constant folding helpers in jsir_ops.cc, in
// particular their behavior when the QuickJS memory limit is reached.

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>

#include "mlir/IR/Attributes.h"
#include "mlir/IR/Builders.h"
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

// Sets the memory limit of `runtime` to its current usage plus `headroom`
// bytes.
void SetMemoryLimitAboveCurrentUsage(JSRuntime *runtime, size_t headroom) {
  JSMemoryUsage usage;
  JS_ComputeMemoryUsage(runtime, &usage);
  JS_SetMemoryLimit(runtime, usage.malloc_size + headroom);
}

// Tests that use their own QuickJS runtime, so that lowering its memory limit
// does not affect the runtime owned by `JsirDialect`.
class QuickJsConversionTest : public ::testing::Test {
 protected:
  QuickJsConversionTest()
      : qjs_runtime_(JS_NewRuntime()),
        qjs_context_(JS_NewContext(qjs_runtime_.get())),
        builder_(&mlir_context_) {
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
  mlir::Builder builder_;
};

TEST_F(QuickJsConversionTest, QuickJsValueToMlirAttributeConvertsString) {
  QjsValue value = Eval("'ab' + 'cd'");

  std::optional<mlir::Attribute> attr = QuickJsValueToMlirAttribute(
      qjs_context_.get(), &mlir_context_, value.get());

  ASSERT_TRUE(attr.has_value());
  auto string_attr = mlir::dyn_cast<mlir::StringAttr>(*attr);
  ASSERT_TRUE(string_attr);
  EXPECT_EQ(string_attr.getValue(), "abcd");
}

// When the QuickJS memory limit is reached, the conversion must fail instead of
// folding the value to "" (or to an empty BigInt literal).
//
// The test uses a BigInt, because the string branch leaks the string when the
// conversion runs out of memory: QuickJS 2025-09-13 does not free its
// reference in JS_ToCStringLen2() on failure. Both branches use the same
// `nullptr` check.
TEST_F(QuickJsConversionTest,
       QuickJsValueToMlirAttributeReturnsNulloptWhenOutOfMemory) {
  // The decimal form of this BigInt has about 60,000 digits.
  QjsValue value = Eval("1n << 200000n");
  ASSERT_TRUE(JS_IsBigInt(qjs_context_.get(), value.get()));

  SetMemoryLimitAboveCurrentUsage(qjs_runtime_.get(), 8 * 1024);

  std::optional<mlir::Attribute> attr = QuickJsValueToMlirAttribute(
      qjs_context_.get(), &mlir_context_, value.get());

  EXPECT_EQ(attr, std::nullopt);
  // The conversion clears the out-of-memory exception.
  EXPECT_FALSE(JS_HasException(qjs_context_.get()));
}

TEST_F(QuickJsConversionTest, MlirAttributeToQuickJsValueConvertsString) {
  std::optional<QjsValue> value = MlirAttributeToQuickJsValue(
      qjs_context_.get(), builder_.getStringAttr("abc"));

  ASSERT_TRUE(value.has_value());
  ASSERT_TRUE(JS_IsString(value->get()));
  size_t len;
  const char *cstr = JS_ToCStringLen(qjs_context_.get(), &len, value->get());
  ASSERT_NE(cstr, nullptr);
  EXPECT_EQ(absl::string_view(cstr, len), "abc");
  JS_FreeCString(qjs_context_.get(), cstr);
}

// When a string constant does not fit in the QuickJS memory limit, the
// conversion must fail. Before the fix, it returned a value that wrapped
// JS_EXCEPTION, which folding then treated as an ordinary operand (e.g.
// `s === s` folded to `false`).
TEST_F(QuickJsConversionTest,
       MlirAttributeToQuickJsValueReturnsNulloptForStringWhenOutOfMemory) {
  mlir::StringAttr attr = builder_.getStringAttr(std::string(64 * 1024, 'a'));

  SetMemoryLimitAboveCurrentUsage(qjs_runtime_.get(), 8 * 1024);

  std::optional<QjsValue> value =
      MlirAttributeToQuickJsValue(qjs_context_.get(), attr);

  EXPECT_FALSE(value.has_value());
  // The conversion clears the out-of-memory exception.
  EXPECT_FALSE(JS_HasException(qjs_context_.get()));
}

// Same as above, for a BigInt constant. This fails when allocating the
// intermediate string that is passed to `BigInt()`.
TEST_F(QuickJsConversionTest,
       MlirAttributeToQuickJsValueReturnsNulloptForBigIntWhenOutOfMemory) {
  auto attr = builder_.getAttr<JsirBigIntLiteralAttr>(
      /*loc=*/nullptr, builder_.getStringAttr(std::string(64 * 1024, '1')));

  SetMemoryLimitAboveCurrentUsage(qjs_runtime_.get(), 8 * 1024);

  std::optional<QjsValue> value =
      MlirAttributeToQuickJsValue(qjs_context_.get(), attr);

  EXPECT_FALSE(value.has_value());
  // The conversion clears the out-of-memory exception.
  EXPECT_FALSE(JS_HasException(qjs_context_.get()));
}

// When the `BigInt()` call itself throws, the conversion must fail and clear
// the exception.
//
// In practice the call throws when the QuickJS memory limit is reached while
// parsing the digits, but hitting that point exactly (after the intermediate
// string is allocated) depends on QuickJS internals. An invalid literal makes
// `BigInt()` throw a SyntaxError deterministically, which exercises the same
// `JS_IsException` check.
TEST_F(QuickJsConversionTest,
       MlirAttributeToQuickJsValueReturnsNulloptWhenBigIntConstructorThrows) {
  auto attr = builder_.getAttr<JsirBigIntLiteralAttr>(
      /*loc=*/nullptr, builder_.getStringAttr("not a bigint"));

  std::optional<QjsValue> value =
      MlirAttributeToQuickJsValue(qjs_context_.get(), attr);

  EXPECT_FALSE(value.has_value());
  EXPECT_FALSE(JS_HasException(qjs_context_.get()));
}

TEST_F(QuickJsConversionTest, MlirAttributeToQuickJsValueConvertsBigInt) {
  auto attr = builder_.getAttr<JsirBigIntLiteralAttr>(
      /*loc=*/nullptr, builder_.getStringAttr("12345678901234567890"));

  std::optional<QjsValue> value =
      MlirAttributeToQuickJsValue(qjs_context_.get(), attr);

  ASSERT_TRUE(value.has_value());
  EXPECT_TRUE(JS_IsBigInt(qjs_context_.get(), value->get()));
}

// Tests that use the QuickJS runtime owned by `JsirDialect`. Each test restores
// the default memory limit, so that the dialect can clean up.
class JsirDialectQuickJsTest : public ::testing::Test {
 protected:
  JsirDialectQuickJsTest()
      : dialect_(mlir_context_.getOrLoadDialect<JsirDialect>()),
        builder_(&mlir_context_) {}

  ~JsirDialectQuickJsTest() override {
    JS_SetMemoryLimit(dialect_->qjs_runtime.get(), kQjsMemoryLimitBytes);
  }

  // Allows no more allocations in the dialect's runtime.
  void ExhaustMemory() {
    SetMemoryLimitAboveCurrentUsage(dialect_->qjs_runtime.get(), 0);
  }

  mlir::MLIRContext mlir_context_;
  JsirDialect *dialect_;
  mlir::Builder builder_;
};

TEST_F(JsirDialectQuickJsTest, RuntimeHasMemoryLimit) {
  // Constant folding runs in this runtime, so it must have a memory limit.
  // Otherwise, inputs such as repeated string concatenation can make folding
  // allocate without bound.
  JSMemoryUsage usage;
  JS_ComputeMemoryUsage(dialect_->qjs_runtime.get(), &usage);
  EXPECT_EQ(usage.malloc_limit, static_cast<int64_t>(kQjsMemoryLimitBytes));
}

TEST_F(JsirDialectQuickJsTest, EmulateBinOpFolds) {
  std::optional<mlir::Attribute> attr =
      EmulateBinOp("+", &mlir_context_, builder_.getF64FloatAttr(1),
                   builder_.getF64FloatAttr(2));

  ASSERT_TRUE(attr.has_value());
  auto float_attr = mlir::dyn_cast<mlir::FloatAttr>(*attr);
  ASSERT_TRUE(float_attr);
  EXPECT_EQ(float_attr.getValueAsDouble(), 3);
}

// When the QuickJS memory limit is reached, folding must fail and leave no
// pending exception behind.
TEST_F(JsirDialectQuickJsTest, EmulateBinOpReturnsNulloptWhenOutOfMemory) {
  ExhaustMemory();

  std::optional<mlir::Attribute> attr =
      EmulateBinOp("+", &mlir_context_, builder_.getStringAttr("abc"),
                   builder_.getStringAttr("def"));

  EXPECT_EQ(attr, std::nullopt);
  EXPECT_FALSE(JS_HasException(dialect_->qjs_context.get()));
}

// When the QuickJS memory limit is reached, member access emulation must fail
// without a crash. Before, a failed JS_Eval() caused LOG(FATAL).
TEST_F(JsirDialectQuickJsTest,
       EmulateMemberAccessOpReturnsNulloptWhenOutOfMemory) {
  ExhaustMemory();

  std::optional<mlir::Attribute> attr = EmulateMemberAccessOp(
      &mlir_context_, builder_.getStringAttr("abc"),
      builder_.getF64FloatAttr(1));

  EXPECT_EQ(attr, std::nullopt);
  EXPECT_FALSE(JS_HasException(dialect_->qjs_context.get()));
}

}  // namespace
}  // namespace maldoca
