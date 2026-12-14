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

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

// IWYU pragma: begin_keep

#include "llvm/ADT/ArrayRef.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/Region.h"
#include "mlir/Support/LLVM.h"
#include "absl/cleanup/cleanup.h"
#include "absl/log/log.h"
#include "absl/strings/str_format.h"
#include "absl/strings/string_view.h"
#include "maldoca/js/ir/ir.h"
#include "maldoca/js/quickjs/quickjs.h"
#include "quickjs/quickjs.h"

// IWYU pragma: end_keep

#define GET_OP_CLASSES
#include "maldoca/js/ir/jsir_ops.cc.inc"

namespace maldoca {

std::optional<QjsValue> MlirAttributeToQuickJsValue(JSContext *qjs_context,
                                                    mlir::Attribute val) {
  if (val == nullptr) {
    return std::nullopt;
  }
  return llvm::TypeSwitch<mlir::Attribute, std::optional<QjsValue>>(val)
      .Case([&](JsirNullLiteralAttr val) {
        return QjsValue{qjs_context, JS_NULL};
      })
      .Case([&](mlir::FloatAttr val) {
        return QjsValue{
            qjs_context,
            JS_NewFloat64(qjs_context, val.getValue().convertToDouble()),
        };
      })
      .Case([&](JsirNumericLiteralAttr val) {
        return MlirAttributeToQuickJsValue(qjs_context, val.getValue());
      })
      .Case([&](mlir::StringAttr val) -> std::optional<QjsValue> {
        QjsValue qjs_str{
            qjs_context,
            JS_NewStringLen(qjs_context, val.data(), val.size()),
        };
        if (JS_IsException(qjs_str.get())) {
          // Allocation failed (e.g. the QuickJS memory limit was hit). Clear
          // the pending exception and leave the value unfolded, rather than
          // propagating JS_EXCEPTION into constant folding.
          JS_FreeValue(qjs_context, JS_GetException(qjs_context));
          return std::nullopt;
        }
        return qjs_str;
      })
      .Case([&](JsirStringLiteralAttr val) {
        return MlirAttributeToQuickJsValue(qjs_context, val.getValue());
      })
      .Case([&](mlir::BoolAttr val) {
        return QjsValue{qjs_context, JS_NewBool(qjs_context, val.getValue())};
      })
      .Case([&](JsirBigIntLiteralAttr val) -> std::optional<QjsValue> {
        // Run the JavaScript code:
        //
        // ```
        // BigInt(val_str)
        // ```

        QjsValue global{qjs_context, JS_GetGlobalObject(qjs_context)};

        QjsValue qjs_big_int_ctor{
            qjs_context,
            JS_GetPropertyStr(qjs_context, global.get(), "BigInt"),
        };
        if (!JS_IsFunction(qjs_context, qjs_big_int_ctor.get())) {
          return std::nullopt;
        }

        std::string val_str = val.getValue().str();
        QjsValue qjs_val_str{
            qjs_context,
            JS_NewStringLen(qjs_context, val_str.data(), val_str.size()),
        };
        if (JS_IsException(qjs_val_str.get())) {
          // See the mlir::StringAttr case above.
          JS_FreeValue(qjs_context, JS_GetException(qjs_context));
          return std::nullopt;
        }

        std::vector<JSValue> argv = {qjs_val_str.get()};
        QjsValue qjs_big_int{
            qjs_context,
            JS_Call(qjs_context, /*func_obj=*/qjs_big_int_ctor.get(),
                    /*this_obj=*/global.get(), argv.size(), argv.data()),
        };
        if (JS_IsException(qjs_big_int.get())) {
          // BigInt construction failed (e.g. the QuickJS memory limit was hit).
          // Clear the pending exception and leave the value unfolded.
          JS_FreeValue(qjs_context, JS_GetException(qjs_context));
          return std::nullopt;
        }
        return qjs_big_int;
      })
      .Default([&](mlir::Attribute val) { return std::nullopt; });
}

std::optional<mlir::Attribute> QuickJsValueToMlirAttribute(
    JSContext *qjs_context, mlir::MLIRContext *context, JSValue val) {
  mlir::OpBuilder builder(context);
  if (JS_IsNull(val)) {
    return JsirNullLiteralAttr::get(context);
  }

  if (JS_IsBool(val)) {
    return builder.getBoolAttr(JS_ToBool(qjs_context, val));
  }

  if (JS_IsNumber(val)) {
    double double_value;

    // JS_TAG_INT or JS_TAG_FLOAT64
    int tag = JS_VALUE_GET_TAG(val);
    if (tag == JS_TAG_INT) {
      int32_t int32_val;
      if (JS_ToInt32(qjs_context, &int32_val, val) != 0) {
        LOG(ERROR) << "JS_ToInt32 returned an exception?";
        return std::nullopt;
      }
      double_value = int32_val;
    } else if (JS_TAG_IS_FLOAT64(tag)) {
      if (JS_ToFloat64(qjs_context, &double_value, val) != 0) {
        return std::nullopt;
      }
    } else {
      return std::nullopt;
    }
    return builder.getF64FloatAttr(double_value);
  }

  if (JS_IsString(val)) {
    // TODO(b/595314028): Skip folding strings above a small size limit. The
    // resulting MLIR attributes are not covered by the QuickJS memory limit.
    size_t len;
    const char *cstr = JS_ToCStringLen(qjs_context, &len, val);
    if (cstr == nullptr) {
      // Conversion failed (e.g. the QuickJS memory limit was hit). Leave the
      // value unfolded instead of producing an incorrect empty string.
      JS_FreeValue(qjs_context, JS_GetException(qjs_context));
      return std::nullopt;
    }
    absl::Cleanup cleanup_cstr = [&] { JS_FreeCString(qjs_context, cstr); };

    std::string s{cstr, len};
    return builder.getStringAttr(s);
  }

  if (JS_IsBigInt(qjs_context, val)) {
    // TODO(b/595314126, b/595314028): Skip folding BigInts above a small bit
    // length before stringifying them. Decimal conversion of values near the
    // QuickJS size cap takes seconds, and the result is stored outside the
    // QuickJS memory limit.
    size_t len;
    const char *cstr = JS_ToCStringLen(qjs_context, &len, val);
    if (cstr == nullptr) {
      // Conversion failed (e.g. the BigInt is too large to stringify). Leave
      // the value unfolded instead of producing an empty BigInt literal.
      JS_FreeValue(qjs_context, JS_GetException(qjs_context));
      return std::nullopt;
    }
    absl::Cleanup cleanup_cstr = [&] { JS_FreeCString(qjs_context, cstr); };

    std::string s{cstr, len};
    return builder.getAttr<JsirBigIntLiteralAttr>(/*loc=*/nullptr,
                                                  builder.getStringAttr(s));
  }

  return std::nullopt;
}

QjsValue EmulateBinOp(JSContext *qjs_context, std::string op, QjsValue left,
                      QjsValue right) {
  constexpr char kSourceTemplate[] = R"js(
        (function(a, b) {
          return (a) %s (b);
        })
      )js";

  QjsValue qjs_global{qjs_context, JS_GetGlobalObject(qjs_context)};
  std::string source = absl::StrFormat(kSourceTemplate, op);

  QjsValue evaluate_bin_op{
      qjs_context,
      JS_Eval(qjs_context, source.data(), source.length(), "evaluate_bin_op.js",
              JS_EVAL_TYPE_GLOBAL),
  };

  std::vector<JSValue> args = {left.get(), right.get()};
  QjsValue bin_op_result{
      qjs_context,
      JS_Call(qjs_context, evaluate_bin_op.get(), qjs_global.get(), args.size(),
              args.data()),
  };
  return bin_op_result;
}

std::optional<mlir::Attribute> EmulateBinOp(std::string op,
                                            mlir::MLIRContext *context,
                                            mlir::Attribute mlir_left,
                                            mlir::Attribute mlir_right) {
  JsirDialect* dialect = context->getOrLoadDialect<JsirDialect>();
  JSContext* qjs_context = dialect->qjs_context.get();

  auto left = MlirAttributeToQuickJsValue(qjs_context, mlir_left);
  auto right = MlirAttributeToQuickJsValue(qjs_context, mlir_right);
  if (!left.has_value() || !right.has_value()) {
    return std::nullopt;
  }

  QjsValue bin_op_result = EmulateBinOp(qjs_context, op, *left, *right);

  if (JS_IsException(bin_op_result.get())) {
    LOG(ERROR) << "evaluate_bin_op returned an exception?";
    JS_FreeValue(qjs_context, JS_GetException(qjs_context));
    return std::nullopt;
  }

  return QuickJsValueToMlirAttribute(qjs_context, context,
                                     bin_op_result.get());
}

QjsValue EmulateUnaryOp(JSContext *qjs_context, std::string op,
                        QjsValue operand) {
  QjsValue qjs_global{qjs_context, JS_GetGlobalObject(qjs_context)};

  static constexpr char kSourceTemplate[] = R"js(
    function evaluate_unary_op(a) {
      return %s (a);
    }
    evaluate_unary_op
  )js";
  std::string source = absl::StrFormat(kSourceTemplate, op);
  QjsValue evaluate_unary_op{
      qjs_context,
      JS_Eval(qjs_context, source.data(), source.length(),
              "evaluate_unary_op.js", JS_EVAL_TYPE_GLOBAL),
  };

  std::vector<JSValue> args = {operand.get()};
  QjsValue unary_op_result{
      qjs_context,
      JS_Call(qjs_context, evaluate_unary_op.get(), qjs_global.get(),
              args.size(), args.data()),
  };

  return unary_op_result;
}

std::optional<mlir::Attribute> EmulateUnaryOp(std::string op,
                                              mlir::MLIRContext *context,
                                              mlir::Attribute mlir_operand) {
  JsirDialect* dialect = context->getOrLoadDialect<JsirDialect>();
  JSContext* qjs_context = dialect->qjs_context.get();

  auto expr = MlirAttributeToQuickJsValue(qjs_context, mlir_operand);
  if (!expr.has_value()) {
    return std::nullopt;
  }

  QjsValue unary_op_result = EmulateUnaryOp(qjs_context, op, *expr);

  if (JS_IsException(unary_op_result.get())) {
    LOG(ERROR) << "evaluate_unary_op returned an exception?";
    JS_FreeValue(qjs_context, JS_GetException(qjs_context));
    return std::nullopt;
  }

  return QuickJsValueToMlirAttribute(qjs_context, context,
                                     unary_op_result.get());
}

std::optional<mlir::Attribute> EmulateMemberAccessOp(mlir::MLIRContext *context,
                                                     mlir::Attribute mlir_obj,
                                                     mlir::Attribute mlir_key) {
  JsirDialect* dialect = context->getOrLoadDialect<JsirDialect>();
  JSContext* qjs_context = dialect->qjs_context.get();

  QjsValue global{qjs_context, JS_GetGlobalObject(qjs_context)};

  static constexpr absl::string_view kSource = R"js(
    function evaluate_member_access(a, b) {
      return a[b];
    }
    evaluate_member_access
  )js";

  QjsValue evaluate_member_access{
      qjs_context,
      JS_Eval(qjs_context, kSource.data(), kSource.length(),
              "evaluate_member_access.js", JS_EVAL_TYPE_GLOBAL),
  };

  if (!JS_IsFunction(qjs_context, evaluate_member_access.get())) {
    // E.g. the QuickJS memory limit is reached. Do not crash: the input is
    // untrusted, and the expression can stay unfolded.
    JS_FreeValue(qjs_context, JS_GetException(qjs_context));
    return std::nullopt;
  }

  auto obj = MlirAttributeToQuickJsValue(qjs_context, mlir_obj);
  auto key = MlirAttributeToQuickJsValue(qjs_context, mlir_key);
  if (!obj.has_value() || !key.has_value()) {
    return std::nullopt;
  }
  std::vector<JSValue> args = {obj->get(), key->get()};
  QjsValue member_access_result{
      qjs_context,
      JS_Call(qjs_context, evaluate_member_access.get(), global.get(),
              args.size(), args.data()),
  };

  if (JS_IsException(member_access_result.get())) {
    LOG(ERROR) << "evaluate_member_access returned an exception?";
    JS_FreeValue(qjs_context, JS_GetException(qjs_context));
    return std::nullopt;
  }

  return QuickJsValueToMlirAttribute(qjs_context, context,
                                     member_access_result.get());
}

mlir::OpFoldResult JsirUnaryExpressionOp::fold(FoldAdaptor adaptor) {
  auto operands = adaptor.getOperands();
  auto ans = EmulateUnaryOp(getOperator_().str(), getContext(), operands[0]);
  return ans.value_or(nullptr);
}

mlir::OpFoldResult JsirBinaryExpressionOp::fold(FoldAdaptor adaptor) {
  auto operands = adaptor.getOperands();
  auto ans = EmulateBinOp(getOperator_().str(), getContext(), operands[0],
                          operands[1]);
  return ans.value_or(nullptr);
}

mlir::OpFoldResult JsirNullLiteralOp::fold(FoldAdaptor adaptor) {
  return JsirNullLiteralAttr::get(getContext());
}

// Returns a trivia with only the `extra` of `op` (e.g. the raw spelling of a
// literal), or nullptr if `op` has no `extra`. The fold results of literals
// keep `extra` but not the source location, so that equal literals fold to
// equal attributes.
static JsirTriviaAttr GetFoldTrivia(mlir::Operation* op) {
  auto op_trivia = llvm::dyn_cast<JsirTriviaAttr>(op->getLoc());
  if (op_trivia == nullptr || op_trivia.getExtra() == nullptr) {
    return nullptr;
  }
  return JsirTriviaAttr::get(
      op->getContext(), /*loc=*/nullptr, /*leading_comment_uids=*/{},
      /*trailing_comment_uids=*/{}, /*inner_comment_uids=*/{},
      /*referenced_symbol=*/nullptr, /*defined_symbols=*/{},
      op_trivia.getExtra());
}

mlir::OpFoldResult JsirRegExpLiteralOp::fold(FoldAdaptor adaptor) {
  return JsirRegExpLiteralAttr::get(getContext(), GetFoldTrivia(*this),
                                    getPatternAttr(), getFlagsAttr());
}

mlir::OpFoldResult JsirStringLiteralOp::fold(FoldAdaptor adaptor) {
  return getValueAttr();
}

mlir::OpFoldResult JsirBooleanLiteralOp::fold(FoldAdaptor adaptor) {
  return getValueAttr();
}

mlir::OpFoldResult JsirNumericLiteralOp::fold(FoldAdaptor adaptor) {
  return getValueAttr();
}

mlir::OpFoldResult JsirBigIntLiteralOp::fold(FoldAdaptor adaptor) {
  mlir::Builder builder(getContext());
  return builder.getAttr<JsirBigIntLiteralAttr>(GetFoldTrivia(*this),
                                                getValueAttr());
}

mlir::OpFoldResult JsirParenthesizedExpressionOp::fold(FoldAdaptor adaptor) {
  auto operands = adaptor.getOperands();
  return operands[0];
}

mlir::OpFoldResult JsirParenthesizedExpressionRefOp::fold(FoldAdaptor adaptor) {
  auto operands = adaptor.getOperands();
  return operands[0];
}

mlir::OpFoldResult JsirMemberExpressionOp::fold(FoldAdaptor adaptor) {
  mlir::Attribute object = adaptor.getObject();

  mlir::Attribute computed_property;
  if (getLiteralProperty().has_value()) {
    mlir::Attribute literal_property = getLiteralPropertyAttr();
    if (auto identifier =
            mlir::dyn_cast<JsirIdentifierAttr>(literal_property)) {
      computed_property = identifier.getName();
    } else if (auto private_name =
                   mlir::dyn_cast<JsirPrivateNameAttr>(literal_property)) {
      emitWarning("a.#b not supported yet");
      return nullptr;
    } else {
      emitOpError(
          "invalid JsirMemberExpressionOp: literal_property must be "
          "JsirIdentifierAttr or JsirPrivateNameAttr");
      return nullptr;
    }

  } else if (getComputedProperty() != nullptr) {
    computed_property = adaptor.getComputedProperty();

  } else {
    emitOpError(
        "invalid JsirMemberExpressionOp: neither literal_property nor "
        "computed_property available");
    return nullptr;
  }

  return EmulateMemberAccessOp(getContext(), object, computed_property)
      .value_or(nullptr);
}

mlir::Region &GetJsirFunctionBody(JsirArrowFunctionExpressionOp op) {
  if (!op.getBodyStatement().empty()) {
    return op.getBodyStatement();
  }
  return op.getBodyExpression();
}

}  // namespace maldoca
