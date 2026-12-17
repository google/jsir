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

#include "maldoca/js/python/ir/jsir_attrs.h"

#include <cstdint>
#include <optional>

#include "mlir-c/Bindings/Python/Interop.h"
#include "maldoca/js/ir/ir.h"
#include "maldoca/js/python/ir/attr_binder.h"
#include "nanobind/nanobind.h"

namespace maldoca {
namespace {

namespace nb = nanobind;

void PopulateManualJsirEnums(nb::module_& m) {
  nb::enum_<maldoca::JsirForInOfKind>(m, "JsirForInOfKind")
      .value("ForIn", maldoca::JsirForInOfKind::ForIn)
      .value("ForOf", maldoca::JsirForInOfKind::ForOf);
}

void PopulateManualJsirAttributes(nb::module_& m) {
  // 1. JsirPositionAttr
  AttrBinder<JsirPositionAttr>(m, "JsirPositionAttr")
      .Get(
          [](nb::object cls, int64_t line, int64_t column, MlirContext ctx) {
            return New<JsirPositionAttr>(cls, ctx, line, column);
          },
          nb::arg("cls"), nb::arg("line"), nb::arg("column"),
          nb::arg("context").none() = nb::none(), "Creates a JsirPositionAttr.")
      .Prop<&JsirPositionAttr::getLine>("line")
      .Prop<&JsirPositionAttr::getColumn>("column");

  // 2. JsirForInOfKindAttr
  AttrBinder<JsirForInOfKindAttr>(m, "JsirForInOfKindAttr")
      .Get(
          [](nb::object cls, nb::object value, MlirContext ctx) {
            return New<JsirForInOfKindAttr>(
                cls, ctx, nb::cast<maldoca::JsirForInOfKind>(value));
          },
          nb::arg("cls"), nb::arg("value"),
          nb::arg("context").none() = nb::none(),
          "Creates a JsirForInOfKindAttr.")
      .Prop<&JsirForInOfKindAttr::getValue>("value");
}

}  // namespace

void PopulateJsirAttrs(nanobind::module_& m) {
  PopulateManualJsirEnums(m);
  PopulateManualJsirAttributes(m);
  PopulateGeneratedJsirAttrs(m);
}

}  // namespace maldoca
