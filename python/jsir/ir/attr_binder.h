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

#ifndef MALDOCA_JS_IR_PYTHON_ATTR_BINDER_H_
#define MALDOCA_JS_IR_PYTHON_ATTR_BINDER_H_

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include "llvm/ADT/ArrayRef.h"
#include "llvm/Support/Casting.h"
#include "llvm/Support/TypeName.h"
#include "mlir-c/Bindings/Python/Interop.h"
#include "mlir/Bindings/Python/NanobindAdaptors.h"
#include "mlir/CAPI/IR.h"
#include "mlir/CAPI/Support.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/MLIRContext.h"
#include "maldoca/js/ir/ir.h"
#include "nanobind/nanobind.h"
#include "nanobind/stl/optional.h"
#include "nanobind/stl/string.h"
#include "nanobind/stl/string_view.h"
#include "nanobind/stl/vector.h"

namespace maldoca {

namespace nb = nanobind;
using mlir::python::nanobind_adaptors::mlir_attribute_subclass;

// Converts an mlir::Attribute to a nanobind Python object.
// Returns None if attr is null.
inline nb::object WrapAttr(mlir::Attribute attr) {
  if (!attr) {
    return nb::none();
  }
  return nb::cast(wrap(attr));
}

// Converts a Python object (str or StringAttr) to an mlir::StringAttr.
inline mlir::StringAttr ToStringAttr(mlir::MLIRContext* ctx, nb::handle obj) {
  if (obj.is_none()) {
    return nullptr;
  }
  if (nb::isinstance<nb::str>(obj)) {
    return mlir::StringAttr::get(ctx, nb::cast<std::string_view>(obj));
  }
  MlirAttribute mlir_attr;
  if (nb::try_cast<MlirAttribute>(obj, mlir_attr)) {
    auto attr = unwrap(mlir_attr);
    if (auto str_attr = llvm::dyn_cast<mlir::StringAttr>(attr)) {
      return str_attr;
    }
  }
  throw nb::type_error("Expected a StringAttr or str");
}

inline mlir::StringAttr ToStringAttr(MlirContext ctx, nb::handle obj) {
  return ToStringAttr(unwrap(ctx), obj);
}

// Converts a Python object (float, int, or FloatAttr) to an mlir::FloatAttr.
inline mlir::FloatAttr ToFloatAttr(mlir::MLIRContext* ctx, nb::handle obj) {
  if (obj.is_none()) {
    return nullptr;
  }
  if (nb::isinstance<nb::float_>(obj) || nb::isinstance<nb::int_>(obj)) {
    return mlir::FloatAttr::get(mlir::Float64Type::get(ctx),
                                nb::cast<double>(obj));
  }
  MlirAttribute mlir_attr;
  if (nb::try_cast<MlirAttribute>(obj, mlir_attr)) {
    auto attr = unwrap(mlir_attr);
    if (auto float_attr = llvm::dyn_cast<mlir::FloatAttr>(attr)) {
      return float_attr;
    }
  }
  throw nb::type_error("Expected a FloatAttr or float/int");
}

inline mlir::FloatAttr ToFloatAttr(MlirContext ctx, nb::handle obj) {
  return ToFloatAttr(unwrap(ctx), obj);
}

// Converts a Python object (bool or BoolAttr) to an mlir::BoolAttr.
inline mlir::BoolAttr ToBoolAttr(mlir::MLIRContext* ctx, nb::handle obj) {
  if (obj.is_none()) {
    return nullptr;
  }
  if (nb::isinstance<nb::bool_>(obj)) {
    return mlir::BoolAttr::get(ctx, nb::cast<bool>(obj));
  }
  MlirAttribute mlir_attr;
  if (nb::try_cast<MlirAttribute>(obj, mlir_attr)) {
    auto attr = unwrap(mlir_attr);
    if (auto bool_attr = llvm::dyn_cast<mlir::BoolAttr>(attr)) {
      return bool_attr;
    }
  }
  throw nb::type_error("Expected a BoolAttr or bool");
}

inline mlir::BoolAttr ToBoolAttr(MlirContext ctx, nb::handle obj) {
  return ToBoolAttr(unwrap(ctx), obj);
}

// Converts a Python object to a specific MLIR Attribute subclass.
template <typename AttrTy>
inline AttrTy ToAttr(nb::handle obj, const char* name = nullptr) {
  if (obj.is_none()) {
    return nullptr;
  }
  MlirAttribute mlir_attr;
  if (nb::try_cast<MlirAttribute>(obj, mlir_attr)) {
    auto attr = unwrap(mlir_attr);
    if (auto typed_attr = llvm::dyn_cast<AttrTy>(attr)) {
      return typed_attr;
    }
  }
  if constexpr (std::is_base_of_v<mlir::LocationAttr, AttrTy>) {
    MlirLocation mlir_loc;
    if (nb::try_cast<MlirLocation>(obj, mlir_loc)) {
      auto attr = unwrap(mlirLocationGetAttribute(mlir_loc));
      if (auto typed_attr = llvm::dyn_cast<AttrTy>(attr)) {
        return typed_attr;
      }
    }
  }
  if (name != nullptr) {
    throw nb::type_error((std::string("Expected ") + name).c_str());
  }
  throw nb::type_error(
      (std::string("Expected ") + llvm::getTypeName<AttrTy>().str()).c_str());
}

// Converts a Python object to a generic mlir::Attribute.
inline mlir::Attribute ToGenericAttr(nb::handle obj) {
  if (obj.is_none()) {
    return nullptr;
  }
  MlirAttribute mlir_attr;
  if (nb::try_cast<MlirAttribute>(obj, mlir_attr)) {
    return unwrap(mlir_attr);
  }
  MlirLocation mlir_loc;
  if (nb::try_cast<MlirLocation>(obj, mlir_loc)) {
    return unwrap(mlirLocationGetAttribute(mlir_loc));
  }
  throw nb::type_error("Expected an mlir.ir.Attribute");
}

inline std::vector<int64_t> ToIntVector(llvm::ArrayRef<int64_t> array) {
  return std::vector<int64_t>(array.begin(), array.end());
}

template <typename AttrT>
inline nb::list ToAttrList(llvm::ArrayRef<AttrT> array) {
  nb::list result;
  for (auto attr : array) {
    result.append(WrapAttr(attr));
  }
  return result;
}

inline nb::list ToSymbolIdList(llvm::ArrayRef<JsirSymbolIdAttr> array) {
  return ToAttrList(array);
}

inline std::vector<int64_t> ParseIntVector(nb::handle obj) {
  std::vector<int64_t> result;
  if (obj.is_none()) {
    return result;
  }
  for (auto item : nb::cast<nb::iterable>(obj)) {
    result.push_back(nb::cast<int64_t>(item));
  }
  return result;
}

template <typename AttrT>
inline std::vector<AttrT> ParseAttrVector(nb::handle obj) {
  std::vector<AttrT> result;
  if (obj.is_none()) {
    return result;
  }
  for (auto item : nb::cast<nb::iterable>(obj)) {
    result.push_back(ToAttr<AttrT>(item));
  }
  return result;
}

// Helper to construct and wrap a new MLIR attribute in nanobind.
template <typename AttrT, typename... Args>
inline nb::object New(nb::object cls, MlirContext ctx, Args&&... args) {
  return cls(wrap(AttrT::get(unwrap(ctx), std::forward<Args>(args)...)));
}

template <typename T>
struct is_array_ref_of_attr : std::false_type {};
template <typename T>
struct is_array_ref_of_attr<llvm::ArrayRef<T>>
    : std::is_base_of<mlir::Attribute, T> {};

// Re-registers the type caster for an attribute that is also a location.
//
// `mlir_attribute_subclass` registers a type caster, keyed on the attribute's
// TypeID, that unconditionally invokes the attribute's casting constructor.
// `PyLocation::maybeDownCast()` consults that same registry, but invokes the
// caster with an `ir.Location` rather than an `ir.Attribute`. The casting
// constructor rejects it, so merely binding a location-typed attribute would
// make `op.location` raise "Cannot cast attribute to ..." for every op
// carrying such a location.
//
// Registering a caster that returns locations unchanged keeps `op.location` an
// `ir.Location` while preserving the downcast for the attribute itself, so
// `op.location.attr.maybe_downcast()` still yields the concrete attribute.
inline void RegisterLocationSafeTypeCaster(nb::object cls, MlirTypeID type_id) {
  nb::module_ ir = nb::module_::import_(MAKE_MLIR_PYTHON_QUALNAME("ir"));
  ir.attr(MLIR_PYTHON_CAPI_TYPE_CASTER_REGISTER_ATTR)(
      type_id, nb::arg("replace") =
                   true)(nb::cpp_function([cls](nb::object obj) -> nb::object {
    MlirLocation mlir_loc;
    if (nb::try_cast<MlirLocation>(obj, mlir_loc)) {
      return obj;
    }
    return cls(obj);
  }));
}

// Fluent builder for MLIR attribute nanobind subclasses.
template <typename AttrT>
class AttrBinder {
 public:
  AttrBinder(nb::handle scope, const char* name)
      : cls_(
            scope, name,
            +[](MlirAttribute a) { return llvm::isa<AttrT>(unwrap(a)); },
            +[]() { return wrap(AttrT::getTypeID()); }) {
    if constexpr (std::is_base_of_v<mlir::LocationAttr, AttrT>) {
      RegisterLocationSafeTypeCaster(cls_.get_class(),
                                     wrap(AttrT::getTypeID()));
    }
  }

  template <typename Func, typename... Extra>
  AttrBinder& Get(Func&& f, Extra&&... extra) {
    cls_.def_classmethod("get", std::forward<Func>(f),
                         std::forward<Extra>(extra)...);
    return *this;
  }

  template <auto Getter>
  AttrBinder& Prop(const char* name) {
    cls_.def_property_readonly(name, [](MlirAttribute self) {
      auto attr = llvm::cast<AttrT>(unwrap(self));
      using RetT =
          std::remove_cvref_t<decltype((std::declval<AttrT>().*Getter)())>;
      if constexpr (std::is_base_of_v<mlir::Attribute, RetT>) {
        return WrapAttr((attr.*Getter)());
      } else if constexpr (std::is_same_v<RetT, llvm::ArrayRef<int64_t>>) {
        return ToIntVector((attr.*Getter)());
      } else if constexpr (is_array_ref_of_attr<RetT>::value) {
        return ToAttrList((attr.*Getter)());
      } else {
        return (attr.*Getter)();
      }
    });
    return *this;
  }

  template <typename Func, typename... Extra>
  AttrBinder& CustomProp(const char* name, Func&& f, Extra&&... extra) {
    cls_.def_property_readonly(name, std::forward<Func>(f),
                               std::forward<Extra>(extra)...);
    return *this;
  }

  mlir_attribute_subclass& cls() { return cls_; }

 private:
  mlir_attribute_subclass cls_;
};

}  // namespace maldoca

#endif  // MALDOCA_JS_IR_PYTHON_ATTR_BINDER_H_
