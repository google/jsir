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

// A minimal nanobind type caster for generated C++ proto messages. It converts
// between a C++ message and a Python message of the same type (`*_pb2`) by
// serialization, so it works with all Python protobuf implementations.
//
// - Python -> C++: accepts a Python message whose `DESCRIPTOR.full_name` is the
//   full name of the C++ message type, and parses
//   `SerializePartialToString()` into a C++ message that the caster owns. Bind
//   proto parameters as `const ProtoT&` or `ProtoT`.
// - C++ -> Python: looks up the Python class for the full name in the default
//   descriptor pool (`google.protobuf.descriptor_pool.Default()`) and calls
//   `FromString()`. If the pool does not have the type, imports the `*_pb2`
//   module for the `.proto` file first (e.g. `a/b/c.proto` -> `a.b.c_pb2`).
//
// nanobind runs both conversions with the GIL held: before a
// `nb::call_guard<nb::gil_scoped_release>` releases it, and after it takes it
// again. This is a reduced version of //third_party/nanobind_protobuf without
// the fast path that shares C++ messages with the C++ Python protobuf
// implementation.

#ifndef MALDOCA_BASE_NANOBIND_PROTO_CASTER_H_
#define MALDOCA_BASE_NANOBIND_PROTO_CASTER_H_

#include <cstdint>
#include <exception>
#include <initializer_list>
#include <string>
#include <type_traits>

#include "nanobind/nanobind.h"
#include "nanobind/stl/string.h"  // IWYU pragma: keep
#include "google/protobuf/descriptor.h"
#include "google/protobuf/message.h"

namespace nanobind::detail {

template <typename ProtoT>
struct type_caster<ProtoT,
                   enable_if_t<std::is_base_of_v<google::protobuf::Message, ProtoT> &&
                               !std::is_abstract_v<ProtoT>>> {
  NB_TYPE_CASTER(ProtoT, const_name<ProtoT>())

  bool from_python(handle src, uint8_t /*flags*/,
                   cleanup_list* /*cleanup*/) noexcept {
    try {
      object descriptor = getattr(src, "DESCRIPTOR", none());
      if (descriptor.is_none() ||
          cast<std::string>(descriptor.attr("full_name")) !=
              ProtoT::descriptor()->full_name()) {
        return false;
      }
      object serialized = src.attr("SerializePartialToString")();
      bytes serialized_bytes = borrow<bytes>(serialized);
      return value.ParsePartialFromArray(
          serialized_bytes.c_str(), static_cast<int>(serialized_bytes.size()));
    } catch (...) {
      PyErr_Clear();
      return false;
    }
  }

  // Returns a null handle with a Python exception set if the conversion fails.
  static handle from_cpp(const ProtoT& proto, rv_policy /*policy*/,
                         cleanup_list* /*cleanup*/) noexcept {
    try {
      object message_class =
          module_::import_("google.protobuf.message_factory")
              .attr("GetMessageClass")(FindPythonDescriptor());
      std::string serialized = proto.SerializePartialAsString();
      return message_class
          .attr("FromString")(bytes(serialized.data(), serialized.size()))
          .release();
    } catch (python_error& e) {
      e.restore();
      return handle();
    } catch (const std::exception& e) {
      PyErr_SetString(PyExc_RuntimeError, e.what());
      return handle();
    }
  }

 private:
  // Returns the Python descriptor of `ProtoT` from the default descriptor pool.
  // Imports the `*_pb2` module of the `.proto` file if the pool does not have
  // it yet. Throws `python_error` if the type is not found.
  static object FindPythonDescriptor() {
    const std::string full_name(ProtoT::descriptor()->full_name());
    object pool =
        module_::import_("google.protobuf.descriptor_pool").attr("Default")();
    try {
      return pool.attr("FindMessageTypeByName")(full_name);
    } catch (python_error&) {
      // Not registered yet: import the `*_pb2` module below.
    }
    std::string module_name(ProtoT::descriptor()->file()->name());
    if (module_name.size() > 6 &&
        module_name.compare(module_name.size() - 6, 6, ".proto") == 0) {
      module_name.resize(module_name.size() - 6);
    }
    for (char& c : module_name) {
      if (c == '/') c = '.';
      if (c == '-') c = '_';
    }
    module_name += "_pb2";
    for (const std::string& name : {module_name}) {
      try {
        module_::import_(name.c_str());
        break;
      } catch (python_error&) {
        // Try the next name.
      }
    }
    return pool.attr("FindMessageTypeByName")(full_name);
  }
};

}  // namespace nanobind::detail

#endif  // MALDOCA_BASE_NANOBIND_PROTO_CASTER_H_
