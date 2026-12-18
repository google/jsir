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

// nanobind type casters for `absl::Status` and `absl::StatusOr<T>`, for return
// values only (C++ -> Python).
//
// An OK `absl::Status` becomes None, and an OK `absl::StatusOr<T>` becomes its
// value (converted with the caster of `T`). A non-OK status raises a Python
// exception:
//
//   absl::StatusCode     Python exception
//   -------------------  -------------------
//   INVALID_ARGUMENT     ValueError
//   DEADLINE_EXCEEDED    TimeoutError
//   UNIMPLEMENTED        NotImplementedError
//   All other codes      RuntimeError
//
// The message is "<CODE>: <status.message()>" for all codes, the same text as
// pybind11_abseil's StatusNotOk, so callers that read the code from the message
// keep working.
//
// The conversion runs after the bound function returns, with the GIL held, so a
// function that returns a status can use
// `nb::call_guard<nb::gil_scoped_release>`.

#ifndef MALDOCA_BASE_NANOBIND_STATUS_CASTER_H_
#define MALDOCA_BASE_NANOBIND_STATUS_CASTER_H_

#include <string>
#include <utility>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "nanobind/nanobind.h"

namespace maldoca {

// Sets the Python exception for the non-OK `status`. See the table above.
//
// Requires the GIL.
inline void SetPythonErrorFromStatus(const absl::Status& status) {
  PyObject* type;
  switch (status.code()) {
    case absl::StatusCode::kInvalidArgument:
      type = PyExc_ValueError;
      break;
    case absl::StatusCode::kDeadlineExceeded:
      type = PyExc_TimeoutError;
      break;
    case absl::StatusCode::kUnimplemented:
      type = PyExc_NotImplementedError;
      break;
    default:
      type = PyExc_RuntimeError;
      break;
  }
  PyErr_SetString(type, absl::StrCat(absl::StatusCodeToString(status.code()),
                                     ": ", status.message())
                            .c_str());
}

}  // namespace maldoca

namespace nanobind::detail {

template <>
struct type_caster<absl::Status> {
  NB_TYPE_CASTER(absl::Status, const_name("None"))

  // Returns a null handle with the Python exception set if `status` is not OK.
  // nanobind then raises that exception.
  static handle from_cpp(const absl::Status& status, rv_policy,
                         cleanup_list*) noexcept {
    if (!status.ok()) {
      maldoca::SetPythonErrorFromStatus(status);
      return handle();
    }
    return none().release();
  }
};

template <typename T>
struct type_caster<absl::StatusOr<T>> {
  using ValueCaster = make_caster<T>;
  NB_TYPE_CASTER(absl::StatusOr<T>, ValueCaster::Name)

  // Returns a null handle with the Python exception set if `status_or` is not
  // OK. nanobind then raises that exception.
  template <typename StatusOrT>
  static handle from_cpp(StatusOrT&& status_or, rv_policy policy,
                         cleanup_list* cleanup) noexcept {
    if (!status_or.ok()) {
      maldoca::SetPythonErrorFromStatus(status_or.status());
      return handle();
    }
    return ValueCaster::from_cpp(*std::forward<StatusOrT>(status_or), policy,
                                 cleanup);
  }
};

}  // namespace nanobind::detail

#endif  // MALDOCA_BASE_NANOBIND_STATUS_CASTER_H_
