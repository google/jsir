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

// nanobind type caster for `absl::Duration`.
//
// Python -> C++:
//   - `datetime.timedelta` -> the exact `absl::Duration` (days, seconds and
//     microseconds are added as `absl::Duration`s, so large values do not
//     overflow, unlike with nanobind's std::chrono caster).
//   - None -> `absl::InfiniteDuration()` (no limit). nanobind passes None to
//     the caster without `nb::arg(...).none()`, because `has_arg_defaults` is
//     set for `absl::Duration` below.
//
// There is no C++ -> Python conversion: the bindings only take durations as
// arguments. (A C++ default value such as `nb::arg("timeout") =
// absl::Seconds(1)` would need one, because nanobind converts default values to
// Python.)
//
// nanobind runs the conversion with the GIL held, before a
// `nb::call_guard<nb::gil_scoped_release>` releases it.

#ifndef MALDOCA_BASE_NANOBIND_DURATION_CASTER_H_
#define MALDOCA_BASE_NANOBIND_DURATION_CASTER_H_

#include <cstdint>
#include <type_traits>

#include "absl/time/time.h"
#include "nanobind/nanobind.h"
#include "nanobind/stl/chrono.h"

namespace nanobind::detail {

// Lets an `absl::Duration` parameter accept None (no limit).
template <>
struct has_arg_defaults<absl::Duration> : std::true_type {};

template <>
struct type_caster<absl::Duration> {
  NB_TYPE_CASTER(absl::Duration, const_name("datetime.timedelta | None"))

  bool from_python(handle src, uint32_t /*flags*/,
                   cleanup_list* cleanup) noexcept {
    if (src.is_none()) {
      value = absl::InfiniteDuration();
      return true;
    }
    int days = 0;
    int seconds = 0;
    int microseconds = 0;
    const int result =
        unpack_timedelta(src.ptr(), &days, &seconds, &microseconds, cleanup);
    if (result < 0) {
      PyErr_Clear();
      return false;
    }
    if (result == 0) {
      // Not a `datetime.timedelta`.
      return false;
    }
    // Unlike nanobind's std::chrono caster, which sums the parts in int64
    // microseconds, absl::Duration holds every `datetime.timedelta` exactly.
    value = absl::Hours(24) * days + absl::Seconds(seconds) +
            absl::Microseconds(microseconds);
    return true;
  }
};

}  // namespace nanobind::detail

#endif  // MALDOCA_BASE_NANOBIND_DURATION_CASTER_H_
