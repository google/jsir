// Copyright 2025 Google LLC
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

// nanobind bindings for the JSIR driver. `absl::Duration`, protos and
// `absl::Status` use the casters in nanobind_duration_caster.h,
// nanobind_proto_caster.h and nanobind_status_caster.h.

#include <memory>
#include <string_view>

#include "absl/algorithm/container.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/time/time.h"
#include "maldoca/base/nanobind_duration_caster.h"
#include "maldoca/base/nanobind_proto_caster.h"
#include "maldoca/base/nanobind_status_caster.h"
#include "maldoca/js/babel/babel.h"
#include "maldoca/js/driver/driver.h"
#include "maldoca/js/driver/driver.pb.h"
#include "maldoca/js/quickjs_babel/quickjs_babel.h"
#include "nanobind/nanobind.h"
#include "nanobind/stl/string_view.h"

namespace maldoca {
namespace {

namespace nb = ::nanobind;

absl::StatusOr<JsPassRunner::Result> RunPassesUnsandboxed(
    absl::string_view original_source, const JsReprPb& input_repr_pb,
    const JsPassConfigs& pass_configs) {
  std::unique_ptr<QuickJsBabel> babel;
  if (absl::c_any_of(pass_configs.passes(), PassRequiresBabel)) {
    babel = std::make_unique<QuickJsBabel>();
  }

  UnsandboxedJsPassRunner pass_runner(babel.get());
  return pass_runner.Run(original_source, input_repr_pb, pass_configs);
}

NB_MODULE(_driver_ext, m) {
  m.doc() = "JSIR driver bindings";

  nb::class_<JsPassRunner::Result>(m, "RunPassesResult")
      .def_ro("output_repr_pb", &JsPassRunner::Result::output_repr_pb)
      .def_ro("analysis_outputs", &JsPassRunner::Result::analysis_outputs);

  // nanobind converts the arguments before it releases the GIL and converts the
  // result after it takes the GIL again.
  m.def("run_passes_unsandboxed", &RunPassesUnsandboxed,
        nb::call_guard<nb::gil_scoped_release>(),
        // Arguments:
        nb::arg("original_source"), nb::arg("input_repr_pb"),
        nb::arg("pass_configs"),
        // Help string:
        "Runs a pipeline of JS passes.");
}

}  // namespace
}  // namespace maldoca
