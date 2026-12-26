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

#include "mlir/IR/MLIRContext.h"
#include "absl/status/status.h"
#include "absl/types/span.h"
#include "maldoca/js/babel/babel.h"
#include "maldoca/js/driver/driver.h"
#include "maldoca/js/driver/driver.pb.h"
#include "maldoca/js/quickjs_babel/quickjs_babel.h"
#include "pybind11/iostream.h"
#include "pybind11/pybind11.h"
#include "pybind11/stl.h"
#include "pybind11/stl_bind.h"
#include "pybind11_abseil/absl_casters.h"
#include "pybind11_abseil/status_casters.h"
#include "pybind11_protobuf/native_proto_caster.h"

namespace maldoca {
namespace {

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

PYBIND11_MODULE(driver_pybind, m) {
  pybind11::google::ImportStatusModule();
  pybind11_protobuf::ImportNativeProtoCasters();

  m.doc() = "JSIR driver bindings";

  pybind11::class_<JsPassRunner::Result>(m, "RunPassesResult")
      .def_readwrite("output_repr_pb", &JsPassRunner::Result::output_repr_pb)
      .def_readwrite("analysis_outputs",
                     &JsPassRunner::Result::analysis_outputs);

  m.def("run_passes_unsandboxed", RunPassesUnsandboxed,
        pybind11::call_guard<pybind11::gil_scoped_release>(),
        // Arguments:
        pybind11::arg("original_source"), pybind11::arg("input_repr_pb"),
        pybind11::arg("pass_configs"),
        // Help string:
        "Runs a pipeline of JS passes.");
}

}  // namespace
}  // namespace maldoca
