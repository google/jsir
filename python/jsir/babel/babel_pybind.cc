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

// Thin pybind11 bindings for the C++ `maldoca::Babel` interface.
//
// This only exposes the C++ API verbatim. The Babel-like Python API
// (`parse()` / `generate()` returning `ast_generated` dataclasses) lives in
// babel.py.

#include "absl/time/time.h"
#include "maldoca/js/babel/babel.h"
#include "maldoca/js/babel/babel.pb.h"
#include "maldoca/js/quickjs_babel/quickjs_babel.h"
#include "pybind11/pybind11.h"
#include "pybind11/stl.h"
#include "pybind11_abseil/absl_casters.h"
#include "pybind11_abseil/status_casters.h"
#include "pybind11_protobuf/native_proto_caster.h"

namespace maldoca {
namespace {

namespace py = ::pybind11;

PYBIND11_MODULE(babel_pybind, m) {
  py::google::ImportStatusModule();
  pybind11_protobuf::ImportNativeProtoCasters();

  m.doc() = "Bindings for maldoca::Babel (@babel/parser + @babel/generator).";

  py::class_<BabelParseResult>(m, "BabelParseResult")
      .def_readonly("ast_string", &BabelParseResult::ast_string)
      .def_readonly("errors", &BabelParseResult::errors);

  py::class_<BabelGenerateResult>(m, "BabelGenerateResult")
      .def_readonly("source_code", &BabelGenerateResult::source_code)
      .def_readonly("error", &BabelGenerateResult::error)
      .def_readonly("source_map", &BabelGenerateResult::source_map);

  // `parse` / `generate` release the GIL, so calls on different instances run
  // in parallel. pybind11 converts the arguments before it releases the GIL and
  // converts the result after it takes the GIL again.
  //
  // Unless a backend is thread-safe, callers must not call one instance from
  // two threads at once (the Python `babel.Babel` wrapper holds a lock per
  // instance). QuickJsBabel also records the stack of the OS thread that
  // created it, so it only works on that thread.
  py::class_<Babel>(m, "Babel")
      .def("parse", &Babel::Parse, py::arg("source_code"), py::arg("request"),
           py::arg("timeout"), py::call_guard<py::gil_scoped_release>(),
           "Uses @babel/parser to parse a piece of JavaScript code.")
      .def("generate", &Babel::Generate, py::arg("ast_string"),
           py::arg("options"), py::arg("timeout"),
           py::call_guard<py::gil_scoped_release>(),
           "Uses @babel/generator to generate JavaScript code from an AST.");

  // Starting a backend boots a JavaScript engine (or starts a process), which
  // takes about a second, so it releases the GIL too.

  py::class_<QuickJsBabel, Babel>(m, "QuickJsBabel")
      .def(py::init<>(), py::call_guard<py::gil_scoped_release>());
}

}  // namespace
}  // namespace maldoca
