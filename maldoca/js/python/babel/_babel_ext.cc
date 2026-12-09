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

// Thin nanobind bindings for the C++ `maldoca::Babel` interface.
//
// This only exposes the C++ API. `absl::Duration`, protos and `absl::Status`
// use the casters in nanobind_duration_caster.h, nanobind_proto_caster.h and
// nanobind_status_caster.h. The Babel-like Python API (`parse()` / `generate()`
// returning `ast_generated` dataclasses) lives in babel.py.

#include <cstdint>

#include "maldoca/base/nanobind_duration_caster.h"
#include "maldoca/base/nanobind_proto_caster.h"
#include "maldoca/base/nanobind_status_caster.h"
#include "maldoca/js/babel/babel.h"
#include "maldoca/js/babel/babel.pb.h"
#include "maldoca/js/quickjs_babel/quickjs_babel.h"
#include "nanobind/nanobind.h"
#include "nanobind/stl/optional.h"
#include "nanobind/stl/string.h"
#include "nanobind/stl/string_view.h"
#include "nanobind/stl/unique_ptr.h"

namespace maldoca {
namespace {

namespace nb = ::nanobind;

NB_MODULE(_babel_ext, m) {
  m.doc() = "Bindings for maldoca::Babel (@babel/parser + @babel/generator).";

  nb::class_<BabelParseResult>(m, "BabelParseResult")
      .def_ro("ast_string", &BabelParseResult::ast_string)
      .def_ro("errors", &BabelParseResult::errors);

  nb::class_<BabelGenerateResult>(m, "BabelGenerateResult")
      .def_ro("source_code", &BabelGenerateResult::source_code)
      .def_ro("error", &BabelGenerateResult::error)
      .def_ro("source_map", &BabelGenerateResult::source_map);

  // `parse` / `generate` release the GIL, so calls on different instances run
  // in parallel. nanobind converts the arguments before it releases the GIL and
  // converts the result after it takes the GIL again.
  //
  // Unless a backend is thread-safe, callers must not call one instance from
  // two threads at once (the Python `babel.Babel` wrapper holds a lock per
  // instance). QuickJsBabel also records the stack of the OS thread that
  // created it, so it only works on that thread.
  nb::class_<Babel>(m, "Babel")
      .def("parse", &Babel::Parse, nb::arg("source_code"), nb::arg("request"),
           nb::arg("timeout"), nb::call_guard<nb::gil_scoped_release>(),
           "Uses @babel/parser to parse a piece of JavaScript code.\n\n"
           "`timeout` is a `datetime.timedelta`, or None for no limit.")
      .def("generate", &Babel::Generate, nb::arg("ast_string"),
           nb::arg("options"), nb::arg("timeout"),
           nb::call_guard<nb::gil_scoped_release>(),
           "Uses @babel/generator to generate JavaScript code from an AST.\n\n"
           "`timeout` is a `datetime.timedelta`, or None for no limit.");

  // Starting a backend boots a JavaScript engine (or starts a process), which
  // takes about a second, so it releases the GIL too.

  nb::class_<QuickJsBabel, Babel>(m, "QuickJsBabel")
      .def(nb::init<>(), nb::call_guard<nb::gil_scoped_release>());
}

}  // namespace
}  // namespace maldoca
