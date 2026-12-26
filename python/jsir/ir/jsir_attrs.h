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

#ifndef MALDOCA_JS_IR_PYTHON_JSIR_ATTRS_H_
#define MALDOCA_JS_IR_PYTHON_JSIR_ATTRS_H_

#include "nanobind/nanobind.h"

namespace maldoca {

// Populates Python bindings for all JSIR attributes and related enums.
void PopulateJsirAttrs(nanobind::module_& m);

// Populates Python bindings for generated JSIR attributes.
void PopulateGeneratedJsirAttrs(nanobind::module_& m);

}  // namespace maldoca

#endif  // MALDOCA_JS_IR_PYTHON_JSIR_ATTRS_H_
