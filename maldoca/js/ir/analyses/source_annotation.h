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

#ifndef MALDOCA_JS_IR_ANALYSES_SOURCE_ANNOTATION_H_
#define MALDOCA_JS_IR_ANALYSES_SOURCE_ANNOTATION_H_

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

#include "absl/types/span.h"

namespace maldoca {

// One annotation on a range or a point of the source code.
struct SourceAnnotation {
  // The group of the annotation, e.g. "value". Annotations of the same group
  // are printed on the same annotation lines.
  std::string group;

  // UTF-16 code unit offset of the start of the annotated code.
  int64_t start;

  // UTF-16 code unit offset of the end (exclusive) of the annotated code. If
  // set, the annotation is printed as a `~` span; otherwise as a `^` point.
  std::optional<int64_t> end;

  std::string text;
};

// Prints `source` with annotation lines under each code line.
//
// Each code line is printed with a 3-space gutter, followed by `//` annotation
// lines whose markers are aligned with the code:
//
//      const b = a + 1;
//   //           ~ value [src]
//   //           ~~~~~ value [src]
//   //       ~~~~~~~~~ state b#0 = [src]
//
// - `~` spans the annotated code (clipped to the code line); `^` marks a point.
// - An annotation is printed under the line where it starts.
// - Groups are printed in the order of `group_order`; groups that are not in
//   `group_order` are printed after them, in the order they first appear.
// - Within a group, annotations on the same range share a marker, and their
//   texts are joined with ", ". Annotations whose markers would overlap
//   otherwise go on additional lines of the same group.
//
// The 3-space gutter keeps a marker under column 0 or 1 clear of the `//`, so
// the output is valid JavaScript if `source` is. Columns are counted in UTF-16
// code units, so markers are aligned for ASCII code. Tabs in a code line are
// kept in its annotation lines.
//
// This is the same format as the scope annotations of the symbol resolution
// tests (see sandboxed_nodejs_babel/babel_scope_annotation.ts).
std::string RenderSourceAnnotations(
    std::u16string_view source, absl::Span<const SourceAnnotation> annotations,
    absl::Span<const std::string> group_order);

}  // namespace maldoca

#endif  // MALDOCA_JS_IR_ANALYSES_SOURCE_ANNOTATION_H_
