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

#include "maldoca/js/ir/analyses/source_annotation.h"

#include <optional>
#include <string>
#include <vector>

#include "gtest/gtest.h"

namespace maldoca {
namespace {

TEST(RenderSourceAnnotationsTest, NoAnnotations) {
  EXPECT_EQ(RenderSourceAnnotations(u"a;\n\nb;\n", {}, {}), "   a;\n\n   b;\n");
}

TEST(RenderSourceAnnotationsTest, SpanAndPoint) {
  // `let x = y;`: `y` is at [8, 9).
  std::vector<SourceAnnotation> annotations = {
      {.group = "value", .start = 8, .end = 9, .text = "[src]"},
      {.group = "entry", .start = 0, .end = std::nullopt, .text = "{}"},
  };
  EXPECT_EQ(
      RenderSourceAnnotations(u"let x = y;\n", annotations, {"entry", "value"}),
      "   let x = y;\n"
      "// ^ entry {}\n"
      "//         ~ value [src]\n");
}

TEST(RenderSourceAnnotationsTest, SharedMarkerAndOverlap) {
  // `a + b;`: `a` is at [0, 1), `b` at [4, 5), `a + b` at [0, 5).
  std::vector<SourceAnnotation> annotations = {
      {.group = "value", .start = 4, .end = 5, .text = "[s2]"},
      {.group = "value", .start = 0, .end = 1, .text = "[s1]"},
      {.group = "value", .start = 0, .end = 5, .text = "[s1, s2]"},
      {.group = "value", .start = 0, .end = 1, .text = "again"},
  };
  EXPECT_EQ(RenderSourceAnnotations(u"a + b;\n", annotations, {"value"}),
            "   a + b;\n"
            "// ~   ~ value [s1], again, [s2]\n"
            "// ~~~~~ value [s1, s2]\n");
}

TEST(RenderSourceAnnotationsTest, GroupOrderAndUnknownGroups) {
  std::vector<SourceAnnotation> annotations = {
      {.group = "zzz", .start = 0, .end = 1, .text = "last"},
      {.group = "state", .start = 0, .end = 1, .text = "second"},
      {.group = "value", .start = 0, .end = 1, .text = "first"},
  };
  EXPECT_EQ(RenderSourceAnnotations(u"a;\n", annotations, {"value", "state"}),
            "   a;\n"
            "// ~ value first\n"
            "// ~ state second\n"
            "// ~ zzz last\n");
}

TEST(RenderSourceAnnotationsTest, SpanIsClippedToTheLine) {
  // A span that starts on line 1 and ends on line 2.
  std::vector<SourceAnnotation> annotations = {
      {.group = "value", .start = 4, .end = 12, .text = "[src]"},
  };
  EXPECT_EQ(RenderSourceAnnotations(u"f = (\n  1);\n", annotations, {}),
            "   f = (\n"
            "//     ~ value [src]\n"
            "     1);\n");
}

TEST(RenderSourceAnnotationsTest, TabsAreKept) {
  std::vector<SourceAnnotation> annotations = {
      {.group = "value", .start = 1, .end = 2, .text = "[src]"},
  };
  EXPECT_EQ(RenderSourceAnnotations(u"\ta;\n", annotations, {}),
            "   \ta;\n"
            "// \t~ value [src]\n");
}

TEST(RenderSourceAnnotationsTest, OutOfRangeAnnotationsAreIgnored) {
  std::vector<SourceAnnotation> annotations = {
      {.group = "value", .start = 100, .end = 101, .text = "ignored"},
  };
  EXPECT_EQ(RenderSourceAnnotations(u"a;", annotations, {}), "   a;\n");
}

}  // namespace
}  // namespace maldoca
