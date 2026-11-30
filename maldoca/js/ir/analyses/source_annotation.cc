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

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_join.h"
#include "absl/types/span.h"
#include "maldoca/js/ir/utf16.h"

namespace maldoca {
namespace {

// Printed before each code line, so that markers can point at column 0.
constexpr std::string_view kGutter = "   ";

// A marker on an annotation line, with the texts that share it.
struct Mark {
  int64_t start;
  int64_t width;
  bool is_span;
  std::vector<std::string> texts;
};

// One annotation line.
struct Row {
  std::string group;
  std::vector<Mark> marks;
};

// Returns the groups in printing order: `group_order` first, then the other
// groups in the order they first appear.
std::vector<std::string> GetGroupOrder(
    absl::Span<const SourceAnnotation> annotations,
    absl::Span<const std::string> group_order) {
  std::vector<std::string> groups(group_order.begin(), group_order.end());
  for (const SourceAnnotation& annotation : annotations) {
    if (!absl::c_linear_search(groups, annotation.group)) {
      groups.push_back(annotation.group);
    }
  }
  return groups;
}

// Puts the annotations of one code line on annotation lines.
std::vector<Row> BuildRows(std::vector<const SourceAnnotation*> annotations,
                           int64_t line_start, int64_t line_length,
                           absl::Span<const std::string> groups) {
  auto width_of = [&](const SourceAnnotation& annotation) -> int64_t {
    if (!annotation.end.has_value()) {
      return 1;
    }
    return std::max<int64_t>(
        1,
        std::min(*annotation.end, line_start + line_length) - annotation.start);
  };

  // `stable_sort` keeps annotations at the same offset in their input order.
  absl::c_stable_sort(annotations,
                      [](const SourceAnnotation* a, const SourceAnnotation* b) {
                        return a->start < b->start;
                      });

  std::vector<Row> rows;
  for (const std::string& group : groups) {
    std::vector<Row> group_rows;
    for (const SourceAnnotation* annotation : annotations) {
      if (annotation->group != group) {
        continue;
      }
      int64_t width = width_of(*annotation);
      bool is_span = annotation->end.has_value();

      // Annotations on the same range share a marker.
      Mark* shared = nullptr;
      for (Row& row : group_rows) {
        for (Mark& mark : row.marks) {
          if (mark.start == annotation->start && mark.width == width &&
              mark.is_span == is_span) {
            shared = &mark;
          }
        }
      }
      if (shared != nullptr) {
        shared->texts.push_back(annotation->text);
        continue;
      }

      // Otherwise, use the first line where the marker does not overlap.
      Row* free_row = nullptr;
      for (Row& row : group_rows) {
        bool overlaps = absl::c_any_of(row.marks, [&](const Mark& mark) {
          return !(mark.start + mark.width <= annotation->start ||
                   annotation->start + width <= mark.start);
        });
        if (!overlaps) {
          free_row = &row;
          break;
        }
      }
      if (free_row == nullptr) {
        group_rows.push_back(Row{.group = group, .marks = {}});
        free_row = &group_rows.back();
      }
      free_row->marks.push_back(Mark{.start = annotation->start,
                                     .width = width,
                                     .is_span = is_span,
                                     .texts = {annotation->text}});
    }
    for (Row& row : group_rows) {
      absl::c_stable_sort(row.marks, [](const Mark& a, const Mark& b) {
        return a.start < b.start;
      });
      rows.push_back(std::move(row));
    }
  }
  return rows;
}

}  // namespace

std::string RenderSourceAnnotations(
    std::u16string_view source, absl::Span<const SourceAnnotation> annotations,
    absl::Span<const std::string> group_order) {
  // Split the source into lines, and record the offset where each line starts.
  std::vector<std::u16string_view> lines;
  std::vector<int64_t> line_starts;
  size_t pos = 0;
  while (true) {
    size_t newline = source.find(u'\n', pos);
    line_starts.push_back(static_cast<int64_t>(pos));
    if (newline == std::u16string_view::npos) {
      lines.push_back(source.substr(pos));
      break;
    }
    lines.push_back(source.substr(pos, newline - pos));
    pos = newline + 1;
  }

  // Group the annotations by the line where they start.
  std::vector<std::vector<const SourceAnnotation*>> annotations_by_line(
      lines.size());
  for (const SourceAnnotation& annotation : annotations) {
    if (annotation.start < 0 ||
        annotation.start > static_cast<int64_t>(source.size())) {
      continue;
    }
    auto it = absl::c_upper_bound(line_starts, annotation.start);
    size_t line = static_cast<size_t>(it - line_starts.begin()) - 1;
    annotations_by_line[line].push_back(&annotation);
  }

  std::vector<std::string> groups = GetGroupOrder(annotations, group_order);

  std::vector<std::string> out;
  for (size_t i = 0; i < lines.size(); ++i) {
    std::u16string_view line = lines[i];
    out.push_back(line.empty() ? "" : absl::StrCat(kGutter, Utf16ToUtf8(line)));
    if (annotations_by_line[i].empty()) {
      continue;
    }
    for (const Row& row :
         BuildRows(annotations_by_line[i], line_starts[i],
                   static_cast<int64_t>(line.size()), groups)) {
      std::string text;
      for (const Mark& mark : row.marks) {
        int64_t column = mark.start - line_starts[i];
        // Pad up to the marker. Keep tabs from the code line, so that the
        // marker stays aligned.
        for (int64_t c = static_cast<int64_t>(text.size()); c < column; ++c) {
          text.push_back(
              c < static_cast<int64_t>(line.size()) && line[c] == u'\t' ? '\t'
                                                                        : ' ');
        }
        text.append(mark.width, mark.is_span ? '~' : '^');
      }
      std::vector<std::string> labels;
      labels.reserve(row.marks.size());
      for (const Mark& mark : row.marks) {
        labels.push_back(absl::StrJoin(mark.texts, ", "));
      }
      out.push_back(absl::StrCat("// ", text, " ", row.group, " ",
                                 absl::StrJoin(labels, ", ")));
    }
  }

  // End with exactly one newline.
  while (!out.empty() && out.back().empty()) {
    out.pop_back();
  }
  return absl::StrCat(absl::StrJoin(out, "\n"), "\n");
}

}  // namespace maldoca
