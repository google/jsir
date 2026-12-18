# Copyright 2025 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Source map model."""

import dataclasses


@dataclasses.dataclass(frozen=True, slots=True)
class SourceMap:
  """Raw v3 JavaScript source map with VLQ-encoded mappings.

  Attributes:
    version: Source map format version (always 3).
    names: Symbol names indexed by VLQ segments in `mappings`.
    sources: Original source paths or identifiers, with `None` for unattributed
      entries.
    mappings: Base64-VLQ encoded coordinate mapping string.
  """

  version: int
  names: list[str]
  sources: list[str | None]
  mappings: str


@dataclasses.dataclass(frozen=True, slots=True)
class DecodedMapping:
  """Single decoded source-map coordinate mapping.

  Attributes:
    generated_line: 1-based line number in the generated JavaScript code.
    generated_column: 0-based column offset in the generated JavaScript code.
    original_line: 1-based line number in the original source, or `None` when
      the generated token has no original position mapping.
    original_column: 0-based column offset in the original source, or `None`
      when the generated token has no original position mapping.
    source: Path or identifier of the original source file, or `None` when the
      token is unmapped or lacks an attributed source.
    name: Original identifier name from `SourceMap.names`, or `None` when no
      symbol name applies to the mapping.
  """

  generated_line: int
  generated_column: int
  original_line: int | None
  original_column: int | None
  source: str | None
  name: str | None
