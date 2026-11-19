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

#include "maldoca/js/ir/utf16.h"

#include <algorithm>
#include <cstddef>
#include <string>
#include <string_view>

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/ConvertUTF.h"
#include "absl/strings/string_view.h"

namespace maldoca {
namespace {

constexpr llvm::UTF16 kReplacementChar = 0xFFFD;

// Lossy UTF-8 -> UTF-16 decoding following Unicode maximal-subpart replacement
// (matching Rust's `String::from_utf8_lossy` and Node.js UTF-8 decoding).
void Utf8ToUtf16Lossy(absl::string_view src,
                      llvm::SmallVectorImpl<llvm::UTF16>& dst) {
  const auto* src_ptr = reinterpret_cast<const llvm::UTF8*>(src.data());
  const auto* src_end = src_ptr + src.size();
  // Every UTF-8 byte sequence produces at most 1 UTF-16 code unit per byte
  // (1-byte -> 1, 2/3-byte -> 1, 4-byte -> 2, invalid subpart >=1 byte -> 1).
  dst.clear();
  dst.resize(src.size());
  llvm::UTF16* dst_start = dst.data();
  llvm::UTF16* dst_ptr = dst_start;
  llvm::UTF16* dst_end = dst_start + dst.size();

  while (src_ptr < src_end) {
    llvm::ConversionResult res = llvm::ConvertUTF8toUTF16(
        &src_ptr, src_end, &dst_ptr, dst_end, llvm::strictConversion);
    if (res == llvm::conversionOK) {
      break;
    }
    unsigned skip =
        llvm::findMaximalSubpartOfIllFormedUTF8Sequence(src_ptr, src_end);
    src_ptr += std::max(skip, 1u);
    *dst_ptr++ = kReplacementChar;
  }
  dst.truncate(static_cast<size_t>(dst_ptr - dst_start));
}

}  // namespace

std::u16string Utf8ToUtf16(absl::string_view src) {
  llvm::StringRef src_ref(src.data(), src.size());
  llvm::SmallVector<llvm::UTF16, 1024> dst;
  if (!llvm::convertUTF8ToUTF16String(src_ref, dst)) {
    Utf8ToUtf16Lossy(src, dst);
  }
  return std::u16string(dst.begin(), dst.end());
}

std::string Utf16ToUtf8(std::u16string_view src) {
  llvm::ArrayRef<llvm::UTF16> src_ref(
      reinterpret_cast<const llvm::UTF16*>(src.data()), src.size());
  std::string dst;
  if (!llvm::convertUTF16ToUTF8String(src_ref, dst)) {
    return "";
  }
  return dst;
}

}  // namespace maldoca
