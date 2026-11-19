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

#include <array>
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

// Lossy UTF-8 -> UTF-16 decoding via LLVM's `ConvertUTF8toUTF32(...,
// lenientConversion)`, which applies Unicode maximal-subpart `U+FFFD`
// replacement (matching Rust's `String::from_utf8_lossy` and Node.js) without
// requiring `findMaximalSubpartOfIllFormedUTF8Sequence` to be exported in older
// LLVM headers.
std::u16string Utf8ToUtf16Lossy(absl::string_view src) {
  // 1024-codepoint chunk + 8-slot guard margin because LLVM's lenient
  // `ConvertUTF8toUTF32` writes `UNI_REPLACEMENT_CHAR` for truncated tail bytes
  // before checking `target >= targetEnd`.
  std::array<llvm::UTF32, 1032> utf32_buf;
  std::array<llvm::UTF16, 2064> utf16_buf;

  std::u16string out;
  out.reserve(src.size());

  const auto* src_ptr = reinterpret_cast<const llvm::UTF8*>(src.data());
  const auto* src_end = src_ptr + src.size();

  while (src_ptr < src_end) {
    llvm::UTF32* utf32_ptr = utf32_buf.data();
    llvm::ConvertUTF8toUTF32(&src_ptr, src_end, &utf32_ptr, &utf32_buf[1024],
                             llvm::lenientConversion);
    const llvm::UTF32* utf32_read = utf32_buf.data();
    llvm::UTF16* utf16_ptr = utf16_buf.data();
    llvm::ConvertUTF32toUTF16(&utf32_read, utf32_ptr, &utf16_ptr,
                              utf16_buf.end(), llvm::strictConversion);
    out.append(utf16_buf.data(), utf16_ptr);
  }
  return out;
}

}  // namespace

std::u16string Utf8ToUtf16(absl::string_view src) {
  {
    llvm::StringRef src_ref(src.data(), src.size());
    llvm::SmallVector<llvm::UTF16, 1024> dst;
    if (llvm::convertUTF8ToUTF16String(src_ref, dst)) {
      return std::u16string(dst.begin(), dst.end());
    }
  }
  return Utf8ToUtf16Lossy(src);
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
