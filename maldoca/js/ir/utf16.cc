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

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/ConvertUTF.h"
#include "absl/strings/string_view.h"

namespace maldoca {
namespace {

// LINT.IfChange(maldoca_utf8_to_utf16_lossy_ffi)
extern "C" {
size_t maldoca_utf8_to_utf16_lossy(const uint8_t* src, size_t src_len,
                                   char16_t* dst, size_t dst_cap);
}
// LINT.ThenChange(utf16.rs:maldoca_utf8_to_utf16_lossy_ffi)

// Lossy UTF-8 -> UTF-16 decoding via Rust's `utf8_chunks()` (matching
// `String::from_utf8_lossy` and Node.js). Every UTF-8 byte produces at most
// one UTF-16 code unit, so `src.size()` is always a sufficient output bound.
std::u16string Utf8ToUtf16Lossy(absl::string_view src) {
  std::u16string out(src.size(), u'\0');
  size_t len =
      maldoca_utf8_to_utf16_lossy(reinterpret_cast<const uint8_t*>(src.data()),
                                  src.size(), out.data(), out.size());
  out.resize(len);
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
