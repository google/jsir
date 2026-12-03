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

use std::mem::{self, MaybeUninit};
use std::slice;

/// Lossily decodes UTF-8 bytes into UTF-16 code units using Unicode
/// maximal-subpart `U+FFFD` replacement (matching `String::from_utf8_lossy`
/// and Node.js), writing at most `dst_cap` code units into `dst`.
///
/// Every UTF-8 byte produces at most one UTF-16 code unit, so `dst_cap >=
/// src_len` always suffices without truncation. When `dst_cap` is smaller,
/// decoding stops before writing a character whose UTF-16 encoding would not
/// fit (avoiding unpaired surrogates). Returns the number of UTF-16 code units
/// written.
///
/// # Safety
/// - If `src_len > 0`, `src` must be non-null and valid for reads of `src_len`
///   bytes, and `src_len <= isize::MAX as usize`.
/// - If `dst_cap > 0`, `dst` must be non-null, properly aligned for `u16`, and
///   valid for writes of `dst_cap` `u16`s (need not be initialized), with
///   `dst_cap <= (isize::MAX as usize) / mem::size_of::<u16>()`.
/// - `src` and `dst` must not overlap.
// LINT.IfChange(maldoca_utf8_to_utf16_lossy_ffi)
#[no_mangle]
pub unsafe extern "C" fn maldoca_utf8_to_utf16_lossy(
    src: *const u8,
    src_len: usize,
    dst: *mut u16,
    dst_cap: usize,
) -> usize {
    // LINT.ThenChange(utf16.cc:maldoca_utf8_to_utf16_lossy_ffi)
    if src_len == 0
        || src.is_null()
        || src_len > isize::MAX as usize
        || dst_cap == 0
        || dst.is_null()
        || !dst.is_aligned()
        || dst_cap > (isize::MAX as usize) / mem::size_of::<u16>()
    {
        return 0;
    }
    // SAFETY: Validated non-null, aligned, and within `isize::MAX` byte bounds
    // above; caller guarantees read/write validity and non-overlap. Using
    // `MaybeUninit<u16>` allows `dst` to point to uninitialized memory.
    let input = unsafe { slice::from_raw_parts(src, src_len) };
    let output = unsafe { slice::from_raw_parts_mut(dst.cast::<MaybeUninit<u16>>(), dst_cap) };

    let mut written = 0;
    let mut utf16_char_buf = [0u16; 2];
    for chunk in input.utf8_chunks() {
        for ch in chunk.valid().chars() {
            let encoded = ch.encode_utf16(&mut utf16_char_buf);
            if written + encoded.len() > output.len() {
                return written;
            }
            for &u in encoded.iter() {
                output[written].write(u);
                written += 1;
            }
        }
        if !chunk.invalid().is_empty() {
            if written >= output.len() {
                return written;
            }
            output[written].write(0xFFFD);
            written += 1;
        }
    }
    written
}

#[cfg(test)]
mod tests {
    use super::*;

    fn decode(bytes: &[u8]) -> Vec<u16> {
        let mut out = vec![MaybeUninit::<u16>::uninit(); bytes.len()];
        // SAFETY: `bytes` and `out` are valid, aligned, non-overlapping slices.
        let n = unsafe {
            maldoca_utf8_to_utf16_lossy(
                bytes.as_ptr(),
                bytes.len(),
                out.as_mut_ptr().cast::<u16>(),
                out.len(),
            )
        };
        // SAFETY: `maldoca_utf8_to_utf16_lossy` initialized the first `n` slots.
        out[..n].iter().map(|slot| unsafe { slot.assume_init() }).collect()
    }

    #[test]
    fn test_lossy_latin1_and_surrogate_pair() {
        let input = b"caf\xe9 \xc3\xa9 \xe4\xb8\xad \xf0\x9f\x98\x80";
        let expected: Vec<u16> = "caf\u{FFFD} \u{00E9} \u{4E2D} \u{1F600}".encode_utf16().collect();
        assert_eq!(decode(input), expected);
    }

    #[test]
    fn test_truncated_sequences_maximal_subpart() {
        assert_eq!(decode(b"\xc3"), vec![0xFFFD]);
        assert_eq!(decode(b"\xe4\xb8"), vec![0xFFFD]);
        assert_eq!(decode(b"\xf0\x9f\x98"), vec![0xFFFD]);
        assert_eq!(decode(b"\xf0\x9f"), vec![0xFFFD]);
        assert_eq!(decode(b"\xff\xff\xff"), vec![0xFFFD, 0xFFFD, 0xFFFD]);
    }

    #[test]
    fn test_empty_small_cap_and_no_unpaired_surrogate() {
        assert_eq!(decode(b""), Vec::<u16>::new());
        let mut small = [0u16; 2];
        // SAFETY: Valid non-overlapping buffers.
        let n = unsafe { maldoca_utf8_to_utf16_lossy(b"abcd".as_ptr(), 4, small.as_mut_ptr(), 2) };
        assert_eq!(n, 2);
        assert_eq!(small, [b'a' as u16, b'b' as u16]);

        // Capacity 2 for "a" (1 unit) + U+1F600 (2 units) must stop at 1 unit
        // rather than emitting an unpaired high surrogate.
        let emoji = "a\u{1F600}".as_bytes();
        let mut buf = [0u16; 2];
        // SAFETY: Valid non-overlapping buffers.
        let written = unsafe {
            maldoca_utf8_to_utf16_lossy(emoji.as_ptr(), emoji.len(), buf.as_mut_ptr(), buf.len())
        };
        assert_eq!(written, 1);
        assert_eq!(buf[0], b'a' as u16);
    }
}
