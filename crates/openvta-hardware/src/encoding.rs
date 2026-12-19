// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Lei Meng

//! Base64 and UTF-16LE helpers used to talk to PowerShell safely.
//!
//! The PowerShell system query is passed as an `-EncodedCommand` (UTF-16LE
//! bytes, base64 encoded) so that script text never has to survive command-line
//! quoting. Its stdout is base64-encoded UTF-8 JSON, which keeps the transport
//! pure ASCII and independent of the console code page.

const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

/// Encodes `bytes` as standard, padded Base64.
pub(crate) fn base64_encode(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b0 = u32::from(chunk[0]);
        let b1 = chunk.get(1).copied().map(u32::from).unwrap_or(0);
        let b2 = chunk.get(2).copied().map(u32::from).unwrap_or(0);
        let triple = (b0 << 16) | (b1 << 8) | b2;

        out.push(char::from(ALPHABET[((triple >> 18) & 0x3F) as usize]));
        out.push(char::from(ALPHABET[((triple >> 12) & 0x3F) as usize]));
        if chunk.len() > 1 {
            out.push(char::from(ALPHABET[((triple >> 6) & 0x3F) as usize]));
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(char::from(ALPHABET[(triple & 0x3F) as usize]));
        } else {
            out.push('=');
        }
    }
    out
}

/// Decodes standard, padded Base64; ASCII whitespace in the input is ignored.
pub(crate) fn base64_decode(input: &str) -> Result<Vec<u8>, String> {
    let chars: Vec<u8> = input
        .bytes()
        .filter(|byte| !byte.is_ascii_whitespace())
        .collect();
    if chars.is_empty() {
        return Ok(Vec::new());
    }
    if chars.len() % 4 != 0 {
        return Err(format!("Base64 长度 {} 不是 4 的倍数", chars.len()));
    }

    let chunk_count = chars.len() / 4;
    let mut out = Vec::with_capacity(chunk_count * 3);
    for (chunk_index, chunk) in chars.chunks(4).enumerate() {
        let is_last = chunk_index + 1 == chunk_count;
        let mut values = [0u8; 4];
        let mut padding = 0usize;
        for (position, &byte) in chunk.iter().enumerate() {
            if byte == b'=' {
                if !is_last || position < 2 {
                    return Err("Base64 填充字符 '=' 的位置非法".to_owned());
                }
                padding += 1;
                values[position] = 0;
            } else {
                if padding > 0 {
                    return Err("Base64 填充字符 '=' 后不能再出现数据字符".to_owned());
                }
                values[position] = match byte {
                    b'A'..=b'Z' => byte - b'A',
                    b'a'..=b'z' => byte - b'a' + 26,
                    b'0'..=b'9' => byte - b'0' + 52,
                    b'+' => 62,
                    b'/' => 63,
                    other => {
                        return Err(format!("Base64 中出现非法字符 '{}'", char::from(other)));
                    }
                };
            }
        }
        if padding > 2 {
            return Err("Base64 填充字符过多".to_owned());
        }

        let triple = (u32::from(values[0]) << 18)
            | (u32::from(values[1]) << 12)
            | (u32::from(values[2]) << 6)
            | u32::from(values[3]);
        out.push((triple >> 16) as u8);
        if padding < 2 {
            out.push((triple >> 8) as u8);
        }
        if padding == 0 {
            out.push(triple as u8);
        }
    }
    Ok(out)
}

/// Encodes `text` as UTF-16LE bytes, the encoding expected by PowerShell's
/// `-EncodedCommand`.
pub(crate) fn utf16le_bytes(text: &str) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(text.len() * 2);
    for unit in text.encode_utf16() {
        bytes.extend_from_slice(&unit.to_le_bytes());
    }
    bytes
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn base64_encodes_known_vectors() {
        assert_eq!(base64_encode(b""), "");
        assert_eq!(base64_encode(b"f"), "Zg==");
        assert_eq!(base64_encode(b"fo"), "Zm8=");
        assert_eq!(base64_encode(b"foo"), "Zm9v");
        assert_eq!(base64_encode(b"foob"), "Zm9vYg==");
        assert_eq!(base64_encode(b"fooba"), "Zm9vYmE=");
        assert_eq!(base64_encode(b"foobar"), "Zm9vYmFy");
        assert_eq!(base64_encode(&[0xFB, 0xFF, 0xBF]), "+/+/");
    }

    #[test]
    fn base64_decodes_known_vectors() {
        assert_eq!(base64_decode("").unwrap(), b"");
        assert_eq!(base64_decode("Zg==").unwrap(), b"f");
        assert_eq!(base64_decode("Zm8=").unwrap(), b"fo");
        assert_eq!(base64_decode("Zm9v").unwrap(), b"foo");
        assert_eq!(base64_decode("Zm9vYmFy").unwrap(), b"foobar");
        assert_eq!(base64_decode(" +/+/ \r\n").unwrap(), &[0xFB, 0xFF, 0xBF]);
    }

    #[test]
    fn base64_round_trips_arbitrary_bytes() {
        for length in 0..=64usize {
            let bytes: Vec<u8> = (0..length).map(|i| (i * 37 + 11) as u8).collect();
            let encoded = base64_encode(&bytes);
            assert_eq!(base64_decode(&encoded).unwrap(), bytes, "length {length}");
        }
    }

    #[test]
    fn base64_rejects_malformed_input() {
        for invalid in [
            "A", "AB", "ABC", "ABCDE", "Zg=", "Z===", "====", "Zg==Zg==", "Zm9v!A==", "=AAA",
            "AA=A",
        ] {
            assert!(base64_decode(invalid).is_err(), "should reject {invalid:?}");
        }
    }

    #[test]
    fn utf16le_encoding_matches_powershell_expectations() {
        assert_eq!(utf16le_bytes(""), Vec::<u8>::new());
        assert_eq!(utf16le_bytes("A"), vec![0x41, 0x00]);
        assert_eq!(utf16le_bytes("AB"), vec![0x41, 0x00, 0x42, 0x00]);
        // Chinese character U+4E2D and an emoji (surrogate pair) round-trip
        // through UTF-16 code units.
        let encoded = utf16le_bytes("中😀");
        assert_eq!(encoded.len(), 2 * (1 + 2));
        assert_eq!(&encoded[0..2], &[0x2D, 0x4E]);
        let units: Vec<u16> = encoded
            .chunks_exact(2)
            .map(|pair| u16::from_le_bytes([pair[0], pair[1]]))
            .collect();
        assert_eq!(String::from_utf16(&units).unwrap(), "中😀");
    }

    #[test]
    fn base64_of_utf16le_script_is_ascii() {
        let encoded = base64_encode(&utf16le_bytes(
            "Get-CimInstance -ClassName Win32_OperatingSystem",
        ));
        assert!(encoded.is_ascii());
        assert_eq!(
            String::from_utf16(
                &base64_decode(&encoded)
                    .unwrap()
                    .chunks_exact(2)
                    .map(|pair| u16::from_le_bytes([pair[0], pair[1]]))
                    .collect::<Vec<_>>()
            )
            .unwrap(),
            "Get-CimInstance -ClassName Win32_OperatingSystem"
        );
    }
}
