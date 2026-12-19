// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Lei Meng

//! Minimal JSON helpers for the hardware probe.
//!
//! OpenVTA P0 has a strict zero-dependency policy, so this module implements
//! only what the hardware crate needs:
//!
//! * parsing the small UTF-8 JSON object emitted by the PowerShell system
//!   query ([`parse`]);
//! * escaping strings and building objects for [`HardwareSnapshot::to_json`].
//!
//! [`HardwareSnapshot::to_json`]: crate::HardwareSnapshot::to_json

use std::collections::BTreeMap;
use std::fmt;

/// A JSON value produced by the small parser below.
///
/// Numbers are stored as `f64`. The PowerShell system query only emits
/// integers far below 2^53, so no precision is lost in practice.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum JsonValue {
    Null,
    Bool(bool),
    Number(f64),
    String(String),
    Array(Vec<JsonValue>),
    Object(BTreeMap<String, JsonValue>),
}

impl JsonValue {
    pub(crate) fn as_object(&self) -> Option<&BTreeMap<String, JsonValue>> {
        match self {
            Self::Object(map) => Some(map),
            _ => None,
        }
    }

    pub(crate) fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(value) => Some(value),
            _ => None,
        }
    }

    /// Returns the value as a non-negative integer, if it is exactly
    /// representable as `u64`.
    pub(crate) fn as_u64(&self) -> Option<u64> {
        match self {
            Self::Number(value)
                if value.is_finite()
                    && *value >= 0.0
                    && value.fract() == 0.0
                    && *value <= u64::MAX as f64 =>
            {
                Some(*value as u64)
            }
            _ => None,
        }
    }
}

/// Error returned by [`parse`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct JsonError {
    position: usize,
    message: String,
}

impl fmt::Display for JsonError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}（字符位置 {}）", self.message, self.position)
    }
}

/// Parses exactly one JSON value and rejects trailing non-whitespace input.
pub(crate) fn parse(input: &str) -> Result<JsonValue, JsonError> {
    let mut parser = Parser {
        chars: input.chars().collect(),
        index: 0,
    };
    parser.skip_whitespace();
    let value = parser.parse_value()?;
    parser.skip_whitespace();
    if parser.index != parser.chars.len() {
        return Err(parser.error("JSON 末尾存在多余字符"));
    }
    Ok(value)
}

struct Parser {
    chars: Vec<char>,
    index: usize,
}

impl Parser {
    fn error(&self, message: impl Into<String>) -> JsonError {
        JsonError {
            position: self.index,
            message: message.into(),
        }
    }

    fn peek(&self) -> Option<char> {
        self.chars.get(self.index).copied()
    }

    fn next(&mut self) -> Option<char> {
        let ch = self.peek()?;
        self.index += 1;
        Some(ch)
    }

    fn skip_whitespace(&mut self) {
        while matches!(self.peek(), Some(' ' | '\t' | '\n' | '\r')) {
            self.index += 1;
        }
    }

    fn expect(&mut self, expected: char) -> Result<(), JsonError> {
        match self.next() {
            Some(ch) if ch == expected => Ok(()),
            Some(_) => Err(self.error(format!("期望字符 '{expected}'"))),
            None => Err(self.error(format!("JSON 意外结束，期望字符 '{expected}'"))),
        }
    }

    fn parse_value(&mut self) -> Result<JsonValue, JsonError> {
        match self.peek() {
            Some('{') => self.parse_object(),
            Some('[') => self.parse_array(),
            Some('"') => self.parse_string().map(JsonValue::String),
            Some('t') => {
                self.parse_literal("true")?;
                Ok(JsonValue::Bool(true))
            }
            Some('f') => {
                self.parse_literal("false")?;
                Ok(JsonValue::Bool(false))
            }
            Some('n') => {
                self.parse_literal("null")?;
                Ok(JsonValue::Null)
            }
            Some('-' | '0'..='9') => self.parse_number(),
            Some(other) => Err(self.error(format!("无法识别的 JSON 值起始字符 '{other}'"))),
            None => Err(self.error("JSON 意外结束")),
        }
    }

    fn parse_literal(&mut self, literal: &str) -> Result<(), JsonError> {
        for expected in literal.chars() {
            match self.next() {
                Some(ch) if ch == expected => {}
                _ => return Err(self.error(format!("非法 JSON 字面量，期望 `{literal}`"))),
            }
        }
        Ok(())
    }

    fn parse_object(&mut self) -> Result<JsonValue, JsonError> {
        self.expect('{')?;
        let mut map = BTreeMap::new();
        self.skip_whitespace();
        if self.peek() == Some('}') {
            self.index += 1;
            return Ok(JsonValue::Object(map));
        }
        loop {
            self.skip_whitespace();
            if self.peek() != Some('"') {
                return Err(self.error("JSON 对象的键必须是字符串"));
            }
            let key = self.parse_string()?;
            self.skip_whitespace();
            self.expect(':')?;
            self.skip_whitespace();
            let value = self.parse_value()?;
            map.insert(key, value);
            self.skip_whitespace();
            match self.next() {
                Some(',') => continue,
                Some('}') => break,
                Some(_) => return Err(self.error("JSON 对象中缺少 ',' 或 '}'")),
                None => return Err(self.error("JSON 对象意外结束")),
            }
        }
        Ok(JsonValue::Object(map))
    }

    fn parse_array(&mut self) -> Result<JsonValue, JsonError> {
        self.expect('[')?;
        let mut items = Vec::new();
        self.skip_whitespace();
        if self.peek() == Some(']') {
            self.index += 1;
            return Ok(JsonValue::Array(items));
        }
        loop {
            self.skip_whitespace();
            items.push(self.parse_value()?);
            self.skip_whitespace();
            match self.next() {
                Some(',') => continue,
                Some(']') => break,
                Some(_) => return Err(self.error("JSON 数组中缺少 ',' 或 ']'")),
                None => return Err(self.error("JSON 数组意外结束")),
            }
        }
        Ok(JsonValue::Array(items))
    }

    fn parse_string(&mut self) -> Result<String, JsonError> {
        self.expect('"')?;
        let mut out = String::new();
        loop {
            let Some(ch) = self.next() else {
                return Err(self.error("JSON 字符串未闭合"));
            };
            match ch {
                '"' => return Ok(out),
                '\\' => {
                    let Some(escape) = self.next() else {
                        return Err(self.error("JSON 字符串转义序列不完整"));
                    };
                    match escape {
                        '"' => out.push('"'),
                        '\\' => out.push('\\'),
                        '/' => out.push('/'),
                        'b' => out.push('\u{08}'),
                        'f' => out.push('\u{0c}'),
                        'n' => out.push('\n'),
                        'r' => out.push('\r'),
                        't' => out.push('\t'),
                        'u' => out.push(self.parse_unicode_escape()?),
                        other => {
                            return Err(self.error(format!("非法 JSON 转义字符 '\\{other}'")));
                        }
                    }
                }
                ch if (ch as u32) < 0x20 => {
                    return Err(self.error("JSON 字符串中出现未转义的控制字符"));
                }
                other => out.push(other),
            }
        }
    }

    fn parse_hex4(&mut self) -> Result<u16, JsonError> {
        let mut value: u16 = 0;
        for _ in 0..4 {
            let Some(ch) = self.next() else {
                return Err(self.error("JSON \\u 转义序列不完整"));
            };
            let Some(digit) = ch.to_digit(16) else {
                return Err(self.error(format!("非法 JSON \\u 十六进制字符 '{ch}'")));
            };
            value = (value << 4) | digit as u16;
        }
        Ok(value)
    }

    fn parse_unicode_escape(&mut self) -> Result<char, JsonError> {
        let first = self.parse_hex4()?;
        let code_point = if (0xD800..=0xDBFF).contains(&first) {
            // High surrogate: a low surrogate must follow as `\uXXXX`.
            if self.next() != Some('\\') || self.next() != Some('u') {
                return Err(self.error("JSON 高代理项后缺少低代理项"));
            }
            let second = self.parse_hex4()?;
            if !(0xDC00..=0xDFFF).contains(&second) {
                return Err(self.error("JSON 低代理项非法"));
            }
            (0x1_0000u32) + (((first as u32) - 0xD800) << 10) + ((second as u32) - 0xDC00)
        } else if (0xDC00..=0xDFFF).contains(&first) {
            return Err(self.error("JSON 出现孤立的低代理项"));
        } else {
            u32::from(first)
        };
        char::from_u32(code_point).ok_or_else(|| self.error("JSON \\u 转义不是合法的 Unicode 标量"))
    }

    fn parse_number(&mut self) -> Result<JsonValue, JsonError> {
        let start = self.index;
        if self.peek() == Some('-') {
            self.index += 1;
        }

        // JSON forbids leading zeros: either a single `0` or `[1-9][0-9]*`.
        match self.peek() {
            Some('0') => self.index += 1,
            Some('1'..='9') => {
                while matches!(self.peek(), Some('0'..='9')) {
                    self.index += 1;
                }
            }
            _ => return Err(self.error("JSON 数字缺少整数部分")),
        }
        if self.peek() == Some('.') {
            self.index += 1;
            let fraction_start = self.index;
            while matches!(self.peek(), Some('0'..='9')) {
                self.index += 1;
            }
            if self.index == fraction_start {
                return Err(self.error("JSON 数字的小数点后缺少数字"));
            }
        }
        if matches!(self.peek(), Some('e' | 'E')) {
            self.index += 1;
            if matches!(self.peek(), Some('+' | '-')) {
                self.index += 1;
            }
            let exponent_start = self.index;
            while matches!(self.peek(), Some('0'..='9')) {
                self.index += 1;
            }
            if self.index == exponent_start {
                return Err(self.error("JSON 数字的指数部分缺少数字"));
            }
        }

        let text: String = self.chars[start..self.index].iter().collect();
        let value: f64 = text
            .parse()
            .map_err(|_| self.error(format!("无法解析 JSON 数字 `{text}`")))?;
        if !value.is_finite() {
            return Err(self.error(format!("JSON 数字超出可表示范围 `{text}`")));
        }
        Ok(JsonValue::Number(value))
    }
}

/// Returns `value` as a quoted JSON string with all required escapes applied.
///
/// Non-ASCII characters are emitted as UTF-8 (valid JSON); control characters
/// below `U+0020`, quote and backslash are escaped.
pub(crate) fn quote(value: &str) -> String {
    let mut out = String::with_capacity(value.len() + 2);
    out.push('"');
    for ch in value.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0c}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            ch if (ch as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", ch as u32));
            }
            ch => out.push(ch),
        }
    }
    out.push('"');
    out
}

/// Builds a compact JSON object one member at a time, preserving insertion
/// order. Used instead of a generic DOM so field order follows the contract in
/// `docs/architecture.md`.
pub(crate) struct ObjectWriter {
    buffer: String,
    first: bool,
}

impl ObjectWriter {
    pub(crate) fn new() -> Self {
        Self {
            buffer: String::from("{"),
            first: true,
        }
    }

    fn key(&mut self, key: &str) {
        if !self.first {
            self.buffer.push(',');
        }
        self.first = false;
        self.buffer.push_str(&quote(key));
        self.buffer.push(':');
    }

    /// Appends a member whose value is already valid JSON text.
    pub(crate) fn raw(&mut self, key: &str, raw_json: &str) {
        self.key(key);
        self.buffer.push_str(raw_json);
    }

    pub(crate) fn string(&mut self, key: &str, value: &str) {
        self.raw(key, &quote(value));
    }

    pub(crate) fn opt_string(&mut self, key: &str, value: Option<&str>) {
        match value {
            Some(value) => self.string(key, value),
            None => self.raw(key, "null"),
        }
    }

    pub(crate) fn u64(&mut self, key: &str, value: u64) {
        self.raw(key, &value.to_string());
    }

    pub(crate) fn finish(mut self) -> String {
        self.buffer.push('}');
        self.buffer
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_the_powershell_system_shape() {
        let text = r#"{"hostname":"DESKTOP-1","os":{"name":"Microsoft Windows 11 企业版","version":"10.0.26300","build":"26300","architecture":"64 位"},"cpu":{"model":"Intel(R) Core(TM) i5-14600KF","physical_cores":14,"logical_cores":20,"max_clock_mhz":3500,"l2_cache_bytes":20971520,"l3_cache_bytes":25165824},"memory":{"total_bytes":34138931200,"available_bytes":18505662464}}"#;
        let value = parse(text).expect("valid JSON");
        let root = value.as_object().expect("root object");
        assert_eq!(
            root.get("hostname").and_then(JsonValue::as_str),
            Some("DESKTOP-1")
        );
        let os = root["os"].as_object().expect("os object");
        assert_eq!(
            os.get("name").and_then(JsonValue::as_str),
            Some("Microsoft Windows 11 企业版")
        );
        let cpu = root["cpu"].as_object().expect("cpu object");
        assert_eq!(cpu["physical_cores"].as_u64(), Some(14));
        assert_eq!(cpu["logical_cores"].as_u64(), Some(20));
        assert_eq!(cpu["l2_cache_bytes"].as_u64(), Some(20_971_520));
        let memory = root["memory"].as_object().expect("memory object");
        assert_eq!(memory["total_bytes"].as_u64(), Some(34_138_931_200));
        assert_eq!(memory["available_bytes"].as_u64(), Some(18_505_662_464));
    }

    #[test]
    fn parses_arrays_literals_and_nested_values() {
        let value = parse(r#"{"a":[1,-2,3.5,1e3,true,false,null],"b":{"c":"d"}}"#).unwrap();
        let root = value.as_object().unwrap();
        let array = match &root["a"] {
            JsonValue::Array(items) => items,
            other => panic!("expected array, got {other:?}"),
        };
        assert_eq!(array[0], JsonValue::Number(1.0));
        assert_eq!(array[1], JsonValue::Number(-2.0));
        assert_eq!(array[2], JsonValue::Number(3.5));
        assert_eq!(array[3], JsonValue::Number(1000.0));
        assert_eq!(array[4], JsonValue::Bool(true));
        assert_eq!(array[5], JsonValue::Bool(false));
        assert_eq!(array[6], JsonValue::Null);
        assert_eq!(root["b"].as_object().unwrap()["c"].as_str(), Some("d"));
    }

    #[test]
    fn parses_empty_object_and_array() {
        assert_eq!(parse("{}").unwrap(), JsonValue::Object(BTreeMap::new()));
        assert_eq!(parse(" [ ] ").unwrap(), JsonValue::Array(Vec::new()));
    }

    #[test]
    fn decodes_string_escapes_and_surrogate_pairs() {
        let value = parse(r#""a\"b\\c\/d\n\t\r\b\f\u4f01\u4e1a\uD83D\uDE00""#).unwrap();
        assert_eq!(value.as_str(), Some("a\"b\\c/d\n\t\r\u{08}\u{0c}企业😀"));
    }

    #[test]
    fn rejects_malformed_documents() {
        for invalid in [
            "",
            "{",
            "{\"a\":}",
            "{\"a\":1,}",
            "{\"a\" 1}",
            "[1,]",
            "{\"a\":1} trailing",
            "\"unterminated",
            "\"bad \\x escape\"",
            "\"bad \\u12 escape\"",
            "\"lone \\uD800 surrogate\"",
            "\"lone \\uDC00 surrogate\"",
            "nul",
            "01x",
            "1.",
            "1e",
            "{\"a\":01}",
        ] {
            assert!(parse(invalid).is_err(), "should reject: {invalid:?}");
        }
    }

    #[test]
    fn u64_accessor_requires_non_negative_integers() {
        let value = parse(r#"{"a":42,"b":4.5,"c":-1,"d":"42","e":1e30}"#).unwrap();
        let root = value.as_object().unwrap();
        assert_eq!(root["a"].as_u64(), Some(42));
        assert_eq!(root["b"].as_u64(), None);
        assert_eq!(root["c"].as_u64(), None);
        assert_eq!(root["d"].as_u64(), None);
        assert_eq!(root["e"].as_u64(), None);
    }

    #[test]
    fn quote_escapes_required_characters_only() {
        assert_eq!(quote("plain"), "\"plain\"");
        assert_eq!(
            quote("quote\" backslash\\ newline\n tab\t"),
            "\"quote\\\" backslash\\\\ newline\\n tab\\t\""
        );
        assert_eq!(quote("\u{08}\u{0c}\r\u{01}"), "\"\\b\\f\\r\\u0001\"");
        assert_eq!(quote("中文 / emoji 😀"), "\"中文 / emoji 😀\"");
    }

    #[test]
    fn quote_output_round_trips_through_the_parser() {
        let original = "line1\nline2\t\"quoted\" \\ 中文 😀 \u{01}";
        let quoted = quote(original);
        let parsed = parse(&quoted).expect("quoted string must be valid JSON");
        assert_eq!(parsed.as_str(), Some(original));
    }

    #[test]
    fn object_writer_preserves_order_and_escapes_values() {
        let mut writer = ObjectWriter::new();
        writer.string("name", "a\"b");
        writer.u64("count", 3);
        writer.opt_string("missing", None);
        writer.opt_string("present", Some("值"));
        writer.raw("nested", "{\"k\":1}");
        assert_eq!(
            writer.finish(),
            r#"{"name":"a\"b","count":3,"missing":null,"present":"值","nested":{"k":1}}"#
        );
    }

    #[test]
    fn json_errors_are_descriptive() {
        let error = parse("{\"a\":}").unwrap_err();
        let message = error.to_string();
        assert!(message.contains("字符位置"), "{message}");
    }
}
