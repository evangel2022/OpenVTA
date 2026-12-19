// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Lei Meng

//! Benchmark record schema shared (field-for-field) with the Python layer.
//!
//! P0 defines the structure, validation rules and JSON serialization only. It
//! does not produce real performance numbers: the Rust side has no benchmark
//! runner and tests only use clearly-labelled mock records. An empty record
//! cannot be marked `completed`, because `completed` requires at least one
//! measured iteration.
//!
//! # JSON contract
//!
//! Key order is fixed and identical to `python/benchmarks/schema.py`:
//! `schema_version`, `name`, `kind`, `status`, `model_id`, `backend`, `device`,
//! `started_at_unix_ms`, `duration_ms`, `warmup_iterations`,
//! `measured_iterations`, `metrics`, `notes`.

use std::collections::BTreeMap;
use std::fmt;

/// Version of the benchmark record schema.
pub const BENCHMARK_SCHEMA_VERSION: u32 = 1;

/// What a benchmark measures.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BenchmarkKind {
    /// Whole pipeline from request to artifact.
    EndToEnd,
    /// A single model generation call.
    Generation,
    /// Host/device data transfer.
    Transfer,
    /// Memory footprint observation.
    Memory,
}

impl BenchmarkKind {
    /// All valid kinds, in JSON spelling order.
    pub const ALL: [Self; 4] = [
        Self::EndToEnd,
        Self::Generation,
        Self::Transfer,
        Self::Memory,
    ];

    /// Returns the JSON string spelling of this kind.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::EndToEnd => "end_to_end",
            Self::Generation => "generation",
            Self::Transfer => "transfer",
            Self::Memory => "memory",
        }
    }

    /// Parses a JSON string spelling; returns `None` for unknown values.
    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "end_to_end" => Some(Self::EndToEnd),
            "generation" => Some(Self::Generation),
            "transfer" => Some(Self::Transfer),
            "memory" => Some(Self::Memory),
            _ => None,
        }
    }
}

/// Whether a benchmark record represents measured, failed or intentionally
/// skipped work.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BenchmarkStatus {
    /// The benchmark ran and produced at least one measured iteration.
    Completed,
    /// The benchmark was attempted and failed.
    Failed,
    /// The benchmark was intentionally not run (for example no GPU).
    Skipped,
}

impl BenchmarkStatus {
    /// All valid statuses, in JSON spelling order.
    pub const ALL: [Self; 3] = [Self::Completed, Self::Failed, Self::Skipped];

    /// Returns the JSON string spelling of this status.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Completed => "completed",
            Self::Failed => "failed",
            Self::Skipped => "skipped",
        }
    }

    /// Parses a JSON string spelling; returns `None` for unknown values.
    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "completed" => Some(Self::Completed),
            "failed" => Some(Self::Failed),
            "skipped" => Some(Self::Skipped),
            _ => None,
        }
    }
}

/// One benchmark observation. See the module docs for the JSON contract.
///
/// All fields are public so callers can build records; [`Self::validate`] (and
/// [`Self::to_json`], which validates first) enforce the invariants.
#[derive(Debug, Clone, PartialEq)]
pub struct BenchmarkRecord {
    /// Schema version; must be [`BENCHMARK_SCHEMA_VERSION`].
    pub schema_version: u32,
    /// Non-empty benchmark name (after trimming).
    pub name: String,
    /// Benchmark category.
    pub kind: BenchmarkKind,
    /// Outcome of the benchmark.
    pub status: BenchmarkStatus,
    /// Model identifier, or `None` when the benchmark is model-independent.
    pub model_id: Option<String>,
    /// Non-empty backend name, for example `"torch"` or `"mock"`.
    pub backend: String,
    /// Non-empty execution device label, for example `"cuda:0"` or `"cpu"`.
    pub device: String,
    /// Start time in milliseconds since the Unix epoch; `0` means unknown.
    pub started_at_unix_ms: u64,
    /// Duration in milliseconds; finite and non-negative.
    pub duration_ms: f64,
    /// Warmup iterations (excluded from metrics).
    pub warmup_iterations: u32,
    /// Measured iterations; at least 1 when `status == Completed`.
    pub measured_iterations: u32,
    /// Metric name to value. Keys are non-empty, values must be finite.
    pub metrics: BTreeMap<String, f64>,
    /// Free-form notes, serialized in order.
    pub notes: Vec<String>,
}

/// Reasons why a [`BenchmarkRecord`] is invalid.
#[derive(Debug, Clone, PartialEq)]
pub enum BenchmarkValidationError {
    /// `schema_version` is not [`BENCHMARK_SCHEMA_VERSION`].
    UnsupportedSchemaVersion {
        /// The version found in the record.
        schema_version: u32,
    },
    /// A required string field is empty or whitespace-only.
    EmptyField {
        /// Name of the offending field (`name`, `backend` or `device`).
        field: &'static str,
    },
    /// `duration_ms` is negative or not finite.
    InvalidDurationMs {
        /// The offending value.
        value: f64,
    },
    /// A metric key is empty or whitespace-only.
    EmptyMetricKey,
    /// A metric value is not finite (`NaN`, `+inf`, `-inf`).
    NonFiniteMetricValue {
        /// The offending metric key.
        key: String,
        /// The offending value.
        value: f64,
    },
    /// A `completed` record must report at least one measured iteration.
    CompletedWithoutMeasurements,
}

impl fmt::Display for BenchmarkValidationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsupportedSchemaVersion { schema_version } => write!(
                f,
                "基准记录 schema_version 不受支持：{schema_version}（期望 {BENCHMARK_SCHEMA_VERSION}）"
            ),
            Self::EmptyField { field } => {
                write!(f, "基准记录字段 `{field}` 去除空白后不能为空")
            }
            Self::InvalidDurationMs { value } => {
                write!(f, "基准记录 duration_ms 必须是有限的非负数，实际为 {value}")
            }
            Self::EmptyMetricKey => write!(f, "基准记录 metrics 的键不能为空"),
            Self::NonFiniteMetricValue { key, value } => write!(
                f,
                "基准记录 metrics[{key:?}] 必须是有限浮点数，实际为 {value}"
            ),
            Self::CompletedWithoutMeasurements => write!(
                f,
                "status 为 completed 的基准记录必须满足 measured_iterations >= 1"
            ),
        }
    }
}

impl std::error::Error for BenchmarkValidationError {}

impl BenchmarkRecord {
    /// Creates an unmeasured, `skipped` record skeleton.
    ///
    /// This intentionally cannot claim a completed measurement: callers must
    /// explicitly set `status`, `measured_iterations` and metrics when they
    /// have real data.
    pub fn new(
        name: impl Into<String>,
        kind: BenchmarkKind,
        backend: impl Into<String>,
        device: impl Into<String>,
    ) -> Self {
        Self {
            schema_version: BENCHMARK_SCHEMA_VERSION,
            name: name.into(),
            kind,
            status: BenchmarkStatus::Skipped,
            model_id: None,
            backend: backend.into(),
            device: device.into(),
            started_at_unix_ms: 0,
            duration_ms: 0.0,
            warmup_iterations: 0,
            measured_iterations: 0,
            metrics: BTreeMap::new(),
            notes: Vec::new(),
        }
    }

    /// Validates every invariant from `docs/architecture.md` §3.4.
    ///
    /// Rules:
    /// * `schema_version == 1`;
    /// * `name`, `backend` and `device` are non-empty after trimming;
    /// * `duration_ms` is finite and non-negative;
    /// * every metrics key is non-empty after trimming and every metrics value
    ///   is finite;
    /// * `status == Completed` requires `measured_iterations >= 1`.
    ///
    /// `started_at_unix_ms`, `warmup_iterations`, `model_id` and `notes` are
    /// unconstrained beyond their types.
    pub fn validate(&self) -> Result<(), BenchmarkValidationError> {
        if self.schema_version != BENCHMARK_SCHEMA_VERSION {
            return Err(BenchmarkValidationError::UnsupportedSchemaVersion {
                schema_version: self.schema_version,
            });
        }
        for (field, value) in [
            ("name", &self.name),
            ("backend", &self.backend),
            ("device", &self.device),
        ] {
            if value.trim().is_empty() {
                return Err(BenchmarkValidationError::EmptyField { field });
            }
        }
        if !self.duration_ms.is_finite() || self.duration_ms < 0.0 {
            return Err(BenchmarkValidationError::InvalidDurationMs {
                value: self.duration_ms,
            });
        }
        for (key, value) in &self.metrics {
            if key.trim().is_empty() {
                return Err(BenchmarkValidationError::EmptyMetricKey);
            }
            if !value.is_finite() {
                return Err(BenchmarkValidationError::NonFiniteMetricValue {
                    key: key.clone(),
                    value: *value,
                });
            }
        }
        if self.status == BenchmarkStatus::Completed && self.measured_iterations == 0 {
            return Err(BenchmarkValidationError::CompletedWithoutMeasurements);
        }
        Ok(())
    }

    /// Validates the record and serializes it as a single line of compact JSON.
    ///
    /// # Errors
    ///
    /// Returns the [`BenchmarkValidationError`] from [`Self::validate`] instead
    /// of emitting invalid JSON (a record that fails validation is never
    /// serialized).
    pub fn to_json(&self) -> Result<String, BenchmarkValidationError> {
        self.validate()?;

        let mut writer = JsonWriter::new();
        writer.raw("schema_version", &self.schema_version.to_string());
        writer.string("name", &self.name);
        writer.string("kind", self.kind.as_str());
        writer.string("status", self.status.as_str());
        match &self.model_id {
            Some(model_id) => writer.string("model_id", model_id),
            None => writer.raw("model_id", "null"),
        }
        writer.string("backend", &self.backend);
        writer.string("device", &self.device);
        writer.raw("started_at_unix_ms", &self.started_at_unix_ms.to_string());
        writer.raw("duration_ms", &format_f64(self.duration_ms));
        writer.raw("warmup_iterations", &self.warmup_iterations.to_string());
        writer.raw("measured_iterations", &self.measured_iterations.to_string());

        let metrics = self
            .metrics
            .iter()
            .map(|(key, value)| format!("{}:{}", quote(key), format_f64(*value)))
            .collect::<Vec<_>>()
            .join(",");
        writer.raw("metrics", &format!("{{{metrics}}}"));

        let notes = self
            .notes
            .iter()
            .map(|note| quote(note))
            .collect::<Vec<_>>()
            .join(",");
        writer.raw("notes", &format!("[{notes}]"));

        Ok(writer.finish())
    }
}

/// Formats a finite `f64` as a JSON number while keeping a decimal point for
/// integer-valued floats (`1.0`, not `1`), matching the Python serializer.
fn format_f64(value: f64) -> String {
    debug_assert!(
        value.is_finite(),
        "format_f64 must only receive finite values"
    );
    format!("{value:?}")
}

/// Returns `value` as a quoted JSON string with all required escapes applied.
fn quote(value: &str) -> String {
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

/// Compact JSON object writer that preserves member insertion order.
struct JsonWriter {
    buffer: String,
    first: bool,
}

impl JsonWriter {
    fn new() -> Self {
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

    fn raw(&mut self, key: &str, raw_json: &str) {
        self.key(key);
        self.buffer.push_str(raw_json);
    }

    fn string(&mut self, key: &str, value: &str) {
        self.raw(key, &quote(value));
    }

    fn finish(mut self) -> String {
        self.buffer.push('}');
        self.buffer
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn valid_record() -> BenchmarkRecord {
        let mut record =
            BenchmarkRecord::new("example", BenchmarkKind::EndToEnd, "torch", "cuda:0");
        record.status = BenchmarkStatus::Completed;
        record.model_id = Some("example-model".to_owned());
        record.started_at_unix_ms = 1_700_000_000_000;
        record.duration_ms = 12.5;
        record.warmup_iterations = 1;
        record.measured_iterations = 3;
        record.metrics.insert("latency_ms.mean".to_owned(), 4.25);
        record.metrics.insert("throughput.fps".to_owned(), 8.0);
        record.notes.push("示例备注".to_owned());
        record
    }

    #[test]
    fn schema_version_is_one() {
        assert_eq!(BENCHMARK_SCHEMA_VERSION, 1);
    }

    #[test]
    fn new_record_is_an_unmeasured_skipped_skeleton() {
        let record = BenchmarkRecord::new("placeholder", BenchmarkKind::Memory, "mock", "cpu");
        assert_eq!(record.schema_version, BENCHMARK_SCHEMA_VERSION);
        assert_eq!(record.status, BenchmarkStatus::Skipped);
        assert_eq!(record.model_id, None);
        assert_eq!(record.started_at_unix_ms, 0);
        assert_eq!(record.duration_ms, 0.0);
        assert_eq!(record.warmup_iterations, 0);
        assert_eq!(record.measured_iterations, 0);
        assert!(record.metrics.is_empty());
        assert!(record.notes.is_empty());
        assert_eq!(record.validate(), Ok(()));
        let json = record.to_json().unwrap();
        assert!(json.contains("\"status\":\"skipped\""), "{json}");
        assert!(json.contains("\"measured_iterations\":0"), "{json}");
        assert!(json.contains("\"model_id\":null"), "{json}");
    }

    #[test]
    fn complete_record_serializes_with_contract_field_order_and_values() {
        let record = valid_record();
        let json = record.to_json().expect("valid record serializes");
        let expected = concat!(
            r#"{"schema_version":1,"name":"example","kind":"end_to_end","status":"completed","#,
            r#""model_id":"example-model","backend":"torch","device":"cuda:0","#,
            r#""started_at_unix_ms":1700000000000,"duration_ms":12.5,"#,
            r#""warmup_iterations":1,"measured_iterations":3,"#,
            r#""metrics":{"latency_ms.mean":4.25,"throughput.fps":8.0},"#,
            r#""notes":["示例备注"]}"#
        );
        assert_eq!(json, expected);
    }

    #[test]
    fn example_record_from_architecture_matches() {
        let mut record =
            BenchmarkRecord::new("example", BenchmarkKind::EndToEnd, "torch", "cuda:0");
        record.status = BenchmarkStatus::Completed;
        record.measured_iterations = 1;
        record.metrics.insert("latency_ms.mean".to_owned(), 1.0);
        let json = record.to_json().unwrap();
        assert_eq!(
            json,
            r#"{"schema_version":1,"name":"example","kind":"end_to_end","status":"completed","model_id":null,"backend":"torch","device":"cuda:0","started_at_unix_ms":0,"duration_ms":0.0,"warmup_iterations":0,"measured_iterations":1,"metrics":{"latency_ms.mean":1.0},"notes":[]}"#
        );
    }

    #[test]
    fn metrics_are_sorted_by_key_and_integer_valued_floats_keep_a_decimal_point() {
        let mut record = valid_record();
        record.metrics.clear();
        record.metrics.insert("zeta".to_owned(), 2.0);
        record.metrics.insert("alpha".to_owned(), 1.0);
        record.metrics.insert("mid".to_owned(), 0.5);
        record.duration_ms = 0.0;
        record.measured_iterations = 1;

        let json = record.to_json().unwrap();
        assert!(
            json.contains(r#""metrics":{"alpha":1.0,"mid":0.5,"zeta":2.0}"#),
            "{json}"
        );
        assert!(json.contains(r#""duration_ms":0.0"#), "{json}");
    }

    #[test]
    fn notes_keep_their_order_and_unicode() {
        let mut record = valid_record();
        record.notes = vec![
            "第一条".to_owned(),
            "second".to_owned(),
            "第三条".to_owned(),
        ];
        let json = record.to_json().unwrap();
        assert!(
            json.contains(r#""notes":["第一条","second","第三条"]}"#),
            "{json}"
        );
    }

    #[test]
    fn strings_are_escaped_correctly() {
        let mut record = valid_record();
        record.name = "a\"b\\c\n\t\u{01}中文".to_owned();
        record.backend = "back\\end".to_owned();
        record.notes = vec!["quote\" backslash\\ newline\n tab\t ctrl\u{02}".to_owned()];
        record.metrics.clear();
        record.metrics.insert("metric\"name\\x".to_owned(), 1.5);

        let json = record.to_json().unwrap();
        assert!(json.contains(r#""name":"a\"b\\c\n\t\u0001中文""#), "{json}");
        assert!(json.contains(r#""backend":"back\\end""#), "{json}");
        assert!(
            json.contains(r#""metrics":{"metric\"name\\x":1.5}"#),
            "{json}"
        );
        assert!(
            json.contains(r#""notes":["quote\" backslash\\ newline\n tab\t ctrl\u0002"]"#),
            "{json}"
        );
        // No raw control characters (other than none at all) leak into JSON.
        assert!(!json.chars().any(|ch| ch.is_control()), "{json:?}");
        assert!(!json.contains('\n'));
    }

    #[test]
    fn failed_and_skipped_records_may_have_zero_measurements() {
        for status in [BenchmarkStatus::Failed, BenchmarkStatus::Skipped] {
            let mut record = valid_record();
            record.status = status;
            record.measured_iterations = 0;
            record.metrics.clear();
            assert_eq!(record.validate(), Ok(()));
            let json = record.to_json().unwrap();
            assert!(json.contains(&format!("\"status\":\"{}\"", status.as_str())));
            assert!(json.contains("\"measured_iterations\":0"));
        }
    }

    #[test]
    fn completed_requires_at_least_one_measured_iteration() {
        let mut record = valid_record();
        record.measured_iterations = 0;
        assert_eq!(
            record.validate(),
            Err(BenchmarkValidationError::CompletedWithoutMeasurements)
        );
        assert_eq!(
            record.to_json(),
            Err(BenchmarkValidationError::CompletedWithoutMeasurements)
        );

        record.measured_iterations = 1;
        assert_eq!(record.validate(), Ok(()));
        assert!(record.to_json().is_ok());
    }

    #[test]
    fn unsupported_schema_versions_are_rejected() {
        for version in [0, 2, u32::MAX] {
            let mut record = valid_record();
            record.schema_version = version;
            assert_eq!(
                record.validate(),
                Err(BenchmarkValidationError::UnsupportedSchemaVersion {
                    schema_version: version
                })
            );
            assert!(record.to_json().is_err());
        }
    }

    #[test]
    fn required_string_fields_must_not_be_empty_or_whitespace() {
        for (field, value) in [
            ("name", ""),
            ("name", "   "),
            ("name", "\t\n"),
            ("backend", ""),
            ("backend", "  "),
            ("device", ""),
            ("device", "\u{3000}"),
        ] {
            let mut record = valid_record();
            match field {
                "name" => record.name = value.to_owned(),
                "backend" => record.backend = value.to_owned(),
                "device" => record.device = value.to_owned(),
                other => panic!("unexpected field {other}"),
            }
            assert_eq!(
                record.validate(),
                Err(BenchmarkValidationError::EmptyField { field }),
                "{field} = {value:?}"
            );
            assert!(record.to_json().is_err());
        }
    }

    #[test]
    fn duration_must_be_finite_and_non_negative() {
        for value in [-0.001_f64, -1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut record = valid_record();
            record.duration_ms = value;
            match record.validate() {
                Err(BenchmarkValidationError::InvalidDurationMs { value: actual }) => {
                    if value.is_nan() {
                        assert!(actual.is_nan());
                    } else {
                        assert_eq!(actual, value);
                    }
                }
                other => panic!("expected InvalidDurationMs for {value}, got {other:?}"),
            }
            assert!(record.to_json().is_err());
        }

        // Zero and -0.0 are non-negative and finite.
        for value in [0.0_f64, -0.0] {
            let mut record = valid_record();
            record.duration_ms = value;
            assert_eq!(record.validate(), Ok(()));
            assert!(record.to_json().is_ok());
        }
    }

    #[test]
    fn metric_keys_must_not_be_empty() {
        for key in ["", " ", "\t", "\u{3000}"] {
            let mut record = valid_record();
            record.metrics.clear();
            record.metrics.insert(key.to_owned(), 1.0);
            assert_eq!(
                record.validate(),
                Err(BenchmarkValidationError::EmptyMetricKey)
            );
            assert!(record.to_json().is_err());
        }
    }

    #[test]
    fn metric_values_must_be_finite() {
        for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut record = valid_record();
            record.metrics.insert("bad".to_owned(), value);
            match record.validate() {
                Err(BenchmarkValidationError::NonFiniteMetricValue { key, value: actual }) => {
                    assert_eq!(key, "bad");
                    if value.is_nan() {
                        assert!(actual.is_nan());
                    } else {
                        assert_eq!(actual, value);
                    }
                }
                other => panic!("expected NonFiniteMetricValue for {value}, got {other:?}"),
            }
            assert!(record.to_json().is_err());
        }

        // Negative finite metric values are allowed (for example deltas).
        let mut record = valid_record();
        record.metrics.insert("delta".to_owned(), -3.5);
        assert_eq!(record.validate(), Ok(()));
        assert!(record.to_json().unwrap().contains("\"delta\":-3.5"));
    }

    #[test]
    fn model_id_is_optional_and_notes_may_be_empty() {
        let mut record = valid_record();
        record.model_id = None;
        record.notes.clear();
        let json = record.to_json().unwrap();
        assert!(json.contains(r#""model_id":null"#), "{json}");
        assert!(json.ends_with(r#""notes":[]}"#), "{json}");

        // An empty-string model id is not forbidden by the contract; it is not
        // one of the required non-empty fields.
        record.model_id = Some(String::new());
        assert_eq!(record.validate(), Ok(()));
        assert!(record.to_json().unwrap().contains(r#""model_id":""#));
    }

    #[test]
    fn kinds_and_statuses_round_trip_through_their_json_spellings() {
        assert_eq!(BenchmarkKind::ALL.len(), 4);
        for kind in BenchmarkKind::ALL {
            let spelling = kind.as_str();
            assert_eq!(BenchmarkKind::parse(spelling), Some(kind));
            assert!(!spelling.is_empty());
        }
        assert_eq!(BenchmarkKind::parse("EndToEnd"), None);
        assert_eq!(BenchmarkKind::parse("latency"), None);
        assert_eq!(BenchmarkKind::parse(""), None);

        assert_eq!(BenchmarkStatus::ALL.len(), 3);
        for status in BenchmarkStatus::ALL {
            let spelling = status.as_str();
            assert_eq!(BenchmarkStatus::parse(spelling), Some(status));
        }
        assert_eq!(BenchmarkStatus::parse("Completed"), None);
        assert_eq!(BenchmarkStatus::parse("done"), None);
        assert_eq!(BenchmarkStatus::parse(""), None);
    }

    #[test]
    fn every_kind_and_status_serializes_with_its_spelling() {
        for kind in BenchmarkKind::ALL {
            for status in BenchmarkStatus::ALL {
                let mut record = BenchmarkRecord::new("matrix", kind, "mock", "cpu");
                record.status = status;
                record.measured_iterations = u32::from(status == BenchmarkStatus::Completed);
                let json = record.to_json().unwrap();
                assert!(
                    json.contains(&format!("\"kind\":\"{}\"", kind.as_str())),
                    "{json}"
                );
                assert!(
                    json.contains(&format!("\"status\":\"{}\"", status.as_str())),
                    "{json}"
                );
            }
        }
    }

    #[test]
    fn validation_errors_implement_display_and_std_error() {
        let errors = [
            BenchmarkValidationError::UnsupportedSchemaVersion { schema_version: 9 },
            BenchmarkValidationError::EmptyField { field: "name" },
            BenchmarkValidationError::InvalidDurationMs { value: -1.0 },
            BenchmarkValidationError::EmptyMetricKey,
            BenchmarkValidationError::NonFiniteMetricValue {
                key: "x".to_owned(),
                value: f64::NAN,
            },
            BenchmarkValidationError::CompletedWithoutMeasurements,
        ];
        for error in errors {
            let message = error.to_string();
            assert!(!message.is_empty());
            let as_std_error: &dyn std::error::Error = &error;
            assert_eq!(as_std_error.to_string(), message);
        }
    }

    #[test]
    fn invalid_record_is_never_serialized() {
        let mut record = valid_record();
        record.status = BenchmarkStatus::Completed;
        record.measured_iterations = 0;
        match record.to_json() {
            Err(BenchmarkValidationError::CompletedWithoutMeasurements) => {}
            other => panic!("expected validation error, got {other:?}"),
        }
    }
}
