// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Lei Meng

//! OpenVTA P0 read-only hardware audit.
//!
//! [`collect`] gathers a [`HardwareSnapshot`] from the local machine:
//!
//! * OS, CPU and memory come from Windows CIM/WMI through PowerShell
//!   (`Win32_OperatingSystem`, `Win32_Processor`, `Win32_ComputerSystem`);
//! * NVIDIA GPUs come from `nvidia-smi` (`--query-gpu`), with the driver-level
//!   CUDA UMD version parsed on a best-effort basis from `nvidia-smi -q`.
//!
//! Everything is read-only: the crate runs read-only system commands, needs no
//! administrator rights and never downloads or modifies anything.
//!
//! Failure policy (see `docs/architecture.md` §3.1):
//!
//! * failure of the OS/CPU/memory query makes [`collect`] return
//!   [`HardwareError`];
//! * GPU telemetry failure (for example `nvidia-smi` is missing) is
//!   non-fatal: the snapshot has an empty `gpus` list plus an explanation in
//!   `warnings`.
//!
//! The `openvta-hardware-probe` binary prints `collect()?.to_json()` as a
//! single line on stdout and exits non-zero with a message on stderr on error.

mod encoding;
mod json;
mod parse;

#[cfg(windows)]
mod windows;

use std::fmt;

pub use parse::{parse_cuda_umd_version, parse_gpu_query_output};

/// Version of the [`HardwareSnapshot`] JSON schema.
pub const HARDWARE_SCHEMA_VERSION: u32 = 1;

/// Operating system facts.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OsInfo {
    /// OS caption, for example `"Microsoft Windows 11 企业版"`.
    pub name: String,
    /// OS version, for example `"10.0.26300"`.
    pub version: String,
    /// OS build number, for example `"26300"`.
    pub build: String,
    /// OS architecture as reported by Windows, for example `"64 位"`.
    pub architecture: String,
}

/// Processor facts aggregated across physical CPU packages.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CpuInfo {
    /// Processor model name(s); multiple packages are joined with `"; "`.
    pub model: String,
    /// Total physical cores across packages.
    pub physical_cores: u64,
    /// Total logical processors (hardware threads) across packages.
    pub logical_cores: u64,
    /// Maximum reported clock speed in MHz (0 if Windows reports none).
    pub max_clock_mhz: u64,
    /// Total L2 cache size in bytes.
    pub l2_cache_bytes: u64,
    /// Total L3 cache size in bytes.
    pub l3_cache_bytes: u64,
}

/// Physical host memory facts.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MemoryInfo {
    /// Total visible physical memory in bytes.
    pub total_bytes: u64,
    /// Currently available physical memory in bytes.
    pub available_bytes: u64,
}

/// Telemetry for one NVIDIA GPU.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GpuInfo {
    /// Zero-based NVIDIA GPU index as reported by `nvidia-smi`.
    pub index: u32,
    /// Product name, for example `"NVIDIA GeForce RTX 5050"`.
    pub name: String,
    /// Total device memory in bytes (MiB from `nvidia-smi` × 1024 × 1024).
    pub memory_total_bytes: u64,
    /// Free device memory in bytes.
    pub memory_free_bytes: u64,
    /// Used device memory in bytes.
    pub memory_used_bytes: u64,
    /// Driver version string, for example `"621.14"`.
    pub driver_version: String,
    /// Compute capability kept verbatim, for example `"12.0"`.
    pub compute_capability: String,
    /// Driver-level CUDA UMD version from `nvidia-smi -q`, when available.
    pub cuda_umd_version: Option<String>,
    /// Where the telemetry came from; currently always `"nvidia-smi"`.
    pub telemetry_source: String,
}

/// A point-in-time, read-only hardware snapshot.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HardwareSnapshot {
    /// Snapshot schema version; always [`HARDWARE_SCHEMA_VERSION`] for
    /// snapshots produced by [`collect`].
    pub schema_version: u32,
    /// Capture time as milliseconds since the Unix epoch (UTC).
    pub captured_at_unix_ms: u64,
    /// Host name reported by Windows.
    pub hostname: String,
    /// Operating system facts.
    pub os: OsInfo,
    /// Processor facts.
    pub cpu: CpuInfo,
    /// Host memory facts.
    pub memory: MemoryInfo,
    /// Detected NVIDIA GPUs. Empty when GPU telemetry is unavailable.
    pub gpus: Vec<GpuInfo>,
    /// Non-fatal telemetry problems (for example missing `nvidia-smi`).
    pub warnings: Vec<String>,
}

/// Errors returned by [`collect`] and the parsing helpers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HardwareError {
    /// The crate is running on an operating system without a collector.
    UnsupportedPlatform {
        /// `std::env::consts::OS` of the current platform.
        os: &'static str,
    },
    /// A required read-only system command could not be started.
    CommandSpawn {
        /// Program that failed to start.
        program: String,
        /// Underlying error message.
        message: String,
    },
    /// A required read-only system command exited with a non-zero status.
    CommandFailed {
        /// Program that failed.
        program: String,
        /// Process exit code, if available.
        exit_code: Option<i32>,
        /// Captured stderr, truncated for readability.
        stderr: String,
    },
    /// A command produced output that could not be decoded or validated.
    InvalidOutput {
        /// Which data source produced the output.
        source: &'static str,
        /// Human-readable description of the problem.
        message: String,
    },
}

impl fmt::Display for HardwareError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsupportedPlatform { os } => {
                write!(
                    f,
                    "当前平台 `{os}` 不支持 OpenVTA P0 硬件采集（仅支持 Windows）"
                )
            }
            Self::CommandSpawn { program, message } => {
                write!(f, "无法启动系统命令 `{program}`：{message}")
            }
            Self::CommandFailed {
                program,
                exit_code,
                stderr,
            } => {
                let code = exit_code.map_or_else(|| "未知".to_owned(), |code| code.to_string());
                if stderr.is_empty() {
                    write!(f, "系统命令 `{program}` 执行失败（退出码 {code}）")
                } else {
                    write!(
                        f,
                        "系统命令 `{program}` 执行失败（退出码 {code}）：{stderr}"
                    )
                }
            }
            Self::InvalidOutput { source, message } => {
                write!(f, "{source} 输出无效：{message}")
            }
        }
    }
}

impl std::error::Error for HardwareError {}

fn gpu_to_json(gpu: &GpuInfo) -> String {
    let mut writer = json::ObjectWriter::new();
    writer.u64("index", u64::from(gpu.index));
    writer.string("name", &gpu.name);
    writer.u64("memory_total_bytes", gpu.memory_total_bytes);
    writer.u64("memory_free_bytes", gpu.memory_free_bytes);
    writer.u64("memory_used_bytes", gpu.memory_used_bytes);
    writer.string("driver_version", &gpu.driver_version);
    writer.string("compute_capability", &gpu.compute_capability);
    writer.opt_string("cuda_umd_version", gpu.cuda_umd_version.as_deref());
    writer.string("telemetry_source", &gpu.telemetry_source);
    writer.finish()
}

impl HardwareSnapshot {
    /// Serializes the snapshot to a single line of compact, valid UTF-8 JSON.
    ///
    /// Field names and order follow `docs/architecture.md` §3.1: keys are
    /// ASCII, strings are escaped correctly and `cuda_umd_version` is `null`
    /// when unknown.
    pub fn to_json(&self) -> String {
        let os_json = {
            let mut writer = json::ObjectWriter::new();
            writer.string("name", &self.os.name);
            writer.string("version", &self.os.version);
            writer.string("build", &self.os.build);
            writer.string("architecture", &self.os.architecture);
            writer.finish()
        };
        let cpu_json = {
            let mut writer = json::ObjectWriter::new();
            writer.string("model", &self.cpu.model);
            writer.u64("physical_cores", self.cpu.physical_cores);
            writer.u64("logical_cores", self.cpu.logical_cores);
            writer.u64("max_clock_mhz", self.cpu.max_clock_mhz);
            writer.u64("l2_cache_bytes", self.cpu.l2_cache_bytes);
            writer.u64("l3_cache_bytes", self.cpu.l3_cache_bytes);
            writer.finish()
        };
        let memory_json = {
            let mut writer = json::ObjectWriter::new();
            writer.u64("total_bytes", self.memory.total_bytes);
            writer.u64("available_bytes", self.memory.available_bytes);
            writer.finish()
        };
        let gpus_json = self
            .gpus
            .iter()
            .map(gpu_to_json)
            .collect::<Vec<_>>()
            .join(",");
        let warnings_json = self
            .warnings
            .iter()
            .map(|warning| json::quote(warning))
            .collect::<Vec<_>>()
            .join(",");

        let mut writer = json::ObjectWriter::new();
        writer.u64("schema_version", u64::from(self.schema_version));
        writer.u64("captured_at_unix_ms", self.captured_at_unix_ms);
        writer.string("hostname", &self.hostname);
        writer.raw("os", &os_json);
        writer.raw("cpu", &cpu_json);
        writer.raw("memory", &memory_json);
        writer.raw("gpus", &format!("[{gpus_json}]"));
        writer.raw("warnings", &format!("[{warnings_json}]"));
        writer.finish()
    }
}

/// Collects a fresh hardware snapshot from the local machine.
///
/// On Windows this runs a read-only PowerShell CIM query and `nvidia-smi`.
/// GPU failures are reported through [`HardwareSnapshot::warnings`] with an
/// empty `gpus` list; OS/CPU/memory failures return [`HardwareError`].
///
/// On non-Windows platforms this returns
/// [`HardwareError::UnsupportedPlatform`].
#[cfg(windows)]
pub fn collect() -> Result<HardwareSnapshot, HardwareError> {
    windows::collect()
}

/// Collects a fresh hardware snapshot from the local machine.
///
/// P0 only implements the Windows collector; on other platforms this returns
/// [`HardwareError::UnsupportedPlatform`].
#[cfg(not(windows))]
pub fn collect() -> Result<HardwareSnapshot, HardwareError> {
    Err(HardwareError::UnsupportedPlatform {
        os: std::env::consts::OS,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_snapshot() -> HardwareSnapshot {
        HardwareSnapshot {
            schema_version: HARDWARE_SCHEMA_VERSION,
            captured_at_unix_ms: 1_700_000_000_123,
            hostname: "HOST-01".to_owned(),
            os: OsInfo {
                name: "TestOS \"quoted\"".to_owned(),
                version: "10.0.1".to_owned(),
                build: "42".to_owned(),
                architecture: "x64".to_owned(),
            },
            cpu: CpuInfo {
                model: "Line1\nLine2\\path\tTab".to_owned(),
                physical_cores: 8,
                logical_cores: 16,
                max_clock_mhz: 3200,
                l2_cache_bytes: 1024,
                l3_cache_bytes: 4096,
            },
            memory: MemoryInfo {
                total_bytes: 32 * 1024 * 1024 * 1024,
                available_bytes: 16 * 1024 * 1024 * 1024,
            },
            gpus: vec![GpuInfo {
                index: 0,
                name: "NVIDIA Test GPU".to_owned(),
                memory_total_bytes: 8 * 1024 * 1024 * 1024,
                memory_free_bytes: 5 * 1024 * 1024 * 1024,
                memory_used_bytes: 3 * 1024 * 1024 * 1024,
                driver_version: "1.2.3".to_owned(),
                compute_capability: "12.0".to_owned(),
                cuda_umd_version: Some("13.5".to_owned()),
                telemetry_source: "nvidia-smi".to_owned(),
            }],
            warnings: vec!["warning with \"quotes\" and \n newline".to_owned()],
        }
    }

    #[test]
    fn to_json_is_single_line_with_contract_fields_in_order() {
        let snapshot = sample_snapshot();
        let json = snapshot.to_json();
        assert!(!json.contains('\n'), "output must be a single line: {json}");
        assert!(json.starts_with("{\"schema_version\":1,\"captured_at_unix_ms\":1700000000123,\"hostname\":\"HOST-01\",\"os\":{"), "{json}");
        assert!(
            json.ends_with("\"warnings\":[\"warning with \\\"quotes\\\" and \\n newline\"]}"),
            "{json}"
        );
        for key in [
            "\"schema_version\":1",
            "\"captured_at_unix_ms\":1700000000123",
            "\"hostname\":\"HOST-01\"",
            "\"os\":{\"name\":",
            "\"cpu\":{\"model\":",
            "\"memory\":{\"total_bytes\":34359738368,\"available_bytes\":17179869184}",
            "\"gpus\":[{",
            "\"index\":0",
            "\"name\":\"NVIDIA Test GPU\"",
            "\"memory_total_bytes\":8589934592",
            "\"memory_free_bytes\":5368709120",
            "\"memory_used_bytes\":3221225472",
            "\"driver_version\":\"1.2.3\"",
            "\"compute_capability\":\"12.0\"",
            "\"cuda_umd_version\":\"13.5\"",
            "\"telemetry_source\":\"nvidia-smi\"",
            "\"physical_cores\":8",
            "\"logical_cores\":16",
            "\"max_clock_mhz\":3200",
            "\"l2_cache_bytes\":1024",
            "\"l3_cache_bytes\":4096",
            "\"warnings\":[",
        ] {
            assert!(json.contains(key), "missing `{key}` in {json}");
        }
        // Field order follows the contract: os before cpu before memory before
        // gpus before warnings.
        let os_pos = json.find("\"os\":").unwrap();
        let cpu_pos = json.find("\"cpu\":").unwrap();
        let memory_pos = json.find("\"memory\":").unwrap();
        let gpus_pos = json.find("\"gpus\":").unwrap();
        let warnings_pos = json.find("\"warnings\":").unwrap();
        assert!(os_pos < cpu_pos && cpu_pos < memory_pos && memory_pos < gpus_pos);
        assert!(gpus_pos < warnings_pos);
    }

    #[test]
    fn to_json_escapes_strings_and_emits_null_for_unknown_cuda() {
        let mut snapshot = sample_snapshot();
        snapshot.gpus[0].cuda_umd_version = None;
        snapshot.warnings.clear();
        let json = snapshot.to_json();
        assert!(json.contains("\"cuda_umd_version\":null"), "{json}");
        assert!(json.contains("\"warnings\":[]"), "{json}");
        assert!(
            json.contains("\"name\":\"TestOS \\\"quoted\\\"\""),
            "{json}"
        );
        assert!(
            json.contains("\"model\":\"Line1\\nLine2\\\\path\\tTab\""),
            "{json}"
        );
    }

    #[test]
    fn to_json_round_trips_through_the_json_parser() {
        let snapshot = sample_snapshot();
        let json_text = snapshot.to_json();
        let parsed = json::parse(&json_text).expect("snapshot JSON must parse");
        let root = parsed.as_object().expect("root object");
        assert_eq!(root["schema_version"].as_u64(), Some(1));
        assert_eq!(root["hostname"].as_str(), Some("HOST-01"));
        assert_eq!(
            root["os"].as_object().unwrap()["name"].as_str(),
            Some("TestOS \"quoted\"")
        );
        assert_eq!(
            root["cpu"].as_object().unwrap()["model"].as_str(),
            Some("Line1\nLine2\\path\tTab")
        );
        assert_eq!(
            root["memory"].as_object().unwrap()["total_bytes"].as_u64(),
            Some(34_359_738_368)
        );
        let gpus = match &root["gpus"] {
            json::JsonValue::Array(items) => items,
            other => panic!("expected array, got {other:?}"),
        };
        assert_eq!(gpus.len(), 1);
        let gpu = gpus[0].as_object().unwrap();
        assert_eq!(gpu["compute_capability"].as_str(), Some("12.0"));
        assert_eq!(gpu["cuda_umd_version"].as_str(), Some("13.5"));
        assert_eq!(gpu["telemetry_source"].as_str(), Some("nvidia-smi"));
        let warnings = match &root["warnings"] {
            json::JsonValue::Array(items) => items,
            other => panic!("expected array, got {other:?}"),
        };
        assert_eq!(warnings.len(), 1);
        assert_eq!(
            warnings[0].as_str(),
            Some("warning with \"quotes\" and \n newline")
        );
    }

    #[test]
    fn to_json_handles_empty_lists_and_empty_strings() {
        let mut snapshot = sample_snapshot();
        snapshot.gpus.clear();
        snapshot.warnings.clear();
        snapshot.hostname.clear();
        let json = snapshot.to_json();
        assert!(json.contains("\"hostname\":\"\""), "{json}");
        assert!(json.contains("\"gpus\":[]"), "{json}");
        assert!(json.contains("\"warnings\":[]"), "{json}");
        let parsed = json::parse(&json).expect("must remain valid JSON");
        assert!(parsed.as_object().is_some());
    }

    #[test]
    fn schema_version_constant_is_one() {
        assert_eq!(HARDWARE_SCHEMA_VERSION, 1);
    }

    #[test]
    fn hardware_error_display_mentions_the_problem() {
        let error = HardwareError::CommandFailed {
            program: "nvidia-smi".to_owned(),
            exit_code: Some(9),
            stderr: "boom".to_owned(),
        };
        let text = error.to_string();
        assert!(
            text.contains("nvidia-smi") && text.contains("9") && text.contains("boom"),
            "{text}"
        );
        let as_std_error: &dyn std::error::Error = &error;
        assert_eq!(as_std_error.to_string(), text);

        let unsupported = HardwareError::UnsupportedPlatform { os: "linux" };
        assert!(unsupported.to_string().contains("linux"));
        let spawn = HardwareError::CommandSpawn {
            program: "powershell.exe".to_owned(),
            message: "not found".to_owned(),
        };
        assert!(spawn.to_string().contains("powershell.exe"));
        let invalid = HardwareError::InvalidOutput {
            source: "nvidia-smi",
            message: "bad".to_owned(),
        };
        assert!(invalid.to_string().contains("bad"));
    }

    #[test]
    fn gpu_parser_is_re_exported_at_crate_root() {
        let gpus = parse_gpu_query_output(
            "0, NVIDIA GeForce RTX 5050, 8151, 5775, 2136, 621.14, 12.0\n",
            Some("13.5"),
        )
        .unwrap();
        assert_eq!(gpus[0].compute_capability, "12.0");
        assert_eq!(
            parse_cuda_umd_version("CUDA UMD Version : 13.5\n").as_deref(),
            Some("13.5")
        );
    }
}
