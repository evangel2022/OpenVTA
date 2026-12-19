// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Lei Meng

//! Pure parsing helpers for the hardware collector.
//!
//! Everything in this module is deterministic and testable without touching
//! the system: PowerShell JSON is turned into [`SystemInfo`], and
//! `nvidia-smi` output is turned into [`GpuInfo`] values or a CUDA UMD version.

use std::collections::{BTreeMap, BTreeSet};

use crate::json::{self, JsonValue};
use crate::{CpuInfo, GpuInfo, HardwareError, MemoryInfo, OsInfo};

const MIB: u64 = 1024 * 1024;

/// System facts parsed from the PowerShell CIM query.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct SystemInfo {
    pub(crate) hostname: String,
    pub(crate) os: OsInfo,
    pub(crate) cpu: CpuInfo,
    pub(crate) memory: MemoryInfo,
}

fn system_error(message: impl Into<String>) -> HardwareError {
    HardwareError::InvalidOutput {
        source: "PowerShell 系统信息",
        message: message.into(),
    }
}

fn gpu_error(message: impl Into<String>) -> HardwareError {
    HardwareError::InvalidOutput {
        source: "nvidia-smi",
        message: message.into(),
    }
}

fn object_field<'a>(
    parent: &'a BTreeMap<String, JsonValue>,
    key: &str,
    path: &str,
) -> Result<&'a BTreeMap<String, JsonValue>, HardwareError> {
    parent
        .get(key)
        .and_then(JsonValue::as_object)
        .ok_or_else(|| system_error(format!("系统信息缺少对象字段 `{path}`")))
}

fn string_field(
    parent: &BTreeMap<String, JsonValue>,
    key: &str,
    path: &str,
) -> Result<String, HardwareError> {
    let value = parent
        .get(key)
        .and_then(JsonValue::as_str)
        .map(str::trim)
        .ok_or_else(|| system_error(format!("系统信息缺少字符串字段 `{path}`")))?;
    if value.is_empty() {
        return Err(system_error(format!("系统信息字段 `{path}` 为空")));
    }
    Ok(value.to_owned())
}

fn u64_field(
    parent: &BTreeMap<String, JsonValue>,
    key: &str,
    path: &str,
) -> Result<u64, HardwareError> {
    parent
        .get(key)
        .and_then(JsonValue::as_u64)
        .ok_or_else(|| system_error(format!("系统信息缺少非负整数字段 `{path}`")))
}

/// Parses and validates the UTF-8 JSON document produced by the PowerShell
/// system query.
pub(crate) fn parse_system_info(json_text: &str) -> Result<SystemInfo, HardwareError> {
    let value = json::parse(json_text)
        .map_err(|error| system_error(format!("PowerShell 系统信息不是合法 JSON：{error}")))?;
    let root = value
        .as_object()
        .ok_or_else(|| system_error("PowerShell 系统信息的根节点不是 JSON 对象"))?;

    let os_object = object_field(root, "os", "os")?;
    let cpu_object = object_field(root, "cpu", "cpu")?;
    let memory_object = object_field(root, "memory", "memory")?;

    let os = OsInfo {
        name: string_field(os_object, "name", "os.name")?,
        version: string_field(os_object, "version", "os.version")?,
        build: string_field(os_object, "build", "os.build")?,
        architecture: string_field(os_object, "architecture", "os.architecture")?,
    };
    let cpu = CpuInfo {
        model: string_field(cpu_object, "model", "cpu.model")?,
        physical_cores: u64_field(cpu_object, "physical_cores", "cpu.physical_cores")?,
        logical_cores: u64_field(cpu_object, "logical_cores", "cpu.logical_cores")?,
        max_clock_mhz: u64_field(cpu_object, "max_clock_mhz", "cpu.max_clock_mhz")?,
        l2_cache_bytes: u64_field(cpu_object, "l2_cache_bytes", "cpu.l2_cache_bytes")?,
        l3_cache_bytes: u64_field(cpu_object, "l3_cache_bytes", "cpu.l3_cache_bytes")?,
    };
    let memory = MemoryInfo {
        total_bytes: u64_field(memory_object, "total_bytes", "memory.total_bytes")?,
        available_bytes: u64_field(memory_object, "available_bytes", "memory.available_bytes")?,
    };

    // Internal consistency checks. A malformed system query is a hard error:
    // unlike GPU telemetry, OS/CPU/memory are required by the snapshot.
    if cpu.physical_cores == 0 {
        return Err(system_error("系统信息不一致：cpu.physical_cores 为 0"));
    }
    if cpu.logical_cores < cpu.physical_cores {
        return Err(system_error(format!(
            "系统信息不一致：cpu.logical_cores ({}) 小于 cpu.physical_cores ({})",
            cpu.logical_cores, cpu.physical_cores
        )));
    }
    if memory.total_bytes == 0 {
        return Err(system_error("系统信息不一致：memory.total_bytes 为 0"));
    }
    if memory.available_bytes > memory.total_bytes {
        return Err(system_error(format!(
            "系统信息不一致：memory.available_bytes ({}) 大于 memory.total_bytes ({})",
            memory.available_bytes, memory.total_bytes
        )));
    }

    let hostname = string_field(root, "hostname", "hostname")?;

    Ok(SystemInfo {
        hostname,
        os,
        cpu,
        memory,
    })
}

fn parse_mib_to_bytes(text: &str, field: &str, line_number: usize) -> Result<u64, HardwareError> {
    let mib: u64 = text.parse().map_err(|_| {
        gpu_error(format!(
            "nvidia-smi 第 {line_number} 行的 {field} 不是整数 MiB：`{text}`"
        ))
    })?;
    mib.checked_mul(MIB).ok_or_else(|| {
        gpu_error(format!(
            "nvidia-smi 第 {line_number} 行的 {field} 换算字节时溢出：{mib} MiB"
        ))
    })
}

/// Parses `nvidia-smi --query-gpu=... --format=csv,noheader,nounits` output.
///
/// Each non-empty line must contain, in order: `index`, `name`, memory total,
/// memory free, memory used (all MiB), driver version and compute capability.
/// A comma inside the GPU name is tolerated (the name is everything between
/// the index and the last five fields). All memory values are converted from
/// MiB to bytes with `× 1024 × 1024`. The raw compute capability string is
/// preserved, for example `"12.0"`.
///
/// `cuda_umd_version` is attached to every parsed GPU; it is driver-level
/// telemetry obtained separately from `nvidia-smi -q` and may be `None`.
pub fn parse_gpu_query_output(
    output: &str,
    cuda_umd_version: Option<&str>,
) -> Result<Vec<GpuInfo>, HardwareError> {
    let cuda_umd_version = cuda_umd_version
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(str::to_owned);

    let mut gpus = Vec::new();
    let mut seen_indices = BTreeSet::new();

    for (line_index, raw_line) in output.lines().enumerate() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        let line_number = line_index + 1;
        let fields: Vec<&str> = line.split(',').map(str::trim).collect();
        if fields.len() < 7 {
            return Err(gpu_error(format!(
                "nvidia-smi 第 {line_number} 行字段数量不足（期望至少 7 个，实际 {} 个）：`{line}`",
                fields.len()
            )));
        }
        let index_text = fields[0];
        let name = fields[1..fields.len() - 5].join(", ");
        let tail = &fields[fields.len() - 5..];
        let memory_total_text = tail[0];
        let memory_free_text = tail[1];
        let memory_used_text = tail[2];
        let driver_version = tail[3];
        let compute_capability = tail[4];

        let index: u32 = index_text.parse().map_err(|_| {
            gpu_error(format!(
                "nvidia-smi 第 {line_number} 行的 index 不是非负整数：`{index_text}`"
            ))
        })?;
        if !seen_indices.insert(index) {
            return Err(gpu_error(format!(
                "nvidia-smi 第 {line_number} 行出现重复的 GPU index：{index}"
            )));
        }
        if name.is_empty() {
            return Err(gpu_error(format!(
                "nvidia-smi 第 {line_number} 行的 GPU name 为空"
            )));
        }
        if driver_version.is_empty() {
            return Err(gpu_error(format!(
                "nvidia-smi 第 {line_number} 行的 driver_version 为空"
            )));
        }
        if compute_capability.is_empty() {
            return Err(gpu_error(format!(
                "nvidia-smi 第 {line_number} 行的 compute_capability 为空"
            )));
        }

        let memory_total_bytes =
            parse_mib_to_bytes(memory_total_text, "memory.total", line_number)?;
        let memory_free_bytes = parse_mib_to_bytes(memory_free_text, "memory.free", line_number)?;
        let memory_used_bytes = parse_mib_to_bytes(memory_used_text, "memory.used", line_number)?;

        if memory_used_bytes > memory_total_bytes || memory_free_bytes > memory_total_bytes {
            return Err(gpu_error(format!(
                "nvidia-smi 第 {line_number} 行显存字段不一致：used={memory_used_bytes}、free={memory_free_bytes}、total={memory_total_bytes} bytes"
            )));
        }

        gpus.push(GpuInfo {
            index,
            name: name.to_owned(),
            memory_total_bytes,
            memory_free_bytes,
            memory_used_bytes,
            driver_version: driver_version.to_owned(),
            compute_capability: compute_capability.to_owned(),
            cuda_umd_version: cuda_umd_version.clone(),
            telemetry_source: "nvidia-smi".to_owned(),
        });
    }

    Ok(gpus)
}

fn normalize_cuda_version(value: &str) -> Option<String> {
    let token = value.split_whitespace().next()?;
    if token.is_empty() || token.len() > 32 {
        return None;
    }
    let mut chars = token.chars();
    let first = chars.next()?;
    if !first.is_ascii_digit() {
        return None;
    }
    if !token.chars().all(|ch| ch.is_ascii_digit() || ch == '.') {
        return None;
    }
    Some(token.to_owned())
}

/// Extracts the driver-level CUDA version from `nvidia-smi -q` output.
///
/// Prefers the `CUDA UMD Version` line and falls back to the legacy
/// `CUDA Version` line. Trailing annotations such as `[Deprecated; ...]` are
/// ignored. Returns `None` when neither line exists or the value is not a
/// numeric version (for example `N/A`).
pub fn parse_cuda_umd_version(output: &str) -> Option<String> {
    let mut umd: Option<String> = None;
    let mut legacy: Option<String> = None;
    for line in output.lines() {
        let Some((key, value)) = line.split_once(':') else {
            continue;
        };
        match key.trim() {
            "CUDA UMD Version" => {
                if let Some(parsed) = normalize_cuda_version(value.trim()) {
                    umd = Some(parsed);
                }
            }
            "CUDA Version" => {
                if let Some(parsed) = normalize_cuda_version(value.trim()) {
                    legacy = Some(parsed);
                }
            }
            _ => {}
        }
    }
    umd.or(legacy)
}

#[cfg(test)]
mod tests {
    use super::*;

    const SYSTEM_JSON: &str = r#"{"hostname":"DESKTOP-EXAMPLE","os":{"name":"Microsoft Windows 11 企业版","version":"10.0.26300","build":"26300","architecture":"64 位"},"cpu":{"model":"Intel(R) Core(TM) i5-14600KF","physical_cores":14,"logical_cores":20,"max_clock_mhz":3500,"l2_cache_bytes":20971520,"l3_cache_bytes":25165824},"memory":{"total_bytes":34138931200,"available_bytes":18505662464}}"#;

    const GPU_CSV: &str = "0, NVIDIA GeForce RTX 5050, 8151, 5775, 2136, 621.14, 12.0\n";

    fn system_json_with(needle: &str, replacement: &str) -> String {
        assert!(SYSTEM_JSON.contains(needle), "needle not found: {needle}");
        SYSTEM_JSON.replacen(needle, replacement, 1)
    }

    #[test]
    fn parses_the_real_system_info_shape() {
        let info = parse_system_info(SYSTEM_JSON).expect("sample system info");
        assert_eq!(info.hostname, "DESKTOP-EXAMPLE");
        assert_eq!(info.os.name, "Microsoft Windows 11 企业版");
        assert_eq!(info.os.version, "10.0.26300");
        assert_eq!(info.os.build, "26300");
        assert_eq!(info.os.architecture, "64 位");
        assert_eq!(info.cpu.model, "Intel(R) Core(TM) i5-14600KF");
        assert_eq!(info.cpu.physical_cores, 14);
        assert_eq!(info.cpu.logical_cores, 20);
        assert_eq!(info.cpu.max_clock_mhz, 3500);
        assert_eq!(info.cpu.l2_cache_bytes, 20_971_520);
        assert_eq!(info.cpu.l3_cache_bytes, 25_165_824);
        assert_eq!(info.memory.total_bytes, 34_138_931_200);
        assert_eq!(info.memory.available_bytes, 18_505_662_464);
    }

    #[test]
    fn trims_strings_from_the_system_query() {
        let json = system_json_with(
            "\"model\":\"Intel(R) Core(TM) i5-14600KF\"",
            "\"model\":\"  Intel(R) Core(TM) i5-14600KF  \"",
        );
        let info = parse_system_info(&json).unwrap();
        assert_eq!(info.cpu.model, "Intel(R) Core(TM) i5-14600KF");
    }

    #[test]
    fn rejects_non_json_and_non_object_roots() {
        assert!(matches!(
            parse_system_info("not json"),
            Err(HardwareError::InvalidOutput {
                source: "PowerShell 系统信息",
                ..
            })
        ));
        assert!(parse_system_info("[]").is_err());
        assert!(parse_system_info("\"text\"").is_err());
    }

    #[test]
    fn rejects_missing_and_wrongly_typed_fields() {
        for needle in [
            "\"hostname\":\"DESKTOP-EXAMPLE\",",
            "\"os\":{",
            "\"cpu\":{",
            "\"memory\":{",
            "\"physical_cores\":14",
            "\"total_bytes\":34138931200",
        ] {
            let json = system_json_with(needle, "");
            assert!(
                parse_system_info(&json).is_err(),
                "removing {needle} should fail"
            );
        }

        let wrong_type = system_json_with("\"hostname\":\"DESKTOP-EXAMPLE\"", "\"hostname\":7");
        let error = parse_system_info(&wrong_type).unwrap_err();
        assert!(error.to_string().contains("hostname"), "{error}");

        let wrong_number = system_json_with("\"physical_cores\":14", "\"physical_cores\":\"14\"");
        let error = parse_system_info(&wrong_number).unwrap_err();
        assert!(error.to_string().contains("cpu.physical_cores"), "{error}");
    }

    #[test]
    fn rejects_empty_system_strings() {
        for (needle, replacement) in [
            ("\"hostname\":\"DESKTOP-EXAMPLE\"", "\"hostname\":\"   \""),
            ("\"name\":\"Microsoft Windows 11 企业版\"", "\"name\":\"\""),
            (
                "\"model\":\"Intel(R) Core(TM) i5-14600KF\"",
                "\"model\":\"\"",
            ),
            ("\"version\":\"10.0.26300\"", "\"version\":\"\""),
            ("\"architecture\":\"64 位\"", "\"architecture\":\"\""),
        ] {
            let json = system_json_with(needle, replacement);
            assert!(
                parse_system_info(&json).is_err(),
                "should reject {replacement}"
            );
        }
    }

    #[test]
    fn rejects_inconsistent_cpu_and_memory_values() {
        let zero_physical = system_json_with("\"physical_cores\":14", "\"physical_cores\":0");
        let error = parse_system_info(&zero_physical).unwrap_err();
        assert!(error.to_string().contains("physical_cores"), "{error}");

        let logical_too_small = system_json_with("\"logical_cores\":20", "\"logical_cores\":8");
        let error = parse_system_info(&logical_too_small).unwrap_err();
        assert!(error.to_string().contains("logical_cores"), "{error}");

        let zero_total = system_json_with("\"total_bytes\":34138931200", "\"total_bytes\":0");
        let error = parse_system_info(&zero_total).unwrap_err();
        assert!(error.to_string().contains("memory.total_bytes"), "{error}");

        let available_too_large = system_json_with(
            "\"available_bytes\":18505662464",
            "\"available_bytes\":999999999999",
        );
        let error = parse_system_info(&available_too_large).unwrap_err();
        assert!(
            error.to_string().contains("memory.available_bytes"),
            "{error}"
        );
    }

    #[test]
    fn accepts_known_edges_for_optional_system_values() {
        // A VM may report a zero clock, empty caches and zero available memory.
        let json = system_json_with("\"max_clock_mhz\":3500", "\"max_clock_mhz\":0");
        let json = json.replacen("\"l2_cache_bytes\":20971520", "\"l2_cache_bytes\":0", 1);
        let json = json.replacen("\"l3_cache_bytes\":25165824", "\"l3_cache_bytes\":0", 1);
        let json = json.replacen(
            "\"available_bytes\":18505662464",
            "\"available_bytes\":0",
            1,
        );
        let info = parse_system_info(&json).unwrap();
        assert_eq!(info.cpu.max_clock_mhz, 0);
        assert_eq!(info.cpu.l2_cache_bytes, 0);
        assert_eq!(info.cpu.l3_cache_bytes, 0);
        assert_eq!(info.memory.available_bytes, 0);

        // physical == logical is valid (hyper-threading disabled).
        let json = system_json_with("\"logical_cores\":20", "\"logical_cores\":14");
        assert_eq!(parse_system_info(&json).unwrap().cpu.logical_cores, 14);
    }

    // ------------------------------------------------------------ nvidia-smi

    #[test]
    fn parses_the_target_gpu_line() {
        let gpus = parse_gpu_query_output(GPU_CSV, Some("13.5")).unwrap();
        assert_eq!(gpus.len(), 1);
        let gpu = &gpus[0];
        assert_eq!(gpu.index, 0);
        assert_eq!(gpu.name, "NVIDIA GeForce RTX 5050");
        assert_eq!(gpu.memory_total_bytes, 8151 * MIB);
        assert_eq!(gpu.memory_free_bytes, 5775 * MIB);
        assert_eq!(gpu.memory_used_bytes, 2136 * MIB);
        assert_eq!(gpu.memory_total_bytes, 8_546_942_976);
        assert_eq!(gpu.driver_version, "621.14");
        assert_eq!(gpu.compute_capability, "12.0");
        assert_eq!(gpu.cuda_umd_version.as_deref(), Some("13.5"));
        assert_eq!(gpu.telemetry_source, "nvidia-smi");
    }

    #[test]
    fn parses_multiple_gpus_and_blank_lines() {
        let csv = "\n0, NVIDIA GeForce RTX 5050, 8151, 5775, 2136, 621.14, 12.0\n\n1, NVIDIA RTX A4000, 16376, 16000, 376, 621.14, 8.6\n";
        let gpus = parse_gpu_query_output(csv, None).unwrap();
        assert_eq!(gpus.len(), 2);
        assert_eq!(gpus[0].index, 0);
        assert_eq!(gpus[1].index, 1);
        assert_eq!(gpus[1].name, "NVIDIA RTX A4000");
        assert_eq!(gpus[1].compute_capability, "8.6");
        assert_eq!(gpus[1].memory_total_bytes, 16376 * MIB);
        assert_eq!(gpus[1].cuda_umd_version, None);
    }

    #[test]
    fn empty_gpu_output_is_an_empty_list_not_an_error() {
        assert_eq!(parse_gpu_query_output("", None).unwrap(), Vec::new());
        assert_eq!(parse_gpu_query_output("  \n\n ", None).unwrap(), Vec::new());
    }

    #[test]
    fn parses_gpu_names_that_contain_commas() {
        let csv = "0, NVIDIA Test GPU, Special Edition, 1000, 500, 500, 1.2.3, 9.0\n";
        let gpus = parse_gpu_query_output(csv, None).unwrap();
        assert_eq!(gpus.len(), 1);
        assert_eq!(gpus[0].name, "NVIDIA Test GPU, Special Edition");
        assert_eq!(gpus[0].memory_total_bytes, 1000 * MIB);
        assert_eq!(gpus[0].driver_version, "1.2.3");
        assert_eq!(gpus[0].compute_capability, "9.0");
    }

    #[test]
    fn compute_capability_string_is_preserved_verbatim() {
        let csv = "0, GPU, 1000, 500, 500, 1.0, 12.0\n";
        let gpus = parse_gpu_query_output(csv, None).unwrap();
        assert_eq!(gpus[0].compute_capability, "12.0");
        assert_ne!(gpus[0].compute_capability, "12");
    }

    #[test]
    fn rejects_malformed_gpu_lines() {
        let cases = [
            "0, GPU, 8151, 5775, 2136, 621.14\n",       // too few fields
            "x, GPU, 8151, 5775, 2136, 621.14, 12.0\n", // bad index
            "0, GPU, many, 5775, 2136, 621.14, 12.0\n", // bad memory
            "0, GPU, 8151, 5775, 2136, 621.14, 12.0\n0, GPU2, 8000, 5000, 3000, 1.0, 9.0\n", // duplicate index
            "0, , 8151, 5775, 2136, 621.14, 12.0\n", // empty name
            "0, GPU, 8151, 5775, 2136, , 12.0\n",    // empty driver
            "0, GPU, 8151, 5775, 2136, 621.14, \n",  // empty compute capability
            "0, GPU, 8151, 5775, 9000, 621.14, 12.0\n", // used > total
            "0, GPU, 8151, 9000, 2136, 621.14, 12.0\n", // free > total
            "0, GPU, 18000000000000000000, 1, 1, 621.14, 12.0\n", // MiB -> bytes overflow
            "-1, GPU, 8151, 5775, 2136, 621.14, 12.0\n", // negative index
        ];
        for case in cases {
            let error =
                parse_gpu_query_output(case, None).expect_err(&format!("should reject: {case:?}"));
            assert!(
                matches!(
                    error,
                    HardwareError::InvalidOutput {
                        source: "nvidia-smi",
                        ..
                    }
                ),
                "unexpected error for {case:?}: {error:?}"
            );
        }
    }

    #[test]
    fn blank_cuda_version_is_normalized_to_none() {
        let gpus = parse_gpu_query_output(GPU_CSV, Some("  ")).unwrap();
        assert_eq!(gpus[0].cuda_umd_version, None);
        let gpus = parse_gpu_query_output(GPU_CSV, Some(" 13.5 ")).unwrap();
        assert_eq!(gpus[0].cuda_umd_version.as_deref(), Some("13.5"));
    }

    // ------------------------------------------------------ CUDA version query

    const NVIDIA_SMI_Q: &str = "\n==============NVSMI LOG==============\n\nTimestamp                                              : Fri Dec 18 00:38:32 2026\nDriver Version                                         : 621.14 [Deprecated; will be removed in CUDA 14.0. Use KMD Version instead]\nCUDA Version                                           : 13.5 [Deprecated; will be removed in CUDA 14.0. Use CUDA UMD Version instead]\nKMD Version                                            : 621.14\nCUDA UMD Version                                       : 13.5\n\nAttached GPUs                                          : 1\nGPU 00000000:01:00.0\n    Product Name                                       : NVIDIA GeForce RTX 5050\n";

    #[test]
    fn parses_cuda_umd_version_from_nvidia_smi_q() {
        assert_eq!(
            parse_cuda_umd_version(NVIDIA_SMI_Q),
            Some("13.5".to_owned())
        );
    }

    #[test]
    fn prefers_cuda_umd_version_over_legacy_cuda_version() {
        let output = "CUDA Version : 12.8\nCUDA UMD Version : 13.1\n";
        assert_eq!(parse_cuda_umd_version(output), Some("13.1".to_owned()));
    }

    #[test]
    fn falls_back_to_legacy_cuda_version() {
        let output = "Driver Version : 560.94\nCUDA Version : 12.6\n";
        assert_eq!(parse_cuda_umd_version(output), Some("12.6".to_owned()));
        let deprecated = "CUDA Version : 13.5 [Deprecated; will be removed in CUDA 14.0]\n";
        assert_eq!(parse_cuda_umd_version(deprecated), Some("13.5".to_owned()));
    }

    #[test]
    fn cuda_version_is_none_when_absent_or_not_numeric() {
        assert_eq!(parse_cuda_umd_version(""), None);
        assert_eq!(parse_cuda_umd_version("Driver Version : 621.14\n"), None);
        assert_eq!(parse_cuda_umd_version("CUDA Version : N/A\n"), None);
        assert_eq!(
            parse_cuda_umd_version("CUDA UMD Version : Not Available\n"),
            None
        );
        // Only the first whitespace-delimited token is used, so a free-form
        // trailing annotation after a numeric version is tolerated.
        assert_eq!(
            parse_cuda_umd_version("CUDA Version : 13.5 beta\n"),
            Some("13.5".to_owned())
        );
        // UMD line with an unusable value falls back to the legacy line.
        let output = "CUDA UMD Version : N/A\nCUDA Version : 12.8\n";
        assert_eq!(parse_cuda_umd_version(output), Some("12.8".to_owned()));
    }

    #[test]
    fn unrelated_colon_lines_are_ignored() {
        let output =
            "    CUDA Compute Capability : 12.0\n    Product Name : GPU\n    CUDA Version : 13.5\n";
        assert_eq!(parse_cuda_umd_version(output), Some("13.5".to_owned()));
    }
}
