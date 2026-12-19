// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Lei Meng

//! Windows collector: read-only PowerShell CIM queries plus `nvidia-smi`.

use std::io::ErrorKind;
use std::process::{Command, Output};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::encoding::{base64_decode, base64_encode, utf16le_bytes};
use crate::parse::{SystemInfo, parse_cuda_umd_version, parse_gpu_query_output, parse_system_info};
use crate::{GpuInfo, HARDWARE_SCHEMA_VERSION, HardwareError, HardwareSnapshot};

/// Read-only PowerShell/CIM query for hostname, OS, CPU and memory.
///
/// The script only calls `Get-CimInstance` and never writes anything. Its
/// compact JSON result is returned as base64 of the UTF-8 bytes so stdout stays
/// pure ASCII regardless of the console code page (the OS caption is localized,
/// for example Chinese on this machine).
const SYSTEM_QUERY_SCRIPT: &str = r#"$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
$os = Get-CimInstance -ClassName Win32_OperatingSystem
$cpus = @(Get-CimInstance -ClassName Win32_Processor)
$cs = Get-CimInstance -ClassName Win32_ComputerSystem
$cpuModel = (@($cpus | ForEach-Object { ([string]$_.Name).Trim() } | Where-Object { $_ -ne '' }) -join '; ')
$physicalCores = [int64](($cpus | Measure-Object -Property NumberOfCores -Sum).Sum)
$logicalCores = [int64](($cpus | Measure-Object -Property NumberOfLogicalProcessors -Sum).Sum)
$maxClock = [int64](($cpus | Measure-Object -Property MaxClockSpeed -Maximum).Maximum)
$l2Kb = [int64](($cpus | Measure-Object -Property L2CacheSize -Sum).Sum)
$l3Kb = [int64](($cpus | Measure-Object -Property L3CacheSize -Sum).Sum)
$payload = [ordered]@{
  hostname = [string]$cs.Name
  os = [ordered]@{ name = [string]$os.Caption; version = [string]$os.Version; build = [string]$os.BuildNumber; architecture = [string]$os.OSArchitecture }
  cpu = [ordered]@{ model = $cpuModel; physical_cores = $physicalCores; logical_cores = $logicalCores; max_clock_mhz = $maxClock; l2_cache_bytes = ($l2Kb * 1024); l3_cache_bytes = ($l3Kb * 1024) }
  memory = [ordered]@{ total_bytes = ([int64]$os.TotalVisibleMemorySize * 1024); available_bytes = ([int64]$os.FreePhysicalMemory * 1024) }
}
$json = $payload | ConvertTo-Json -Depth 6 -Compress
[Console]::Out.Write([Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes($json)))
"#;

const GPU_QUERY_ARGS: [&str; 2] = [
    "--query-gpu=index,name,memory.total,memory.free,memory.used,driver_version,compute_cap",
    "--format=csv,noheader,nounits",
];

fn unix_time_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |duration| {
            u64::try_from(duration.as_millis()).unwrap_or(u64::MAX)
        })
}

/// Truncates a diagnostic string to at most `max_chars` characters (never
/// splits a UTF-8 code point) and appends an ellipsis when shortened.
fn truncate(text: &str, max_chars: usize) -> String {
    if text.chars().count() <= max_chars {
        return text.to_owned();
    }
    let mut shortened: String = text.chars().take(max_chars).collect();
    shortened.push('…');
    shortened
}

fn summarize_stderr(stderr: &[u8], max_chars: usize) -> String {
    let text = String::from_utf8_lossy(stderr);
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    truncate(trimmed, max_chars)
}

fn run_powershell(script: &str) -> Result<Vec<u8>, HardwareError> {
    let encoded = base64_encode(&utf16le_bytes(script));
    let args = [
        "-NoLogo",
        "-NoProfile",
        "-NonInteractive",
        "-ExecutionPolicy",
        "Bypass",
        "-EncodedCommand",
        encoded.as_str(),
    ];

    let mut missing = Vec::new();
    for program in ["powershell.exe", "pwsh.exe"] {
        match Command::new(program).args(args).output() {
            Ok(output) => {
                if output.status.success() {
                    return Ok(output.stdout);
                }
                return Err(HardwareError::CommandFailed {
                    program: program.to_owned(),
                    exit_code: output.status.code(),
                    stderr: summarize_stderr(&output.stderr, 600),
                });
            }
            Err(error) if error.kind() == ErrorKind::NotFound => {
                missing.push(format!("{program}: {error}"));
            }
            Err(error) => {
                return Err(HardwareError::CommandSpawn {
                    program: program.to_owned(),
                    message: error.to_string(),
                });
            }
        }
    }

    Err(HardwareError::CommandSpawn {
        program: "powershell.exe / pwsh.exe".to_owned(),
        message: format!(
            "未找到可用的 PowerShell 可执行文件（{}）",
            missing.join("; ")
        ),
    })
}

/// Runs the PowerShell system query and returns the decoded UTF-8 JSON text.
fn query_system_json() -> Result<String, HardwareError> {
    let stdout = run_powershell(SYSTEM_QUERY_SCRIPT)?;
    let encoded = std::str::from_utf8(&stdout).map_err(|error| HardwareError::InvalidOutput {
        source: "PowerShell 系统信息",
        message: format!("stdout 不是 ASCII/UTF-8：{error}"),
    })?;
    let bytes = base64_decode(encoded.trim()).map_err(|message| HardwareError::InvalidOutput {
        source: "PowerShell 系统信息",
        message: format!("stdout 不是合法的 Base64：{message}"),
    })?;
    String::from_utf8(bytes).map_err(|error| HardwareError::InvalidOutput {
        source: "PowerShell 系统信息",
        message: format!("Base64 解码后的内容不是 UTF-8：{error}"),
    })
}

fn query_system_info() -> Result<SystemInfo, HardwareError> {
    let json_text = query_system_json()?;
    parse_system_info(&json_text)
}

/// Queries `nvidia-smi -q` for the driver-level CUDA UMD version. Failures are
/// non-fatal and appended to `warnings`.
fn query_cuda_umd_version(warnings: &mut Vec<String>) -> Option<String> {
    let output = match Command::new("nvidia-smi").arg("-q").output() {
        Ok(output) if output.status.success() => output,
        Ok(output) => {
            warnings.push(format!(
                "CUDA UMD 版本探测失败：nvidia-smi -q 退出码 {:?}",
                output.status.code()
            ));
            return None;
        }
        Err(error) => {
            warnings.push(format!(
                "CUDA UMD 版本探测失败：无法运行 nvidia-smi -q（{error}）"
            ));
            return None;
        }
    };
    let stdout = String::from_utf8_lossy(&output.stdout);
    let version = parse_cuda_umd_version(&stdout);
    if version.is_none() {
        warnings.push(
            "CUDA UMD 版本探测：nvidia-smi -q 输出中未找到 CUDA UMD Version/CUDA Version 字段"
                .to_owned(),
        );
    }
    version
}

/// Queries NVIDIA GPU telemetry. Any failure degrades to an empty GPU list plus
/// warnings; it never fails the whole hardware snapshot.
fn query_gpus() -> (Vec<GpuInfo>, Vec<String>) {
    query_gpus_with("nvidia-smi")
}

/// Implementation of [`query_gpus`] parameterized by the GPU tool executable so
/// the failure/degradation paths can be tested without touching the system.
///
/// Failure modes covered here (all non-fatal): tool missing, non-zero exit,
/// empty output, and malformed output.
fn query_gpus_with(program: &str) -> (Vec<GpuInfo>, Vec<String>) {
    let mut warnings = Vec::new();

    let output: Output = match Command::new(program).args(GPU_QUERY_ARGS).output() {
        Ok(output) => output,
        Err(error) => {
            warnings.push(format!(
                "GPU 探测失败：无法运行 {program}（{error}）；gpus 为空"
            ));
            return (Vec::new(), warnings);
        }
    };

    if !output.status.success() {
        let stderr = summarize_stderr(&output.stderr, 400);
        let detail = match (output.status.code(), stderr.is_empty()) {
            (Some(code), true) => format!("退出码 {code}"),
            (Some(code), false) => format!("退出码 {code}：{stderr}"),
            (None, true) => "进程被终止且无退出码".to_owned(),
            (None, false) => format!("进程被终止且无退出码：{stderr}"),
        };
        warnings.push(format!(
            "GPU 探测失败：{program} 查询失败（{detail}）；gpus 为空"
        ));
        return (Vec::new(), warnings);
    }

    let stdout = String::from_utf8_lossy(&output.stdout);
    let cuda_umd_version = query_cuda_umd_version(&mut warnings);

    match parse_gpu_query_output(&stdout, cuda_umd_version.as_deref()) {
        Ok(gpus) if gpus.is_empty() => {
            warnings.push("GPU 探测失败：nvidia-smi 未返回任何 GPU 记录；gpus 为空".to_owned());
            (Vec::new(), warnings)
        }
        Ok(gpus) => (gpus, warnings),
        Err(error) => {
            warnings.push(format!("GPU 探测失败：{error}；gpus 为空"));
            (Vec::new(), warnings)
        }
    }
}

pub(crate) fn collect() -> Result<HardwareSnapshot, HardwareError> {
    let captured_at_unix_ms = unix_time_ms();
    let system = query_system_info()?;
    let (gpus, warnings) = query_gpus();

    Ok(HardwareSnapshot {
        schema_version: HARDWARE_SCHEMA_VERSION,
        captured_at_unix_ms,
        hostname: system.hostname,
        os: system.os,
        cpu: system.cpu,
        memory: system.memory,
        gpus,
        warnings,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn truncate_keeps_short_text_and_caps_long_text_on_char_boundaries() {
        assert_eq!(truncate("hello", 10), "hello");
        assert_eq!(truncate("hello", 5), "hello");
        assert_eq!(truncate("hello", 4), "hell…");
        assert_eq!(truncate("中文中文", 2), "中文…");
        assert_eq!(truncate("", 0), "");
        assert_eq!(truncate("abc", 0), "…");
    }

    #[test]
    fn unix_time_is_after_2020() {
        // 2020-01-01T00:00:00Z in milliseconds.
        assert!(unix_time_ms() > 1_577_836_800_000);
    }

    #[test]
    fn powershell_script_is_encoded_as_utf16le_base64() {
        let encoded = base64_encode(&utf16le_bytes(SYSTEM_QUERY_SCRIPT));
        assert!(encoded.is_ascii());
        assert!(encoded.starts_with("JABF"));
        let decoded = base64_decode(&encoded).unwrap();
        let units: Vec<u16> = decoded
            .chunks_exact(2)
            .map(|pair| u16::from_le_bytes([pair[0], pair[1]]))
            .collect();
        assert_eq!(String::from_utf16(&units).unwrap(), SYSTEM_QUERY_SCRIPT);
    }

    #[test]
    fn missing_gpu_tool_degrades_to_empty_gpus_and_warning() {
        let missing = "openvta-missing-nvidia-smi-for-test";
        let (gpus, warnings) = query_gpus_with(missing);

        assert!(
            gpus.is_empty(),
            "a missing GPU tool must yield an empty gpus list"
        );
        assert_eq!(
            warnings.len(),
            1,
            "expected exactly one warning: {warnings:?}"
        );
        assert!(warnings[0].contains("GPU 探测失败"), "{}", warnings[0]);
        assert!(warnings[0].contains(missing), "{}", warnings[0]);
        assert!(warnings[0].contains("gpus 为空"), "{}", warnings[0]);
    }

    #[test]
    fn failing_gpu_tool_exit_degrades_to_empty_gpus_and_warning() {
        // `where.exe` is a standard Windows tool; invoked with the nvidia-smi
        // query arguments it exits non-zero and writes to stderr.
        let (gpus, warnings) = query_gpus_with("where.exe");

        assert!(
            gpus.is_empty(),
            "a failing GPU tool must yield an empty gpus list"
        );
        assert_eq!(
            warnings.len(),
            1,
            "expected exactly one warning: {warnings:?}"
        );
        assert!(warnings[0].contains("GPU 探测失败"), "{}", warnings[0]);
        assert!(
            warnings[0].contains("where.exe 查询失败"),
            "{}",
            warnings[0]
        );
        assert!(warnings[0].contains("gpus 为空"), "{}", warnings[0]);
        assert!(warnings[0].contains("退出码"), "{}", warnings[0]);
    }

    #[test]
    fn gpu_query_arguments_request_all_contract_fields() {
        let joined = GPU_QUERY_ARGS.join(" ");
        for field in [
            "index",
            "name",
            "memory.total",
            "memory.free",
            "memory.used",
            "driver_version",
            "compute_cap",
        ] {
            assert!(joined.contains(field), "missing query field {field}");
        }
        assert!(joined.contains("noheader"));
        assert!(joined.contains("nounits"));
    }
}
