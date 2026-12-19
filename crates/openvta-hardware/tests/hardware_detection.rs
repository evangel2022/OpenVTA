// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Lei Meng

//! Real-hardware integration test for `openvta_hardware::collect()`.
//!
//! Unlike the unit tests, this test runs the real read-only PowerShell CIM
//! query and the real `nvidia-smi` on the build machine. The OpenVTA P0 target
//! is the lab machine with an RTX 5050 (Blackwell, compute capability 12.0);
//! the test asserts that the probe actually detects that GPU. Other GPUs may
//! also be present.

use std::collections::BTreeSet;
use std::time::{SystemTime, UNIX_EPOCH};

use openvta_hardware::{HARDWARE_SCHEMA_VERSION, HardwareSnapshot, collect};

fn now_unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("system clock must be after the Unix epoch")
        .as_millis()
        .try_into()
        .expect("current time fits in u64 milliseconds")
}

#[test]
fn probe_detects_target_rtx_5050_and_returns_consistent_snapshot() {
    let before = now_unix_ms();
    let snapshot: HardwareSnapshot = collect().expect("read-only hardware collection must succeed");
    let after = now_unix_ms();

    // ------------------------------------------------------------- Schema/time
    assert_eq!(snapshot.schema_version, 1);
    assert_eq!(snapshot.schema_version, HARDWARE_SCHEMA_VERSION);
    assert!(
        snapshot.captured_at_unix_ms >= before && snapshot.captured_at_unix_ms <= after,
        "captured_at_unix_ms {} must lie within [{before}, {after}]",
        snapshot.captured_at_unix_ms
    );
    assert!(snapshot.captured_at_unix_ms > 1_577_836_800_000);

    // ----------------------------------------------------------------- Hostname
    assert!(
        !snapshot.hostname.trim().is_empty(),
        "hostname must not be empty"
    );
    if let Ok(env_hostname) = std::env::var("COMPUTERNAME") {
        assert!(
            snapshot.hostname.eq_ignore_ascii_case(&env_hostname),
            "hostname {:?} should match COMPUTERNAME {:?}",
            snapshot.hostname,
            env_hostname
        );
    }

    // ----------------------------------------------------------------------- OS
    assert!(!snapshot.os.name.trim().is_empty());
    assert!(
        snapshot.os.name.to_ascii_lowercase().contains("windows"),
        "expected a Windows host, got os.name = {:?}",
        snapshot.os.name
    );
    assert!(!snapshot.os.version.trim().is_empty());
    assert!(!snapshot.os.build.trim().is_empty());
    assert!(
        snapshot.os.build.chars().all(|ch| ch.is_ascii_digit()),
        "build = {:?}",
        snapshot.os.build
    );
    assert!(!snapshot.os.architecture.trim().is_empty());
    assert!(
        snapshot.os.architecture.contains("64")
            || snapshot.os.architecture.eq_ignore_ascii_case("x64"),
        "expected a 64-bit OS architecture, got {:?}",
        snapshot.os.architecture
    );

    // ---------------------------------------------------------------------- CPU
    assert!(!snapshot.cpu.model.trim().is_empty());
    assert!(
        snapshot.cpu.model.contains("i5-14600KF"),
        "expected the lab machine CPU (i5-14600KF), got {:?}",
        snapshot.cpu.model
    );
    assert_eq!(
        snapshot.cpu.physical_cores, 14,
        "i5-14600KF has 14 physical cores"
    );
    assert_eq!(
        snapshot.cpu.logical_cores, 20,
        "i5-14600KF has 20 logical cores"
    );
    assert!(snapshot.cpu.logical_cores >= snapshot.cpu.physical_cores);
    assert!(
        snapshot.cpu.max_clock_mhz > 0,
        "max clock should be reported"
    );
    assert!(
        snapshot.cpu.l2_cache_bytes > 0 && snapshot.cpu.l2_cache_bytes % 1024 == 0,
        "L2 cache must be a positive KiB multiple, got {}",
        snapshot.cpu.l2_cache_bytes
    );
    assert!(
        snapshot.cpu.l3_cache_bytes > 0 && snapshot.cpu.l3_cache_bytes % 1024 == 0,
        "L3 cache must be a positive KiB multiple, got {}",
        snapshot.cpu.l3_cache_bytes
    );

    // ------------------------------------------------------------------- Memory
    assert!(
        snapshot.memory.total_bytes > 32_000_000_000,
        "expected ~32 GiB RAM, got {} bytes",
        snapshot.memory.total_bytes
    );
    assert!(snapshot.memory.available_bytes > 0);
    assert!(snapshot.memory.available_bytes <= snapshot.memory.total_bytes);
    assert_eq!(snapshot.memory.total_bytes % 1024, 0);
    assert_eq!(snapshot.memory.available_bytes % 1024, 0);

    // --------------------------------------------------------------------- GPUs
    assert!(
        snapshot.warnings.is_empty(),
        "expected a clean probe on the target machine, got warnings: {:?}",
        snapshot.warnings
    );
    assert!(
        !snapshot.gpus.is_empty(),
        "nvidia-smi should report at least the RTX 5050"
    );

    let mut indices = BTreeSet::new();
    for gpu in &snapshot.gpus {
        assert!(
            indices.insert(gpu.index),
            "GPU index {} reported twice",
            gpu.index
        );
        assert!(!gpu.name.trim().is_empty());
        assert!(!gpu.driver_version.trim().is_empty());
        assert!(!gpu.compute_capability.trim().is_empty());
        assert_eq!(gpu.telemetry_source, "nvidia-smi");
        assert!(
            gpu.memory_total_bytes > 0,
            "{} has zero total memory",
            gpu.name
        );
        assert!(
            gpu.memory_total_bytes % (1024 * 1024) == 0,
            "{} total memory must be a whole number of MiB, got {}",
            gpu.name,
            gpu.memory_total_bytes
        );
        assert!(
            gpu.memory_free_bytes % (1024 * 1024) == 0
                && gpu.memory_used_bytes % (1024 * 1024) == 0,
            "{} free/used memory must be whole MiB values",
            gpu.name
        );
        assert!(
            gpu.memory_free_bytes <= gpu.memory_total_bytes,
            "{} free ({}) exceeds total ({})",
            gpu.name,
            gpu.memory_free_bytes,
            gpu.memory_total_bytes
        );
        assert!(
            gpu.memory_used_bytes <= gpu.memory_total_bytes,
            "{} used ({}) exceeds total ({})",
            gpu.name,
            gpu.memory_used_bytes,
            gpu.memory_total_bytes
        );
        if let Some(version) = &gpu.cuda_umd_version {
            assert!(!version.trim().is_empty());
            assert!(
                version.chars().next().is_some_and(|ch| ch.is_ascii_digit()),
                "CUDA UMD version should start with a digit, got {version:?}"
            );
        }
    }

    // Target-hardware assertion required by the P0 acceptance criteria: the
    // RTX 5050 must be detected and its compute capability must be 12.0.
    let target_gpu = snapshot
        .gpus
        .iter()
        .find(|gpu| gpu.name.contains("RTX 5050"))
        .unwrap_or_else(|| {
            panic!(
                "RTX 5050 was not detected; probe reported GPUs: {:?}",
                snapshot
                    .gpus
                    .iter()
                    .map(|gpu| &gpu.name)
                    .collect::<Vec<_>>()
            )
        });
    assert_eq!(
        target_gpu.compute_capability, "12.0",
        "RTX 5050 compute capability must be preserved as the string \"12.0\" (got {:?})",
        target_gpu.compute_capability
    );
    // 8151 MiB as reported by nvidia-smi, converted with x 1024 x 1024.
    assert_eq!(
        target_gpu.memory_total_bytes,
        8151 * 1024 * 1024,
        "RTX 5050 total memory should be 8151 MiB converted to bytes"
    );
    assert_eq!(target_gpu.driver_version, "621.14");
    assert_eq!(target_gpu.cuda_umd_version.as_deref(), Some("13.5"));
    assert!(target_gpu.memory_free_bytes > 0);
    assert!(target_gpu.memory_used_bytes > 0);
    assert!(
        target_gpu.memory_free_bytes + target_gpu.memory_used_bytes
            <= target_gpu.memory_total_bytes
    );

    // --------------------------------------------------- JSON output consistency
    let json = snapshot.to_json();
    assert!(
        !json.contains('\n'),
        "probe JSON must stay on a single line"
    );
    assert!(
        json.starts_with("{\"schema_version\":1,"),
        "unexpected JSON prefix: {json}"
    );
    assert!(json.ends_with('}'));
    assert!(
        json.contains("\"name\":\"NVIDIA GeForce RTX 5050\""),
        "JSON missing RTX 5050: {json}"
    );
    assert!(
        json.contains("\"compute_capability\":\"12.0\""),
        "JSON missing compute capability 12.0: {json}"
    );
    assert!(
        json.contains("\"cuda_umd_version\":\"13.5\""),
        "JSON missing CUDA UMD 13.5: {json}"
    );
    assert!(
        json.contains("\"driver_version\":\"621.14\""),
        "JSON missing driver 621.14: {json}"
    );
    assert!(
        json.contains("\"telemetry_source\":\"nvidia-smi\""),
        "JSON missing telemetry_source: {json}"
    );
    assert!(
        json.ends_with("\"warnings\":[]}"),
        "expected no warnings in JSON: {json}"
    );
}
