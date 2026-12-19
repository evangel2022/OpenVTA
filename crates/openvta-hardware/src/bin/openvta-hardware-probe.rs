// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Lei Meng

//! `openvta-hardware-probe`: print the read-only hardware snapshot as a single
//! line of JSON on stdout.
//!
//! On success the exit code is 0 and stdout contains exactly one compact JSON
//! document (see [`openvta_hardware::HardwareSnapshot::to_json`]). On failure
//! the error is written to stderr and the exit code is non-zero.

use std::process::ExitCode;

fn main() -> ExitCode {
    match openvta_hardware::collect() {
        Ok(snapshot) => {
            println!("{}", snapshot.to_json());
            ExitCode::SUCCESS
        }
        Err(error) => {
            eprintln!("openvta-hardware-probe: 硬件探测失败：{error}");
            ExitCode::FAILURE
        }
    }
}
