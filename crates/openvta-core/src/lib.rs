// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Lei Meng

//! OpenVTA P0 core: unified model adapter contract, single-threaded runtime
//! control plane and the benchmark record schema.
//!
//! The crate composes the three foundation crates:
//!
//! * [`openvta_hardware`] supplies real, read-only hardware snapshots;
//! * [`openvta_memory`] supplies the memory budget / offload planning types;
//! * [`openvta_scheduler`] supplies the strict FIFO task scheduler.
//!
//! P0 is a skeleton: no real model adapter exists, no weights are loaded and no
//! GPU kernels or offload transfers are executed. The runtime control plane is
//! single-threaded, synchronous and cooperative.
//!
//! ```
//! use openvta_core::runtime::{Runtime, RuntimeConfig, RuntimeState};
//! use openvta_core::{Device, OffloadPolicy};
//!
//! let mut runtime =
//!     Runtime::new(RuntimeConfig::new(Device::Cpu, OffloadPolicy::Disabled, 4)).unwrap();
//! assert_eq!(runtime.state(), RuntimeState::Created);
//! runtime.shutdown().unwrap();
//! assert_eq!(runtime.state(), RuntimeState::Stopped);
//! ```

pub mod benchmark;
pub mod model;
pub mod runtime;

pub use benchmark::{
    BENCHMARK_SCHEMA_VERSION, BenchmarkKind, BenchmarkRecord, BenchmarkStatus,
    BenchmarkValidationError,
};
pub use model::{
    ExecutionContext, GenerationOutput, GenerationRequest, ModelAdapter, ModelDescriptor,
    ModelError, ModelFamily, Precision,
};
pub use runtime::{
    DEFAULT_MAX_QUEUE_DEPTH, ReleaseFailure, Runtime, RuntimeConfig, RuntimeError, RuntimeState,
    RuntimeStatus, TaskOutcome,
};

// Re-export the foundation types that appear in the core public API so callers
// can name them without adding direct dependencies on the leaf crates.
pub use openvta_memory::{Device, OffloadPolicy};
pub use openvta_scheduler::{TaskId, TaskState};
