// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Lei Meng

//! End-to-end integration tests for the OpenVTA P0 runtime control plane.
//!
//! These tests use a mock [`ModelAdapter`] and a synthetic hardware snapshot for
//! deterministic state-machine coverage, plus one test that runs the real
//! read-only hardware collection through [`Runtime::initialize`].
//!
//! No network, no model weights, no CUDA and no real offload are involved. The
//! only "performance" numbers are clearly-labelled mock benchmark records.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use openvta_core::benchmark::{
    BENCHMARK_SCHEMA_VERSION, BenchmarkKind, BenchmarkRecord, BenchmarkStatus,
    BenchmarkValidationError,
};
use openvta_core::model::{
    ExecutionContext, GenerationOutput, GenerationRequest, ModelAdapter, ModelDescriptor,
    ModelError, ModelFamily, Precision,
};
use openvta_core::runtime::{ReleaseFailure, Runtime, RuntimeConfig, RuntimeError, RuntimeState};
use openvta_core::{Device, OffloadPolicy, TaskId};
use openvta_hardware::{
    CpuInfo, GpuInfo, HARDWARE_SCHEMA_VERSION, HardwareSnapshot, MemoryInfo, OsInfo,
};

const MIB: u64 = 1024 * 1024;
const GIB: u64 = 1024 * MIB;

fn mib(value: u64) -> u64 {
    value * MIB
}

fn gib(value: u64) -> u64 {
    value * GIB
}

// ---------------------------------------------------------------- Mock model

/// Shared recorder inspected by tests after adapters have been moved into the
/// runtime as `Box<dyn ModelAdapter>`.
#[derive(Clone, Default)]
struct Recorder {
    events: Arc<Mutex<Vec<String>>>,
    prepare_contexts: Arc<Mutex<Vec<ExecutionContext>>>,
    generate_contexts: Arc<Mutex<Vec<ExecutionContext>>>,
}

impl Recorder {
    fn new() -> Self {
        Self::default()
    }

    fn push_event(&self, event: String) {
        self.events
            .lock()
            .expect("event log mutex must not be poisoned")
            .push(event);
    }

    fn events(&self) -> Vec<String> {
        self.events
            .lock()
            .expect("event log mutex must not be poisoned")
            .clone()
    }

    fn prepare_contexts(&self) -> Vec<ExecutionContext> {
        self.prepare_contexts
            .lock()
            .expect("prepare context mutex must not be poisoned")
            .clone()
    }

    fn generate_contexts(&self) -> Vec<ExecutionContext> {
        self.generate_contexts
            .lock()
            .expect("generate context mutex must not be poisoned")
            .clone()
    }
}

/// Configurable mock adapter. It records every lifecycle call and can be told
/// to fail at prepare, fail at generate, fail at release, enforce a width
/// multiple, or reject prompts containing a marker.
struct MockAdapter {
    descriptor: ModelDescriptor,
    recorder: Recorder,
    fail_prepare: bool,
    fail_generate: bool,
    fail_release: bool,
    width_step: Option<u32>,
    rejected_prompt_marker: Option<&'static str>,
}

impl MockAdapter {
    fn new(id: &str, recorder: &Recorder) -> Self {
        Self {
            descriptor: ModelDescriptor {
                id: id.to_owned(),
                family: ModelFamily::CogVideoX,
                upstream_repo: "mock/openvta-mock-model".to_owned(),
                upstream_revision: "0000000000000000000000000000000000000000".to_owned(),
                precision: Precision::F16,
            },
            recorder: recorder.clone(),
            fail_prepare: false,
            fail_generate: false,
            fail_release: false,
            width_step: None,
            rejected_prompt_marker: None,
        }
    }

    fn with_fail_prepare(mut self) -> Self {
        self.fail_prepare = true;
        self
    }

    fn with_fail_generate(mut self) -> Self {
        self.fail_generate = true;
        self
    }

    fn with_fail_release(mut self) -> Self {
        self.fail_release = true;
        self
    }

    fn with_width_step(mut self, step: u32) -> Self {
        self.width_step = Some(step);
        self
    }

    fn with_rejected_prompt(mut self, marker: &'static str) -> Self {
        self.rejected_prompt_marker = Some(marker);
        self
    }
}

impl ModelAdapter for MockAdapter {
    fn descriptor(&self) -> &ModelDescriptor {
        &self.descriptor
    }

    fn validate_request(&self, request: &GenerationRequest) -> Result<(), ModelError> {
        // Adapters enforce the common invariants first, then model limits.
        request.validate_common()?;
        if let Some(marker) = self.rejected_prompt_marker
            && request.prompt.contains(marker)
        {
            return Err(ModelError::invalid_request(format!(
                "prompt 包含被该模型拒绝的标记 `{marker}`"
            )));
        }
        if let Some(step) = self.width_step
            && request.width % step != 0
        {
            return Err(ModelError::invalid_request(format!(
                "width {} 不是 {step} 的倍数（模型特定限制）",
                request.width
            )));
        }
        Ok(())
    }

    fn prepare(&mut self, context: &ExecutionContext) -> Result<(), ModelError> {
        self.recorder
            .push_event(format!("prepare:{}", self.descriptor.id));
        self.recorder
            .prepare_contexts
            .lock()
            .expect("prepare context mutex must not be poisoned")
            .push(context.clone());
        if self.fail_prepare {
            return Err(ModelError::prepare("模拟准备失败"));
        }
        Ok(())
    }

    fn generate(
        &mut self,
        request: &GenerationRequest,
        context: &ExecutionContext,
    ) -> Result<GenerationOutput, ModelError> {
        self.recorder.push_event(format!(
            "generate:{}:{}",
            self.descriptor.id, request.prompt
        ));
        self.recorder
            .generate_contexts
            .lock()
            .expect("generate context mutex must not be poisoned")
            .push(context.clone());
        if self.fail_generate {
            return Err(ModelError::generation("模拟生成失败"));
        }

        let mut metadata = BTreeMap::new();
        metadata.insert("model_id".to_owned(), self.descriptor.id.clone());
        metadata.insert("prompt".to_owned(), request.prompt.clone());
        if let Some(seed) = request.seed {
            metadata.insert("seed".to_owned(), seed.to_string());
        }
        metadata.insert("steps".to_owned(), request.inference_steps.to_string());

        Ok(GenerationOutput {
            width: request.width,
            height: request.height,
            frame_count: request.frame_count,
            artifact: Some(format!("mock://{}/artifact", self.descriptor.id)),
            metadata,
        })
    }

    fn release(&mut self) -> Result<(), ModelError> {
        self.recorder
            .push_event(format!("release:{}", self.descriptor.id));
        if self.fail_release {
            return Err(ModelError::release("模拟释放失败"));
        }
        Ok(())
    }
}

// ------------------------------------------------------------------- Helpers

fn request(prompt: &str) -> GenerationRequest {
    GenerationRequest {
        prompt: prompt.to_owned(),
        width: 64,
        height: 64,
        frame_count: 8,
        inference_steps: 4,
        seed: Some(7),
    }
}

fn expected_metadata(
    model_id: &str,
    prompt: &str,
    seed: Option<u64>,
    steps: u32,
) -> BTreeMap<String, String> {
    let mut metadata = BTreeMap::new();
    metadata.insert("model_id".to_owned(), model_id.to_owned());
    metadata.insert("prompt".to_owned(), prompt.to_owned());
    if let Some(seed) = seed {
        metadata.insert("seed".to_owned(), seed.to_string());
    }
    metadata.insert("steps".to_owned(), steps.to_string());
    metadata
}

fn new_runtime(device: Device, policy: OffloadPolicy, max_queue_depth: usize) -> Runtime {
    Runtime::new(RuntimeConfig::new(device, policy, max_queue_depth))
        .expect("test runtime configuration must be valid")
}

fn synthetic_gpu(index: u32, name: &str, total_mib: u64, free_mib: u64, used_mib: u64) -> GpuInfo {
    GpuInfo {
        index,
        name: name.to_owned(),
        memory_total_bytes: mib(total_mib),
        memory_free_bytes: mib(free_mib),
        memory_used_bytes: mib(used_mib),
        driver_version: "621.14".to_owned(),
        compute_capability: "12.0".to_owned(),
        cuda_umd_version: Some("13.5".to_owned()),
        telemetry_source: "nvidia-smi".to_owned(),
    }
}

fn synthetic_snapshot(gpus: Vec<GpuInfo>) -> HardwareSnapshot {
    HardwareSnapshot {
        schema_version: HARDWARE_SCHEMA_VERSION,
        captured_at_unix_ms: 1_700_000_000_000,
        hostname: "openvta-test-host".to_owned(),
        os: OsInfo {
            name: "Test Windows".to_owned(),
            version: "10.0.26300".to_owned(),
            build: "26300".to_owned(),
            architecture: "x64".to_owned(),
        },
        cpu: CpuInfo {
            model: "Test CPU".to_owned(),
            physical_cores: 8,
            logical_cores: 16,
            max_clock_mhz: 3000,
            l2_cache_bytes: mib(4),
            l3_cache_bytes: mib(16),
        },
        memory: MemoryInfo {
            total_bytes: gib(32),
            available_bytes: gib(20),
        },
        gpus,
        warnings: Vec::new(),
    }
}

/// Host-only snapshot (no GPUs); memory: 32 GiB total / 20 GiB available.
fn host_only_snapshot() -> HardwareSnapshot {
    synthetic_snapshot(Vec::new())
}

/// Two-GPU snapshot:
/// * index 0: 8000 MiB total / 6000 MiB free / 2000 MiB used;
/// * index 1: 16000 MiB total / 12000 MiB free / 4000 MiB used.
fn cuda_snapshot() -> HardwareSnapshot {
    synthetic_snapshot(vec![
        synthetic_gpu(0, "NVIDIA Mock GPU 0", 8000, 6000, 2000),
        synthetic_gpu(1, "NVIDIA Mock GPU 1", 16000, 12000, 4000),
    ])
}

fn assert_invalid_state<T: std::fmt::Debug>(
    result: Result<T, RuntimeError>,
    operation: &str,
    state: RuntimeState,
) {
    match result {
        Err(RuntimeError::InvalidState {
            operation: actual_operation,
            state: actual_state,
        }) => {
            assert_eq!(actual_operation, operation);
            assert_eq!(actual_state, state);
        }
        other => panic!(
            "expected InvalidState {{ operation: {operation:?}, state: {state:?} }}, got {other:?}"
        ),
    }
}

// -------------------------------------------------------------- Real hardware

#[test]
fn real_hardware_initialize_reaches_ready_and_runs_a_task() {
    let recorder = Recorder::new();
    let mut runtime = new_runtime(Device::Cpu, OffloadPolicy::Disabled, 4);
    runtime
        .register_adapter(Box::new(MockAdapter::new("cogvideox-mock", &recorder)))
        .unwrap();

    // Real, read-only hardware collection through the runtime.
    runtime
        .initialize()
        .expect("real hardware collection must succeed on the target machine");
    assert_eq!(runtime.state(), RuntimeState::Ready);

    let snapshot = runtime
        .hardware_snapshot()
        .expect("initialized runtime must retain its hardware snapshot");
    assert_eq!(snapshot.schema_version, 1);
    assert!(!snapshot.hostname.trim().is_empty());
    assert!(
        snapshot.cpu.model.contains("i5-14600KF"),
        "expected the lab machine CPU, got {:?}",
        snapshot.cpu.model
    );
    assert_eq!(snapshot.cpu.logical_cores, 20);
    assert!(snapshot.memory.total_bytes > 32_000_000_000);
    let target_gpu = snapshot
        .gpus
        .iter()
        .find(|gpu| gpu.name.contains("RTX 5050"))
        .expect("real collect() must detect the target RTX 5050");
    assert_eq!(target_gpu.compute_capability, "12.0");
    assert_eq!(target_gpu.memory_total_bytes, 8151 * MIB);
    assert!(
        snapshot.warnings.is_empty(),
        "target machine should produce no GPU warnings: {:?}",
        snapshot.warnings
    );

    let budget = runtime
        .memory_budget()
        .expect("initialize must build a budget");
    assert_eq!(budget.host_total_bytes, snapshot.memory.total_bytes);
    assert_eq!(budget.host_available_bytes, snapshot.memory.available_bytes);
    assert_eq!(budget.device_total_bytes, 0, "CPU device memory must be 0");
    assert_eq!(budget.device_free_bytes, 0, "CPU device memory must be 0");
    assert_eq!(budget.host_reserve_bytes, 0);
    assert_eq!(budget.device_reserve_bytes, 0);

    // prepare ran once with the CPU/Disabled context.
    let cpu_disabled = ExecutionContext {
        device: Device::Cpu,
        offload_policy: OffloadPolicy::Disabled,
    };
    assert_eq!(recorder.events(), vec!["prepare:cogvideox-mock"]);
    assert_eq!(recorder.prepare_contexts(), vec![cpu_disabled.clone()]);
    assert!(recorder.generate_contexts().is_empty());

    runtime.start().unwrap();
    assert_eq!(runtime.state(), RuntimeState::Running);
    let task_id: TaskId = runtime
        .submit("cogvideox-mock", request("real hardware smoke"))
        .unwrap();
    let outcome = runtime.run_next().expect("mock task must succeed");
    assert_eq!(outcome.task_id, task_id);
    assert_eq!(outcome.model_id, "cogvideox-mock");
    assert_eq!(outcome.output.width, 64);
    assert_eq!(outcome.output.height, 64);
    assert_eq!(outcome.output.frame_count, 8);
    assert_eq!(
        outcome.output.artifact.as_deref(),
        Some("mock://cogvideox-mock/artifact")
    );
    assert_eq!(
        outcome.output.metadata,
        expected_metadata("cogvideox-mock", "real hardware smoke", Some(7), 4)
    );
    assert_eq!(recorder.generate_contexts(), vec![cpu_disabled]);

    runtime.shutdown().unwrap();
    assert_eq!(runtime.state(), RuntimeState::Stopped);
    assert_eq!(
        recorder.events(),
        vec![
            "prepare:cogvideox-mock",
            "generate:cogvideox-mock:real hardware smoke",
            "release:cogvideox-mock",
        ]
    );
    let status = runtime.status();
    assert_eq!(status.state, RuntimeState::Stopped);
    assert_eq!(status.registered_adapters, 1);
    assert_eq!(status.queued_tasks, 0);
    assert_eq!(status.submitted_tasks, 1);
    assert_eq!(status.succeeded_tasks, 1);
    assert_eq!(status.failed_tasks, 0);
    assert_eq!(status.cancelled_tasks, 0);
}

// -------------------------------------------------------------- State machine

#[test]
fn runtime_state_machine_enforces_legal_transitions() {
    let recorder = Recorder::new();
    let mut runtime = new_runtime(Device::Cpu, OffloadPolicy::Disabled, 2);
    runtime
        .register_adapter(Box::new(MockAdapter::new("good", &recorder)))
        .unwrap();

    // Created: only register_adapter, initialize*, shutdown are allowed.
    assert_invalid_state(runtime.start(), "start", RuntimeState::Created);
    assert_invalid_state(
        runtime.submit("good", request("x")),
        "submit",
        RuntimeState::Created,
    );
    assert_invalid_state(runtime.run_next(), "run_next", RuntimeState::Created);

    runtime
        .initialize_with_snapshot(host_only_snapshot())
        .expect("synthetic snapshot must initialize");
    assert_eq!(runtime.state(), RuntimeState::Ready);

    // Ready: only start and shutdown are allowed.
    assert_invalid_state(
        runtime.initialize_with_snapshot(host_only_snapshot()),
        "initialize_with_snapshot",
        RuntimeState::Ready,
    );
    assert_invalid_state(runtime.initialize(), "initialize", RuntimeState::Ready);
    assert_invalid_state(
        runtime.register_adapter(Box::new(MockAdapter::new("late", &recorder))),
        "register_adapter",
        RuntimeState::Ready,
    );
    assert_invalid_state(
        runtime.submit("good", request("x")),
        "submit",
        RuntimeState::Ready,
    );
    assert_invalid_state(runtime.run_next(), "run_next", RuntimeState::Ready);

    runtime.start().expect("Ready -> Running");
    assert_eq!(runtime.state(), RuntimeState::Running);

    // Running: start/initialize/register are rejected; submit/run_next work.
    assert_invalid_state(runtime.start(), "start", RuntimeState::Running);
    assert_invalid_state(runtime.initialize(), "initialize", RuntimeState::Running);
    assert_invalid_state(
        runtime.register_adapter(Box::new(MockAdapter::new("late", &recorder))),
        "register_adapter",
        RuntimeState::Running,
    );

    runtime.shutdown().expect("Running -> Stopped");
    assert_eq!(runtime.state(), RuntimeState::Stopped);

    // Stopped: shutdown is idempotent; everything else is rejected.
    for _ in 0..2 {
        assert_eq!(runtime.shutdown(), Ok(()));
        assert_eq!(runtime.state(), RuntimeState::Stopped);
    }
    assert_invalid_state(runtime.start(), "start", RuntimeState::Stopped);
    assert_invalid_state(
        runtime.submit("good", request("x")),
        "submit",
        RuntimeState::Stopped,
    );
    assert_invalid_state(runtime.run_next(), "run_next", RuntimeState::Stopped);
    assert_invalid_state(runtime.initialize(), "initialize", RuntimeState::Stopped);
    assert_invalid_state(
        runtime.initialize_with_snapshot(host_only_snapshot()),
        "initialize_with_snapshot",
        RuntimeState::Stopped,
    );
    assert_invalid_state(
        runtime.register_adapter(Box::new(MockAdapter::new("late", &recorder))),
        "register_adapter",
        RuntimeState::Stopped,
    );

    // Exactly one prepare and one release for the single registered adapter.
    assert_eq!(recorder.events(), vec!["prepare:good", "release:good"]);
    assert_eq!(recorder.prepare_contexts().len(), 1);
}

// --------------------------------------------------------------- Registration

#[test]
fn registration_requires_non_empty_unique_ids_only_in_created() {
    let recorder = Recorder::new();
    let mut runtime = new_runtime(Device::Cpu, OffloadPolicy::Disabled, 4);

    for invalid in ["", "   ", "\t\n"] {
        let error = runtime
            .register_adapter(Box::new(MockAdapter::new(invalid, &recorder)))
            .expect_err("empty/whitespace adapter id must be rejected");
        assert_eq!(error, RuntimeError::InvalidAdapterId, "id = {invalid:?}");
    }
    assert_eq!(runtime.status().registered_adapters, 0);

    runtime
        .register_adapter(Box::new(MockAdapter::new("model-a", &recorder)))
        .unwrap();
    runtime
        .register_adapter(Box::new(MockAdapter::new("model-b", &recorder)))
        .unwrap();

    let duplicate = runtime
        .register_adapter(Box::new(MockAdapter::new("model-a", &recorder)))
        .expect_err("duplicate adapter id must be rejected");
    assert_eq!(
        duplicate,
        RuntimeError::AdapterAlreadyRegistered {
            model_id: "model-a".to_owned()
        }
    );
    assert_eq!(runtime.status().registered_adapters, 2);
    assert!(
        recorder.events().is_empty(),
        "registration alone must not prepare or release adapters"
    );

    // Ids are compared exactly: a trailing space makes a distinct id.
    runtime
        .register_adapter(Box::new(MockAdapter::new("model-a ", &recorder)))
        .unwrap();
    assert_eq!(runtime.status().registered_adapters, 3);

    runtime
        .initialize_with_snapshot(host_only_snapshot())
        .unwrap();
    // prepare runs in registration order.
    assert_eq!(
        recorder.events(),
        vec!["prepare:model-a", "prepare:model-b", "prepare:model-a "]
    );

    // Registration is closed once the runtime leaves Created.
    assert_invalid_state(
        runtime.register_adapter(Box::new(MockAdapter::new("model-c", &recorder))),
        "register_adapter",
        RuntimeState::Ready,
    );
    assert_eq!(runtime.status().registered_adapters, 3);

    runtime.shutdown().unwrap();
    // release runs in reverse registration order.
    assert_eq!(
        recorder.events(),
        vec![
            "prepare:model-a",
            "prepare:model-b",
            "prepare:model-a ",
            "release:model-a ",
            "release:model-b",
            "release:model-a",
        ]
    );
}

// ---------------------------------------------------- Submit validation/queue

#[test]
fn submit_validates_state_adapter_queue_and_request() {
    let recorder = Recorder::new();
    let mut runtime = new_runtime(Device::Cpu, OffloadPolicy::Disabled, 2);
    runtime
        .register_adapter(Box::new(
            MockAdapter::new("good", &recorder).with_width_step(32),
        ))
        .unwrap();
    runtime
        .register_adapter(Box::new(
            MockAdapter::new("gen-fail", &recorder).with_fail_generate(),
        ))
        .unwrap();
    runtime
        .register_adapter(Box::new(
            MockAdapter::new("prompt-filter", &recorder).with_rejected_prompt("forbidden"),
        ))
        .unwrap();
    runtime
        .initialize_with_snapshot(host_only_snapshot())
        .unwrap();
    runtime.start().unwrap();

    // Unknown adapter.
    assert_eq!(
        runtime.submit("missing", request("x")).unwrap_err(),
        RuntimeError::AdapterNotFound {
            model_id: "missing".to_owned()
        }
    );

    // Common invariants from GenerationRequest::validate_common.
    let invalid_requests = [
        GenerationRequest {
            prompt: "   ".to_owned(),
            ..request("placeholder")
        },
        GenerationRequest {
            width: 0,
            ..request("x")
        },
        GenerationRequest {
            height: 0,
            ..request("x")
        },
        GenerationRequest {
            frame_count: 0,
            ..request("x")
        },
        GenerationRequest {
            inference_steps: 0,
            ..request("x")
        },
    ];
    for invalid in invalid_requests {
        match runtime.submit("good", invalid.clone()).unwrap_err() {
            RuntimeError::InvalidRequest { model_id, source } => {
                assert_eq!(model_id, "good");
                assert_eq!(source, invalid.validate_common().unwrap_err());
                assert!(matches!(source, ModelError::InvalidRequest(_)));
            }
            other => panic!("expected InvalidRequest for {invalid:?}, got {other:?}"),
        }
    }

    // Adapter-specific limit: width must be a multiple of 32.
    let bad_width = GenerationRequest {
        width: 50,
        ..request("x")
    };
    match runtime.submit("good", bad_width).unwrap_err() {
        RuntimeError::InvalidRequest { model_id, source } => {
            assert_eq!(model_id, "good");
            assert!(matches!(source, ModelError::InvalidRequest(_)));
            assert!(source.message().contains("32"), "{}", source.message());
        }
        other => panic!("expected InvalidRequest for bad width, got {other:?}"),
    }

    // Adapter-specific prompt filter.
    match runtime
        .submit("prompt-filter", request("a forbidden phrase"))
        .unwrap_err()
    {
        RuntimeError::InvalidRequest { model_id, source } => {
            assert_eq!(model_id, "prompt-filter");
            assert!(
                source.message().contains("forbidden"),
                "{}",
                source.message()
            );
        }
        other => panic!("expected InvalidRequest from prompt filter, got {other:?}"),
    }

    // Rejected submissions leave the queue and counters untouched.
    assert_eq!(runtime.status().queued_tasks, 0);
    assert_eq!(runtime.status().submitted_tasks, 0);
    assert!(
        recorder
            .events()
            .iter()
            .all(|event| !event.starts_with("generate")),
        "validation failures must never invoke generate: {:?}",
        recorder.events()
    );

    // Fill the queue to max_queue_depth = 2.
    let first: TaskId = runtime
        .submit("good", request("first"))
        .expect("first valid submit");
    let second: TaskId = runtime
        .submit("gen-fail", request("second"))
        .expect("second valid submit");
    assert!(first < second, "task ids must increase monotonically");
    assert_eq!(runtime.status().queued_tasks, 2);
    assert_eq!(runtime.status().submitted_tasks, 2);

    // Third submit is rejected until a slot is freed.
    assert_eq!(
        runtime.submit("good", request("third")).unwrap_err(),
        RuntimeError::QueueFull { max_queue_depth: 2 }
    );
    assert_eq!(runtime.status().queued_tasks, 2);
    assert_eq!(runtime.status().submitted_tasks, 2);

    // Running one task frees exactly one queue slot.
    let outcome = runtime.run_next().expect("first task runs");
    assert_eq!(outcome.task_id, first);
    assert_eq!(runtime.status().queued_tasks, 1);
    let third: TaskId = runtime
        .submit("good", request("third"))
        .expect("slot freed by run_next must be reusable");
    assert!(third > second);
    assert_eq!(runtime.status().queued_tasks, 2);
    assert_eq!(runtime.status().submitted_tasks, 3);

    runtime.shutdown().unwrap();
    assert_eq!(runtime.status().cancelled_tasks, 2);
}

#[test]
fn zero_queue_depth_rejects_every_submit() {
    let recorder = Recorder::new();
    let mut runtime = new_runtime(Device::Cpu, OffloadPolicy::Disabled, 0);
    runtime
        .register_adapter(Box::new(MockAdapter::new("good", &recorder)))
        .unwrap();
    runtime
        .initialize_with_snapshot(host_only_snapshot())
        .unwrap();
    runtime.start().unwrap();

    assert_eq!(
        runtime.submit("good", request("x")).unwrap_err(),
        RuntimeError::QueueFull { max_queue_depth: 0 }
    );
    assert_eq!(runtime.status().queued_tasks, 0);
    assert_eq!(runtime.status().submitted_tasks, 0);
    assert_eq!(runtime.run_next().unwrap_err(), RuntimeError::NoQueuedTask);
    runtime.shutdown().unwrap();
    assert_eq!(recorder.events(), vec!["prepare:good", "release:good"]);
}

// ------------------------------------------------------------- run_next paths

#[test]
fn run_next_executes_in_fifo_order_and_keeps_running_after_a_task_failure() {
    let recorder = Recorder::new();
    let mut runtime = new_runtime(Device::Cpu, OffloadPolicy::Disabled, 8);
    runtime
        .register_adapter(Box::new(MockAdapter::new("good", &recorder)))
        .unwrap();
    runtime
        .register_adapter(Box::new(
            MockAdapter::new("gen-fail", &recorder).with_fail_generate(),
        ))
        .unwrap();
    runtime
        .initialize_with_snapshot(host_only_snapshot())
        .unwrap();
    runtime.start().unwrap();

    // Running an empty queue is an error, but does not disturb the state.
    assert_eq!(runtime.run_next().unwrap_err(), RuntimeError::NoQueuedTask);
    assert_eq!(runtime.state(), RuntimeState::Running);
    assert_eq!(runtime.status().queued_tasks, 0);

    let first = runtime.submit("good", request("first")).unwrap();
    let second = runtime.submit("gen-fail", request("boom")).unwrap();
    let third = runtime.submit("good", request("second")).unwrap();
    assert!(first < second && second < third);
    assert_eq!(runtime.status().queued_tasks, 3);

    // 1st task: success. The queue is FIFO, so "good/first" runs first.
    let first_outcome = runtime.run_next().expect("first task succeeds");
    assert_eq!(first_outcome.task_id, first);
    assert_eq!(first_outcome.model_id, "good");
    assert_eq!(
        first_outcome.output,
        GenerationOutput {
            width: 64,
            height: 64,
            frame_count: 8,
            artifact: Some("mock://good/artifact".to_owned()),
            metadata: expected_metadata("good", "first", Some(7), 4),
        }
    );
    let status = runtime.status();
    assert_eq!(status.succeeded_tasks, 1);
    assert_eq!(status.failed_tasks, 0);
    assert_eq!(status.queued_tasks, 2);

    // 2nd task: generation failure. Recorded as Failed, runtime stays Running.
    match runtime.run_next() {
        Err(RuntimeError::TaskFailed {
            task_id,
            model_id,
            source,
        }) => {
            assert_eq!(task_id, second);
            assert_eq!(model_id, "gen-fail");
            assert_eq!(source, ModelError::generation("模拟生成失败"));
            assert!(matches!(source, ModelError::Generation(_)));
        }
        other => panic!("expected TaskFailed for the second task, got {other:?}"),
    }
    assert_eq!(runtime.state(), RuntimeState::Running);
    let status = runtime.status();
    assert_eq!(status.succeeded_tasks, 1);
    assert_eq!(status.failed_tasks, 1);
    assert_eq!(status.queued_tasks, 1);

    // 3rd task: the runtime is still usable and FIFO continues with "good/second".
    let third_outcome = runtime.run_next().expect("third task succeeds");
    assert_eq!(third_outcome.task_id, third);
    assert_eq!(third_outcome.model_id, "good");
    assert_eq!(
        third_outcome.output.metadata,
        expected_metadata("good", "second", Some(7), 4)
    );
    let status = runtime.status();
    assert_eq!(status.succeeded_tasks, 2);
    assert_eq!(status.failed_tasks, 1);
    assert_eq!(status.queued_tasks, 0);

    // Queue is drained now.
    assert_eq!(runtime.run_next().unwrap_err(), RuntimeError::NoQueuedTask);

    let events_before_shutdown = recorder.events();
    assert_eq!(
        events_before_shutdown,
        vec![
            "prepare:good",
            "prepare:gen-fail",
            "generate:good:first",
            "generate:gen-fail:boom",
            "generate:good:second",
        ]
    );
    // generate received the same execution context as prepare.
    let expected_context = ExecutionContext {
        device: Device::Cpu,
        offload_policy: OffloadPolicy::Disabled,
    };
    assert_eq!(
        recorder.prepare_contexts(),
        vec![expected_context.clone(), expected_context.clone()]
    );
    assert_eq!(
        recorder.generate_contexts(),
        vec![
            expected_context.clone(),
            expected_context.clone(),
            expected_context
        ]
    );

    runtime
        .shutdown()
        .expect("shutdown after a failed task succeeds");
    assert_eq!(runtime.state(), RuntimeState::Stopped);
    let status = runtime.status();
    assert_eq!(status.submitted_tasks, 3);
    assert_eq!(status.succeeded_tasks, 2);
    assert_eq!(status.failed_tasks, 1);
    assert_eq!(status.cancelled_tasks, 0);
    assert_eq!(
        recorder.events(),
        vec![
            "prepare:good",
            "prepare:gen-fail",
            "generate:good:first",
            "generate:gen-fail:boom",
            "generate:good:second",
            "release:gen-fail",
            "release:good",
        ]
    );
}

// ------------------------------------------------------------------- Shutdown

#[test]
fn shutdown_cancels_queued_tasks_and_releases_adapters_once() {
    let recorder = Recorder::new();
    let mut runtime = new_runtime(Device::Cpu, OffloadPolicy::Disabled, 4);
    runtime
        .register_adapter(Box::new(MockAdapter::new("good", &recorder)))
        .unwrap();
    runtime
        .initialize_with_snapshot(host_only_snapshot())
        .unwrap();
    runtime.start().unwrap();

    let first = runtime.submit("good", request("t1")).unwrap();
    let second = runtime.submit("good", request("t2")).unwrap();
    let third = runtime.submit("good", request("t3")).unwrap();
    assert!(first < second && second < third);
    assert_eq!(runtime.status().queued_tasks, 3);

    let outcome = runtime.run_next().expect("t1 runs before shutdown");
    assert_eq!(outcome.task_id, first);
    assert_eq!(runtime.status().queued_tasks, 2);
    assert_eq!(runtime.status().succeeded_tasks, 1);

    runtime
        .shutdown()
        .expect("shutdown with queued tasks must succeed");
    assert_eq!(runtime.state(), RuntimeState::Stopped);

    let status = runtime.status();
    assert_eq!(status.queued_tasks, 0);
    assert_eq!(status.submitted_tasks, 3);
    assert_eq!(status.succeeded_tasks, 1);
    assert_eq!(status.failed_tasks, 0);
    assert_eq!(
        status.cancelled_tasks, 2,
        "t2 and t3 were queued when shutdown began"
    );

    // Cancelled tasks never execute; release happened once.
    assert_eq!(
        recorder.events(),
        vec!["prepare:good", "generate:good:t1", "release:good"]
    );

    // Idempotent shutdown: no extra releases, no counter changes.
    assert_eq!(runtime.shutdown(), Ok(()));
    assert_eq!(runtime.state(), RuntimeState::Stopped);
    assert_eq!(
        recorder
            .events()
            .iter()
            .filter(|event| event.as_str() == "release:good")
            .count(),
        1
    );
    assert_eq!(runtime.status().cancelled_tasks, 2);

    // The cancelled queue cannot be drained or extended after shutdown.
    assert_invalid_state(runtime.run_next(), "run_next", RuntimeState::Stopped);
    assert_invalid_state(
        runtime.submit("good", request("t4")),
        "submit",
        RuntimeState::Stopped,
    );
    assert_eq!(recorder.events().len(), 3);
}

#[test]
fn shutdown_reports_release_errors_but_still_converges_to_stopped() {
    let recorder = Recorder::new();
    let mut runtime = new_runtime(Device::Cpu, OffloadPolicy::Disabled, 2);
    runtime
        .register_adapter(Box::new(MockAdapter::new("first", &recorder)))
        .unwrap();
    runtime
        .register_adapter(Box::new(
            MockAdapter::new("second", &recorder).with_fail_release(),
        ))
        .unwrap();
    runtime
        .initialize_with_snapshot(host_only_snapshot())
        .unwrap();
    assert_eq!(runtime.state(), RuntimeState::Ready);

    let error = runtime
        .shutdown()
        .expect_err("release failure must be reported through the return value");
    match error {
        RuntimeError::ReleaseFailed { failures } => {
            assert_eq!(
                failures,
                vec![ReleaseFailure {
                    model_id: "second".to_owned(),
                    error: ModelError::release("模拟释放失败"),
                }]
            );
            assert_eq!(failures[0].error.message(), "模拟释放失败");
        }
        other => panic!("expected ReleaseFailed, got {other:?}"),
    }
    assert_eq!(runtime.state(), RuntimeState::Stopped);

    // Both adapters were attempted, in reverse registration order; the failing
    // adapter did not prevent the other adapter from being released.
    assert_eq!(
        recorder.events(),
        vec![
            "prepare:first",
            "prepare:second",
            "release:second",
            "release:first",
        ]
    );

    // Stopped: second shutdown is an idempotent success and does not retry release.
    assert_eq!(runtime.shutdown(), Ok(()));
    assert_eq!(runtime.state(), RuntimeState::Stopped);
    assert_eq!(recorder.events().len(), 4);
}

// -------------------------------------------------------------- Failed paths

#[test]
fn prepare_failure_enters_failed_releases_prepared_adapters_and_shutdown_recovers() {
    let recorder = Recorder::new();
    let mut runtime = new_runtime(Device::Cpu, OffloadPolicy::Disabled, 4);
    runtime
        .register_adapter(Box::new(MockAdapter::new("good", &recorder)))
        .unwrap();
    runtime
        .register_adapter(Box::new(
            MockAdapter::new("bad", &recorder).with_fail_prepare(),
        ))
        .unwrap();
    runtime
        .register_adapter(Box::new(MockAdapter::new("tail", &recorder)))
        .unwrap();

    let error = runtime
        .initialize_with_snapshot(host_only_snapshot())
        .expect_err("failing prepare must fail initialization");
    let error_text = error.to_string();
    match error {
        RuntimeError::PrepareFailed { model_id, source } => {
            assert_eq!(model_id, "bad");
            assert_eq!(source, ModelError::prepare("模拟准备失败"));
            assert!(matches!(source, ModelError::Prepare(_)));
        }
        other => panic!("expected PrepareFailed, got {other:?}"),
    }
    assert!(error_text.contains("bad"), "{error_text}");

    assert_eq!(runtime.state(), RuntimeState::Failed);
    // good and bad were prepared and are best-effort released in reverse order;
    // the never-prepared tail adapter is not touched during failed init.
    assert_eq!(
        recorder.events(),
        vec!["prepare:good", "prepare:bad", "release:bad", "release:good"]
    );
    assert_eq!(runtime.status().registered_adapters, 3);
    assert_eq!(runtime.status().queued_tasks, 0);
    assert_eq!(runtime.status().submitted_tasks, 0);
    assert_eq!(
        runtime
            .memory_budget()
            .map(|budget| budget.host_total_bytes),
        Some(gib(32)),
        "the budget built before prepare is retained for diagnostics"
    );

    // Failed only allows shutdown; every other operation is rejected and the
    // state stays Failed.
    assert_invalid_state(runtime.start(), "start", RuntimeState::Failed);
    assert_invalid_state(
        runtime.submit("good", request("x")),
        "submit",
        RuntimeState::Failed,
    );
    assert_invalid_state(runtime.run_next(), "run_next", RuntimeState::Failed);
    assert_invalid_state(
        runtime.register_adapter(Box::new(MockAdapter::new("late", &recorder))),
        "register_adapter",
        RuntimeState::Failed,
    );
    assert_invalid_state(runtime.initialize(), "initialize", RuntimeState::Failed);
    assert_invalid_state(
        runtime.initialize_with_snapshot(host_only_snapshot()),
        "initialize_with_snapshot",
        RuntimeState::Failed,
    );
    assert_eq!(runtime.state(), RuntimeState::Failed);

    // Failed --shutdown--> Stopped: every adapter is released (reverse order),
    // even the tail adapter that was never prepared. Adapters should therefore
    // make release idempotent.
    assert_eq!(runtime.shutdown(), Ok(()));
    assert_eq!(runtime.state(), RuntimeState::Stopped);
    assert_eq!(
        recorder.events(),
        vec![
            "prepare:good",
            "prepare:bad",
            "release:bad",
            "release:good",
            "release:tail",
            "release:bad",
            "release:good",
        ]
    );

    // Idempotent afterwards.
    assert_eq!(runtime.shutdown(), Ok(()));
    assert_eq!(recorder.events().len(), 7);
    assert_eq!(runtime.status().queued_tasks, 0);
    assert_eq!(runtime.status().cancelled_tasks, 0);
}

#[test]
fn initialize_failures_move_to_failed_and_shutdown_still_releases_adapters() {
    // 1) Unknown CUDA device index in the snapshot.
    let recorder = Recorder::new();
    let mut runtime = new_runtime(Device::Cuda(7), OffloadPolicy::ModelCpuOffload, 2);
    runtime
        .register_adapter(Box::new(MockAdapter::new("good", &recorder)))
        .unwrap();
    let error = runtime
        .initialize_with_snapshot(cuda_snapshot())
        .expect_err("missing CUDA index must fail initialization");
    assert_eq!(error, RuntimeError::DeviceUnavailable { index: 7 });
    assert!(error.to_string().contains('7'));
    assert_eq!(runtime.state(), RuntimeState::Failed);
    assert!(
        runtime.hardware_snapshot().is_some(),
        "the accepted snapshot is kept for diagnostics"
    );
    assert_eq!(runtime.memory_budget(), None);
    assert!(
        recorder.events().is_empty(),
        "prepare must not run when device resolution fails"
    );
    assert_eq!(runtime.shutdown(), Ok(()));
    assert_eq!(runtime.state(), RuntimeState::Stopped);
    assert_eq!(recorder.events(), vec!["release:good"]);

    // 2) Unsupported snapshot schema version.
    let recorder = Recorder::new();
    let mut runtime = new_runtime(Device::Cpu, OffloadPolicy::Disabled, 2);
    runtime
        .register_adapter(Box::new(MockAdapter::new("good", &recorder)))
        .unwrap();
    let mut snapshot = host_only_snapshot();
    snapshot.schema_version = HARDWARE_SCHEMA_VERSION + 1;
    let error = runtime
        .initialize_with_snapshot(snapshot)
        .expect_err("unsupported snapshot schema must fail initialization");
    assert!(
        matches!(error, RuntimeError::InvalidSnapshot { .. }),
        "got {error:?}"
    );
    assert!(error.to_string().contains("schema_version"), "{error}");
    assert_eq!(runtime.state(), RuntimeState::Failed);
    assert_eq!(runtime.hardware_snapshot(), None);
    assert_eq!(runtime.memory_budget(), None);
    assert!(recorder.events().is_empty());
    assert_eq!(runtime.shutdown(), Ok(()));
    assert_eq!(runtime.state(), RuntimeState::Stopped);
    assert_eq!(recorder.events(), vec!["release:good"]);
}

// -------------------------------------------------------------- Device budget

#[test]
fn cuda_snapshot_builds_budget_from_the_matching_gpu_and_passes_context_to_prepare_and_generate() {
    let recorder = Recorder::new();
    let config = RuntimeConfig::new(Device::Cuda(1), OffloadPolicy::ModelCpuOffload, 4)
        .with_reserves(gib(1), mib(512));
    let mut runtime = Runtime::new(config).expect("CUDA + ModelCpuOffload is a valid config");
    runtime
        .register_adapter(Box::new(MockAdapter::new("cuda-model", &recorder)))
        .unwrap();
    runtime
        .initialize_with_snapshot(cuda_snapshot())
        .expect("GPU index 1 exists in the synthetic snapshot");
    assert_eq!(runtime.state(), RuntimeState::Ready);

    let budget = runtime.memory_budget().expect("budget must be built");
    assert_eq!(budget.host_total_bytes, gib(32));
    assert_eq!(budget.host_available_bytes, gib(20));
    assert_eq!(
        budget.device_total_bytes,
        mib(16000),
        "must use GPU index 1, not index 0"
    );
    assert_eq!(
        budget.device_free_bytes,
        mib(12000),
        "must use GPU index 1, not index 0"
    );
    assert_eq!(budget.host_reserve_bytes, gib(1));
    assert_eq!(budget.device_reserve_bytes, mib(512));

    let expected_context = ExecutionContext {
        device: Device::Cuda(1),
        offload_policy: OffloadPolicy::ModelCpuOffload,
    };
    assert_eq!(runtime.execution_context(), expected_context);
    assert_eq!(recorder.prepare_contexts(), vec![expected_context.clone()]);
    assert!(recorder.generate_contexts().is_empty());

    runtime.start().unwrap();
    assert_eq!(runtime.run_next().unwrap_err(), RuntimeError::NoQueuedTask);
    let id = runtime.submit("cuda-model", request("on cuda")).unwrap();
    let outcome = runtime.run_next().unwrap();
    assert_eq!(outcome.task_id, id);
    assert_eq!(
        outcome.output.artifact.as_deref(),
        Some("mock://cuda-model/artifact")
    );
    assert_eq!(recorder.generate_contexts(), vec![expected_context.clone()]);

    runtime.shutdown().unwrap();
    assert_eq!(
        recorder.events(),
        vec![
            "prepare:cuda-model",
            "generate:cuda-model:on cuda",
            "release:cuda-model",
        ]
    );
    assert_eq!(
        recorder.prepare_contexts().len(),
        1,
        "generate must reuse the prepared context instead of preparing again"
    );
    assert_eq!(
        recorder.generate_contexts(),
        vec![expected_context],
        "generate must receive the same context as prepare"
    );
}

// -------------------------------------------------------------- Benchmark JSON

#[test]
fn benchmark_record_json_matches_the_contract() {
    let mut record =
        BenchmarkRecord::new("mock_end_to_end", BenchmarkKind::EndToEnd, "mock", "cpu");
    assert_eq!(record.schema_version, BENCHMARK_SCHEMA_VERSION);
    assert_eq!(record.schema_version, 1);
    assert_eq!(
        record.status,
        BenchmarkStatus::Skipped,
        "new records must not claim a measurement"
    );
    assert_eq!(record.measured_iterations, 0);

    record.status = BenchmarkStatus::Completed;
    record.model_id = Some("cogvideox-mock".to_owned());
    record.started_at_unix_ms = 1_700_000_000_000;
    record.duration_ms = 12.5;
    record.warmup_iterations = 1;
    record.measured_iterations = 3;
    record.metrics.insert("latency_ms.mean".to_owned(), 4.25);
    record.metrics.insert("throughput.fps".to_owned(), 8.0);
    record.notes.push("P0 mock 数据，不是实测性能".to_owned());

    assert_eq!(record.validate(), Ok(()));
    let json = record
        .to_json()
        .expect("valid benchmark record must serialize");
    let expected = concat!(
        r#"{"schema_version":1,"name":"mock_end_to_end","kind":"end_to_end","status":"completed","#,
        r#""model_id":"cogvideox-mock","backend":"mock","device":"cpu","#,
        r#""started_at_unix_ms":1700000000000,"duration_ms":12.5,"#,
        r#""warmup_iterations":1,"measured_iterations":3,"#,
        r#""metrics":{"latency_ms.mean":4.25,"throughput.fps":8.0},"#,
        r#""notes":["P0 mock 数据，不是实测性能"]}"#
    );
    assert_eq!(json, expected);
    assert!(!json.contains('\n'), "benchmark JSON must be a single line");

    // A completed record without measurements is rejected and never serialized.
    let mut empty_completed = record.clone();
    empty_completed.measured_iterations = 0;
    assert_eq!(
        empty_completed.validate(),
        Err(BenchmarkValidationError::CompletedWithoutMeasurements)
    );
    assert_eq!(
        empty_completed.to_json(),
        Err(BenchmarkValidationError::CompletedWithoutMeasurements)
    );

    // Unmeasured records must remain skipped/failed, not completed.
    let mut skipped = BenchmarkRecord::new("mock_memory", BenchmarkKind::Memory, "mock", "cpu");
    skipped.notes.push("未测量，仅占位".to_owned());
    assert_eq!(skipped.validate(), Ok(()));
    let skipped_json = skipped
        .to_json()
        .expect("skipped placeholder is a valid record");
    assert!(
        skipped_json.contains(r#""kind":"memory""#),
        "{skipped_json}"
    );
    assert!(
        skipped_json.contains(r#""status":"skipped""#),
        "{skipped_json}"
    );
    assert!(
        skipped_json.contains(r#""measured_iterations":0"#),
        "{skipped_json}"
    );
    assert!(
        skipped_json.contains(r#""model_id":null"#),
        "{skipped_json}"
    );

    // NaN/Infinity and unknown enum spellings are rejected.
    let mut bad_duration = record.clone();
    bad_duration.duration_ms = f64::NAN;
    assert!(matches!(
        bad_duration.validate(),
        Err(BenchmarkValidationError::InvalidDurationMs { .. })
    ));
    let mut bad_metric = record.clone();
    bad_metric.metrics.insert("bad".to_owned(), f64::INFINITY);
    assert!(matches!(
        bad_metric.validate(),
        Err(BenchmarkValidationError::NonFiniteMetricValue { .. })
    ));
    assert_eq!(
        BenchmarkKind::parse("end_to_end"),
        Some(BenchmarkKind::EndToEnd)
    );
    assert_eq!(
        BenchmarkKind::parse("transfer"),
        Some(BenchmarkKind::Transfer)
    );
    assert_eq!(
        BenchmarkStatus::parse("completed"),
        Some(BenchmarkStatus::Completed)
    );
    assert_eq!(
        BenchmarkStatus::parse("failed"),
        Some(BenchmarkStatus::Failed)
    );
    assert_eq!(BenchmarkKind::parse("unknown"), None);
    assert_eq!(BenchmarkStatus::parse("unknown"), None);
}
