// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Lei Meng

//! Single-threaded, synchronous runtime control plane for OpenVTA P0.
//!
//! # Lifecycle
//!
//! ```text
//! Created --initialize/initialize_with_snapshot--> Ready --start--> Running --shutdown--> Stopped
//!    |                                               |                  |
//!    +--------- initialize failure ------------------+------------------+--> Failed --shutdown--> Stopped
//! ```
//!
//! `shutdown` may be called from any non-`Stopped` state. From `Created` it
//! goes directly to `Stopped`; from every other state it cancels queued tasks,
//! enters `ShuttingDown`, calls `release` on every adapter and converges to
//! `Stopped` even when a `release` fails (errors are reported through the
//! return value). `shutdown` on an already `Stopped` runtime is an idempotent
//! success.
//!
//! The control plane is single-threaded, synchronous and cooperative: there is
//! no worker thread, no priority, no preemption and no cancellation of a
//! running task. A failing task is recorded as `Failed` and the runtime stays
//! `Running`.
//!
//! `initialize` performs a real, read-only hardware collection via
//! [`openvta_hardware::collect`]. `initialize_with_snapshot` accepts an
//! injected snapshot (used for deterministic tests). The runtime builds a
//! [`MemoryBudget`] from the snapshot, but P0 does not allocate device memory
//! or execute any offload.

use std::fmt;

use openvta_hardware::{HARDWARE_SCHEMA_VERSION, HardwareError, HardwareSnapshot};
use openvta_memory::{Device, MemoryBudget, OffloadPolicy};
use openvta_scheduler::{FifoScheduler, SchedulerError, Task, TaskId, TaskScheduler};

use crate::model::{
    ExecutionContext, GenerationOutput, GenerationRequest, ModelAdapter, ModelError,
};

/// Default queue capacity used by [`RuntimeConfig::default`].
pub const DEFAULT_MAX_QUEUE_DEPTH: usize = 16;

/// Observable runtime control-plane state.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RuntimeState {
    /// Fresh runtime: adapters may be registered, nothing is initialized.
    Created,
    /// Hardware snapshot taken, memory budget built, all adapters prepared.
    Ready,
    /// Accepting submissions and executing tasks.
    Running,
    /// Transitional state used while `shutdown` releases adapters.
    ShuttingDown,
    /// Terminal state reached by `shutdown` (from any state).
    Stopped,
    /// Initialization failed. Only `shutdown` is allowed from here.
    Failed,
}

impl RuntimeState {
    /// Returns the ASCII name of the state (for example `"Running"`).
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Created => "Created",
            Self::Ready => "Ready",
            Self::Running => "Running",
            Self::ShuttingDown => "ShuttingDown",
            Self::Stopped => "Stopped",
            Self::Failed => "Failed",
        }
    }
}

impl fmt::Display for RuntimeState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Static configuration for a [`Runtime`].
///
/// Use [`RuntimeConfig::new`] for the common case and
/// [`RuntimeConfig::with_reserves`] to reserve host/device memory in the
/// [`MemoryBudget`]. `device == Cpu` requires
/// `offload_policy == OffloadPolicy::Disabled`; [`Runtime::new`] validates this.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RuntimeConfig {
    /// Target device. `Cuda(index)` must exist in the hardware snapshot.
    pub device: Device,
    /// Planned offload policy (P0 records it; it never executes an offload).
    pub offload_policy: OffloadPolicy,
    /// Maximum number of *queued* tasks; the task currently being executed by
    /// `run_next` does not count against this limit. A value of `0` means the
    /// queue is always full.
    pub max_queue_depth: usize,
    /// Host bytes reserved out of `host_available_bytes`.
    pub host_reserve_bytes: u64,
    /// Device bytes reserved out of `device_free_bytes`.
    pub device_reserve_bytes: u64,
}

impl RuntimeConfig {
    /// Creates a config with no memory reserves.
    pub fn new(device: Device, offload_policy: OffloadPolicy, max_queue_depth: usize) -> Self {
        Self {
            device,
            offload_policy,
            max_queue_depth,
            host_reserve_bytes: 0,
            device_reserve_bytes: 0,
        }
    }

    /// Sets the host/device memory reserves recorded in the runtime's
    /// [`MemoryBudget`].
    pub fn with_reserves(mut self, host_reserve_bytes: u64, device_reserve_bytes: u64) -> Self {
        self.host_reserve_bytes = host_reserve_bytes;
        self.device_reserve_bytes = device_reserve_bytes;
        self
    }

    /// Checks the configuration invariants.
    ///
    /// # Errors
    ///
    /// Returns [`RuntimeError::InvalidConfig`] when `device == Cpu` is combined
    /// with an offload policy other than [`OffloadPolicy::Disabled`].
    pub fn validate(&self) -> Result<(), RuntimeError> {
        if self.device == Device::Cpu && self.offload_policy != OffloadPolicy::Disabled {
            return Err(RuntimeError::InvalidConfig(
                "device = Cpu 时必须使用 OffloadPolicy::Disabled".to_owned(),
            ));
        }
        Ok(())
    }
}

impl Default for RuntimeConfig {
    /// CPU device, [`OffloadPolicy::Disabled`], queue depth
    /// [`DEFAULT_MAX_QUEUE_DEPTH`], no reserves.
    fn default() -> Self {
        Self::new(
            Device::Cpu,
            OffloadPolicy::Disabled,
            DEFAULT_MAX_QUEUE_DEPTH,
        )
    }
}

/// A snapshot of runtime counters and queue state, returned by
/// [`Runtime::status`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RuntimeStatus {
    /// Current control-plane state.
    pub state: RuntimeState,
    /// Number of registered adapters.
    pub registered_adapters: usize,
    /// Number of tasks waiting in the FIFO queue.
    pub queued_tasks: usize,
    /// Tasks accepted by `submit` (including later failed/cancelled ones).
    pub submitted_tasks: u64,
    /// Tasks whose `generate` call succeeded.
    pub succeeded_tasks: u64,
    /// Tasks whose `generate` call (or lookup) failed.
    pub failed_tasks: u64,
    /// Queued tasks cancelled by `shutdown`.
    pub cancelled_tasks: u64,
}

/// Successful result of one [`Runtime::run_next`] call.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TaskOutcome {
    /// Scheduler-assigned task id.
    pub task_id: TaskId,
    /// Adapter that produced the output.
    pub model_id: String,
    /// Output returned by the adapter.
    pub output: GenerationOutput,
}

/// An adapter `release` failure collected during `shutdown`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReleaseFailure {
    /// Adapter whose `release` failed.
    pub model_id: String,
    /// Error returned by the adapter.
    pub error: ModelError,
}

/// Errors returned by runtime operations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RuntimeError {
    /// The [`RuntimeConfig`] violates an invariant.
    InvalidConfig(String),
    /// The operation is not allowed in the current [`RuntimeState`].
    InvalidState {
        /// Name of the rejected operation.
        operation: &'static str,
        /// State the runtime was in when the operation was rejected.
        state: RuntimeState,
    },
    /// An adapter descriptor id was empty or whitespace-only.
    InvalidAdapterId,
    /// An adapter with the same descriptor id is already registered.
    AdapterAlreadyRegistered {
        /// Duplicate model id.
        model_id: String,
    },
    /// `submit` referenced a model id with no registered adapter.
    AdapterNotFound {
        /// Unknown model id.
        model_id: String,
    },
    /// The queue already holds `max_queue_depth` tasks.
    QueueFull {
        /// Configured queue capacity.
        max_queue_depth: usize,
    },
    /// The request failed common validation or the adapter's own
    /// `validate_request`.
    InvalidRequest {
        /// Model the request was submitted to.
        model_id: String,
        /// Validation error from the model layer.
        source: ModelError,
    },
    /// The configured CUDA device index is absent from the hardware snapshot.
    DeviceUnavailable {
        /// Requested CUDA device index.
        index: u32,
    },
    /// The injected snapshot has an unsupported schema version.
    InvalidSnapshot {
        /// Description of the problem.
        message: String,
    },
    /// The real hardware collection failed.
    Hardware(HardwareError),
    /// An adapter's `prepare` failed during initialization.
    PrepareFailed {
        /// Adapter that failed to prepare.
        model_id: String,
        /// Error returned by the adapter.
        source: ModelError,
    },
    /// `run_next` was called on an empty queue.
    NoQueuedTask,
    /// A task's `generate` call failed; the task is recorded as `Failed` and
    /// the runtime remains `Running`.
    TaskFailed {
        /// Failed task id.
        task_id: TaskId,
        /// Model the task was submitted to.
        model_id: String,
        /// Error returned by the adapter.
        source: ModelError,
    },
    /// An internal scheduler transition failed. This indicates an invariant
    /// violation between the runtime and its scheduler.
    Scheduler {
        /// Scheduler operation that failed.
        operation: &'static str,
        /// Underlying scheduler error.
        source: SchedulerError,
    },
    /// One or more adapters failed to `release` during `shutdown`. The runtime
    /// has still converged to `Stopped`.
    ReleaseFailed {
        /// Every release failure, in release order (reverse registration order).
        failures: Vec<ReleaseFailure>,
    },
}

impl fmt::Display for RuntimeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfig(message) => write!(f, "运行时配置非法：{message}"),
            Self::InvalidState { operation, state } => {
                write!(f, "操作 `{operation}` 不允许在运行时状态 {state} 下执行")
            }
            Self::InvalidAdapterId => write!(f, "适配器 ID 不能为空"),
            Self::AdapterAlreadyRegistered { model_id } => {
                write!(f, "适配器 ID 已注册：`{model_id}`")
            }
            Self::AdapterNotFound { model_id } => write!(f, "未找到模型适配器：`{model_id}`"),
            Self::QueueFull { max_queue_depth } => {
                write!(f, "任务队列已满（max_queue_depth = {max_queue_depth}）")
            }
            Self::InvalidRequest { model_id, source } => {
                write!(f, "模型 `{model_id}` 拒绝请求：{source}")
            }
            Self::DeviceUnavailable { index } => {
                write!(f, "硬件快照中没有 CUDA 设备 {index}")
            }
            Self::InvalidSnapshot { message } => write!(f, "硬件快照无效：{message}"),
            Self::Hardware(error) => write!(f, "硬件采集失败：{error}"),
            Self::PrepareFailed { model_id, source } => {
                write!(f, "适配器 `{model_id}` 准备失败：{source}")
            }
            Self::NoQueuedTask => write!(f, "队列中没有待执行任务"),
            Self::TaskFailed {
                task_id,
                model_id,
                source,
            } => write!(f, "任务 {task_id}（模型 `{model_id}`）执行失败：{source}"),
            Self::Scheduler { operation, source } => {
                write!(f, "调度器操作 `{operation}` 失败：{source}")
            }
            Self::ReleaseFailed { failures } => {
                let details = failures
                    .iter()
                    .map(|failure| format!("{}: {}", failure.model_id, failure.error))
                    .collect::<Vec<_>>()
                    .join("; ");
                write!(f, "适配器释放失败（{} 个）：{details}", failures.len())
            }
        }
    }
}

impl std::error::Error for RuntimeError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Hardware(error) => Some(error),
            Self::InvalidRequest { source, .. }
            | Self::PrepareFailed { source, .. }
            | Self::TaskFailed { source, .. } => Some(source),
            Self::Scheduler { source, .. } => Some(source),
            _ => None,
        }
    }
}

impl From<HardwareError> for RuntimeError {
    fn from(error: HardwareError) -> Self {
        Self::Hardware(error)
    }
}

/// Payload stored in the FIFO scheduler for each submitted task.
struct TaskPayload {
    model_id: String,
    request: GenerationRequest,
}

/// Single-threaded, synchronous runtime control plane.
///
/// See the module documentation for the lifecycle and failure semantics.
/// Adapters are stored as `Box<dyn ModelAdapter>` in registration order; their
/// `release` methods are called in reverse registration order on shutdown.
pub struct Runtime {
    config: RuntimeConfig,
    state: RuntimeState,
    adapters: Vec<Box<dyn ModelAdapter>>,
    scheduler: FifoScheduler<TaskPayload>,
    snapshot: Option<HardwareSnapshot>,
    memory_budget: Option<MemoryBudget>,
    submitted_tasks: u64,
    succeeded_tasks: u64,
    failed_tasks: u64,
    cancelled_tasks: u64,
}

impl Runtime {
    /// Creates a runtime in [`RuntimeState::Created`] after validating
    /// `config`.
    ///
    /// # Errors
    ///
    /// Returns [`RuntimeError::InvalidConfig`] for an invalid configuration
    /// (for example `Cpu` with a non-`Disabled` offload policy).
    pub fn new(config: RuntimeConfig) -> Result<Self, RuntimeError> {
        config.validate()?;
        Ok(Self {
            config,
            state: RuntimeState::Created,
            adapters: Vec::new(),
            scheduler: FifoScheduler::new(),
            snapshot: None,
            memory_budget: None,
            submitted_tasks: 0,
            succeeded_tasks: 0,
            failed_tasks: 0,
            cancelled_tasks: 0,
        })
    }

    /// Returns the validated configuration.
    pub fn config(&self) -> &RuntimeConfig {
        &self.config
    }

    /// Returns the current control-plane state.
    pub fn state(&self) -> RuntimeState {
        self.state
    }

    /// Returns a snapshot of runtime counters and queue state.
    pub fn status(&self) -> RuntimeStatus {
        RuntimeStatus {
            state: self.state,
            registered_adapters: self.adapters.len(),
            queued_tasks: self.scheduler.queued_len(),
            submitted_tasks: self.submitted_tasks,
            succeeded_tasks: self.succeeded_tasks,
            failed_tasks: self.failed_tasks,
            cancelled_tasks: self.cancelled_tasks,
        }
    }

    /// Returns the hardware snapshot captured during `initialize` /
    /// `initialize_with_snapshot`, if a snapshot was accepted (it may remain
    /// available for diagnostics after a failed initialization).
    pub fn hardware_snapshot(&self) -> Option<&HardwareSnapshot> {
        self.snapshot.as_ref()
    }

    /// Returns the memory budget built during initialization, if any.
    pub fn memory_budget(&self) -> Option<&MemoryBudget> {
        self.memory_budget.as_ref()
    }

    /// Returns the execution context derived from the configuration.
    ///
    /// The same context is passed to `prepare` and `generate`. It is a pure
    /// function of [`RuntimeConfig`], so it is available before
    /// initialization; adapters only receive it after `initialize` succeeds.
    pub fn execution_context(&self) -> ExecutionContext {
        ExecutionContext {
            device: self.config.device,
            offload_policy: self.config.offload_policy,
        }
    }

    fn require_state(
        &self,
        operation: &'static str,
        expected: RuntimeState,
    ) -> Result<(), RuntimeError> {
        if self.state == expected {
            Ok(())
        } else {
            Err(RuntimeError::InvalidState {
                operation,
                state: self.state,
            })
        }
    }

    fn adapter_index(&self, model_id: &str) -> Option<usize> {
        self.adapters
            .iter()
            .position(|adapter| adapter.descriptor().id == model_id)
    }

    /// Registers an adapter. Only allowed in [`RuntimeState::Created`].
    ///
    /// # Errors
    ///
    /// * [`RuntimeError::InvalidState`] if the runtime is not `Created`;
    /// * [`RuntimeError::InvalidAdapterId`] if the descriptor id is empty or
    ///   whitespace-only (the adapter is not registered);
    /// * [`RuntimeError::AdapterAlreadyRegistered`] if the descriptor id is
    ///   already taken (the duplicate adapter is dropped).
    pub fn register_adapter(&mut self, adapter: Box<dyn ModelAdapter>) -> Result<(), RuntimeError> {
        self.require_state("register_adapter", RuntimeState::Created)?;
        let model_id = adapter.descriptor().id.clone();
        if model_id.trim().is_empty() {
            return Err(RuntimeError::InvalidAdapterId);
        }
        if self.adapter_index(&model_id).is_some() {
            return Err(RuntimeError::AdapterAlreadyRegistered { model_id });
        }
        self.adapters.push(adapter);
        Ok(())
    }

    /// Collects real hardware via [`openvta_hardware::collect`], builds the
    /// memory budget and prepares all registered adapters.
    ///
    /// Only allowed in [`RuntimeState::Created`]. Any failure moves the runtime
    /// to [`RuntimeState::Failed`]:
    ///
    /// * hardware collection failure -> [`RuntimeError::Hardware`];
    /// * unknown CUDA index -> [`RuntimeError::DeviceUnavailable`];
    /// * `prepare` failure -> [`RuntimeError::PrepareFailed`], after
    ///   best-effort releasing adapters that may hold resources (the failing
    ///   adapter and those prepared before it, in reverse registration order).
    ///
    /// On success the state becomes [`RuntimeState::Ready`].
    pub fn initialize(&mut self) -> Result<(), RuntimeError> {
        self.require_state("initialize", RuntimeState::Created)?;
        match openvta_hardware::collect() {
            Ok(snapshot) => self.initialize_inner(snapshot),
            Err(error) => {
                self.state = RuntimeState::Failed;
                Err(RuntimeError::Hardware(error))
            }
        }
    }

    /// Like [`Self::initialize`], but uses an injected hardware snapshot
    /// instead of running real hardware collection (for deterministic tests).
    ///
    /// Only allowed in [`RuntimeState::Created`]. A snapshot whose
    /// `schema_version` is not [`HARDWARE_SCHEMA_VERSION`] fails the runtime
    /// with [`RuntimeError::InvalidSnapshot`].
    pub fn initialize_with_snapshot(
        &mut self,
        snapshot: HardwareSnapshot,
    ) -> Result<(), RuntimeError> {
        self.require_state("initialize_with_snapshot", RuntimeState::Created)?;
        self.initialize_inner(snapshot)
    }

    fn initialize_inner(&mut self, snapshot: HardwareSnapshot) -> Result<(), RuntimeError> {
        if snapshot.schema_version != HARDWARE_SCHEMA_VERSION {
            self.state = RuntimeState::Failed;
            return Err(RuntimeError::InvalidSnapshot {
                message: format!(
                    "不支持的 schema_version：{}（期望 {HARDWARE_SCHEMA_VERSION}）",
                    snapshot.schema_version
                ),
            });
        }

        self.snapshot = Some(snapshot);

        let (host_total_bytes, host_available_bytes) = {
            let snapshot = self.snapshot.as_ref().expect("snapshot was just stored");
            (snapshot.memory.total_bytes, snapshot.memory.available_bytes)
        };

        // Resolve the device memory portion. For CPU both device fields are 0.
        let device_memory = match self.config.device {
            Device::Cpu => Ok((0_u64, 0_u64)),
            Device::Cuda(index) => self
                .snapshot
                .as_ref()
                .and_then(|snapshot| snapshot.gpus.iter().find(|gpu| gpu.index == index))
                .map(|gpu| (gpu.memory_total_bytes, gpu.memory_free_bytes))
                .ok_or(index),
        };
        let (device_total_bytes, device_free_bytes) = match device_memory {
            Ok(pair) => pair,
            Err(index) => {
                self.state = RuntimeState::Failed;
                return Err(RuntimeError::DeviceUnavailable { index });
            }
        };

        self.memory_budget = Some(MemoryBudget {
            host_total_bytes,
            host_available_bytes,
            device_total_bytes,
            device_free_bytes,
            host_reserve_bytes: self.config.host_reserve_bytes,
            device_reserve_bytes: self.config.device_reserve_bytes,
        });

        // Prepare adapters in registration order. On failure, best-effort
        // release the failing adapter and every adapter prepared before it.
        let context = self.execution_context();
        for index in 0..self.adapters.len() {
            let model_id = self.adapters[index].descriptor().id.clone();
            if let Err(source) = self.adapters[index].prepare(&context) {
                for release_index in (0..=index).rev() {
                    let _ = self.adapters[release_index].release();
                }
                self.state = RuntimeState::Failed;
                return Err(RuntimeError::PrepareFailed { model_id, source });
            }
        }

        self.state = RuntimeState::Ready;
        Ok(())
    }

    /// Moves the runtime from [`RuntimeState::Ready`] to
    /// [`RuntimeState::Running`].
    ///
    /// # Errors
    ///
    /// Returns [`RuntimeError::InvalidState`] unless the runtime is `Ready`.
    pub fn start(&mut self) -> Result<(), RuntimeError> {
        self.require_state("start", RuntimeState::Ready)?;
        self.state = RuntimeState::Running;
        Ok(())
    }

    /// Validates and enqueues a request for `model_id`.
    ///
    /// Only allowed in [`RuntimeState::Running`]. Checks, in order: the runtime
    /// state, that the adapter exists, that the queue is below
    /// `max_queue_depth`, and finally that the request passes
    /// [`GenerationRequest::validate_common`] and the adapter's
    /// `validate_request`. Rejected submissions do not consume a task id and do
    /// not change the queue or counters.
    ///
    /// # Errors
    ///
    /// * [`RuntimeError::InvalidState`] if not `Running`;
    /// * [`RuntimeError::AdapterNotFound`] for an unknown model id;
    /// * [`RuntimeError::QueueFull`] when `max_queue_depth` tasks are queued;
    /// * [`RuntimeError::InvalidRequest`] when validation fails.
    pub fn submit(
        &mut self,
        model_id: &str,
        request: GenerationRequest,
    ) -> Result<TaskId, RuntimeError> {
        self.require_state("submit", RuntimeState::Running)?;

        let Some(adapter_index) = self.adapter_index(model_id) else {
            return Err(RuntimeError::AdapterNotFound {
                model_id: model_id.to_owned(),
            });
        };

        if self.scheduler.queued_len() >= self.config.max_queue_depth {
            return Err(RuntimeError::QueueFull {
                max_queue_depth: self.config.max_queue_depth,
            });
        }

        let validation = request
            .validate_common()
            .and_then(|()| self.adapters[adapter_index].validate_request(&request));
        if let Err(source) = validation {
            return Err(RuntimeError::InvalidRequest {
                model_id: model_id.to_owned(),
                source,
            });
        }

        let task_id = self.scheduler.submit(TaskPayload {
            model_id: model_id.to_owned(),
            request,
        });
        self.submitted_tasks = self.submitted_tasks.saturating_add(1);
        Ok(task_id)
    }

    /// Pops the oldest queued task, runs the corresponding adapter's
    /// `generate`, and records the result.
    ///
    /// Only allowed in [`RuntimeState::Running`]. A successful task is marked
    /// `Succeeded` and returned as [`TaskOutcome`]. A failing `generate` marks
    /// the task `Failed` and returns [`RuntimeError::TaskFailed`]; the runtime
    /// stays `Running` so later tasks can still run. An empty queue returns
    /// [`RuntimeError::NoQueuedTask`]. If the adapter disappears between
    /// submit and run (not possible through the public API), the task is
    /// marked `Failed` and reported as `TaskFailed`.
    ///
    /// # Errors
    ///
    /// * [`RuntimeError::InvalidState`] if not `Running`;
    /// * [`RuntimeError::NoQueuedTask`] if the queue is empty;
    /// * [`RuntimeError::TaskFailed`] if generation fails;
    /// * [`RuntimeError::Scheduler`] if an internal transition is rejected.
    pub fn run_next(&mut self) -> Result<TaskOutcome, RuntimeError> {
        self.require_state("run_next", RuntimeState::Running)?;

        let Some(task) = self.scheduler.pop_next() else {
            return Err(RuntimeError::NoQueuedTask);
        };
        let Task {
            id: task_id,
            payload: TaskPayload { model_id, request },
        } = task;

        let Some(adapter_index) = self.adapter_index(&model_id) else {
            if let Err(source) = self.scheduler.fail(task_id) {
                return Err(RuntimeError::Scheduler {
                    operation: "fail",
                    source,
                });
            }
            self.failed_tasks = self.failed_tasks.saturating_add(1);
            return Err(RuntimeError::TaskFailed {
                task_id,
                model_id,
                source: ModelError::generation("提交任务后适配器已不存在"),
            });
        };

        let context = self.execution_context();
        // Keep the mutable adapter borrow scoped so the scheduler and counters
        // can be updated afterwards.
        let result = {
            let adapter = &mut self.adapters[adapter_index];
            adapter.generate(&request, &context)
        };

        match result {
            Ok(output) => {
                if let Err(source) = self.scheduler.complete(task_id) {
                    return Err(RuntimeError::Scheduler {
                        operation: "complete",
                        source,
                    });
                }
                self.succeeded_tasks = self.succeeded_tasks.saturating_add(1);
                Ok(TaskOutcome {
                    task_id,
                    model_id,
                    output,
                })
            }
            Err(source) => {
                if let Err(scheduler_error) = self.scheduler.fail(task_id) {
                    return Err(RuntimeError::Scheduler {
                        operation: "fail",
                        source: scheduler_error,
                    });
                }
                self.failed_tasks = self.failed_tasks.saturating_add(1);
                Err(RuntimeError::TaskFailed {
                    task_id,
                    model_id,
                    source,
                })
            }
        }
    }

    /// Shuts the runtime down and releases all adapters.
    ///
    /// * `Stopped`: idempotent success, no adapter is released again.
    /// * `Created`: goes directly to `Stopped` without calling `release` (no
    ///   adapter was ever prepared).
    /// * Any other state (`Ready`, `Running`, `Failed`, and defensively
    ///   `ShuttingDown`): every queued task is cancelled, the state becomes
    ///   `ShuttingDown`, every adapter's `release` is called in reverse
    ///   registration order, and the state converges to `Stopped`. Release
    ///   errors are collected and returned as [`RuntimeError::ReleaseFailed`]
    ///   after the state has become `Stopped`.
    ///
    /// Because a failed `prepare` may already have best-effort released some
    /// adapters, and `shutdown` releases every adapter again, adapters should
    /// make `release` idempotent.
    ///
    /// # Errors
    ///
    /// Returns [`RuntimeError::ReleaseFailed`] if any adapter's `release`
    /// failed. The state is `Stopped` in that case too.
    pub fn shutdown(&mut self) -> Result<(), RuntimeError> {
        if self.state == RuntimeState::Stopped {
            return Ok(());
        }
        if self.state == RuntimeState::Created {
            self.state = RuntimeState::Stopped;
            return Ok(());
        }

        // Cancel every queued task in FIFO order; the queue is left empty.
        let cancelled = self.scheduler.cancel_queued();
        self.cancelled_tasks = self
            .cancelled_tasks
            .saturating_add(u64::try_from(cancelled.len()).unwrap_or(u64::MAX));

        self.state = RuntimeState::ShuttingDown;

        let mut failures = Vec::new();
        for index in (0..self.adapters.len()).rev() {
            let model_id = self.adapters[index].descriptor().id.clone();
            if let Err(error) = self.adapters[index].release() {
                failures.push(ReleaseFailure { model_id, error });
            }
        }

        // Converge to Stopped regardless of release errors.
        self.state = RuntimeState::Stopped;

        if failures.is_empty() {
            Ok(())
        } else {
            Err(RuntimeError::ReleaseFailed { failures })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_config_is_cpu_disabled_with_default_queue_depth() {
        let config = RuntimeConfig::default();
        assert_eq!(config.device, Device::Cpu);
        assert_eq!(config.offload_policy, OffloadPolicy::Disabled);
        assert_eq!(config.max_queue_depth, DEFAULT_MAX_QUEUE_DEPTH);
        assert_eq!(config.host_reserve_bytes, 0);
        assert_eq!(config.device_reserve_bytes, 0);
        assert_eq!(config.validate(), Ok(()));
    }

    #[test]
    fn cpu_requires_disabled_offload_policy() {
        let policies = [
            OffloadPolicy::ModelCpuOffload,
            OffloadPolicy::SequentialCpuOffload,
            OffloadPolicy::GroupOffload {
                max_resident_weight_bytes: 1,
            },
        ];
        for policy in policies {
            let config = RuntimeConfig::new(Device::Cpu, policy, 4);
            assert!(matches!(
                config.validate(),
                Err(RuntimeError::InvalidConfig(_))
            ));
            assert!(matches!(
                Runtime::new(config),
                Err(RuntimeError::InvalidConfig(_))
            ));
        }
        assert!(
            RuntimeConfig::new(Device::Cpu, OffloadPolicy::Disabled, 4)
                .validate()
                .is_ok()
        );
    }

    #[test]
    fn cuda_allows_every_offload_policy() {
        let policies = [
            OffloadPolicy::Disabled,
            OffloadPolicy::ModelCpuOffload,
            OffloadPolicy::SequentialCpuOffload,
            OffloadPolicy::GroupOffload {
                max_resident_weight_bytes: 1024,
            },
        ];
        for (index, policy) in policies.into_iter().enumerate() {
            let config = RuntimeConfig::new(Device::Cuda(index as u32), policy, 4);
            assert_eq!(config.validate(), Ok(()));
            assert!(Runtime::new(config).is_ok());
        }
    }

    #[test]
    fn with_reserves_sets_reserve_fields() {
        let config = RuntimeConfig::new(Device::Cuda(0), OffloadPolicy::ModelCpuOffload, 2)
            .with_reserves(1024, 2048);
        assert_eq!(config.host_reserve_bytes, 1024);
        assert_eq!(config.device_reserve_bytes, 2048);
        assert_eq!(config.max_queue_depth, 2);
    }

    #[test]
    fn new_runtime_starts_created_with_clean_status() {
        let runtime = Runtime::new(RuntimeConfig::default()).unwrap();
        assert_eq!(runtime.state(), RuntimeState::Created);
        assert_eq!(runtime.config(), &RuntimeConfig::default());
        assert_eq!(runtime.hardware_snapshot(), None);
        assert_eq!(runtime.memory_budget(), None);
        let status = runtime.status();
        assert_eq!(status.state, RuntimeState::Created);
        assert_eq!(status.registered_adapters, 0);
        assert_eq!(status.queued_tasks, 0);
        assert_eq!(status.submitted_tasks, 0);
        assert_eq!(status.succeeded_tasks, 0);
        assert_eq!(status.failed_tasks, 0);
        assert_eq!(status.cancelled_tasks, 0);
    }

    #[test]
    fn execution_context_is_derived_from_config() {
        let config = RuntimeConfig::new(Device::Cuda(2), OffloadPolicy::ModelCpuOffload, 1);
        let runtime = Runtime::new(config).unwrap();
        assert_eq!(
            runtime.execution_context(),
            ExecutionContext {
                device: Device::Cuda(2),
                offload_policy: OffloadPolicy::ModelCpuOffload,
            }
        );
        assert_eq!(runtime.execution_context(), runtime.execution_context());
    }

    #[test]
    fn start_before_initialize_is_rejected_and_state_is_unchanged() {
        let mut runtime = Runtime::new(RuntimeConfig::default()).unwrap();
        assert_eq!(
            runtime.start(),
            Err(RuntimeError::InvalidState {
                operation: "start",
                state: RuntimeState::Created,
            })
        );
        assert_eq!(runtime.state(), RuntimeState::Created);
    }

    #[test]
    fn run_next_before_initialize_is_rejected() {
        let mut runtime = Runtime::new(RuntimeConfig::default()).unwrap();
        assert_eq!(
            runtime.run_next(),
            Err(RuntimeError::InvalidState {
                operation: "run_next",
                state: RuntimeState::Created,
            })
        );
    }

    #[test]
    fn submit_before_initialize_is_rejected() {
        let mut runtime = Runtime::new(RuntimeConfig::default()).unwrap();
        let request = GenerationRequest {
            prompt: "hello".to_owned(),
            width: 64,
            height: 64,
            frame_count: 8,
            inference_steps: 4,
            seed: None,
        };
        assert_eq!(
            runtime.submit("any", request),
            Err(RuntimeError::InvalidState {
                operation: "submit",
                state: RuntimeState::Created,
            })
        );
    }

    #[test]
    fn shutdown_from_created_goes_directly_to_stopped_and_is_idempotent() {
        let mut runtime = Runtime::new(RuntimeConfig::default()).unwrap();
        assert_eq!(runtime.shutdown(), Ok(()));
        assert_eq!(runtime.state(), RuntimeState::Stopped);
        assert_eq!(runtime.shutdown(), Ok(()));
        assert_eq!(runtime.state(), RuntimeState::Stopped);
        assert_eq!(runtime.status().cancelled_tasks, 0);
    }

    #[test]
    fn start_after_shutdown_is_rejected() {
        let mut runtime = Runtime::new(RuntimeConfig::default()).unwrap();
        runtime.shutdown().unwrap();
        assert_eq!(
            runtime.start(),
            Err(RuntimeError::InvalidState {
                operation: "start",
                state: RuntimeState::Stopped,
            })
        );
        assert_eq!(
            runtime.run_next(),
            Err(RuntimeError::InvalidState {
                operation: "run_next",
                state: RuntimeState::Stopped,
            })
        );
        assert_eq!(
            runtime.initialize(),
            Err(RuntimeError::InvalidState {
                operation: "initialize",
                state: RuntimeState::Stopped,
            })
        );
    }

    #[test]
    fn state_names_and_display_are_stable() {
        assert_eq!(RuntimeState::Created.to_string(), "Created");
        assert_eq!(RuntimeState::Ready.to_string(), "Ready");
        assert_eq!(RuntimeState::Running.to_string(), "Running");
        assert_eq!(RuntimeState::ShuttingDown.to_string(), "ShuttingDown");
        assert_eq!(RuntimeState::Stopped.to_string(), "Stopped");
        assert_eq!(RuntimeState::Failed.to_string(), "Failed");
    }

    #[test]
    fn hardware_errors_convert_into_runtime_errors() {
        let hardware_error = HardwareError::UnsupportedPlatform { os: "linux" };
        let runtime_error: RuntimeError = hardware_error.clone().into();
        assert_eq!(runtime_error, RuntimeError::Hardware(hardware_error));
        assert!(runtime_error.to_string().contains("linux"));
        assert!(std::error::Error::source(&runtime_error).is_some());
    }

    #[test]
    fn runtime_errors_display_actionable_messages() {
        let errors = [
            RuntimeError::InvalidConfig("cpu".to_owned()),
            RuntimeError::InvalidState {
                operation: "start",
                state: RuntimeState::Ready,
            },
            RuntimeError::InvalidAdapterId,
            RuntimeError::AdapterAlreadyRegistered {
                model_id: "m".to_owned(),
            },
            RuntimeError::AdapterNotFound {
                model_id: "m".to_owned(),
            },
            RuntimeError::QueueFull { max_queue_depth: 2 },
            RuntimeError::InvalidRequest {
                model_id: "m".to_owned(),
                source: ModelError::invalid_request("bad"),
            },
            RuntimeError::DeviceUnavailable { index: 3 },
            RuntimeError::InvalidSnapshot {
                message: "bad".to_owned(),
            },
            RuntimeError::PrepareFailed {
                model_id: "m".to_owned(),
                source: ModelError::prepare("oom"),
            },
            RuntimeError::NoQueuedTask,
            RuntimeError::TaskFailed {
                task_id: TaskId(9),
                model_id: "m".to_owned(),
                source: ModelError::generation("boom"),
            },
            RuntimeError::Scheduler {
                operation: "complete",
                source: SchedulerError::UnknownTask(TaskId(9)),
            },
            RuntimeError::ReleaseFailed {
                failures: vec![ReleaseFailure {
                    model_id: "m".to_owned(),
                    error: ModelError::release("leak"),
                }],
            },
        ];
        for error in errors {
            let text = error.to_string();
            assert!(!text.is_empty());
            let as_std_error: &dyn std::error::Error = &error;
            assert_eq!(as_std_error.to_string(), text);
        }
    }

    #[test]
    fn queue_depth_zero_means_always_full() {
        // Covered end-to-end in tests/runtime_integration.rs; here we only
        // validate the config accepts 0 (it is a valid, if degenerate, limit).
        assert!(
            RuntimeConfig::new(Device::Cpu, OffloadPolicy::Disabled, 0)
                .validate()
                .is_ok()
        );
    }
}
