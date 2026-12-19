// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Lei Meng

//! Unified model adapter contract for OpenVTA P0.
//!
//! P0 defines the contract and two model descriptors (via configs); it does
//! **not** ship a real CogVideoX or LTX-Video adapter and never loads weights.
//! The trait mirrors the Python `ModelAdapter` ABC in `python/models/base.py`.
//!
//! The runtime owns adapters as `Box<dyn ModelAdapter>`, so the trait is object
//! safe and `Send` (P1 worker threads will need that; P0 control flow is
//! single-threaded).

use std::collections::BTreeMap;
use std::fmt;

use openvta_memory::{Device, OffloadPolicy};

/// Model family used for reporting and adapter dispatch.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum ModelFamily {
    /// CogVideoX family (for example CogVideoX-2B).
    CogVideoX,
    /// LTX-Video family (for example LTX-Video 2B Distilled).
    LtxVideo,
    /// Any other family.
    Other(String),
}

/// Weight / computation precision declared for a model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Precision {
    /// 32-bit floating point.
    F32,
    /// 16-bit floating point.
    F16,
    /// Brain floating point 16.
    BF16,
}

/// Static description of a model, independent of any loaded weights.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelDescriptor {
    /// Stable model identifier (non-empty; unique within a runtime).
    pub id: String,
    /// Model family.
    pub family: ModelFamily,
    /// Upstream repository, for example `"THUDM/CogVideoX-2b"`.
    pub upstream_repo: String,
    /// Pinned upstream revision; P0 configs must not use a floating branch.
    pub upstream_revision: String,
    /// Declared precision.
    pub precision: Precision,
}

/// A model-agnostic video generation request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GenerationRequest {
    /// Text prompt. Must be non-empty after trimming whitespace.
    pub prompt: String,
    /// Output width in pixels; must be greater than zero.
    pub width: u32,
    /// Output height in pixels; must be greater than zero.
    pub height: u32,
    /// Number of frames; must be greater than zero.
    pub frame_count: u32,
    /// Number of inference steps; must be greater than zero.
    pub inference_steps: u32,
    /// Optional random seed; `None` leaves seeding to the adapter.
    pub seed: Option<u64>,
}

impl GenerationRequest {
    /// Checks only the model-independent invariants from `docs/architecture.md`
    /// §3.4: the prompt is non-empty after trimming, and width, height,
    /// frame count and inference steps are all greater than zero.
    ///
    /// Model-specific limits (resolution multiples, maximum frame count, step
    /// ranges, ...) are enforced by each adapter's
    /// [`ModelAdapter::validate_request`].
    pub fn validate_common(&self) -> Result<(), ModelError> {
        if self.prompt.trim().is_empty() {
            return Err(ModelError::invalid_request("prompt 去除空白后不能为空"));
        }
        if self.width == 0 {
            return Err(ModelError::invalid_request("width 必须大于 0"));
        }
        if self.height == 0 {
            return Err(ModelError::invalid_request("height 必须大于 0"));
        }
        if self.frame_count == 0 {
            return Err(ModelError::invalid_request("frame_count 必须大于 0"));
        }
        if self.inference_steps == 0 {
            return Err(ModelError::invalid_request("inference_steps 必须大于 0"));
        }
        Ok(())
    }
}

/// Result of a successful generation step.
///
/// P0 adapters are mocks/descriptors only: `artifact` points at a placeholder
/// or is `None`, never at a real generated video file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GenerationOutput {
    /// Produced width in pixels.
    pub width: u32,
    /// Produced height in pixels.
    pub height: u32,
    /// Produced frame count.
    pub frame_count: u32,
    /// Optional artifact reference (path/URI); P0 does not create real media.
    pub artifact: Option<String>,
    /// Free-form string metadata (for example the seed actually used).
    pub metadata: BTreeMap<String, String>,
}

/// Execution placement passed to adapter lifecycle methods.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExecutionContext {
    /// Target device.
    pub device: Device,
    /// Planned offload policy. P0 never executes a real offload.
    pub offload_policy: OffloadPolicy,
}

/// Errors produced by model adapters.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ModelError {
    /// The request violates a common or model-specific constraint.
    InvalidRequest(String),
    /// `prepare` failed (missing dependency, insufficient resources, ...).
    Prepare(String),
    /// `generate` failed.
    Generation(String),
    /// `release` failed.
    Release(String),
    /// The requested model/feature is not supported by this adapter.
    Unsupported(String),
}

impl ModelError {
    /// Creates an [`ModelError::InvalidRequest`].
    pub fn invalid_request(message: impl Into<String>) -> Self {
        Self::InvalidRequest(message.into())
    }

    /// Creates an [`ModelError::Prepare`].
    pub fn prepare(message: impl Into<String>) -> Self {
        Self::Prepare(message.into())
    }

    /// Creates an [`ModelError::Generation`].
    pub fn generation(message: impl Into<String>) -> Self {
        Self::Generation(message.into())
    }

    /// Creates an [`ModelError::Release`].
    pub fn release(message: impl Into<String>) -> Self {
        Self::Release(message.into())
    }

    /// Creates an [`ModelError::Unsupported`].
    pub fn unsupported(message: impl Into<String>) -> Self {
        Self::Unsupported(message.into())
    }

    /// Returns the human-readable message carried by this error.
    pub fn message(&self) -> &str {
        match self {
            Self::InvalidRequest(message)
            | Self::Prepare(message)
            | Self::Generation(message)
            | Self::Release(message)
            | Self::Unsupported(message) => message,
        }
    }
}

impl fmt::Display for ModelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (stage, message) = match self {
            Self::InvalidRequest(message) => ("模型请求非法", message),
            Self::Prepare(message) => ("模型准备失败", message),
            Self::Generation(message) => ("模型生成失败", message),
            Self::Release(message) => ("模型释放失败", message),
            Self::Unsupported(message) => ("模型能力不支持", message),
        };
        write!(f, "{stage}：{message}")
    }
}

impl std::error::Error for ModelError {}

/// Contract implemented by every P0/P1 model adapter.
///
/// Lifecycle driven by [`crate::runtime::Runtime`]: `validate_request` while
/// submitting, then `prepare` once during `initialize`, `generate` per task,
/// and `release` during `shutdown` (implementations should make `release`
/// idempotent because a failed `prepare` is best-effort released and shutdown
/// releases every adapter).
///
/// P0 ships no real model adapter; tests use mock implementations.
pub trait ModelAdapter: Send {
    /// Static model description. Its `id` must be non-empty and unique within
    /// a runtime.
    fn descriptor(&self) -> &ModelDescriptor;

    /// Validates a request against common invariants and model-specific
    /// limits. Implementations should call
    /// [`GenerationRequest::validate_common`] first.
    fn validate_request(&self, request: &GenerationRequest) -> Result<(), ModelError>;

    /// Prepares the adapter for execution under `context`. Called once while
    /// the runtime transitions `Created -> Ready`.
    fn prepare(&mut self, context: &ExecutionContext) -> Result<(), ModelError>;

    /// Generates one output for `request` under `context`.
    fn generate(
        &mut self,
        request: &GenerationRequest,
        context: &ExecutionContext,
    ) -> Result<GenerationOutput, ModelError>;

    /// Releases any resources held by the adapter. Idempotent implementations
    /// are strongly recommended. Defaults to a no-op.
    fn release(&mut self) -> Result<(), ModelError> {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn valid_request() -> GenerationRequest {
        GenerationRequest {
            prompt: "a cat riding a bicycle".to_owned(),
            width: 720,
            height: 480,
            frame_count: 49,
            inference_steps: 50,
            seed: Some(42),
        }
    }

    fn assert_invalid_request(request: &GenerationRequest) {
        match request.validate_common() {
            Err(ModelError::InvalidRequest(message)) => {
                assert!(
                    !message.is_empty(),
                    "error message must explain the problem"
                );
            }
            other => panic!("expected InvalidRequest, got {other:?}"),
        }
    }

    #[test]
    fn valid_requests_pass_common_validation() {
        let request = valid_request();
        assert_eq!(request.validate_common(), Ok(()));

        let mut minimal = valid_request();
        minimal.prompt = "x".to_owned();
        minimal.width = 1;
        minimal.height = 1;
        minimal.frame_count = 1;
        minimal.inference_steps = 1;
        minimal.seed = None;
        assert_eq!(minimal.validate_common(), Ok(()));

        let mut unicode = valid_request();
        unicode.prompt = "  一只猫骑自行车 🚲  ".to_owned();
        assert_eq!(unicode.validate_common(), Ok(()));
    }

    #[test]
    fn empty_or_whitespace_prompt_is_rejected() {
        for prompt in ["", " ", "   \t\n\r ", "\u{3000}"] {
            let mut request = valid_request();
            request.prompt = prompt.to_owned();
            assert_invalid_request(&request);
        }
    }

    #[test]
    fn zero_dimensions_are_rejected() {
        let mut request = valid_request();
        request.width = 0;
        assert_invalid_request(&request);

        let mut request = valid_request();
        request.height = 0;
        assert_invalid_request(&request);
    }

    #[test]
    fn zero_frame_count_and_zero_steps_are_rejected() {
        let mut request = valid_request();
        request.frame_count = 0;
        assert_invalid_request(&request);

        let mut request = valid_request();
        request.inference_steps = 0;
        assert_invalid_request(&request);
    }

    #[test]
    fn validate_common_does_not_enforce_model_specific_limits() {
        // Resolution multiples, frame limits and step limits belong to adapters.
        let mut request = valid_request();
        request.width = 17;
        request.height = 3;
        request.frame_count = 100_000;
        request.inference_steps = 1;
        assert_eq!(request.validate_common(), Ok(()));
    }

    #[test]
    fn validation_checks_prompt_first_then_dimensions_in_contract_order() {
        let mut request = valid_request();
        request.prompt = "  ".to_owned();
        request.width = 0;
        request.height = 0;
        request.frame_count = 0;
        request.inference_steps = 0;
        let Err(ModelError::InvalidRequest(message)) = request.validate_common() else {
            panic!("expected invalid request");
        };
        assert!(message.contains("prompt"), "{message}");

        request.prompt = "ok".to_owned();
        let Err(ModelError::InvalidRequest(message)) = request.validate_common() else {
            panic!("expected invalid request");
        };
        assert!(message.contains("width"), "{message}");

        request.width = 64;
        let Err(ModelError::InvalidRequest(message)) = request.validate_common() else {
            panic!("expected invalid request");
        };
        assert!(message.contains("height"), "{message}");

        request.height = 64;
        let Err(ModelError::InvalidRequest(message)) = request.validate_common() else {
            panic!("expected invalid request");
        };
        assert!(message.contains("frame_count"), "{message}");

        request.frame_count = 8;
        let Err(ModelError::InvalidRequest(message)) = request.validate_common() else {
            panic!("expected invalid request");
        };
        assert!(message.contains("inference_steps"), "{message}");

        request.inference_steps = 4;
        assert_eq!(request.validate_common(), Ok(()));
    }

    #[test]
    fn error_constructors_carry_messages_and_display_stage() {
        let cases = [
            (
                ModelError::invalid_request("bad request"),
                "InvalidRequest",
                "bad request",
                "请求",
            ),
            (
                ModelError::prepare("no weights"),
                "Prepare",
                "no weights",
                "准备",
            ),
            (ModelError::generation("oom"), "Generation", "oom", "生成"),
            (ModelError::release("leak"), "Release", "leak", "释放"),
            (
                ModelError::unsupported("no cuda"),
                "Unsupported",
                "no cuda",
                "不支持",
            ),
        ];
        for (error, variant, payload, stage_hint) in cases {
            assert_eq!(error.message(), payload);
            match &error {
                ModelError::InvalidRequest(_) => assert_eq!(variant, "InvalidRequest"),
                ModelError::Prepare(_) => assert_eq!(variant, "Prepare"),
                ModelError::Generation(_) => assert_eq!(variant, "Generation"),
                ModelError::Release(_) => assert_eq!(variant, "Release"),
                ModelError::Unsupported(_) => assert_eq!(variant, "Unsupported"),
            }
            let text = error.to_string();
            assert!(text.contains(payload), "{text}");
            assert!(text.contains(stage_hint), "{text}");
            let as_std_error: &dyn std::error::Error = &error;
            assert_eq!(as_std_error.to_string(), text);
        }
    }

    #[test]
    fn generated_output_carries_dimensions_artifact_and_metadata() {
        let mut metadata = BTreeMap::new();
        metadata.insert("seed".to_owned(), "42".to_owned());
        metadata.insert("steps".to_owned(), "50".to_owned());
        let output = GenerationOutput {
            width: 720,
            height: 480,
            frame_count: 49,
            artifact: Some("mock://output/001".to_owned()),
            metadata,
        };
        assert_eq!(output.width, 720);
        assert_eq!(output.height, 480);
        assert_eq!(output.frame_count, 49);
        assert_eq!(output.artifact.as_deref(), Some("mock://output/001"));
        assert_eq!(output.metadata.get("seed").map(String::as_str), Some("42"));
        assert_eq!(output.metadata.len(), 2);

        let empty = GenerationOutput {
            width: 1,
            height: 1,
            frame_count: 1,
            artifact: None,
            metadata: BTreeMap::new(),
        };
        assert_eq!(empty.artifact, None);
        assert!(empty.metadata.is_empty());
    }

    #[test]
    fn execution_context_combines_device_and_policy() {
        let context = ExecutionContext {
            device: Device::Cuda(0),
            offload_policy: OffloadPolicy::ModelCpuOffload,
        };
        assert_eq!(context.device, Device::Cuda(0));
        assert_eq!(context.offload_policy, OffloadPolicy::ModelCpuOffload);
        assert_ne!(context.device, Device::Cpu);
    }

    fn descriptor(id: &str) -> ModelDescriptor {
        ModelDescriptor {
            id: id.to_owned(),
            family: ModelFamily::CogVideoX,
            upstream_repo: "THUDM/CogVideoX-2b".to_owned(),
            upstream_revision: "0123456789abcdef0123456789abcdef01234567".to_owned(),
            precision: Precision::BF16,
        }
    }

    /// A minimal adapter that only uses the default `release` implementation.
    struct MinimalAdapter {
        descriptor: ModelDescriptor,
        generated: usize,
    }

    impl ModelAdapter for MinimalAdapter {
        fn descriptor(&self) -> &ModelDescriptor {
            &self.descriptor
        }

        fn validate_request(&self, request: &GenerationRequest) -> Result<(), ModelError> {
            request.validate_common()
        }

        fn prepare(&mut self, _context: &ExecutionContext) -> Result<(), ModelError> {
            Ok(())
        }

        fn generate(
            &mut self,
            request: &GenerationRequest,
            _context: &ExecutionContext,
        ) -> Result<GenerationOutput, ModelError> {
            self.generated += 1;
            Ok(GenerationOutput {
                width: request.width,
                height: request.height,
                frame_count: request.frame_count,
                artifact: Some(format!("mock://minimal/{}", self.generated)),
                metadata: BTreeMap::new(),
            })
        }
    }

    #[test]
    fn trait_is_object_safe_send_and_has_a_noop_default_release() {
        fn assert_send<T: Send + ?Sized>() {}
        assert_send::<dyn ModelAdapter>();

        let mut adapter: Box<dyn ModelAdapter> = Box::new(MinimalAdapter {
            descriptor: descriptor("minimal"),
            generated: 0,
        });
        assert_eq!(adapter.descriptor().id, "minimal");

        let context = ExecutionContext {
            device: Device::Cpu,
            offload_policy: OffloadPolicy::Disabled,
        };
        let request = valid_request();
        assert_eq!(adapter.validate_request(&request), Ok(()));
        adapter.prepare(&context).expect("prepare");
        let output = adapter.generate(&request, &context).expect("generate");
        assert_eq!(output.artifact.as_deref(), Some("mock://minimal/1"));
        // Default release implementation succeeds without overriding it.
        assert_eq!(adapter.release(), Ok(()));
    }

    #[test]
    fn descriptors_and_precisions_are_comparable() {
        assert_eq!(descriptor("a"), descriptor("a"));
        assert_ne!(descriptor("a"), descriptor("b"));
        assert_eq!(ModelFamily::CogVideoX, ModelFamily::CogVideoX);
        assert_ne!(ModelFamily::CogVideoX, ModelFamily::LtxVideo);
        assert_eq!(
            ModelFamily::Other("x".to_owned()),
            ModelFamily::Other("x".to_owned())
        );
        assert_ne!(
            ModelFamily::Other("x".to_owned()),
            ModelFamily::Other("y".to_owned())
        );
        assert_ne!(Precision::F16, Precision::BF16);
        assert_ne!(Precision::F32, Precision::F16);
        assert_eq!(Precision::BF16, Precision::BF16);
        let mut other = descriptor("a");
        other.precision = Precision::F16;
        assert_ne!(other, descriptor("a"));
    }
}
