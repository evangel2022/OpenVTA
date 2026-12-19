// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Lei Meng

//! Host/device memory budget planning for OpenVTA P0.
//!
//! This crate is **pure arithmetic**. It estimates whether a model fits under a
//! given [`MemoryBudget`] and [`OffloadPolicy`], but it never allocates device
//! memory, never moves tensors and never performs a real CPU/GPU offload.
//!
//! The assumptions implemented here are the conservative P0 planning rules
//! from `docs/architecture.md` §3.2:
//!
//! * [`OffloadPolicy::Disabled`]: all weights, the activation peak and runtime
//!   overhead live on the device; host memory is only used for staging.
//! * [`OffloadPolicy::ModelCpuOffload`]: the host keeps the full weights and
//!   the device only holds the largest top-level component at a time.
//! * [`OffloadPolicy::SequentialCpuOffload`]: the host keeps the full weights
//!   and the device peak weight is the caller-provided
//!   [`ModelMemoryEstimate::largest_offload_unit_bytes`].
//! * [`OffloadPolicy::GroupOffload`]: the host keeps the full weights and the
//!   device holds at most `max_resident_weight_bytes`, capped by the total
//!   weight size.
//!
//! Activation peak and runtime overhead always stay on the device. A plan that
//! does not fit is still returned (with `fits == false` and explanatory
//! warnings); only malformed inputs produce [`MemoryPlanError`].

use std::fmt;

/// A compute device that a plan can target.
///
/// P0 only performs arithmetic with this value; no CUDA device is touched.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Device {
    /// Host CPU.
    Cpu,
    /// CUDA device with the given zero-based index.
    Cuda(u32),
}

/// How model weights are expected to be placed between host and device.
///
/// These are planning policies only. OpenVTA P0 does not execute any of them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum OffloadPolicy {
    /// Keep all weights, activations and runtime overhead on the device.
    Disabled,
    /// Keep the full weights on the host; the device holds the largest
    /// top-level component (as listed in [`ModelMemoryEstimate::components`]).
    ModelCpuOffload,
    /// Keep the full weights on the host; the device holds one explicitly
    /// sized offload unit at a time
    /// ([`ModelMemoryEstimate::largest_offload_unit_bytes`]).
    SequentialCpuOffload,
    /// Keep the full weights on the host; the device holds at most
    /// `max_resident_weight_bytes` of weights at a time.
    GroupOffload {
        /// Upper bound on resident weight bytes on the device. Must be `> 0`.
        max_resident_weight_bytes: u64,
    },
}

/// The memory budget available to a plan.
///
/// `host_available_bytes` and `device_free_bytes` are the current free
/// amounts; the reserve fields are subtracted before any requirement is
/// compared against them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemoryBudget {
    /// Total physical host memory in bytes.
    pub host_total_bytes: u64,
    /// Currently available host memory in bytes.
    pub host_available_bytes: u64,
    /// Total device memory in bytes.
    pub device_total_bytes: u64,
    /// Currently free device memory in bytes.
    pub device_free_bytes: u64,
    /// Host memory kept in reserve (not available to the plan).
    pub host_reserve_bytes: u64,
    /// Device memory kept in reserve (not available to the plan).
    pub device_reserve_bytes: u64,
}

/// Estimated weight size of one top-level model component.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ComponentMemory {
    /// Component name, for example `"transformer"` or `"vae"`.
    pub name: String,
    /// Estimated weight size in bytes.
    pub weight_bytes: u64,
}

/// Caller-provided memory estimate for one model.
///
/// All values are estimates; the caller is responsible for deriving them from
/// the real model structure. The sum of `components[*].weight_bytes` must
/// equal `weight_bytes` and be greater than zero.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelMemoryEstimate {
    /// Model identifier, for example `"cogvideox-2b"`.
    pub model_id: String,
    /// Total weight bytes; must equal the sum of the component weights.
    pub weight_bytes: u64,
    /// Top-level components whose weights make up `weight_bytes`.
    pub components: Vec<ComponentMemory>,
    /// Largest unit that [`OffloadPolicy::SequentialCpuOffload`] would place on
    /// the device at once. Must be `> 0` when that policy is planned.
    pub largest_offload_unit_bytes: u64,
    /// Peak activation bytes resident on the device.
    pub activation_peak_bytes: u64,
    /// Device-side runtime overhead in bytes (workspace, CUDA context, ...).
    pub runtime_overhead_bytes: u64,
    /// Host-side staging bytes (for example pinned buffers or transfer
    /// staging). Always counted against the host budget.
    pub host_staging_bytes: u64,
}

/// Result of [`plan_memory`]. A plan with `fits == false` is still returned.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MemoryPlan {
    /// Policy used for this plan.
    pub policy: OffloadPolicy,
    /// Peak weight bytes expected to be resident on the device under `policy`.
    pub peak_device_weight_bytes: u64,
    /// Peak device requirement: `peak_device_weight_bytes + activation peak +
    /// runtime overhead` (saturating arithmetic).
    pub peak_device_bytes: u64,
    /// Host requirement: offloaded full weights (for offload policies) plus
    /// host staging. For [`OffloadPolicy::Disabled`] only staging is counted.
    pub required_host_bytes: u64,
    /// Device budget after reserve: `device_free_bytes - device_reserve_bytes`
    /// (saturating at zero).
    pub usable_device_bytes: u64,
    /// Host budget after reserve: `host_available_bytes - host_reserve_bytes`
    /// (saturating at zero).
    pub usable_host_bytes: u64,
    /// `usable_device_bytes - peak_device_bytes`, saturating at zero.
    pub device_headroom_bytes: u64,
    /// `usable_host_bytes - required_host_bytes`, saturating at zero.
    pub host_headroom_bytes: u64,
    /// Minimum of the device and host headroom. Zero whenever `fits == false`.
    pub headroom: u64,
    /// Whether both the device and host requirements fit their usable budgets.
    pub fits: bool,
    /// Human-readable warnings. Empty when the plan fits; otherwise one
    /// warning per exhausted budget (device and/or host).
    pub warnings: Vec<String>,
}

/// Reasons why a memory estimate or policy cannot be planned.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MemoryPlanError {
    /// The component weights sum to zero (no components, or all weights zero).
    ZeroComponentWeights,
    /// The declared total weight does not equal the sum of the components.
    WeightSumMismatch {
        /// `ModelMemoryEstimate::weight_bytes`.
        declared_weight_bytes: u64,
        /// Sum of `components[*].weight_bytes`.
        component_weight_sum: u64,
    },
    /// Summing the component weights overflowed `u64`.
    ComponentWeightOverflow,
    /// [`OffloadPolicy::SequentialCpuOffload`] requires
    /// `largest_offload_unit_bytes > 0`.
    InvalidLargestOffloadUnit,
    /// [`OffloadPolicy::GroupOffload`] requires
    /// `max_resident_weight_bytes > 0`.
    InvalidGroupResidentLimit,
}

impl fmt::Display for MemoryPlanError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ZeroComponentWeights => {
                write!(
                    f,
                    "模型权重估算非法：组件权重之和为 0（至少需要一个非零组件）"
                )
            }
            Self::WeightSumMismatch {
                declared_weight_bytes,
                component_weight_sum,
            } => write!(
                f,
                "模型权重估算非法：声明总权重 {declared_weight_bytes} bytes 与组件权重之和 {component_weight_sum} bytes 不一致"
            ),
            Self::ComponentWeightOverflow => {
                write!(f, "模型权重估算非法：组件权重之和溢出 u64")
            }
            Self::InvalidLargestOffloadUnit => write!(
                f,
                "SequentialCpuOffload 需要 largest_offload_unit_bytes > 0"
            ),
            Self::InvalidGroupResidentLimit => {
                write!(f, "GroupOffload 需要 max_resident_weight_bytes > 0")
            }
        }
    }
}

impl std::error::Error for MemoryPlanError {}

/// Validates the estimate and returns the largest top-level component.
fn validate_estimate(estimate: &ModelMemoryEstimate) -> Result<u64, MemoryPlanError> {
    let mut sum: u64 = 0;
    let mut largest: u64 = 0;
    for component in &estimate.components {
        sum = sum
            .checked_add(component.weight_bytes)
            .ok_or(MemoryPlanError::ComponentWeightOverflow)?;
        largest = largest.max(component.weight_bytes);
    }

    if sum == 0 {
        return Err(MemoryPlanError::ZeroComponentWeights);
    }
    if sum != estimate.weight_bytes {
        return Err(MemoryPlanError::WeightSumMismatch {
            declared_weight_bytes: estimate.weight_bytes,
            component_weight_sum: sum,
        });
    }
    Ok(largest)
}

/// Plans host/device memory for `estimate` under `budget` and `policy`.
///
/// The function is pure: it only computes numbers and never allocates memory.
/// A plan that exceeds either budget is returned with `fits == false` and
/// warnings; malformed estimates or invalid policy limits return
/// [`MemoryPlanError`].
///
/// # Errors
///
/// * [`MemoryPlanError::ZeroComponentWeights`] if the component weights sum to
///   zero.
/// * [`MemoryPlanError::WeightSumMismatch`] if the component weights do not
///   add up to `estimate.weight_bytes`.
/// * [`MemoryPlanError::ComponentWeightOverflow`] if summing the component
///   weights overflows `u64`.
/// * [`MemoryPlanError::InvalidLargestOffloadUnit`] for
///   [`OffloadPolicy::SequentialCpuOffload`] with a zero unit size.
/// * [`MemoryPlanError::InvalidGroupResidentLimit`] for
///   [`OffloadPolicy::GroupOffload`] with a zero resident limit.
///
/// All budget arithmetic saturates instead of overflowing or panicking.
pub fn plan_memory(
    estimate: &ModelMemoryEstimate,
    budget: &MemoryBudget,
    policy: OffloadPolicy,
) -> Result<MemoryPlan, MemoryPlanError> {
    let largest_component = validate_estimate(estimate)?;

    let peak_device_weight_bytes = match policy {
        OffloadPolicy::Disabled => estimate.weight_bytes,
        OffloadPolicy::ModelCpuOffload => largest_component,
        OffloadPolicy::SequentialCpuOffload => {
            if estimate.largest_offload_unit_bytes == 0 {
                return Err(MemoryPlanError::InvalidLargestOffloadUnit);
            }
            estimate.largest_offload_unit_bytes
        }
        OffloadPolicy::GroupOffload {
            max_resident_weight_bytes,
        } => {
            if max_resident_weight_bytes == 0 {
                return Err(MemoryPlanError::InvalidGroupResidentLimit);
            }
            estimate.weight_bytes.min(max_resident_weight_bytes)
        }
    };

    let peak_device_bytes = peak_device_weight_bytes
        .saturating_add(estimate.activation_peak_bytes)
        .saturating_add(estimate.runtime_overhead_bytes);

    let offloaded_weight_bytes = match policy {
        OffloadPolicy::Disabled => 0,
        OffloadPolicy::ModelCpuOffload
        | OffloadPolicy::SequentialCpuOffload
        | OffloadPolicy::GroupOffload { .. } => estimate.weight_bytes,
    };
    let required_host_bytes = offloaded_weight_bytes.saturating_add(estimate.host_staging_bytes);

    let usable_device_bytes = budget
        .device_free_bytes
        .saturating_sub(budget.device_reserve_bytes);
    let usable_host_bytes = budget
        .host_available_bytes
        .saturating_sub(budget.host_reserve_bytes);

    let device_headroom_bytes = usable_device_bytes.saturating_sub(peak_device_bytes);
    let host_headroom_bytes = usable_host_bytes.saturating_sub(required_host_bytes);
    let headroom = device_headroom_bytes.min(host_headroom_bytes);

    let device_fits = peak_device_bytes <= usable_device_bytes;
    let host_fits = required_host_bytes <= usable_host_bytes;
    let fits = device_fits && host_fits;

    let mut warnings = Vec::new();
    if !device_fits {
        let deficit = peak_device_bytes.saturating_sub(usable_device_bytes);
        warnings.push(format!(
            "GPU 显存预算不足：峰值需求 {peak_device_bytes} bytes，可用 {usable_device_bytes} bytes，缺口 {deficit} bytes"
        ));
    }
    if !host_fits {
        let deficit = required_host_bytes.saturating_sub(usable_host_bytes);
        warnings.push(format!(
            "主机内存预算不足：需求 {required_host_bytes} bytes，可用 {usable_host_bytes} bytes，缺口 {deficit} bytes"
        ));
    }

    Ok(MemoryPlan {
        policy,
        peak_device_weight_bytes,
        peak_device_bytes,
        required_host_bytes,
        usable_device_bytes,
        usable_host_bytes,
        device_headroom_bytes,
        host_headroom_bytes,
        headroom,
        fits,
        warnings,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const MIB: u64 = 1024 * 1024;
    const GIB: u64 = 1024 * MIB;

    fn component(name: &str, weight_mib: u64) -> ComponentMemory {
        ComponentMemory {
            name: name.to_owned(),
            weight_bytes: weight_mib * MIB,
        }
    }

    /// A synthetic 2B-class estimate: 4096 MiB of weights split into
    /// 3000 + 800 + 296 MiB, with a 256 MiB sequential unit and 512 MiB of
    /// activation peak.
    fn sample_estimate() -> ModelMemoryEstimate {
        ModelMemoryEstimate {
            model_id: "sample-2b".to_owned(),
            weight_bytes: 4096 * MIB,
            components: vec![
                component("transformer", 3000),
                component("text_encoder", 800),
                component("vae", 296),
            ],
            largest_offload_unit_bytes: 256 * MIB,
            activation_peak_bytes: 512 * MIB,
            runtime_overhead_bytes: 256 * MIB,
            host_staging_bytes: 128 * MIB,
        }
    }

    /// Host: 32 GiB total / 20 GiB available / 1 GiB reserve.
    /// Device: 8 GiB total / 7 GiB free / 512 MiB reserve.
    /// Usable host = 19 GiB, usable device = 6.5 GiB = 6656 MiB.
    fn sample_budget() -> MemoryBudget {
        MemoryBudget {
            host_total_bytes: 32 * GIB,
            host_available_bytes: 20 * GIB,
            device_total_bytes: 8 * GIB,
            device_free_bytes: 7 * GIB,
            host_reserve_bytes: GIB,
            device_reserve_bytes: 512 * MIB,
        }
    }

    fn plan(policy: OffloadPolicy) -> MemoryPlan {
        plan_memory(&sample_estimate(), &sample_budget(), policy).expect("sample plan must succeed")
    }

    // ---------------------------------------------------------------- Disabled

    #[test]
    fn disabled_keeps_everything_on_device_and_only_stages_on_host() {
        let result = plan(OffloadPolicy::Disabled);

        assert_eq!(result.policy, OffloadPolicy::Disabled);
        assert_eq!(result.peak_device_weight_bytes, 4096 * MIB);
        assert_eq!(result.peak_device_bytes, (4096 + 512 + 256) * MIB);
        assert_eq!(result.required_host_bytes, 128 * MIB);
        assert_eq!(result.usable_device_bytes, 6656 * MIB);
        assert_eq!(result.usable_host_bytes, 19 * GIB);
        assert_eq!(result.device_headroom_bytes, (6656 - 4864) * MIB);
        assert_eq!(result.host_headroom_bytes, 19 * GIB - 128 * MIB);
        assert_eq!(result.headroom, 1792 * MIB);
        assert!(result.fits);
        assert!(result.warnings.is_empty());
    }

    #[test]
    fn disabled_does_not_require_host_space_for_weights() {
        let estimate = sample_estimate();
        let budget = MemoryBudget {
            host_total_bytes: 8 * GIB,
            host_available_bytes: 0,
            device_total_bytes: 8 * GIB,
            device_free_bytes: 8 * GIB,
            host_reserve_bytes: 0,
            device_reserve_bytes: 0,
        };

        let result = plan_memory(&estimate, &budget, OffloadPolicy::Disabled).unwrap();
        assert_eq!(result.required_host_bytes, 128 * MIB);
        // 128 MiB staging does not fit in 0 available host bytes.
        assert!(!result.fits);
        assert_eq!(result.warnings.len(), 1);
        assert!(result.warnings[0].contains("主机内存"));

        let mut staging_free = estimate.clone();
        staging_free.host_staging_bytes = 0;
        let result = plan_memory(&staging_free, &budget, OffloadPolicy::Disabled).unwrap();
        assert_eq!(result.required_host_bytes, 0);
        assert!(result.fits);
        assert!(result.warnings.is_empty());
    }

    // ----------------------------------------------------------- ModelCpuOffload

    #[test]
    fn model_cpu_offload_puts_largest_component_on_device_and_full_weights_on_host() {
        let result = plan(OffloadPolicy::ModelCpuOffload);

        assert_eq!(result.peak_device_weight_bytes, 3000 * MIB);
        assert_eq!(result.peak_device_bytes, (3000 + 512 + 256) * MIB);
        assert_eq!(result.required_host_bytes, (4096 + 128) * MIB);
        assert_eq!(result.device_headroom_bytes, (6656 - 3768) * MIB);
        assert_eq!(result.host_headroom_bytes, 19 * GIB - 4224 * MIB);
        assert_eq!(result.headroom, 2888 * MIB);
        assert!(result.fits);
        assert!(result.warnings.is_empty());
    }

    #[test]
    fn model_cpu_offload_uses_the_largest_component_not_the_first() {
        let mut estimate = sample_estimate();
        estimate.components = vec![
            component("vae", 100),
            component("transformer", 3900),
            component("text_encoder", 96),
        ];
        let result =
            plan_memory(&estimate, &sample_budget(), OffloadPolicy::ModelCpuOffload).unwrap();
        assert_eq!(result.peak_device_weight_bytes, 3900 * MIB);
        assert_eq!(result.peak_device_bytes, (3900 + 512 + 256) * MIB);
        assert!(result.fits);
    }

    #[test]
    fn model_cpu_offload_ties_pick_the_same_largest_value() {
        let mut estimate = sample_estimate();
        estimate.components = vec![component("a", 2048), component("b", 2048)];
        let result =
            plan_memory(&estimate, &sample_budget(), OffloadPolicy::ModelCpuOffload).unwrap();
        assert_eq!(result.peak_device_weight_bytes, 2048 * MIB);
    }

    // ------------------------------------------------------ SequentialCpuOffload

    #[test]
    fn sequential_cpu_offload_uses_the_explicit_offload_unit() {
        let result = plan(OffloadPolicy::SequentialCpuOffload);

        assert_eq!(result.peak_device_weight_bytes, 256 * MIB);
        assert_eq!(result.peak_device_bytes, (256 + 512 + 256) * MIB);
        assert_eq!(result.required_host_bytes, (4096 + 128) * MIB);
        assert_eq!(result.device_headroom_bytes, (6656 - 1024) * MIB);
        assert_eq!(result.headroom, 5632 * MIB);
        assert!(result.fits);
        assert!(result.warnings.is_empty());
    }

    #[test]
    fn sequential_cpu_offload_accepts_unit_equal_to_total_weight() {
        let mut estimate = sample_estimate();
        estimate.largest_offload_unit_bytes = estimate.weight_bytes;
        let result = plan_memory(
            &estimate,
            &sample_budget(),
            OffloadPolicy::SequentialCpuOffload,
        )
        .unwrap();
        assert_eq!(result.peak_device_weight_bytes, 4096 * MIB);
        assert_eq!(result.peak_device_bytes, 4864 * MIB);
        assert!(result.fits);
    }

    #[test]
    fn sequential_cpu_offload_rejects_a_zero_unit_but_allows_oversized_units() {
        let mut estimate = sample_estimate();
        estimate.largest_offload_unit_bytes = 0;
        let error = plan_memory(
            &estimate,
            &sample_budget(),
            OffloadPolicy::SequentialCpuOffload,
        )
        .unwrap_err();
        assert_eq!(error, MemoryPlanError::InvalidLargestOffloadUnit);

        // Larger than the total weight is conservative, not malformed.
        estimate.largest_offload_unit_bytes = 8192 * MIB;
        let result = plan_memory(
            &estimate,
            &sample_budget(),
            OffloadPolicy::SequentialCpuOffload,
        )
        .unwrap();
        assert_eq!(result.peak_device_weight_bytes, 8192 * MIB);
        assert!(!result.fits);
        assert_eq!(result.warnings.len(), 1);
        assert!(result.warnings[0].contains("GPU 显存"));
    }

    // -------------------------------------------------------------- GroupOffload

    #[test]
    fn group_offload_caps_resident_weights_at_the_limit() {
        let result = plan(OffloadPolicy::GroupOffload {
            max_resident_weight_bytes: 2500 * MIB,
        });

        assert_eq!(result.peak_device_weight_bytes, 2500 * MIB);
        assert_eq!(result.peak_device_bytes, (2500 + 512 + 256) * MIB);
        assert_eq!(result.required_host_bytes, (4096 + 128) * MIB);
        assert_eq!(result.device_headroom_bytes, (6656 - 3268) * MIB);
        assert_eq!(result.headroom, 3388 * MIB);
        assert!(result.fits);
        assert!(result.warnings.is_empty());
    }

    #[test]
    fn group_offload_limit_above_total_weight_uses_total_weight() {
        let result = plan(OffloadPolicy::GroupOffload {
            max_resident_weight_bytes: 8192 * MIB,
        });
        assert_eq!(result.peak_device_weight_bytes, 4096 * MIB);
        assert_eq!(result.peak_device_bytes, 4864 * MIB);
        assert!(result.fits);
    }

    #[test]
    fn group_offload_limit_equal_to_total_weight_is_exactly_disabled_peak() {
        let disabled = plan(OffloadPolicy::Disabled);
        let grouped = plan(OffloadPolicy::GroupOffload {
            max_resident_weight_bytes: 4096 * MIB,
        });
        assert_eq!(
            grouped.peak_device_weight_bytes,
            disabled.peak_device_weight_bytes
        );
        assert_eq!(grouped.peak_device_bytes, disabled.peak_device_bytes);
        // The host still keeps the full weights under GroupOffload.
        assert_eq!(grouped.required_host_bytes, (4096 + 128) * MIB);
        assert_ne!(grouped.required_host_bytes, disabled.required_host_bytes);
    }

    #[test]
    fn group_offload_rejects_a_zero_limit() {
        let error = plan_memory(
            &sample_estimate(),
            &sample_budget(),
            OffloadPolicy::GroupOffload {
                max_resident_weight_bytes: 0,
            },
        )
        .unwrap_err();
        assert_eq!(error, MemoryPlanError::InvalidGroupResidentLimit);
    }

    // ------------------------------------------------------- Fits and warnings

    #[test]
    fn device_shortfall_returns_a_plan_with_warning_and_zero_headroom() {
        // Usable device = 4096 MiB, peak = 4864 MiB: short by 768 MiB.
        let budget = MemoryBudget {
            device_free_bytes: 4096 * MIB,
            device_reserve_bytes: 0,
            ..sample_budget()
        };
        let result = plan_memory(&sample_estimate(), &budget, OffloadPolicy::Disabled).unwrap();

        assert!(!result.fits);
        assert_eq!(result.peak_device_bytes, 4864 * MIB);
        assert_eq!(result.usable_device_bytes, 4096 * MIB);
        assert_eq!(result.device_headroom_bytes, 0);
        // Host side still fits: 128 MiB staging against 19 GiB usable.
        assert_eq!(result.host_headroom_bytes, 19 * GIB - 128 * MIB);
        assert_eq!(result.headroom, 0);
        assert_eq!(result.warnings.len(), 1);
        assert!(result.warnings[0].contains("GPU 显存"));
        assert!(
            result.warnings[0].contains(&(768 * MIB).to_string()),
            "warning should report the byte deficit: {}",
            result.warnings[0]
        );
    }

    #[test]
    fn host_shortfall_returns_a_plan_with_warning() {
        let budget = MemoryBudget {
            host_available_bytes: 100 * MIB,
            host_reserve_bytes: 0,
            ..sample_budget()
        };
        // Disabled needs only 128 MiB of staging.
        let result = plan_memory(&sample_estimate(), &budget, OffloadPolicy::Disabled).unwrap();

        assert!(!result.fits);
        assert_eq!(result.required_host_bytes, 128 * MIB);
        assert_eq!(result.usable_host_bytes, 100 * MIB);
        assert_eq!(result.host_headroom_bytes, 0);
        // Device side still fits.
        assert_eq!(result.device_headroom_bytes, 1792 * MIB);
        assert_eq!(result.headroom, 0);
        assert_eq!(result.warnings.len(), 1);
        assert!(result.warnings[0].contains("主机内存"));
        assert!(
            result.warnings[0].contains(&(28 * MIB).to_string()),
            "warning should report the byte deficit: {}",
            result.warnings[0]
        );
    }

    #[test]
    fn offload_fits_device_but_can_fail_on_host() {
        // 1 GiB host is enough for Disabled staging but not for 4 GiB offloaded weights.
        let budget = MemoryBudget {
            host_available_bytes: GIB,
            host_reserve_bytes: 0,
            ..sample_budget()
        };

        let disabled = plan_memory(&sample_estimate(), &budget, OffloadPolicy::Disabled).unwrap();
        assert!(disabled.fits);

        let offloaded =
            plan_memory(&sample_estimate(), &budget, OffloadPolicy::ModelCpuOffload).unwrap();
        assert!(!offloaded.fits);
        assert_eq!(offloaded.required_host_bytes, 4224 * MIB);
        assert_eq!(offloaded.device_headroom_bytes, 2888 * MIB);
        assert_eq!(offloaded.warnings.len(), 1);
        assert!(offloaded.warnings[0].contains("主机内存"));
    }

    #[test]
    fn both_shortfalls_report_two_warnings_in_device_then_host_order() {
        let budget = MemoryBudget {
            host_total_bytes: GIB,
            host_available_bytes: 64 * MIB,
            device_total_bytes: GIB,
            device_free_bytes: GIB,
            host_reserve_bytes: 0,
            device_reserve_bytes: 0,
        };
        let result = plan_memory(&sample_estimate(), &budget, OffloadPolicy::Disabled).unwrap();

        assert!(!result.fits);
        assert_eq!(result.headroom, 0);
        assert_eq!(result.device_headroom_bytes, 0);
        assert_eq!(result.host_headroom_bytes, 0);
        assert_eq!(result.warnings.len(), 2);
        assert!(result.warnings[0].contains("GPU 显存"));
        assert!(result.warnings[1].contains("主机内存"));
    }

    // ------------------------------------------------- Boundaries and saturation

    #[test]
    fn exact_budget_boundary_fits_with_zero_headroom() {
        let estimate = sample_estimate();
        let budget = MemoryBudget {
            host_total_bytes: GIB,
            host_available_bytes: 128 * MIB,
            device_total_bytes: GIB,
            device_free_bytes: (4096 + 512 + 256) * MIB,
            host_reserve_bytes: 0,
            device_reserve_bytes: 0,
        };
        let result = plan_memory(&estimate, &budget, OffloadPolicy::Disabled).unwrap();

        assert!(result.fits);
        assert_eq!(result.peak_device_bytes, result.usable_device_bytes);
        assert_eq!(result.required_host_bytes, result.usable_host_bytes);
        assert_eq!(result.device_headroom_bytes, 0);
        assert_eq!(result.host_headroom_bytes, 0);
        assert_eq!(result.headroom, 0);
        assert!(result.warnings.is_empty());
    }

    #[test]
    fn one_byte_short_on_either_budget_does_not_fit() {
        let estimate = sample_estimate();

        let device_short = MemoryBudget {
            device_free_bytes: (4096 + 512 + 256) * MIB - 1,
            device_reserve_bytes: 0,
            host_available_bytes: 128 * MIB,
            host_reserve_bytes: 0,
            ..sample_budget()
        };
        let result = plan_memory(&estimate, &device_short, OffloadPolicy::Disabled).unwrap();
        assert!(!result.fits);
        assert_eq!(result.warnings.len(), 1);
        assert!(result.warnings[0].contains("GPU 显存"));

        let host_short = MemoryBudget {
            device_free_bytes: (4096 + 512 + 256) * MIB,
            device_reserve_bytes: 0,
            host_available_bytes: 128 * MIB - 1,
            host_reserve_bytes: 0,
            ..sample_budget()
        };
        let result = plan_memory(&estimate, &host_short, OffloadPolicy::Disabled).unwrap();
        assert!(!result.fits);
        assert_eq!(result.warnings.len(), 1);
        assert!(result.warnings[0].contains("主机内存"));
    }

    #[test]
    fn reserve_is_subtracted_and_saturates_at_zero() {
        // available == reserve => usable 0.
        let budget = MemoryBudget {
            host_total_bytes: GIB,
            host_available_bytes: 512 * MIB,
            device_total_bytes: GIB,
            device_free_bytes: 512 * MIB,
            host_reserve_bytes: 512 * MIB,
            device_reserve_bytes: 512 * MIB,
        };
        let result = plan_memory(&sample_estimate(), &budget, OffloadPolicy::Disabled).unwrap();
        assert_eq!(result.usable_device_bytes, 0);
        assert_eq!(result.usable_host_bytes, 0);
        assert!(!result.fits);
        assert_eq!(result.warnings.len(), 2);

        // reserve > available => usable saturates at 0 instead of wrapping.
        let budget = MemoryBudget {
            host_total_bytes: GIB,
            host_available_bytes: 64 * MIB,
            device_total_bytes: GIB,
            device_free_bytes: 64 * MIB,
            host_reserve_bytes: 500 * MIB,
            device_reserve_bytes: 500 * MIB,
        };
        let result = plan_memory(&sample_estimate(), &budget, OffloadPolicy::Disabled).unwrap();
        assert_eq!(result.usable_device_bytes, 0);
        assert_eq!(result.usable_host_bytes, 0);
        assert!(!result.fits);
        assert_eq!(result.device_headroom_bytes, 0);
        assert_eq!(result.host_headroom_bytes, 0);
    }

    #[test]
    fn reserve_of_zero_keeps_full_available_budget() {
        let budget = MemoryBudget {
            host_total_bytes: GIB,
            host_available_bytes: GIB,
            device_total_bytes: GIB,
            device_free_bytes: GIB,
            host_reserve_bytes: 0,
            device_reserve_bytes: 0,
        };
        let result = plan_memory(&sample_estimate(), &budget, OffloadPolicy::Disabled).unwrap();
        assert_eq!(result.usable_device_bytes, GIB);
        assert_eq!(result.usable_host_bytes, GIB);
    }

    #[test]
    fn arithmetic_saturates_instead_of_overflowing() {
        let estimate = ModelMemoryEstimate {
            model_id: "max".to_owned(),
            weight_bytes: u64::MAX,
            components: vec![ComponentMemory {
                name: "all".to_owned(),
                weight_bytes: u64::MAX,
            }],
            largest_offload_unit_bytes: u64::MAX,
            activation_peak_bytes: 1,
            runtime_overhead_bytes: 1,
            host_staging_bytes: 1,
        };
        let budget = MemoryBudget {
            host_total_bytes: u64::MAX,
            host_available_bytes: u64::MAX,
            device_total_bytes: u64::MAX,
            device_free_bytes: u64::MAX,
            host_reserve_bytes: 0,
            device_reserve_bytes: 0,
        };

        // weight + activation + overhead saturates to u64::MAX, which still fits.
        let disabled = plan_memory(&estimate, &budget, OffloadPolicy::Disabled).unwrap();
        assert_eq!(disabled.peak_device_bytes, u64::MAX);
        assert_eq!(disabled.required_host_bytes, 1);
        assert!(disabled.fits);

        let model = plan_memory(&estimate, &budget, OffloadPolicy::ModelCpuOffload).unwrap();
        assert_eq!(model.peak_device_bytes, u64::MAX);
        // u64::MAX (weights) + 1 (staging) saturates.
        assert_eq!(model.required_host_bytes, u64::MAX);
        assert!(model.fits);

        let sequential =
            plan_memory(&estimate, &budget, OffloadPolicy::SequentialCpuOffload).unwrap();
        assert_eq!(sequential.peak_device_bytes, u64::MAX);
        assert_eq!(sequential.required_host_bytes, u64::MAX);
        assert!(sequential.fits);

        let grouped = plan_memory(
            &estimate,
            &budget,
            OffloadPolicy::GroupOffload {
                max_resident_weight_bytes: u64::MAX,
            },
        )
        .unwrap();
        assert_eq!(grouped.peak_device_weight_bytes, u64::MAX);
        assert_eq!(grouped.peak_device_bytes, u64::MAX);
        assert!(grouped.fits);
    }

    // ------------------------------------------------------ Invalid estimates

    #[test]
    fn zero_component_weights_are_rejected() {
        let mut estimate = sample_estimate();
        estimate.components.clear();
        estimate.weight_bytes = 0;
        assert_eq!(
            plan_memory(&estimate, &sample_budget(), OffloadPolicy::Disabled).unwrap_err(),
            MemoryPlanError::ZeroComponentWeights
        );

        // Components exist but all are zero.
        let mut estimate = sample_estimate();
        estimate.weight_bytes = 0;
        estimate.components = vec![component("a", 0), component("b", 0)];
        assert_eq!(
            plan_memory(&estimate, &sample_budget(), OffloadPolicy::Disabled).unwrap_err(),
            MemoryPlanError::ZeroComponentWeights
        );

        // No components but a non-zero declared weight: still a zero component sum.
        let mut estimate = sample_estimate();
        estimate.components.clear();
        assert_eq!(
            plan_memory(&estimate, &sample_budget(), OffloadPolicy::Disabled).unwrap_err(),
            MemoryPlanError::ZeroComponentWeights
        );
    }

    #[test]
    fn weight_sum_must_match_the_declared_total() {
        let mut estimate = sample_estimate();
        estimate.weight_bytes = 4095 * MIB;
        let error = plan_memory(&estimate, &sample_budget(), OffloadPolicy::Disabled).unwrap_err();
        assert_eq!(
            error,
            MemoryPlanError::WeightSumMismatch {
                declared_weight_bytes: 4095 * MIB,
                component_weight_sum: 4096 * MIB,
            }
        );

        let mut estimate = sample_estimate();
        estimate.weight_bytes = 0;
        let error = plan_memory(&estimate, &sample_budget(), OffloadPolicy::Disabled).unwrap_err();
        assert_eq!(
            error,
            MemoryPlanError::WeightSumMismatch {
                declared_weight_bytes: 0,
                component_weight_sum: 4096 * MIB,
            }
        );

        // Every policy validates the estimate first.
        for policy in [
            OffloadPolicy::ModelCpuOffload,
            OffloadPolicy::SequentialCpuOffload,
            OffloadPolicy::GroupOffload {
                max_resident_weight_bytes: 1,
            },
        ] {
            assert!(matches!(
                plan_memory(&estimate, &sample_budget(), policy),
                Err(MemoryPlanError::WeightSumMismatch { .. })
            ));
        }
    }

    #[test]
    fn component_weight_overflow_is_reported_as_an_error() {
        let estimate = ModelMemoryEstimate {
            model_id: "overflow".to_owned(),
            weight_bytes: u64::MAX,
            components: vec![
                ComponentMemory {
                    name: "a".to_owned(),
                    weight_bytes: u64::MAX,
                },
                ComponentMemory {
                    name: "b".to_owned(),
                    weight_bytes: 1,
                },
            ],
            largest_offload_unit_bytes: 1,
            activation_peak_bytes: 0,
            runtime_overhead_bytes: 0,
            host_staging_bytes: 0,
        };
        let error = plan_memory(&estimate, &sample_budget(), OffloadPolicy::Disabled).unwrap_err();
        assert_eq!(error, MemoryPlanError::ComponentWeightOverflow);
    }

    #[test]
    fn invalid_policy_limits_are_only_rejected_for_their_own_policy() {
        let mut estimate = sample_estimate();
        estimate.largest_offload_unit_bytes = 0;
        // Disabled and ModelCpuOffload do not look at the sequential unit.
        assert!(plan_memory(&estimate, &sample_budget(), OffloadPolicy::Disabled).is_ok());
        assert!(plan_memory(&estimate, &sample_budget(), OffloadPolicy::ModelCpuOffload).is_ok());
        assert!(matches!(
            plan_memory(
                &estimate,
                &sample_budget(),
                OffloadPolicy::SequentialCpuOffload
            ),
            Err(MemoryPlanError::InvalidLargestOffloadUnit)
        ));
        assert!(matches!(
            plan_memory(
                &estimate,
                &sample_budget(),
                OffloadPolicy::GroupOffload {
                    max_resident_weight_bytes: 0
                }
            ),
            Err(MemoryPlanError::InvalidGroupResidentLimit)
        ));
    }

    #[test]
    fn errors_implement_display_and_std_error() {
        let errors = [
            MemoryPlanError::ZeroComponentWeights,
            MemoryPlanError::WeightSumMismatch {
                declared_weight_bytes: 1,
                component_weight_sum: 2,
            },
            MemoryPlanError::ComponentWeightOverflow,
            MemoryPlanError::InvalidLargestOffloadUnit,
            MemoryPlanError::InvalidGroupResidentLimit,
        ];
        for error in errors {
            let message = error.to_string();
            assert!(!message.is_empty());
            let as_std_error: &dyn std::error::Error = &error;
            assert_eq!(as_std_error.to_string(), message);
        }
    }

    #[test]
    fn planning_is_pure_and_deterministic() {
        let estimate = sample_estimate();
        let budget = sample_budget();
        let first = plan_memory(&estimate, &budget, OffloadPolicy::ModelCpuOffload).unwrap();
        let second = plan_memory(&estimate, &budget, OffloadPolicy::ModelCpuOffload).unwrap();
        assert_eq!(first, second);
        // The inputs are untouched.
        assert_eq!(estimate, sample_estimate());
        assert_eq!(budget, sample_budget());
    }

    #[test]
    fn device_variants_are_distinct() {
        assert_ne!(Device::Cpu, Device::Cuda(0));
        assert_ne!(Device::Cuda(0), Device::Cuda(1));
        assert_eq!(Device::Cuda(2), Device::Cuda(2));
    }
}
