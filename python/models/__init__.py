# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Lei Meng

"""OpenVTA P0 model contract, descriptor catalog and model specs."""

from .base import (
    OFFLOAD_DISABLED,
    OFFLOAD_GROUP,
    OFFLOAD_MODEL_CPU,
    OFFLOAD_POLICIES,
    OFFLOAD_SEQUENTIAL_CPU,
    ExecutionContext,
    GenerationOutput,
    GenerationRequest,
    ModelAdapter,
    ModelDescriptor,
    ModelError,
    ModelFamily,
    Precision,
)
from .catalog import (
    DEFAULT_MODEL_CONFIG_DIR,
    ModelCatalogError,
    ModelSpec,
    load_model_spec,
    load_model_specs,
)

__all__ = [
    "ModelFamily",
    "Precision",
    "ModelError",
    "ModelDescriptor",
    "GenerationRequest",
    "GenerationOutput",
    "ExecutionContext",
    "ModelAdapter",
    "OFFLOAD_DISABLED",
    "OFFLOAD_MODEL_CPU",
    "OFFLOAD_SEQUENTIAL_CPU",
    "OFFLOAD_GROUP",
    "OFFLOAD_POLICIES",
    "DEFAULT_MODEL_CONFIG_DIR",
    "ModelCatalogError",
    "ModelSpec",
    "load_model_spec",
    "load_model_specs",
]
