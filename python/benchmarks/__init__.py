# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Lei Meng

"""OpenVTA P0 benchmark record schema (structure and validation only)."""

from .schema import (
    BENCHMARK_FIELDS,
    BENCHMARK_SCHEMA_VERSION,
    BenchmarkKind,
    BenchmarkRecord,
    BenchmarkStatus,
    BenchmarkValidationError,
)

__all__ = [
    "BENCHMARK_SCHEMA_VERSION",
    "BENCHMARK_FIELDS",
    "BenchmarkKind",
    "BenchmarkStatus",
    "BenchmarkValidationError",
    "BenchmarkRecord",
]
