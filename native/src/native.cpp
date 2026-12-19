// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Lei Meng

// OpenVTA native C ABI -- P0 implementation.
//
// P0 deliberately contains only the ABI/version query, the checked align_up
// helper and a static build-info string. There are no CUDA kernels, no memory
// allocation and no third-party dependencies here.

#include "openvta/native.h"

#include <cstddef>
#include <cstdint>
#include <limits>

namespace {

constexpr std::uint32_t kOpenVtaNativeAbiVersion = 1u;

#define OPENVTA_NATIVE_STRINGIFY_IMPL(x) #x
#define OPENVTA_NATIVE_STRINGIFY(x) OPENVTA_NATIVE_STRINGIFY_IMPL(x)

#if defined(_MSC_VER)
#  define OPENVTA_NATIVE_COMPILER "MSVC " OPENVTA_NATIVE_STRINGIFY(_MSC_VER)
#elif defined(__clang__)
#  define OPENVTA_NATIVE_COMPILER \
       "Clang " OPENVTA_NATIVE_STRINGIFY(__clang_major__) "." OPENVTA_NATIVE_STRINGIFY(__clang_minor__)
#elif defined(__GNUC__)
#  define OPENVTA_NATIVE_COMPILER \
       "GCC " OPENVTA_NATIVE_STRINGIFY(__GNUC__) "." OPENVTA_NATIVE_STRINGIFY(__GNUC_MINOR__)
#else
#  define OPENVTA_NATIVE_COMPILER "unknown"
#endif

// Static, immutable, ASCII build description. P0 scope is stated explicitly
// so callers and the build log cannot mistake this library for a CUDA layer.
constexpr char kOpenVtaNativeBuildInfo[] =
    "openvta_native P0.1.0 | C ABI 1 | features=abi_version,align_up | cuda_kernels=0 | compiler="
    OPENVTA_NATIVE_COMPILER;

#undef OPENVTA_NATIVE_COMPILER
#undef OPENVTA_NATIVE_STRINGIFY
#undef OPENVTA_NATIVE_STRINGIFY_IMPL

}  // namespace

extern "C" {

uint32_t openvta_native_abi_version(void) {
    return kOpenVtaNativeAbiVersion;
}

int openvta_native_align_up(size_t value, size_t alignment, size_t *out) {
    // Validate arguments before touching *out. NULL out is an error even if
    // the other arguments would otherwise be valid.
    if (out == nullptr) {
        return OPENVTA_NATIVE_ERROR_INVALID_ARGUMENT;
    }
    if (alignment == 0u || (alignment & (alignment - 1u)) != 0u) {
        return OPENVTA_NATIVE_ERROR_INVALID_ARGUMENT;
    }

    const size_t mask = alignment - 1u;
    const size_t max_size = (std::numeric_limits<size_t>::max)();
    // Rounding up adds `mask`; guard that addition against overflow first.
    // Since alignment is a power of two, mask < alignment <= max_size, so
    // max_size - mask cannot underflow.
    if (value > max_size - mask) {
        return OPENVTA_NATIVE_ERROR_OVERFLOW;
    }
    *out = (value + mask) & ~mask;
    return OPENVTA_NATIVE_OK;
}

const char *openvta_native_build_info(void) {
    return kOpenVtaNativeBuildInfo;
}

}  // extern "C"
