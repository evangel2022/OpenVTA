// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Lei Meng

/*
 * OpenVTA native C ABI -- P0 minimal surface.
 *
 * Scope of P0
 * -----------
 * This library exposes only:
 *   - the ABI version of this header,
 *   - a checked round-up alignment helper intended for future pinned/transfer
 *     buffer work,
 *   - a static build information string.
 *
 * P0 contains NO CUDA kernels, NO CUDA runtime/driver calls, NO memory
 * allocation, NO streams and NO data transfer. The library is a plain C++20
 * shared library with no third-party or CUDA dependency.
 *
 * ABI rules
 * ---------
 * All functions use the C calling convention (extern "C") and are exported
 * from the shared library. They are stateless and do not allocate; they may be
 * called concurrently from multiple threads. The ABI is versioned as a whole:
 * openvta_native_abi_version() returns OPENVTA_NATIVE_ABI_VERSION, and callers
 * must refuse to use a library whose returned version differs from the header
 * they compiled against. Any future incompatible change increments the ABI
 * version. P0 adds only the three functions declared below.
 *
 * Alignment contract
 * ------------------
 * openvta_native_align_up(value, alignment, out):
 *   - Computes the smallest multiple of `alignment` that is >= `value` and
 *     stores it through `out`.
 *   - `alignment` must be a non-zero power of two (1, 2, 4, 8, 16, ...);
 *     alignment 1 is valid and returns `value` unchanged.
 *   - `out` must be a valid, writable pointer to size_t.
 *   - Returns OPENVTA_NATIVE_OK (0) on success.
 *   - Returns OPENVTA_NATIVE_ERROR_INVALID_ARGUMENT (1) when `out` is NULL, or
 *     `alignment` is zero, or `alignment` is not a power of two.
 *   - Returns OPENVTA_NATIVE_ERROR_OVERFLOW (2) when the rounded-up result
 *     would exceed SIZE_MAX.
 *   - On any error, *out is left unmodified.
 *   - The function has no undefined behavior for any input bit pattern; in
 *     particular it never computes value + alignment - 1 without first
 *     checking for overflow, and never invokes the signed `%` operator.
 *
 * Build info contract
 * -------------------
 * openvta_native_build_info() returns a non-NULL pointer to a statically
 * allocated, NUL-terminated, immutable ASCII string describing the build.
 * The pointer stays valid for the lifetime of the loaded library and the same
 * content is returned on every call; callers must not free or modify it.
 *
 * Compatibility
 * -------------
 * This header is valid C (C11 or newer) and C++20. On Windows, define
 * OPENVTA_NATIVE_BUILD_SHARED when building the DLL; consumers normally do not
 * need any macro (the import library resolves the exported symbols).
 */
#ifndef OPENVTA_NATIVE_H
#define OPENVTA_NATIVE_H

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32)
#  if defined(OPENVTA_NATIVE_BUILD_SHARED)
#    define OPENVTA_NATIVE_API __declspec(dllexport)
#  elif defined(OPENVTA_NATIVE_USE_SHARED)
#    define OPENVTA_NATIVE_API __declspec(dllimport)
#  else
#    define OPENVTA_NATIVE_API
#  endif
#elif defined(__GNUC__) || defined(__clang__)
#  define OPENVTA_NATIVE_API __attribute__((visibility("default")))
#else
#  define OPENVTA_NATIVE_API
#endif

/* ABI version implemented by this header and expected from the library. */
#define OPENVTA_NATIVE_ABI_VERSION 1u

/* Return codes for openvta_native_align_up(). */
#define OPENVTA_NATIVE_OK 0
#define OPENVTA_NATIVE_ERROR_INVALID_ARGUMENT 1
#define OPENVTA_NATIVE_ERROR_OVERFLOW 2

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Returns the ABI version of the loaded library. P0 always returns 1, equal to
 * OPENVTA_NATIVE_ABI_VERSION. Never fails.
 */
OPENVTA_NATIVE_API uint32_t openvta_native_abi_version(void);

/*
 * Rounds `value` up to the next multiple of `alignment`.
 *
 * Parameters:
 *   value      -- arbitrary size_t value; 0 is allowed.
 *   alignment  -- non-zero power of two; values 0, 3, 6, ... are rejected.
 *   out        -- non-NULL writable destination; untouched on failure.
 *
 * Returns OPENVTA_NATIVE_OK (0) on success, otherwise one of the non-zero
 * OPENVTA_NATIVE_ERROR_* codes documented above. Never overflows, never
 * dereferences an invalid pointer, and never reads or writes outside `out`.
 */
OPENVTA_NATIVE_API int openvta_native_align_up(size_t value, size_t alignment, size_t *out);

/*
 * Returns a non-NULL, statically allocated, NUL-terminated build information
 * string (UTF-8/ASCII). The string is immutable and lives for the lifetime of
 * the loaded library. P0 build info includes the ABI version, the enabled
 * features and "cuda_kernels=0".
 */
OPENVTA_NATIVE_API const char *openvta_native_build_info(void);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* OPENVTA_NATIVE_H */
