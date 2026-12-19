// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Lei Meng

// Smoke test for the exported OpenVTA P0 native C ABI.
//
// The executable links against the shared openvta_native library (not a copy
// of the implementation), so a successful run exercises the real DLL export
// table and calling convention. No test framework is required: P0 stays
// dependency free.

#include "openvta/native.h"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>

namespace {

constexpr std::size_t kSentinel = static_cast<std::size_t>(0x5A5A5A5A5A5A5A5Au);
constexpr std::size_t kMaxSize = (std::numeric_limits<std::size_t>::max)();
constexpr std::size_t kTopBit = static_cast<std::size_t>(1)
                              << (std::numeric_limits<std::size_t>::digits - 1);

int g_checks = 0;
int g_failures = 0;

void report_failure(const char *what, int line) {
    ++g_failures;
    std::fprintf(stderr, "[FAIL] line %d: %s\n", line, what);
}

void check_true(bool condition, const char *expression, int line) {
    ++g_checks;
    if (!condition) {
        char message[256];
        std::snprintf(message, sizeof(message), "expected true: %s", expression);
        report_failure(message, line);
    }
}

#define CHECK(expr) check_true((expr), #expr, __LINE__)

void check_align_ok(std::size_t value, std::size_t alignment, std::size_t expected, int line) {
    ++g_checks;
    std::size_t out = kSentinel;
    const int rc = openvta_native_align_up(value, alignment, &out);
    if (rc != OPENVTA_NATIVE_OK) {
        char message[256];
        std::snprintf(message, sizeof(message),
                      "align_up(%zu, %zu) returned %d, expected 0", value, alignment, rc);
        report_failure(message, line);
        return;
    }
    ++g_checks;
    if (out != expected) {
        char message[256];
        std::snprintf(message, sizeof(message),
                      "align_up(%zu, %zu) wrote %zu, expected %zu", value, alignment, out, expected);
        report_failure(message, line);
    }
}

void check_align_error(std::size_t value, std::size_t alignment, bool null_out, int line) {
    ++g_checks;
    std::size_t out = kSentinel;
    std::size_t *const out_ptr = null_out ? nullptr : &out;
    const bool invalid_alignment = alignment == 0 || (alignment & (alignment - 1)) != 0;
    const int expected_rc =
        (null_out || invalid_alignment) ? OPENVTA_NATIVE_ERROR_INVALID_ARGUMENT
                                        : OPENVTA_NATIVE_ERROR_OVERFLOW;
    const int rc = openvta_native_align_up(value, alignment, out_ptr);
    if (rc == OPENVTA_NATIVE_OK) {
        char message[256];
        std::snprintf(message, sizeof(message),
                      "align_up(%zu, %zu%s) unexpectedly succeeded", value, alignment,
                      null_out ? ", NULL" : "");
        report_failure(message, line);
        return;
    }
    ++g_checks;
    if (rc != expected_rc) {
        char message[256];
        std::snprintf(message, sizeof(message),
                      "align_up(%zu, %zu%s) returned error code %d, expected %d", value,
                      alignment, null_out ? ", NULL" : "", rc, expected_rc);
        report_failure(message, line);
    }
    if (!null_out) {
        ++g_checks;
        if (out != kSentinel) {
            char message[256];
            std::snprintf(message, sizeof(message),
                          "align_up(%zu, %zu) modified *out on failure (now %zu)", value, alignment,
                          out);
            report_failure(message, line);
        }
    }
}

void test_abi_version() {
    CHECK(OPENVTA_NATIVE_ABI_VERSION == 1u);
    CHECK(OPENVTA_NATIVE_EXPECTED_ABI_VERSION == 1);
    CHECK(openvta_native_abi_version() == 1u);
    CHECK(openvta_native_abi_version() == OPENVTA_NATIVE_ABI_VERSION);
    // Calling again must be stable (stateless, no hidden initialization).
    CHECK(openvta_native_abi_version() == openvta_native_abi_version());
}

void test_build_info() {
    const char *first = openvta_native_build_info();
    CHECK(first != nullptr);
    if (first == nullptr) {
        return;
    }
    CHECK(std::strlen(first) > 0u);
    CHECK(std::strlen(first) < 512u);
    CHECK(std::strstr(first, "openvta_native") != nullptr);
    CHECK(std::strstr(first, "C ABI 1") != nullptr);
    CHECK(std::strstr(first, "cuda_kernels=0") != nullptr);

    // The returned pointer must be static and immutable across calls.
    const char *second = openvta_native_build_info();
    CHECK(second == first);
    if (second != nullptr) {
        CHECK(std::strcmp(first, second) == 0);
    }
}

void test_align_up_common_cases() {
    check_align_ok(0, 1, 0, __LINE__);
    check_align_ok(0, 2, 0, __LINE__);
    check_align_ok(0, 16, 0, __LINE__);
    check_align_ok(0, 4096, 0, __LINE__);

    check_align_ok(1, 1, 1, __LINE__);
    check_align_ok(7, 1, 7, __LINE__);
    check_align_ok(1, 2, 2, __LINE__);
    check_align_ok(2, 2, 2, __LINE__);
    check_align_ok(3, 2, 4, __LINE__);
    check_align_ok(1, 8, 8, __LINE__);
    check_align_ok(123, 8, 128, __LINE__);

    // Already aligned values must be returned unchanged.
    check_align_ok(16, 16, 16, __LINE__);
    check_align_ok(256, 256, 256, __LINE__);
    check_align_ok(4096, 4096, 4096, __LINE__);

    // Values needing one or more units of rounding.
    check_align_ok(1, 16, 16, __LINE__);
    check_align_ok(2, 16, 16, __LINE__);
    check_align_ok(15, 16, 16, __LINE__);
    check_align_ok(17, 16, 32, __LINE__);
    check_align_ok(31, 32, 32, __LINE__);
    check_align_ok(33, 32, 64, __LINE__);
    check_align_ok(1000, 4096, 4096, __LINE__);
    check_align_ok(4097, 4096, 8192, __LINE__);
    check_align_ok(8191, 4096, 8192, __LINE__);
    check_align_ok(8193, 4096, 12288, __LINE__);

    // Large alignment values (still powers of two).
    constexpr std::size_t kOneGiB = static_cast<std::size_t>(1) << 30;
    check_align_ok(1, kOneGiB, kOneGiB, __LINE__);
    check_align_ok(kOneGiB, kOneGiB, kOneGiB, __LINE__);
    check_align_ok(kOneGiB + 1, kOneGiB, 2u * kOneGiB, __LINE__);
}

void test_align_up_boundaries() {
    // Largest value with alignment 1 is a no-op and must not overflow.
    check_align_ok(kMaxSize, 1, kMaxSize, __LINE__);

    // SIZE_MAX is 16 * n + 15, so SIZE_MAX - 15 is the largest aligned value.
    check_align_ok(kMaxSize - 15, 16, kMaxSize - 15, __LINE__);
    check_align_ok(kMaxSize - 16, 16, kMaxSize - 15, __LINE__);
    check_align_ok(kMaxSize - 30, 16, kMaxSize - 15, __LINE__);
    check_align_ok(kMaxSize - 31, 16, kMaxSize - 31, __LINE__);

    // Overflow cases: rounding up would exceed SIZE_MAX.
    check_align_error(kMaxSize, 2, false, __LINE__);
    check_align_error(kMaxSize, 4, false, __LINE__);
    check_align_error(kMaxSize, 16, false, __LINE__);
    // SIZE_MAX - 1 is even, hence already aligned for alignment 2.
    check_align_ok(kMaxSize - 1, 2, kMaxSize - 1, __LINE__);
    check_align_error(kMaxSize - 7, 16, false, __LINE__);
    check_align_error(kMaxSize - 14, 16, false, __LINE__);
    check_align_error(kMaxSize, kTopBit, false, __LINE__);
    // kTopBit is aligned with itself; kTopBit + 1 would need 2 * kTopBit.
    check_align_ok(kTopBit, kTopBit, kTopBit, __LINE__);
    check_align_error(kTopBit + 1, kTopBit, false, __LINE__);
}

void test_align_up_invalid_arguments() {
    // NULL output pointer is always rejected and must not be dereferenced.
    check_align_error(0, 16, true, __LINE__);
    check_align_error(17, 16, true, __LINE__);
    check_align_error(kMaxSize, 16, true, __LINE__);
    check_align_error(0, 1, true, __LINE__);

    // Zero alignment.
    check_align_error(0, 0, false, __LINE__);
    check_align_error(1, 0, false, __LINE__);
    check_align_error(kMaxSize, 0, false, __LINE__);

    // Non-powers of two (odd, even non-power, SIZE_MAX).
    check_align_error(1, 3, false, __LINE__);
    check_align_error(8, 3, false, __LINE__);
    check_align_error(8, 5, false, __LINE__);
    check_align_error(8, 6, false, __LINE__);
    check_align_error(8, 7, false, __LINE__);
    check_align_error(8, 12, false, __LINE__);
    check_align_error(8, 48, false, __LINE__);
    check_align_error(0, kMaxSize, false, __LINE__);
    check_align_error(kMaxSize, kMaxSize, false, __LINE__);

    // Invalid arguments take precedence over overflow, but all that matters to
    // callers is a non-zero return code and an untouched *out.
    check_align_error(kMaxSize, 3, false, __LINE__);
}

}  // namespace

int main() {
    test_abi_version();
    test_build_info();
    test_align_up_common_cases();
    test_align_up_boundaries();
    test_align_up_invalid_arguments();

    if (g_failures == 0) {
        std::printf("PASS: openvta_native_smoke_test (%d checks)\n", g_checks);
        return 0;
    }
    std::fprintf(stderr, "FAILED: openvta_native_smoke_test (%d/%d checks failed)\n", g_failures,
                 g_checks);
    return 1;
}
