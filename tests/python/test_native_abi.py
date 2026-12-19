# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Lei Meng

"""ctypes bridge tests for the real C++ native DLL (native/include/openvta/native.h).

The tests load ``build/native/bin/openvta_native.dll`` (or ``OPENVTA_NATIVE_DLL``
or a DLL found under ``build/native``) through ctypes and call the exported C
ABI. A missing DLL is a hard failure with build instructions, never a skip.
"""

from __future__ import annotations

import ctypes
import random
import sys
from pathlib import Path

import pytest

_BITS = ctypes.sizeof(ctypes.c_size_t) * 8
_SIZE_MAX = (1 << _BITS) - 1
_TOP_BIT = 1 << (_BITS - 1)
_SENTINEL = 0x5A5A5A5A5A5A5A5A & _SIZE_MAX

_OK = 0
_ERR_INVALID_ARGUMENT = 1
_ERR_OVERFLOW = 2


def _align_up(lib: ctypes.CDLL, value: int, alignment: int) -> tuple[int, int]:
    out = ctypes.c_size_t(_SENTINEL)
    rc = lib.openvta_native_align_up(value, alignment, ctypes.byref(out))
    return int(rc), int(out.value)


def _align_up_null_out(lib: ctypes.CDLL, value: int, alignment: int) -> int:
    return int(lib.openvta_native_align_up(value, alignment, None))


# --------------------------------------------------------------------- artifacts


def test_dll_artifact_exists_and_is_loadable(native_dll_path: Path, native_lib: ctypes.CDLL) -> None:
    assert native_dll_path.is_file()
    assert native_dll_path.stat().st_size > 0
    assert native_lib is not None


def test_default_stable_build_layout(repo_root: Path, native_dll_path: Path) -> None:
    """The documented stable output paths must exist, not only an env override."""

    if sys.platform == "win32":
        dll_name, lib_name, exe_name = (
            "openvta_native.dll",
            "openvta_native.lib",
            "openvta_native_smoke_test.exe",
        )
    else:
        dll_name, lib_name, exe_name = (
            "libopenvta_native.so",
            "libopenvta_native.a",
            "openvta_native_smoke_test",
        )
    build_root = repo_root / "build" / "native"
    assert (build_root / "bin" / dll_name).is_file(), (
        f"expected stable DLL at {build_root / 'bin' / dll_name}; "
        "configure CMake with -B build/native and build Release"
    )
    assert (build_root / "lib" / lib_name).is_file(), (
        f"expected import library at {build_root / 'lib' / lib_name}"
    )
    assert (build_root / "bin" / exe_name).is_file(), (
        f"expected native smoke test executable at {build_root / 'bin' / exe_name}"
    )
    # And the fixture must have resolved to that same real artifact.
    assert native_dll_path.resolve() == (build_root / "bin" / dll_name).resolve()


# --------------------------------------------------------------------------- ABI


def test_abi_version_is_one(native_lib: ctypes.CDLL) -> None:
    version = native_lib.openvta_native_abi_version()
    assert isinstance(version, int)
    assert version == 1
    assert int(version) == 1
    # Stable across calls.
    assert native_lib.openvta_native_abi_version() == version


def test_build_info_is_non_empty_static_ascii(native_lib: ctypes.CDLL) -> None:
    raw = native_lib.openvta_native_build_info()
    assert isinstance(raw, bytes)
    assert raw, "openvta_native_build_info() must not return NULL/empty"
    assert b"\x00" not in raw
    info = raw.decode("ascii")
    assert info.strip()
    assert "openvta_native" in info
    assert "C ABI 1" in info
    # P0 explicitly has no CUDA kernels; the build string states this.
    assert "cuda_kernels=0" in info
    assert "features=abi_version,align_up" in info
    # Stable content across calls.
    assert native_lib.openvta_native_build_info() == raw


# ---------------------------------------------------------------------- align_up


@pytest.mark.parametrize(
    ("value", "alignment", "expected"),
    [
        (0, 1, 0),
        (0, 2, 0),
        (0, 16, 0),
        (0, 4096, 0),
        (1, 1, 1),
        (7, 1, 7),
        (1, 2, 2),
        (2, 2, 2),
        (3, 2, 4),
        (1, 8, 8),
        (123, 8, 128),
        (1, 16, 16),
        (2, 16, 16),
        (15, 16, 16),
        (16, 16, 16),
        (17, 16, 32),
        (31, 32, 32),
        (32, 32, 32),
        (33, 32, 64),
        (256, 256, 256),
        (257, 256, 512),
        (1000, 4096, 4096),
        (4096, 4096, 4096),
        (4097, 4096, 8192),
        (8191, 4096, 8192),
        (8193, 4096, 12288),
        (1, 1 << 30, 1 << 30),
        (1 << 30, 1 << 30, 1 << 30),
        ((1 << 30) + 1, 1 << 30, 1 << 31),
        (3, 1 << 30, 1 << 30),
        (_SIZE_MAX, 1, _SIZE_MAX),
        (_SIZE_MAX - 1, 2, _SIZE_MAX - 1),
        (_SIZE_MAX - 15, 16, _SIZE_MAX - 15),
        (_SIZE_MAX - 16, 16, _SIZE_MAX - 15),
        (_SIZE_MAX - 30, 16, _SIZE_MAX - 15),
        (_SIZE_MAX - 31, 16, _SIZE_MAX - 31),
        (_TOP_BIT, _TOP_BIT, _TOP_BIT),
        (_TOP_BIT, 2, _TOP_BIT),
    ],
)
def test_align_up_valid_cases(
    native_lib: ctypes.CDLL, value: int, alignment: int, expected: int
) -> None:
    rc, out = _align_up(native_lib, value, alignment)
    assert rc == _OK, f"align_up({value}, {alignment}) returned {rc}"
    assert out == expected


@pytest.mark.parametrize(
    "alignment",
    [0, 3, 5, 6, 7, 9, 10, 12, 15, 17, 24, 31, 33, 48, 100, 1000, _SIZE_MAX, _SIZE_MAX - 1],
)
@pytest.mark.parametrize("value", [0, 1, 17, 4097])
def test_align_up_rejects_non_power_of_two_alignment(
    native_lib: ctypes.CDLL, value: int, alignment: int
) -> None:
    rc, out = _align_up(native_lib, value, alignment)
    assert rc == _ERR_INVALID_ARGUMENT, (
        f"align_up({value}, {alignment}) should reject non-power-of-two alignment"
    )
    assert out == _SENTINEL, "*out must be left unmodified on invalid arguments"


def test_align_up_rejects_overflow_without_touching_out(native_lib: ctypes.CDLL) -> None:
    overflow_cases = [
        (_SIZE_MAX, 2),
        (_SIZE_MAX, 4),
        (_SIZE_MAX, 16),
        (_SIZE_MAX, 4096),
        (_SIZE_MAX - 7, 16),
        (_SIZE_MAX - 14, 16),
        (_TOP_BIT + 1, _TOP_BIT),
        (_SIZE_MAX, _TOP_BIT),
    ]
    for value, alignment in overflow_cases:
        rc, out = _align_up(native_lib, value, alignment)
        assert rc == _ERR_OVERFLOW, f"align_up({value}, {alignment}) should report overflow"
        assert out == _SENTINEL, "*out must be left unmodified on overflow"


@pytest.mark.parametrize(
    ("value", "alignment"),
    [(0, 16), (1, 16), (17, 16), (_SIZE_MAX, 16), (0, 1), (_SIZE_MAX, 1)],
)
def test_align_up_rejects_null_out_pointer(
    native_lib: ctypes.CDLL, value: int, alignment: int
) -> None:
    rc = _align_up_null_out(native_lib, value, alignment)
    assert rc == _ERR_INVALID_ARGUMENT


def test_align_up_error_codes_are_documented_values(native_lib: ctypes.CDLL) -> None:
    # The header documents 0 = OK, 1 = invalid argument, 2 = overflow.
    out = ctypes.c_size_t(_SENTINEL)
    assert native_lib.openvta_native_align_up(5, 8, ctypes.byref(out)) == 0
    assert out.value == 8
    assert native_lib.openvta_native_align_up(5, 0, ctypes.byref(out)) == 1
    assert native_lib.openvta_native_align_up(5, 3, ctypes.byref(out)) == 1
    assert native_lib.openvta_native_align_up(5, 8, None) == 1
    assert out.value == 8  # untouched by the failed calls above
    assert native_lib.openvta_native_align_up(_SIZE_MAX, 2, ctypes.byref(out)) == 2
    assert out.value == 8


def test_align_up_accepts_a_real_ctypes_pointer(native_lib: ctypes.CDLL) -> None:
    out = ctypes.c_size_t(_SENTINEL)
    pointer = ctypes.pointer(out)
    rc = native_lib.openvta_native_align_up(4097, 4096, pointer)
    assert rc == 0
    assert out.value == 8192
    assert pointer.contents.value == 8192


def test_align_up_matches_python_model_for_many_values(native_lib: ctypes.CDLL) -> None:
    rng = random.Random(20261218)
    alignments = [1, 2, 4, 8, 16, 32, 64, 128, 256, 4096, 65536]
    edge_values = [
        0,
        1,
        _SIZE_MAX,
        _SIZE_MAX - 1,
        _SIZE_MAX - 15,
        _SIZE_MAX - 16,
        _TOP_BIT - 1,
        _TOP_BIT,
        _TOP_BIT + 1,
    ]
    values: list[int] = []
    for _ in range(300):
        values.append(rng.getrandbits(_BITS))
    values.extend(edge_values)

    checked = 0
    for value in values:
        for alignment in alignments:
            expected = ((value + alignment - 1) // alignment) * alignment
            rc, out = _align_up(native_lib, value, alignment)
            if expected > _SIZE_MAX:
                assert rc == _ERR_OVERFLOW, f"align_up({value}, {alignment}) should overflow"
                assert out == _SENTINEL
            else:
                assert rc == _OK, f"align_up({value}, {alignment}) returned {rc}"
                assert out == expected, f"align_up({value}, {alignment}) != {expected}"
            checked += 1
    assert checked == len(values) * len(alignments)
    assert checked > 2500
