# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Lei Meng

"""OpenVTA Python layer (P0).

The Python packages live directly in the source tree under ``python/`` and are
imported through ``PYTHONPATH=python`` (or pytest's ``pythonpath`` setting).
P0 does not install the project into any environment.

Subpackages:

* ``backends``    -- read-only environment probes (PyTorch/CUDA).
* ``models``      -- model adapter contract, descriptors and config catalog.
* ``benchmarks``  -- benchmark record schema and validation.

This package intentionally imports no subpackage eagerly so that importing
``python`` never imports torch or touches the filesystem.
"""

__all__ = ["backends", "models", "benchmarks"]
