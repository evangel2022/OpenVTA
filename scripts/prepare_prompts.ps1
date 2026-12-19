# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Lei Meng

param(
    [string]$ModelDir = $env:OPENVTA_MODEL_DIR,
    [string]$Python = $env:OPENVTA_PYTHON
)
$ErrorActionPreference = 'Stop'
$env:PYTHONDONTWRITEBYTECODE = '1'
$rc = Split-Path -Parent $PSScriptRoot
$parent = Split-Path -Parent $rc
if (-not $Python) {
    foreach ($c in @((Join-Path $parent '.venv\Scripts\python.exe'), (Join-Path $rc '.venv\Scripts\python.exe'), 'python')) {
        if ($c -eq 'python' -or (Test-Path -LiteralPath $c)) { $Python = $c; break }
    }
}
if (-not $ModelDir) {
    foreach ($c in @((Join-Path $rc 'p1\models\cogvideox-2b'), (Join-Path $parent 'p1\models\cogvideox-2b'))) {
        if (Test-Path -LiteralPath $c) { $ModelDir = $c; break }
    }
}
if (-not $ModelDir) { throw 'CogVideoX-2B not found. Set OPENVTA_MODEL_DIR or place it at <repo>\p1\models\cogvideox-2b.' }
$env:OPENVTA_MODEL_DIR = $ModelDir
& $Python (Join-Path $rc 'p4\scripts\encode_prompts.py')
exit $LASTEXITCODE
