# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Lei Meng

param(
    [string]$ModelDir = $env:OPENVTA_MODEL_DIR,
    [string]$PromptEmbeds = $env:OPENVTA_PROMPT_EMBEDS,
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
if (-not $PromptEmbeds) {
    foreach ($c in @((Join-Path $rc 'p2\evidence\g2\prompt_embeds_negpos_fp16_v2.pt'), (Join-Path $rc 'p4\evidence\prompts\p0\embeds.pt'), (Join-Path $parent 'p2\evidence\g2\prompt_embeds_negpos_fp16_v2.pt'), (Join-Path $parent 'p4\evidence\prompts\p0\embeds.pt'))) {
        if (Test-Path -LiteralPath $c) { $PromptEmbeds = $c; break }
    }
}
$pyArgs = @((Join-Path $PSScriptRoot 'check_environment.py'))
if ($ModelDir) { $pyArgs += @('--model-dir', $ModelDir) }
if ($PromptEmbeds) { $pyArgs += @('--prompt-embeds', $PromptEmbeds) }
& $Python @pyArgs
$code = $LASTEXITCODE
if (-not $PromptEmbeds) { Write-Host '[OpenVTA] Prompt embeddings are optional at this stage; run_demo.ps1 prepares them automatically (T5-XXL CPU, ~70 s), or run scripts\prepare_prompts.ps1.' -ForegroundColor Yellow }
exit $code
