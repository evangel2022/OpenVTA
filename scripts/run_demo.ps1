# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Lei Meng

param(
    [string]$OutRoot = '',
    [int]$Steps = 2,
    [int]$Runs = 1,
    [string]$Python = $env:OPENVTA_PYTHON,
    [string]$ModelDir = $env:OPENVTA_MODEL_DIR,
    [string]$PromptEmbeds = $env:OPENVTA_PROMPT_EMBEDS
)
$ErrorActionPreference = 'Stop'
$env:PYTHONDONTWRITEBYTECODE = '1'
$rc = Split-Path -Parent $PSScriptRoot          # repository root
$parent = Split-Path -Parent $rc                # parent dir when staged inside the research repo
if (-not $OutRoot) { $OutRoot = Join-Path $rc ('p4\outputs\demo-' + (Get-Date -Format 'yyyyMMdd-HHmmss')) }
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
if (-not $ModelDir) { throw 'CogVideoX-2B not found. Set OPENVTA_MODEL_DIR or place it at <repo>\p1\models\cogvideox-2b (see docs/INSTALLATION.md).' }
if (-not (Test-Path -LiteralPath (Join-Path $ModelDir 'transformer\diffusion_pytorch_model.safetensors'))) { throw "Model directory looks incomplete: $ModelDir (see docs/INSTALLATION.md)" }
$env:OPENVTA_MODEL_DIR = $ModelDir
if (-not $PromptEmbeds) {
    foreach ($c in @((Join-Path $rc 'p2\evidence\g2\prompt_embeds_negpos_fp16_v2.pt'), (Join-Path $rc 'p4\evidence\prompts\p0\embeds.pt'), (Join-Path $parent 'p2\evidence\g2\prompt_embeds_negpos_fp16_v2.pt'), (Join-Path $parent 'p4\evidence\prompts\p0\embeds.pt'))) {
        if (Test-Path -LiteralPath $c) { $PromptEmbeds = $c; break }
    }
}
if (-not $PromptEmbeds) {
    Write-Host '[OpenVTA] Prompt embeddings not found; preparing them once on CPU with T5-XXL (about 70 s, ~10 GB RAM)...' -ForegroundColor Yellow
    & $Python (Join-Path $rc 'p4\scripts\encode_prompts.py')
    if ($LASTEXITCODE -ne 0) { throw 'Prompt preparation failed. See docs/INSTALLATION.md > Prompt preparation.' }
    $PromptEmbeds = Join-Path $rc 'p4\evidence\prompts\p0\embeds.pt'
}
$promptFile = Join-Path $rc 'p1\configs\panda-prompt.txt'
if (-not (Test-Path -LiteralPath $promptFile)) { $promptFile = Join-Path $parent 'p1\configs\panda-prompt.txt' }
if (-not (Test-Path -LiteralPath $promptFile)) { throw 'panda-prompt.txt not found (expected p1/configs/panda-prompt.txt).' }
Write-Host "[OpenVTA] steps=$Steps runs=$Runs out=$OutRoot" -ForegroundColor Cyan
& $Python (Join-Path $rc 'p4\experiments\run_p4.py') --out-root $OutRoot --steps $Steps --runs $Runs --frames 49 --window 2 --model-dir $ModelDir --prompt-file $promptFile --prompt-embeds $PromptEmbeds --allow-custom-prompt
exit $LASTEXITCODE
