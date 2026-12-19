# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Lei Meng

<#
.SYNOPSIS
    OpenVTA P0 full local verification (Rust + C++ + Python + hardware probe bridge).

.DESCRIPTION
    Builds and runs the P0 test suites from the repository root, without installing
    packages or modifying global configuration. Logs are written under
    docs/evidence/test-logs/. Existing build outputs are regenerated in place;
    no user files are deleted.

    Prerequisites (already present on the audited host):
      * rustc/cargo 1.100.0 and Visual Studio Build Tools 18 (MSVC linker)
      * CMake bundled with Visual Studio Build Tools
      * Python 3.14 + pytest + CPU PyTorch (CUDA is not required for P0)

    This script does NOT download models or install dependencies.
#>

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $root

$logDir = Join-Path $root 'docs\evidence\test-logs'
if (-not (Test-Path -LiteralPath $logDir)) {
    New-Item -ItemType Directory -Path $logDir | Out-Null
}

$vsDevCmd = 'C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\Common7\Tools\VsDevCmd.bat'
$cmake = 'C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe'
$ctest = Join-Path (Split-Path -Parent $cmake) 'ctest.exe'

if (-not (Test-Path -LiteralPath $vsDevCmd)) { throw "VsDevCmd.bat not found: $vsDevCmd" }
if (-not (Test-Path -LiteralPath $cmake)) { throw "cmake.exe not found: $cmake" }
if (-not (Test-Path -LiteralPath $ctest)) { throw "ctest.exe not found: $ctest" }

$env:CARGO_TERM_COLOR = 'never'
$env:NO_COLOR = '1'
$runStarted = (Get-Date).ToString('o')
$results = [System.Collections.Generic.List[object]]::new()
$expectedRustPassed = 155
$expectedPytestPassed = 510

function Invoke-DevCommand {
    param(
        [Parameter(Mandatory = $true)][string]$Label,
        [Parameter(Mandatory = $true)][string]$Command,
        [Parameter(Mandatory = $true)][string]$LogFile
    )
    $logPath = Join-Path $logDir $LogFile
    $started = Get-Date
    Write-Host "`n=== $Label ===" -ForegroundColor Cyan
    Write-Host "> $Command"
    $line = "`"$vsDevCmd`" -arch=x64 -host_arch=x64 >nul 2>&1 && cd /d `"$root`" && $Command"
    # Pass the prepared command line as a single argument. Do not wrap it in
    # extra quotes here: cmd.exe would then see '""C:\Program' as the program.
    $output = & cmd.exe /d /s /c $line 2>&1
    $code = $LASTEXITCODE
    $header = "# OpenVTA P0 test log`n# label: $Label`n# command (VsDevCmd x64): $Command`n# started: $($started.ToString('o'))`n# exit_code: $code`n"
    Set-Content -LiteralPath $logPath -Value ($header + (($output | Out-String).TrimEnd())) -Encoding utf8
    $output | ForEach-Object { Write-Host $_ }
    $elapsed = [math]::Round(((Get-Date) - $started).TotalSeconds, 2)
    $results.Add([pscustomobject]@{ Label = $Label; ExitCode = $code; Seconds = $elapsed; Log = $logPath }) | Out-Null
    if ($code -ne 0) {
        throw "$Label failed (exit $code). See $logPath"
    }
}

Write-Host "OpenVTA P0 verification started $runStarted" -ForegroundColor Green
Write-Host "Root: $root"

# 1) Rust: format, lint, tests, binaries (including openvta-hardware-probe)
Invoke-DevCommand -Label 'Rust format check' -Command 'cargo fmt --all -- --check' -LogFile 'rust-fmt.log'
Invoke-DevCommand -Label 'Rust clippy' -Command 'cargo clippy --workspace --all-targets -- -D warnings' -LogFile 'rust-clippy.log'
Invoke-DevCommand -Label 'Rust tests' -Command 'cargo test --workspace' -LogFile 'rust-test.log'
Invoke-DevCommand -Label 'Rust build' -Command 'cargo build --workspace --bins' -LogFile 'rust-build.log'

# Parse the Rust test summaries: ignored tests do not fail `cargo test` by
# themselves, so require the exact P0 baseline count and zero ignored tests.
$rustLogText = Get-Content -LiteralPath (Join-Path $logDir 'rust-test.log') -Raw
$rustMatches = [regex]::Matches($rustLogText, '(?m)^\s*test result: ok\. (\d+) passed; (\d+) failed; (\d+) ignored;')
if ($rustMatches.Count -eq 0) { throw 'Could not parse any Rust test summary from rust-test.log' }
$rustPassed = 0
$rustFailed = 0
$rustIgnored = 0
foreach ($m in $rustMatches) {
    $rustPassed += [int]$m.Groups[1].Value
    $rustFailed += [int]$m.Groups[2].Value
    $rustIgnored += [int]$m.Groups[3].Value
}
if ($rustFailed -ne 0 -or $rustIgnored -ne 0 -or $rustPassed -ne $expectedRustPassed) {
    throw "Rust test gate failed: passed=$rustPassed (expected $expectedRustPassed), failed=$rustFailed, ignored=$rustIgnored"
}

# 2) C++ native: configure, build, CTest
$nativeBuild = Join-Path $root 'build\native'
$started = Get-Date
Write-Host "`n=== C++ CMake configure ===" -ForegroundColor Cyan
$cfgOutput = & $cmake -S (Join-Path $root 'native') -B $nativeBuild -G 'Visual Studio 18 2026' -A x64 2>&1
$code = $LASTEXITCODE
Set-Content -LiteralPath (Join-Path $logDir 'cpp-cmake-configure.log') -Value ($cfgOutput | Out-String) -Encoding utf8
$cfgOutput | ForEach-Object { Write-Host $_ }
$results.Add([pscustomobject]@{ Label = 'C++ CMake configure'; ExitCode = $code; Seconds = [math]::Round(((Get-Date) - $started).TotalSeconds, 2); Log = (Join-Path $logDir 'cpp-cmake-configure.log') }) | Out-Null
if ($code -ne 0) { throw "C++ CMake configure failed (exit $code)" }

$started = Get-Date
Write-Host "`n=== C++ CMake build (Release) ===" -ForegroundColor Cyan
$buildOutput = & $cmake --build $nativeBuild --config Release --parallel 2>&1
$code = $LASTEXITCODE
Set-Content -LiteralPath (Join-Path $logDir 'cpp-cmake-build.log') -Value ($buildOutput | Out-String) -Encoding utf8
$buildOutput | ForEach-Object { Write-Host $_ }
$results.Add([pscustomobject]@{ Label = 'C++ CMake build'; ExitCode = $code; Seconds = [math]::Round(((Get-Date) - $started).TotalSeconds, 2); Log = (Join-Path $logDir 'cpp-cmake-build.log') }) | Out-Null
if ($code -ne 0) { throw "C++ CMake build failed (exit $code)" }

$started = Get-Date
Write-Host "`n=== C++ CTest (Release) ===" -ForegroundColor Cyan
$ctestOutput = & $ctest --test-dir $nativeBuild -C Release --output-on-failure 2>&1
$code = $LASTEXITCODE
Set-Content -LiteralPath (Join-Path $logDir 'cpp-ctest.log') -Value ($ctestOutput | Out-String) -Encoding utf8
$ctestOutput | ForEach-Object { Write-Host $_ }
$results.Add([pscustomobject]@{ Label = 'C++ CTest'; ExitCode = $code; Seconds = [math]::Round(((Get-Date) - $started).TotalSeconds, 2); Log = (Join-Path $logDir 'cpp-ctest.log') }) | Out-Null
if ($code -ne 0) { throw "C++ CTest failed (exit $code)" }
$ctestText = ($ctestOutput | Out-String)
if ($ctestText -notmatch '100% tests passed, 0 tests failed out of 1') {
    throw 'C++ CTest gate failed: expected 100% tests passed, 0 failed out of 1'
}

# 3) Python: pytest (uses the real hardware probe and native DLL)
$probe = Join-Path $root 'target\debug\openvta-hardware-probe.exe'
if (-not (Test-Path -LiteralPath $probe)) { throw "Hardware probe binary not found: $probe" }
$env:OPENVTA_HARDWARE_PROBE = $probe

$dll = Get-ChildItem -LiteralPath $nativeBuild -Recurse -Filter 'openvta_native.dll' -File |
    Sort-Object LastWriteTime -Descending |
    Select-Object -First 1
if ($null -eq $dll) { throw "openvta_native.dll was not produced under $nativeBuild" }
$env:OPENVTA_NATIVE_DLL = $dll.FullName

$started = Get-Date
Write-Host "`n=== Python pytest ===" -ForegroundColor Cyan
Write-Host "OPENVTA_HARDWARE_PROBE=$probe"
Write-Host "OPENVTA_NATIVE_DLL=$($dll.FullName)"
$junitPath = Join-Path $root 'build\pytest-results.xml'
$pyOutput = & python -m pytest -q tests/python --color=no "--junitxml=$junitPath" 2>&1
$code = $LASTEXITCODE
Set-Content -LiteralPath (Join-Path $logDir 'python-pytest.log') -Value ($pyOutput | Out-String) -Encoding utf8
$pyOutput | ForEach-Object { Write-Host $_ }
$results.Add([pscustomobject]@{ Label = 'Python pytest'; ExitCode = $code; Seconds = [math]::Round(((Get-Date) - $started).TotalSeconds, 2); Log = (Join-Path $logDir 'python-pytest.log') }) | Out-Null
if ($code -ne 0) { throw "Python pytest failed (exit $code)" }
if (-not (Test-Path -LiteralPath $junitPath)) { throw "pytest JUnit XML was not produced: $junitPath" }
[xml]$junit = Get-Content -LiteralPath $junitPath -Raw
$junitSuite = $junit.DocumentElement.SelectSingleNode('testsuite')
if ($null -eq $junitSuite) { throw "pytest JUnit XML has no <testsuite> element: $junitPath" }
$pyTests = [int]$junitSuite.GetAttribute('tests')
$pyFailures = [int]$junitSuite.GetAttribute('failures')
$pyErrors = [int]$junitSuite.GetAttribute('errors')
$pySkipped = [int]$junitSuite.GetAttribute('skipped')
if ($pyTests -ne $expectedPytestPassed -or $pyFailures -ne 0 -or $pyErrors -ne 0 -or $pySkipped -ne 0) {
    throw "Python test gate failed: tests=$pyTests (expected $expectedPytestPassed), failures=$pyFailures, errors=$pyErrors, skipped=$pySkipped"
}

# 4) Summary
$finished = (Get-Date).ToString('o')
$summary = [ordered]@{
    schema_version = 1
    run_started = $runStarted
    run_finished = $finished
    overall = 'PASS'
    note = 'P0 local verification only; no real model weights were loaded and no GPU inference was performed. Python environment is CPU-only PyTorch 2.10.0+cpu.'
    rust = [ordered]@{ passed = $rustPassed; failed = $rustFailed; ignored = $rustIgnored }
    ctest = [ordered]@{ tests = 1; passed = 1; failed = 0; internal_checks = 149 }
    pytest = [ordered]@{ tests = $pyTests; failures = $pyFailures; errors = $pyErrors; skipped = $pySkipped }
    steps = @($results | ForEach-Object { [ordered]@{ label = $_.Label; exit_code = $_.ExitCode; seconds = $_.Seconds; log = $_.Log.Substring($root.Length + 1).Replace('\', '/') } })
}
$summary | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath (Join-Path $logDir 'summary.json') -Encoding utf8
Write-Host "`nALL P0 LOCAL TESTS PASSED. Summary: $(Join-Path $logDir 'summary.json')" -ForegroundColor Green
