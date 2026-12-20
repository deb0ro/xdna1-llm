<#
.SYNOPSIS
    Opens the XDNA1 chat as an app window (Edge --app), starting the NPU server if needed.

.DESCRIPTION
    If http://127.0.0.1:<Port>/health already answers, the window just connects to it. Otherwise server.py is started hidden in
    the ironenv, logging to ..\cache\server.log. The window uses its own Edge profile, so
    its process can be waited on; when the window closes, a server this script started is
    stopped again (a server that was already running is left alone).
#>
param(
    [int]$Port = 8910,
    [string]$Model = "qwen2.5-1.5b-w4",
    [ValidateSet("npu+cpu", "npu+gpu")] [string]$Placement = "npu+cpu"
)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$python = Join-Path $root "repos\midhatn__phoenix-sdr-dsp\third_party\mlir-aie\ironenv\Scripts\python.exe"
$url = "http://127.0.0.1:$Port/"
$log = Join-Path $root "cache\server.log"

function Test-Server {
    try { Invoke-RestMethod -Uri "${url}health" -TimeoutSec 2 | Out-Null; return $true } catch { return $false }
}

$server = $null
if (-not (Test-Server)) {
    if (-not (Test-Path $python)) { throw "ironenv python not found: $python" }
    $env:PEANO_INSTALL_DIR = Join-Path $root "repos\midhatn__phoenix-sdr-dsp\third_party\mlir-aie\ironenv\Lib\site-packages\llvm-aie"
    $env:PYTHONUTF8 = "1"
    New-Item -ItemType Directory -Force (Split-Path $log) | Out-Null
    $server = Start-Process -FilePath $python `
        -ArgumentList @("-u", "server.py", "--port", $Port, "--model", $Model, "--placement", $Placement) `
        -WorkingDirectory $PSScriptRoot -WindowStyle Hidden -PassThru `
        -RedirectStandardOutput $log -RedirectStandardError "$log.err"
    # The HTTP side answers within a few seconds; the page itself shows model loading.
    $deadline = (Get-Date).AddSeconds(60)
    while (-not (Test-Server)) {
        if ($server.HasExited) { throw "server.py exited, see $log.err" }
        if ((Get-Date) -gt $deadline) { throw "server did not answer on $url, see $log" }
        Start-Sleep -Milliseconds 300
    }
}

$edge = @(
    "${env:ProgramFiles(x86)}\Microsoft\Edge\Application\msedge.exe",
    "$env:ProgramFiles\Microsoft\Edge\Application\msedge.exe"
) | Where-Object { Test-Path $_ } | Select-Object -First 1
$profileDir = Join-Path $root "cache\edge-app-profile"
if ($edge) {
    $window = Start-Process -FilePath $edge -PassThru -ArgumentList @(
        "--app=$url", "--user-data-dir=$profileDir", "--no-first-run",
        "--no-default-browser-check", "--window-size=1320,880")
    $window.WaitForExit()
} else {
    Start-Process $url   # no Edge: default browser; the server then keeps running
    exit 0
}

if ($server -and -not $server.HasExited) {
    Stop-Process -Id $server.Id -Force
    # a killed server cannot restore the NPU power mode it pinned (npu_power.py)
    $xrtsmi = Join-Path $env:SystemRoot "System32\AMD\xrt-smi.exe"
    if (Test-Path $xrtsmi) { & $xrtsmi configure --pmode default | Out-Null }
}
