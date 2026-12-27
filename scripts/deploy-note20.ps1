<#
.SYNOPSIS
    Installs the NoteDream APK onto a connected Samsung Galaxy Note 20 Ultra,
    optionally pushes a GGUF model, launches the console, and probes /health + /v1/metrics.

.PARAMETER ApkPath
    Path to the APK file to install.
.PARAMETER ModelPath
    Optional local path to a .gguf model file to push to /sdcard/Download/models/.
.PARAMETER DeviceIp
    Optional LAN IP address of the Note 20 Ultra to probe endpoints (defaults to adb forward localhost).
.PARAMETER Port
    HTTP API port configured in the app (default 8080).
.PARAMETER ApiKey
    Optional Bearer API key for /v1/admin/* probes.
#>
[CmdletBinding()]
param(
    [string]$ApkPath = "app\build\outputs\apk\debug\app-debug.apk",
    [string]$ModelPath = "",
    [string]$DeviceIp = "",
    [int]$Port = 8080,
    [string]$ApiKey = ""
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$ResolvedApk = if ([System.IO.Path]::IsPathRooted($ApkPath)) { $ApkPath } else { Join-Path $RepoRoot $ApkPath }

if (-not (Get-Command adb -ErrorAction SilentlyContinue)) {
    throw "adb not found on PATH. Run scripts/setup-android-sdk.ps1 or add platform-tools to PATH."
}

Write-Host "=== Deploying NoteDream to Note 20 Ultra ===" -ForegroundColor Cyan
adb devices
if (-not (Test-Path $ResolvedApk)) {
    throw "APK not found at $ResolvedApk. Build first with setup-android-sdk.ps1."
}

Write-Host "Installing APK..."
adb install -r -g $ResolvedApk

# Ensure default model scan folder exists
adb shell mkdir -p /sdcard/Download/models

if ($ModelPath -ne "") {
    if (-not (Test-Path $ModelPath)) { throw "Model file not found: $ModelPath" }
    $ModelName = Split-Path -Leaf $ModelPath
    Write-Host "Pushing $ModelName to /sdcard/Download/models/..."
    adb push $ModelPath "/sdcard/Download/models/$ModelName"
}

Write-Host "Launching NoteDream console..."
adb shell am start -n com.notedream.app/.MainActivity

# Probe API over LAN IP or adb port forward
$BaseUrl = if ($DeviceIp -ne "") {
    "http://${DeviceIp}:${Port}"
} else {
    adb forward "tcp:$Port" "tcp:$Port" | Out-Null
    "http://127.0.0.1:${Port}"
}

Write-Host "Tap 'Start Server' in Server & IPC tab, then press Enter to probe $BaseUrl (or Ctrl+C to skip)..."
Read-Host | Out-Null

$Headers = @{}
if ($ApiKey -ne "") { $Headers["Authorization"] = "Bearer $ApiKey" }

Write-Host "GET $BaseUrl/health" -ForegroundColor Green
Invoke-RestMethod -Uri "$BaseUrl/health" -Headers $Headers | ConvertTo-Json -Depth 4

Write-Host "GET $BaseUrl/v1/metrics" -ForegroundColor Green
Invoke-RestMethod -Uri "$BaseUrl/v1/metrics" -Headers $Headers | ConvertTo-Json -Depth 6
