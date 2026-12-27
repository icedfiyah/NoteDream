<#
.SYNOPSIS
    Clones upstream llama.cpp at the pinned NoteDream base commit and applies
    NoteDream's Adreno OpenCL/Vulkan patches.
#>
[CmdletBinding()]
param(
    [string]$TargetDir = (Join-Path $PSScriptRoot "..\engine\src\main\cpp\third_party\llama.cpp")
)

$ErrorActionPreference = "Stop"
$PinnedCommit = "525dba5653262812d0a607e9ef1d81a9c74a2fee"
$PatchFile = Resolve-Path (Join-Path $PSScriptRoot "..\engine\src\main\cpp\patches\llama_cpp_notedream.patch")

if (Test-Path (Join-Path $TargetDir "CMakeLists.txt")) {
    Write-Host "llama.cpp already present at $TargetDir" -ForegroundColor Yellow
    exit 0
}

New-Item -ItemType Directory -Force -Path (Split-Path -Parent $TargetDir) | Out-Null
git clone https://github.com/ggml-org/llama.cpp.git $TargetDir
git -C $TargetDir checkout $PinnedCommit
git -C $TargetDir apply $PatchFile
Write-Host "llama.cpp ready at commit $PinnedCommit with NoteDream patches applied." -ForegroundColor Green
