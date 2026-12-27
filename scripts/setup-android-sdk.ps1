<#
.SYNOPSIS
    Bootstraps Android SDK/NDK/CMake, optionally clones llama.cpp, and builds the
    NoteDream Engine APK for Samsung Galaxy Note 20 Ultra (arm64-v8a / SD865+).

.PARAMETER SdkRoot
    Target Android SDK root directory (defaults to $env:LOCALAPPDATA\Android\Sdk).
.PARAMETER CloneLlamaCpp
    Clone ggerganov/llama.cpp into engine/src/main/cpp/third_party/llama.cpp.
.PARAMETER BuildRelease
    Build release APK instead of debug APK.
#>
[CmdletBinding()]
param(
    [string]$SdkRoot = "$env:LOCALAPPDATA\Android\Sdk",
    [switch]$CloneLlamaCpp,
    [switch]$BuildRelease
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot

Write-Host "=== NoteDream Android Setup (Note 20 Ultra / SM8250-AB) ===" -ForegroundColor Cyan

# 1. Verify Java 17+
if (-not (Get-Command java -ErrorAction SilentlyContinue)) {
    throw "Java (JDK 17+) not found on PATH. Install Eclipse Temurin 17 and retry."
}

# 2. Ensure Android cmdline-tools are installed
$CmdlineToolsDir = Join-Path $SdkRoot "cmdline-tools\latest"
$SdkManager = Join-Path $CmdlineToolsDir "bin\sdkmanager.bat"
if (-not (Test-Path $SdkManager)) {
    New-Item -ItemType Directory -Force -Path (Join-Path $SdkRoot "cmdline-tools") | Out-Null
    $ZipUrl = "https://dl.google.com/android/repository/commandlinetools-win-11076708_latest.zip"
    $TempZip = Join-Path $env:TEMP "android-cmdline-tools.zip"
    $TempExtract = Join-Path $env:TEMP "android-cmdline-extract"
    Write-Host "Downloading Android command-line tools..."
    Invoke-WebRequest -Uri $ZipUrl -OutFile $TempZip
    if (Test-Path $TempExtract) { Remove-Item -Recurse -Force $TempExtract }
    Expand-Archive -Path $TempZip -DestinationPath $TempExtract -Force
    if (Test-Path $CmdlineToolsDir) { Remove-Item -Recurse -Force $CmdlineToolsDir }
    Move-Item -Path (Join-Path $TempExtract "cmdline-tools") -Destination $CmdlineToolsDir
    Remove-Item -Force $TempZip
    Remove-Item -Recurse -Force $TempExtract
}

# 3. Accept licenses and install SDK, NDK 26.3, and CMake 3.22.1
$env:ANDROID_HOME = $SdkRoot
$env:ANDROID_SDK_ROOT = $SdkRoot
Write-Host "Installing Android SDK packages into $SdkRoot..."
"y`ny`ny`ny`ny`ny`ny`n" | & $SdkManager --sdk_root="$SdkRoot" `
    "platform-tools" `
    "platforms;android-34" `
    "build-tools;34.0.0" `
    "ndk;26.3.11579264" `
    "cmake;3.22.1"

# 4. Write local.properties
$EscapedSdk = $SdkRoot.Replace("\", "\\")
Set-Content -Path (Join-Path $RepoRoot "local.properties") -Value "sdk.dir=$EscapedSdk" -Encoding ASCII

# 5. Optional: clone llama.cpp submodule
$LlamaDir = Join-Path $RepoRoot "engine\src\main\cpp\third_party\llama.cpp"
if ($CloneLlamaCpp -and -not (Test-Path (Join-Path $LlamaDir "CMakeLists.txt"))) {
    New-Item -ItemType Directory -Force -Path (Split-Path -Parent $LlamaDir) | Out-Null
    Write-Host "Cloning llama.cpp..."
    git clone --depth 1 https://github.com/ggml-org/llama.cpp.git $LlamaDir
}

# 6. Check for Gradle wrapper or system gradle
$GradleCmd = Join-Path $RepoRoot "gradlew.bat"
if (-not (Test-Path $GradleCmd)) {
    if (Get-Command gradle -ErrorAction SilentlyContinue) {
        Write-Host "Generating Gradle 8.10.2 wrapper..."
        Push-Location $RepoRoot
        gradle wrapper --gradle-version 8.10.2
        Pop-Location
    } else {
        Write-Host "WARN: gradlew.bat not found and system 'gradle' not on PATH. Open project in Android Studio or install Gradle 8.10.2 to generate gradlew.bat." -ForegroundColor Yellow
        exit 0
    }
}

# 7. Run JVM unit tests and build APK
Push-Location $RepoRoot
try {
    & $GradleCmd :app:testDebugUnitTest
    if ($LASTEXITCODE -ne 0) { throw "Unit tests failed." }
    $Task = if ($BuildRelease) { ":app:assembleRelease" } else { ":app:assembleDebug" }
    & $GradleCmd $Task
    if ($LASTEXITCODE -ne 0) { throw "Gradle build failed ($Task)." }
    Write-Host "Build complete ($Task)!" -ForegroundColor Green
} finally {
    Pop-Location
}
