#Requires -Version 5.1
param(
    [string]$InstallDir = "$env:LOCALAPPDATA\Nuty",
    [string]$SourceDir = ""
)

$ErrorActionPreference = "Stop"
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

if ([string]::IsNullOrWhiteSpace($SourceDir)) {
    $SourceDir = Split-Path -Parent $PSScriptRoot
}

Write-Host "=============================================" -ForegroundColor Cyan
Write-Host "   Instalator Nuty AI (Windows 10 / 11)" -ForegroundColor Cyan
Write-Host "=============================================" -ForegroundColor Cyan
Write-Host "Folder instalacji: $InstallDir"
Write-Host ""

New-Item -ItemType Directory -Force -Path $InstallDir | Out-Null
New-Item -ItemType Directory -Force -Path "$InstallDir\bin" | Out-Null

# 1. Copy application files if running from separate source folder
if ((Resolve-Path $SourceDir).Path -ne (Resolve-Path $InstallDir).Path) {
    Write-Host "[1/6] Kopiowanie plikow aplikacji..." -ForegroundColor Yellow
    Copy-Item -Path "$SourceDir\app" -Destination "$InstallDir\app" -Recurse -Force
    Copy-Item -Path "$SourceDir\pyproject.toml" -Destination "$InstallDir\pyproject.toml" -Force
    Copy-Item -Path "$SourceDir\version.json" -Destination "$InstallDir\version.json" -Force
    if (Test-Path "$SourceDir\installer\uninstall_windows.ps1") {
        Copy-Item -Path "$SourceDir\installer\uninstall_windows.ps1" -Destination "$InstallDir\uninstall_windows.ps1" -Force
    }
}

# 2. Download portable uv.exe
$uvExe = "$InstallDir\bin\uv.exe"
if (-not (Test-Path $uvExe)) {
    Write-Host "[2/6] Pobieranie przenosnego uv.exe..." -ForegroundColor Yellow
    $uvZip = "$env:TEMP\nuty_uv.zip"
    Invoke-WebRequest -Uri "https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-pc-windows-msvc.zip" -OutFile $uvZip
    $uvTmp = "$env:TEMP\nuty_uv_extract"
    if (Test-Path $uvTmp) { Remove-Item $uvTmp -Recurse -Force }
    Expand-Archive -Path $uvZip -DestinationPath $uvTmp -Force
    $foundUv = Get-ChildItem -Path $uvTmp -Filter "uv.exe" -Recurse | Select-Object -First 1
    Copy-Item $foundUv.FullName $uvExe -Force
    Remove-Item $uvZip, $uvTmp -Recurse -Force -ErrorAction SilentlyContinue
}

# 3. Create Python 3.11 virtual environment
Write-Host "[3/6] Tworzenie srodowiska Python 3.11..." -ForegroundColor Yellow
$venvDir = "$InstallDir\.venv"
& $uvExe venv $venvDir --python 3.11 --clear
$venvPython = "$venvDir\Scripts\python.exe"

# 4. Detect NVIDIA GPU and install PyTorch + AI packages (no git required!)
$hasNvidia = $false
try {
    $smi = Get-Command "nvidia-smi.exe" -ErrorAction SilentlyContinue
    if ($smi) {
        & $smi.Source --query-gpu=name --format=csv,noheader 2>$null | Out-Null
        if ($LASTEXITCODE -eq 0) { $hasNvidia = $true }
    }
} catch {}

if ($hasNvidia) {
    Write-Host "[4/6] Wykryto karte NVIDIA - instalacja PyTorch CUDA 12.4 + modeli AI..." -ForegroundColor Green
    $torchIndex = "https://download.pytorch.org/whl/cu124"
} else {
    Write-Host "[4/6] Brak karty NVIDIA - instalacja lekkiej wersji PyTorch CPU + modeli AI..." -ForegroundColor Yellow
    $torchIndex = "https://download.pytorch.org/whl/cpu"
}

& $uvExe pip install --no-cache --python $venvPython --index-url $torchIndex --extra-index-url https://pypi.org/simple `
    torch==2.6.0 torchaudio==2.6.0 "setuptools<81"

& $uvExe pip install --no-cache --no-upgrade --python $venvPython `
    customtkinter audio-separator transkun torchfcpe onnxruntime music21 pretty-midi mido librosa soundfile pydub resampy mir-eval rich yt-dlp huggingface-hub

& $uvExe pip install --no-cache --no-deps --python $venvPython `
    basic-pitch "https://github.com/haveyouwantto/piano-hand-assignment/archive/refs/heads/main.zip"

# 5. Download portable ffmpeg.exe
$ffmpegExe = "$InstallDir\bin\ffmpeg.exe"
if (-not (Test-Path $ffmpegExe)) {
    Write-Host "[5/6] Pobieranie przenosnego ffmpeg.exe..." -ForegroundColor Yellow
    try {
        $ffZip = "$env:TEMP\nuty_ffmpeg.zip"
        $ffTmp = "$env:TEMP\nuty_ffmpeg_extract"
        Invoke-WebRequest -Uri "https://www.gyan.dev/ffmpeg/builds/ffmpeg-release-essentials.zip" -OutFile $ffZip
        if (Test-Path $ffTmp) { Remove-Item $ffTmp -Recurse -Force }
        Expand-Archive -Path $ffZip -DestinationPath $ffTmp -Force
        $foundFf = Get-ChildItem -Path $ffTmp -Filter "ffmpeg.exe" -Recurse | Select-Object -First 1
        if ($foundFf) { Copy-Item $foundFf.FullName $ffmpegExe -Force }
        $foundFp = Get-ChildItem -Path $ffTmp -Filter "ffprobe.exe" -Recurse | Select-Object -First 1
        if ($foundFp) { Copy-Item $foundFp.FullName "$InstallDir\bin\ffprobe.exe" -Force }
        Remove-Item $ffZip, $ffTmp -Recurse -Force -ErrorAction SilentlyContinue
    } catch {
        Write-Warning "Nie udalo sie pobrac ffmpeg.exe automatycznie: $_"
    }
}

# 6. Create silent launcher, shortcuts, and Windows Uninstall registration
Write-Host "[6/6] Tworzenie skrotow (Pulpit, Menu Start) i deinstalatora..." -ForegroundColor Yellow

$vbsLauncher = "$InstallDir\Nuty.vbs"
@"
Set WshShell = CreateObject("WScript.Shell")
WshShell.CurrentDirectory = "$InstallDir"
WshShell.Run """$InstallDir\.venv\Scripts\pythonw.exe"" ""$InstallDir\app\main.py""", 0, False
"@ | Set-Content -Path $vbsLauncher -Encoding ASCII

$uninstallBat = "$InstallDir\Odinstaluj_Nuty.bat"
@"
@echo off
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0uninstall_windows.ps1" -InstallDir "%~dp0."
"@ | Set-Content -Path $uninstallBat -Encoding ASCII

$WshShell = New-Object -ComObject WScript.Shell

# Desktop shortcut
$desktopLnk = Join-Path ([Environment]::GetFolderPath("Desktop")) "Nuty AI.lnk"
$sc = $WshShell.CreateShortcut($desktopLnk)
$sc.TargetPath = "wscript.exe"
$sc.Arguments = """$vbsLauncher"""
$sc.WorkingDirectory = $InstallDir
$sc.Description = "Nuty AI - Muzyka na Nuty (PDF + MusicXML)"
$sc.Save()

# Start Menu folder
$startDir = Join-Path ([Environment]::GetFolderPath("Programs")) "Nuty AI"
New-Item -ItemType Directory -Force -Path $startDir | Out-Null

$startLnk = Join-Path $startDir "Nuty AI.lnk"
$sc2 = $WshShell.CreateShortcut($startLnk)
$sc2.TargetPath = "wscript.exe"
$sc2.Arguments = """$vbsLauncher"""
$sc2.WorkingDirectory = $InstallDir
$sc2.Save()

$uninstLnk = Join-Path $startDir "Odinstaluj Nuty AI.lnk"
$sc3 = $WshShell.CreateShortcut($uninstLnk)
$sc3.TargetPath = $uninstallBat
$sc3.WorkingDirectory = $InstallDir
$sc3.Save()

# Register in Windows Apps & Features (Add/Remove Programs)
$regPath = "HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall\NutyAI"
New-Item -Path $regPath -Force | Out-Null
Set-ItemProperty -Path $regPath -Name "DisplayName" -Value "Nuty AI"
Set-ItemProperty -Path $regPath -Name "DisplayVersion" -Value "1.0.0"
Set-ItemProperty -Path $regPath -Name "Publisher" -Value "Nuty AI"
Set-ItemProperty -Path $regPath -Name "InstallLocation" -Value $InstallDir
Set-ItemProperty -Path $regPath -Name "UninstallString" -Value "powershell.exe -NoProfile -ExecutionPolicy Bypass -File `"$InstallDir\uninstall_windows.ps1`" -InstallDir `"$InstallDir`""
Set-ItemProperty -Path $regPath -Name "NoModify" -Value 1 -Type DWord
Set-ItemProperty -Path $regPath -Name "NoRepair" -Value 1 -Type DWord

Write-Host ""
Write-Host "Instalacja zakonczona pomyslnie! Mozesz uruchomic 'Nuty AI' z Pulpitu." -ForegroundColor Green
