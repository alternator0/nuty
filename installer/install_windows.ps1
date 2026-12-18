#Requires -Version 5.1
param(
    [string]$InstallDir = "${env:ProgramFiles(x86)}\Nuty",
    [string]$SourceDir = ""
)

$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

# Disable Windows Console QuickEdit Mode so accidental clicks inside the PowerShell window
# never freeze the installer waiting for Enter.
try {
    Add-Type -TypeDefinition @"
using System;
using System.Runtime.InteropServices;
public static class ConsoleQuickEdit {
    [DllImport("kernel32.dll", SetLastError = true)]
    static extern IntPtr GetStdHandle(int nStdHandle);
    [DllImport("kernel32.dll", SetLastError = true)]
    static extern bool GetConsoleMode(IntPtr hConsoleHandle, out uint lpMode);
    [DllImport("kernel32.dll", SetLastError = true)]
    static extern bool SetConsoleMode(IntPtr hConsoleHandle, uint dwMode);
    public static void Disable() {
        IntPtr h = GetStdHandle(-10);
        uint mode;
        if (GetConsoleMode(h, out mode)) {
            mode &= ~0x0040u; // ENABLE_QUICK_EDIT_MODE
            mode |= 0x0080u;  // ENABLE_EXTENDED_FLAGS
            SetConsoleMode(h, mode);
        }
    }
}
"@ -ErrorAction SilentlyContinue
    [ConsoleQuickEdit]::Disable()
} catch {}

if ([string]::IsNullOrWhiteSpace($SourceDir)) {
    $SourceDir = Split-Path -Parent $PSScriptRoot
}

function Download-File {
    param([string]$Url, [string]$OutFile)
    $curl = Get-Command "curl.exe" -ErrorAction SilentlyContinue
    if ($curl) {
        & $curl.Source -L --fail --retry 3 --connect-timeout 20 -sS -o $OutFile $Url
        if ($LASTEXITCODE -eq 0 -and (Test-Path $OutFile) -and (Get-Item $OutFile).Length -gt 0) {
            return
        }
    }
    Invoke-WebRequest -Uri $Url -OutFile $OutFile -UseBasicParsing
}

function Get-NvidiaCudaTag {
    # Returns "cu124", "cu118", or "" (no compatible NVIDIA GPU)
    $hasNvidia = $false
    try {
        $gpus = Get-CimInstance -ClassName Win32_VideoController -ErrorAction SilentlyContinue
        foreach ($gpu in $gpus) {
            if ($gpu.Name -match "NVIDIA") {
                Write-Host "  Wykryto GPU: $($gpu.Name)" -ForegroundColor Green
                $hasNvidia = $true
                break
            }
        }
    } catch {}

    $smiPaths = @(
        "C:\Windows\System32\nvidia-smi.exe",
        "$env:ProgramFiles\NVIDIA Corporation\NVSMI\nvidia-smi.exe"
    )
    $inPath = Get-Command "nvidia-smi.exe" -ErrorAction SilentlyContinue
    if ($inPath) { $smiPaths += $inPath.Source }

    foreach ($p in $smiPaths) {
        if (Test-Path $p) {
            try {
                $fullOut = (& $p 2>$null) -join "`n"
                if ($LASTEXITCODE -eq 0 -and -not [string]::IsNullOrWhiteSpace($fullOut)) {
                    $hasNvidia = $true
                    if ($fullOut -match "CUDA Version:\s*(\d+)\.(\d+)") {
                        $maj = [int]$Matches[1]
                        $min = [int]$Matches[2]
                        Write-Host "  Wersja sterownika CUDA: $maj.$min" -ForegroundColor Green
                        if ($maj -gt 12 -or ($maj -eq 12 -and $min -ge 4)) {
                            return "cu124"
                        } elseif ($maj -gt 11 -or ($maj -eq 11 -and $min -ge 8)) {
                            return "cu118"
                        } else {
                            Write-Host "  Sterownik CUDA ($maj.$min) starszy niz 11.8 - uzywam CPU." -ForegroundColor Yellow
                            return ""
                        }
                    }
                }
            } catch {}
        }
    }
    # If NVIDIA card detected via WMI without nvidia-smi version info, prefer cu118 (supports GTX 1050 Ti..RTX 4090)
    if ($hasNvidia) { return "cu118" }
    return ""
}

Write-Host "=============================================" -ForegroundColor Cyan
Write-Host "   Instalator Nuty (Windows 10 / 11)" -ForegroundColor Cyan
Write-Host "=============================================" -ForegroundColor Cyan
Write-Host "Folder instalacji: $InstallDir"
Write-Host ""

New-Item -ItemType Directory -Force -Path $InstallDir | Out-Null
New-Item -ItemType Directory -Force -Path "$InstallDir\bin" | Out-Null

# Grant standard Users Modify permissions on InstallDir so auto-updater and model cache
# work without requiring admin elevation on every launch.
try {
    & icacls.exe "$InstallDir" /grant "*S-1-5-32-545:(OI)(CI)M" /T /Q 2>$null | Out-Null
} catch {}

# 1. Copy application files if running from separate source folder
if ((Resolve-Path $SourceDir).Path -ne (Resolve-Path $InstallDir).Path) {
    Write-Host "[1/6] Kopiowanie plikow aplikacji..." -ForegroundColor Yellow
    Copy-Item -Path "$SourceDir\app" -Destination "$InstallDir\app" -Recurse -Force
    if (Test-Path "$SourceDir\assets") {
        Copy-Item -Path "$SourceDir\assets" -Destination "$InstallDir\assets" -Recurse -Force
    }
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
    Download-File -Url "https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-pc-windows-msvc.zip" -OutFile $uvZip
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

# 4. Detect NVIDIA GPU + CUDA driver version and install PyTorch + AI packages
$cudaTag = Get-NvidiaCudaTag
if ($cudaTag) {
    Write-Host "[4/6] Instalacja PyTorch ($cudaTag) + modeli AI..." -ForegroundColor Green
    & $uvExe pip install --no-cache --python $venvPython --index-url "https://download.pytorch.org/whl/$cudaTag" `
        "torch==2.6.0+$cudaTag" "torchaudio==2.6.0+$cudaTag"
} else {
    Write-Host "[4/6] Brak wspieranej karty NVIDIA - instalacja lekkiej wersji PyTorch CPU + modeli AI..." -ForegroundColor Yellow
    & $uvExe pip install --no-cache --python $venvPython --index-url "https://download.pytorch.org/whl/cpu" `
        "torch==2.6.0+cpu" "torchaudio==2.6.0+cpu"
}

& $uvExe pip install --no-cache --no-upgrade --python $venvPython `
    "setuptools<81" customtkinter windnd audio-separator torchfcpe torchlibrosa onnxruntime moduleconf soxr scipy matplotlib tqdm music21 pretty-midi mido librosa soundfile pydub resampy mir-eval rich yt-dlp huggingface-hub transformers pytorch-lightning pandas einops safetensors httpx rotary-embedding-torch

# Install transkun, basic-pitch, piano-hand-assignment, and guitar GAPS with --no-deps so
# optional training-only C/C++ packages like 'ncls' (no Windows/Linux wheels)
# are never compiled on machines without a C++ compiler.
& $uvExe pip install --no-cache --no-deps --python $venvPython `
    "transkun>=2.0.1" basic-pitch muscriptor beat-this `
    "https://github.com/haveyouwantto/piano-hand-assignment/archive/refs/heads/main.zip" `
    "https://github.com/xavriley/piano_transcription_inference/archive/refs/heads/master.zip" `
    "https://github.com/xavriley/hf_midi_transcription/archive/refs/heads/main.zip" `
    "https://github.com/xavriley/ADTOF-pytorch/archive/refs/heads/main.zip"

# 5. Download portable ffmpeg.exe & ffprobe.exe (with fallback mirrors)
$ffmpegExe = "$InstallDir\bin\ffmpeg.exe"
if (-not (Test-Path $ffmpegExe)) {
    Write-Host "[5/6] Pobieranie przenosnego ffmpeg.exe i ffprobe.exe..." -ForegroundColor Yellow
    $ffUrls = @(
        "https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-master-latest-win64-gpl.zip",
        "https://www.gyan.dev/ffmpeg/builds/ffmpeg-release-essentials.zip"
    )
    $ffOk = $false
    foreach ($u in $ffUrls) {
        try {
            $ffZip = "$env:TEMP\nuty_ffmpeg.zip"
            $ffTmp = "$env:TEMP\nuty_ffmpeg_extract"
            if (Test-Path $ffZip) { Remove-Item $ffZip -Force }
            if (Test-Path $ffTmp) { Remove-Item $ffTmp -Recurse -Force }
            Download-File -Url $u -OutFile $ffZip
            Expand-Archive -Path $ffZip -DestinationPath $ffTmp -Force
            $foundFf = Get-ChildItem -Path $ffTmp -Filter "ffmpeg.exe" -Recurse | Select-Object -First 1
            $foundFp = Get-ChildItem -Path $ffTmp -Filter "ffprobe.exe" -Recurse | Select-Object -First 1
            if ($foundFf) {
                Copy-Item $foundFf.FullName $ffmpegExe -Force
                if ($foundFp) { Copy-Item $foundFp.FullName "$InstallDir\bin\ffprobe.exe" -Force }
                $ffOk = $true
            }
            Remove-Item $ffZip, $ffTmp -Recurse -Force -ErrorAction SilentlyContinue
            if ($ffOk) { break }
        } catch {
            Write-Host "  Nie udalo sie z $u - probuje zapasowe zrodlo..." -ForegroundColor DarkYellow
        }
    }
    if (-not $ffOk) {
        Write-Warning "Nie udalo sie pobrac ffmpeg.exe! Pobieranie z YouTube moze wymagac recznej instalacji ffmpeg."
    } else {
        Write-Host "  ffmpeg.exe gotowe." -ForegroundColor Green
    }
}

# 6. Create shortcuts pointing directly to Nuty.exe (so "Open file location" opens InstallDir!)
Write-Host "[6/6] Tworzenie skrotow (Pulpit, Menu Start) i deinstalatora..." -ForegroundColor Yellow

$uninstallBat = "$InstallDir\Odinstaluj_Nuty.bat"
@"
@echo off
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0uninstall_windows.ps1" -InstallDir "%~dp0."
"@ | Set-Content -Path $uninstallBat -Encoding ASCII

$iconPath = "$InstallDir\assets\icon.ico"
$nutyExe = "$InstallDir\Nuty.exe"
$WshShell = New-Object -ComObject WScript.Shell

# Desktop shortcut
$desktopLnk = Join-Path ([Environment]::GetFolderPath("Desktop")) "Nuty.lnk"
$sc = $WshShell.CreateShortcut($desktopLnk)
if (Test-Path $nutyExe) {
    $sc.TargetPath = $nutyExe
    $sc.Arguments = ""
} else {
    $sc.TargetPath = "$InstallDir\.venv\Scripts\pythonw.exe"
    $sc.Arguments = """$InstallDir\app\main.py"""
}
$sc.WorkingDirectory = $InstallDir
if (Test-Path $iconPath) { $sc.IconLocation = "$iconPath,0" }
$sc.Description = "Nuty"
$sc.Save()

# Start Menu folder
$startDir = Join-Path ([Environment]::GetFolderPath("CommonPrograms")) "Nuty"
try {
    New-Item -ItemType Directory -Force -Path $startDir | Out-Null
} catch {
    $startDir = Join-Path ([Environment]::GetFolderPath("Programs")) "Nuty"
    New-Item -ItemType Directory -Force -Path $startDir | Out-Null
}

$startLnk = Join-Path $startDir "Nuty.lnk"
$sc2 = $WshShell.CreateShortcut($startLnk)
$sc2.TargetPath = $sc.TargetPath
$sc2.Arguments = $sc.Arguments
$sc2.WorkingDirectory = $InstallDir
if (Test-Path $iconPath) { $sc2.IconLocation = "$iconPath,0" }
$sc2.Save()

$uninstLnk = Join-Path $startDir "Odinstaluj Nuty.lnk"
$sc3 = $WshShell.CreateShortcut($uninstLnk)
$sc3.TargetPath = $uninstallBat
$sc3.WorkingDirectory = $InstallDir
if (Test-Path $iconPath) { $sc3.IconLocation = "$iconPath,0" }
$sc3.Save()

# Permissions are already inherited from InstallDir ((OI)(CI)M set at the start);
# avoid recursive icacls /T over thousands of .venv files which looked like a hang.
try {
    & icacls.exe "$InstallDir" /grant "*S-1-5-32-545:(OI)(CI)M" /Q 2>$null | Out-Null
} catch {}

# Register in Windows Apps & Features
$regPath = "HKLM:\Software\Microsoft\Windows\CurrentVersion\Uninstall\Nuty"
try {
    New-Item -Path $regPath -Force | Out-Null
} catch {
    $regPath = "HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall\Nuty"
    New-Item -Path $regPath -Force | Out-Null
}
Set-ItemProperty -Path $regPath -Name "DisplayName" -Value "Nuty"
Set-ItemProperty -Path $regPath -Name "DisplayVersion" -Value "1.5.0"
Set-ItemProperty -Path $regPath -Name "Publisher" -Value "Konrad Fraczek"
Set-ItemProperty -Path $regPath -Name "InstallLocation" -Value $InstallDir
if (Test-Path $iconPath) { Set-ItemProperty -Path $regPath -Name "DisplayIcon" -Value $iconPath }
Set-ItemProperty -Path $regPath -Name "UninstallString" -Value "powershell.exe -NoProfile -ExecutionPolicy Bypass -File `"$InstallDir\uninstall_windows.ps1`" -InstallDir `"$InstallDir`""
Set-ItemProperty -Path $regPath -Name "NoModify" -Value 1 -Type DWord
Set-ItemProperty -Path $regPath -Name "NoRepair" -Value 1 -Type DWord

Write-Host ""
Write-Host "Instalacja zakonczona pomyslnie! Mozesz uruchomic 'Nuty' z Pulpitu." -ForegroundColor Green
