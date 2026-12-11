#Requires -Version 5.1
param(
    [string]$InstallDir = "$env:LOCALAPPDATA\Nuty"
)

$ErrorActionPreference = "SilentlyContinue"

Write-Host "=============================================" -ForegroundColor Cyan
Write-Host "   Deinstalator Nuty AI" -ForegroundColor Cyan
Write-Host "=============================================" -ForegroundColor Cyan

# Remove Desktop shortcut
$desktopLnk = Join-Path ([Environment]::GetFolderPath("Desktop")) "Nuty AI.lnk"
if (Test-Path $desktopLnk) { Remove-Item $desktopLnk -Force }

# Remove Start Menu folder
$startDir = Join-Path ([Environment]::GetFolderPath("Programs")) "Nuty AI"
if (Test-Path $startDir) { Remove-Item $startDir -Recurse -Force }

# Remove Windows Uninstall registry entry
$regPath = "HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall\NutyAI"
if (Test-Path $regPath) { Remove-Item $regPath -Recurse -Force }

# Remove installation directory (via detached cmd if script is running from inside InstallDir)
$resolvedDir = (Resolve-Path $InstallDir).Path
if ($resolvedDir -and (Test-Path $resolvedDir)) {
    Write-Host "Usuwanie folderu: $resolvedDir" -ForegroundColor Yellow
    Start-Process -FilePath "cmd.exe" -ArgumentList "/c ping 127.0.0.1 -n 3 > nul & rmdir /s /q `"$resolvedDir`"" -WindowStyle Hidden
}

Write-Host "Nuty AI zostalo odinstalowane." -ForegroundColor Green
