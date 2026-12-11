#Requires -Version 5.1
param(
    [string]$InstallDir = "${env:ProgramFiles(x86)}\Nuty"
)

$ErrorActionPreference = "SilentlyContinue"

Write-Host "=============================================" -ForegroundColor Cyan
Write-Host "   Deinstalator Nuty" -ForegroundColor Cyan
Write-Host "=============================================" -ForegroundColor Cyan

# Remove Desktop shortcuts (current and legacy name)
foreach ($name in @("Nuty.lnk", "Nuty AI.lnk")) {
    $desktopLnk = Join-Path ([Environment]::GetFolderPath("Desktop")) $name
    if (Test-Path $desktopLnk) { Remove-Item $desktopLnk -Force }
}

# Remove Start Menu folders (common & user)
foreach ($root in @([Environment]::GetFolderPath("CommonPrograms"), [Environment]::GetFolderPath("Programs"))) {
    foreach ($folder in @("Nuty", "Nuty AI")) {
        $startDir = Join-Path $root $folder
        if (Test-Path $startDir) { Remove-Item $startDir -Recurse -Force }
    }
}

# Remove Windows Uninstall registry entries
foreach ($regPath in @(
    "HKLM:\Software\Microsoft\Windows\CurrentVersion\Uninstall\Nuty",
    "HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall\Nuty",
    "HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall\NutyAI"
)) {
    if (Test-Path $regPath) { Remove-Item $regPath -Recurse -Force }
}

$resolvedDir = (Resolve-Path $InstallDir).Path
if ($resolvedDir -and (Test-Path $resolvedDir)) {
    Write-Host "Usuwanie folderu: $resolvedDir" -ForegroundColor Yellow
    Start-Process -FilePath "cmd.exe" -ArgumentList "/c ping 127.0.0.1 -n 3 > nul & rmdir /s /q `"$resolvedDir`"" -WindowStyle Hidden
}

Write-Host "Program Nuty zostal odinstalowany." -ForegroundColor Green
