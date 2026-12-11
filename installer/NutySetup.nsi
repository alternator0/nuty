; NSIS Installer Script for Nuty AI (Windows 10/11)
; Compile on Linux with: makensis installer/NutySetup.nsi

!include "MUI2.nsh"

Name "Nuty AI 1.0.0"
OutFile "..\dist\NutySetup.exe"
Unicode True
InstallDir "$LOCALAPPDATA\Nuty"
RequestExecutionLevel user

!define MUI_ABORTWARNING
!insertmacro MUI_PAGE_WELCOME
!insertmacro MUI_PAGE_DIRECTORY
!insertmacro MUI_PAGE_INSTFILES
!insertmacro MUI_PAGE_FINISH

!insertmacro MUI_UNPAGE_CONFIRM
!insertmacro MUI_UNPAGE_INSTFILES

!insertmacro MUI_LANGUAGE "Polish"

Section "Nuty AI" SecMain
    SetOutPath "$INSTDIR"
    File "..\pyproject.toml"
    File "..\version.json"
    File "uninstall_windows.ps1"

    SetOutPath "$INSTDIR\app"
    File /r "..\app\*.py"

    SetOutPath "$INSTDIR\installer"
    File "install_windows.ps1"
    File "uninstall_windows.ps1"

    WriteUninstaller "$INSTDIR\Uninstall.exe"

    ; Run PowerShell setup to install uv, Python 3.11, PyTorch (CUDA/CPU), AI models, ffmpeg & shortcuts
    DetailPrint "Instalowanie srodowiska Python 3.11 i modeli AI (moze potrwac kilka minut)..."
    ExecWait 'powershell.exe -NoProfile -ExecutionPolicy Bypass -File "$INSTDIR\installer\install_windows.ps1" -InstallDir "$INSTDIR" -SourceDir "$INSTDIR"' $0
    ${If} $0 != 0
        MessageBox MB_ICONEXCLAMATION "Instalacja zakonczyla sie kodem $0. Sprawdz polaczenie z internetem."
    ${EndIf}

    ; Point Windows Apps & Features uninstall string to native NSIS Uninstall.exe
    WriteRegStr HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\NutyAI" "UninstallString" '"$INSTDIR\Uninstall.exe"'
SectionEnd

Section "Uninstall"
    Delete "$DESKTOP\Nuty AI.lnk"
    RMDir /r "$SMPROGRAMS\Nuty AI"
    DeleteRegKey HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\NutyAI"
    RMDir /r "$INSTDIR"
SectionEnd
