; NSIS Installer Script for Nuty (Windows 10/11)
; Compile on Linux with: makensis installer/NutySetup.nsi

!include "MUI2.nsh"

Name "Nuty 1.4.0"
OutFile "..\dist\NutySetup.exe"
Unicode True
InstallDir "$PROGRAMFILES32\Nuty"
RequestExecutionLevel admin

!define MUI_ICON "..\assets\icon.ico"
!define MUI_UNICON "..\assets\icon.ico"
!define MUI_ABORTWARNING
!insertmacro MUI_PAGE_WELCOME
!insertmacro MUI_PAGE_DIRECTORY
!insertmacro MUI_PAGE_INSTFILES
!insertmacro MUI_PAGE_FINISH

!insertmacro MUI_UNPAGE_CONFIRM
!insertmacro MUI_UNPAGE_INSTFILES

!insertmacro MUI_LANGUAGE "Polish"

Section "Nuty" SecMain
    SetOutPath "$INSTDIR"
    File "..\dist\Nuty.exe"
    File "..\pyproject.toml"
    File "..\version.json"
    File "uninstall_windows.ps1"

    SetOutPath "$INSTDIR\app"
    File /r "..\app\*.py"

    SetOutPath "$INSTDIR\assets"
    File "..\assets\icon.ico"
    File "..\assets\icon.png"
    File "..\assets\icon.svg"

    SetOutPath "$INSTDIR\installer"
    File "install_windows.ps1"
    File "uninstall_windows.ps1"

    WriteUninstaller "$INSTDIR\Uninstall.exe"

    DetailPrint "Instalowanie srodowiska Python 3.11, PyTorch, modeli AI i ffmpeg..."
    ExecWait 'powershell.exe -NoProfile -ExecutionPolicy Bypass -File "$INSTDIR\installer\install_windows.ps1" -InstallDir "$INSTDIR" -SourceDir "$INSTDIR"' $0
    ${If} $0 != 0
        MessageBox MB_ICONEXCLAMATION "Instalacja zakonczyla sie kodem $0. Sprawdz polaczenie z internetem."
    ${EndIf}

    WriteRegStr HKLM "Software\Microsoft\Windows\CurrentVersion\Uninstall\Nuty" "UninstallString" '"$INSTDIR\Uninstall.exe"'
    WriteRegStr HKLM "Software\Microsoft\Windows\CurrentVersion\Uninstall\Nuty" "DisplayIcon" "$INSTDIR\assets\icon.ico"
SectionEnd

Section "Uninstall"
    Delete "$DESKTOP\Nuty.lnk"
    Delete "$DESKTOP\Nuty AI.lnk"
    RMDir /r "$SMPROGRAMS\Nuty"
    RMDir /r "$SMPROGRAMS\Nuty AI"
    SetShellVarContext all
    RMDir /r "$SMPROGRAMS\Nuty"
    DeleteRegKey HKLM "Software\Microsoft\Windows\CurrentVersion\Uninstall\Nuty"
    DeleteRegKey HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\Nuty"
    DeleteRegKey HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\NutyAI"
    RMDir /r "$INSTDIR"
SectionEnd
