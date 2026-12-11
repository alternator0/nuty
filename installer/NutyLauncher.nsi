; Lightweight native Windows launcher (Nuty.exe)
; Launches .venv\Scripts\pythonw.exe app\main.py silently with our embedded icon,
; so Right-Click -> "Open file location" opens C:\Program Files (x86)\Nuty!

Name "Nuty"
OutFile "..\dist\Nuty.exe"
Icon "..\assets\icon.ico"
SilentInstall silent
RequestExecutionLevel user
AutoCloseWindow true

Section ""
    SetOutPath "$EXEDIR"
    Exec '"$EXEDIR\.venv\Scripts\pythonw.exe" "$EXEDIR\app\main.py"'
SectionEnd
