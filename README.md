# Nuty AI (Desktop — Windows & Linux)

Lokalna aplikacja z interfejsem graficznym zamieniająca pliki muzyczne (`MP3`, `WAV`, `FLAC`, `MIDI`) oraz linki **YouTube** na gotowe nuty **PDF + MusicXML** (oraz `.mid` i opcjonalnie odizolowane `.wav`).

## Jak skompilować instalator Windows (`NutySetup.exe`) na Linuxie

1. Zainstaluj NSIS:
   ```bash
   sudo apt update && sudo apt install -y nsis
   ```
2. Zbuduj instalator:
   ```bash
   bash installer/build_installer.sh
   ```
3. Powstanie pojedynczy plik **`dist/NutySetup.exe`** (~150 KB), który możesz wysłać nauczycielowi:
   - Sam pobiera przenośne `uv.exe`, Pythona 3.11, `ffmpeg.exe` oraz PyTorch (automatycznie wykrywa kartę NVIDIA CUDA lub instaluje lżejszą wersję CPU).
   - Tworzy skróty na Pulpicie i w Menu Start.
   - Rejestruje pełny deinstalator **`Uninstall.exe`** (widoczny też w *Ustawienia → Aplikacje* w Windows).

*(Alternatywnie można też skopiować cały folder projektu na Windowsa i kliknąć `installer/Zainstaluj_Nuty.bat`, a do usunięcia `installer/Odinstaluj_Nuty.bat`).*
