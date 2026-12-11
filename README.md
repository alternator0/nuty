# Nuty — Muzyka na Nuty (AI)

> [!IMPORTANT]
> **Wymaganie wstępne — MuseScore 3:**
> Do automatycznego generowania plików **PDF** oraz wygodnego otwierania i poprawiania wygenerowanych nut `.musicxml` wymagany jest darmowy program **MuseScore 3** (zalecana wersja **3.6.2**):
> - Pobierz MuseScore 3 (Windows / macOS / Linux): [MuseScore 3.6.2 (GitHub Releases)](https://github.com/musescore/MuseScore/releases/tag/v3.6.2)
> - Strona główna MuseScore: [musescore.org/pl/download](https://musescore.org/pl/download)
>
> *(Bez MuseScore aplikacja nadal wygeneruje pliki `.musicxml` oraz `.mid`, ale nie wyrenderuje automatycznie `.pdf`).*

---

## Opis programu

**Nuty** to lokalna aplikacja desktopowa (Windows 10/11 i Linux) z interfejsem graficznym, która zamienia nagrania muzyczne (`MP3`, `WAV`, `FLAC`, `OGG`, `M4A`), gotowe pliki `MIDI` oraz linki **YouTube** w gotowy zapis nutowy w formacie **PDF** oraz **MusicXML** (do ewentualnych ręcznych poprawek w MuseScore).

Wszystkie modele AI działają **lokalnie na komputerze użytkownika** — automatycznie wykorzystują kartę graficzną **NVIDIA (CUDA)**, a w razie jej braku działają również na procesorze (**CPU**).

---

## Główne funkcje

- **Obsługiwane źródła:** pliki audio (`MP3`, `WAV`, `FLAC`, `OGG`, `M4A`), pliki `MIDI` (`.mid`/`.midi`) oraz bezpośrednie linki **YouTube**.
- **5 instrumentów z dedykowanymi modelami AI:**
  - **Pianino** — zapis na jednej dwupięcioliniowej akoladzie fortepianowej (działa skrót `Ctrl+Shift+↑/↓` w MuseScore do przerzucania nut między rękami),
  - **Wokal**, **Skrzypce**, **Gitara**, **Perkusja**.
- **3 metody podziału nut pianina na prawą i lewą rękę:**
  1. **Model AI (BiLSTM + Transformer)** — wytrenowany na >30 tys. partytur fortepianowych,
  2. **Algorytm Viterbi** — optymalizacja ergonomii dłoni,
  3. **Stały próg (np. `C4`, `C3`)** — z automatycznym pilnowaniem rozpiętości oktawy w obu rękach.
- **Separacja ścieżek z pełnego miksu (BS-RoFormer):** wycinanie wybranego instrumentu z nagrań wieloinstrumentalnych + opcja zapisu obu plików audio (przed i po izolacji).
- **Renowacja starych/zaszumionych nagrań (np. z płyt winylowych):** odszumianie (De-Noise), usuwanie pogłosu (De-Reverb) oraz automatyczna korekta stroju do `A4 = 440 Hz`.
- **Symbole akordów nad pięciolinią:** opcjonalne automatyczne wykrywanie i dopisywanie akordów (`Em`, `G`, `D`, `A7`, ...).
- **Porządek w plikach:** każdy utwór zapisywany jest we własnym podfolderze o nazwie utworu (lub z datą, jeśli tytuł pozostawiono pusty) wraz z `.pdf`, `.musicxml` i `.mid`.
- **Automatyczne aktualizacje:** program sam sprawdza nowe wersje w repozytorium GitHub i aktualizuje się jednym kliknięciem.

---

## Z jakich modeli i narzędzi korzysta program

| Zastosowanie | Model / Narzędzie | Źródło |
| --- | --- | --- |
| Transkrypcja pianina (Audio → MIDI) | **Transkun v2** (Transformer + Semi-CRF) | [github.com/Yujia-Yan/Transkun](https://github.com/Yujia-Yan/Transkun) |
| Podział na prawą i lewą rękę | **Piano Hand Assignment** (BiLSTM + Transformer) | [github.com/haveyouwantto/piano-hand-assignment](https://github.com/haveyouwantto/piano-hand-assignment) |
| Transkrypcja wokalu i skrzypiec | **TorchFCPE** (Fast Context-based Pitch Estimator) | [github.com/CNChTu/FCPE](https://github.com/CNChTu/FCPE) |
| Transkrypcja gitary | **Spotify Basic Pitch** (ONNX) | [github.com/spotify/basic-pitch](https://github.com/spotify/basic-pitch) |
| Separacja instrumentów (6-stem / wokal) | **BS-RoFormer-SW** & **BS-RoFormer Vocals** (`audio-separator`) | [github.com/nomadkaraoke/python-audio-separator](https://github.com/nomadkaraoke/python-audio-separator) |
| Renowacja nagrań (De-Noise / De-Reverb) | **Mel-Band RoFormer De-Noise** & **BS-RoFormer De-Reverb** | [github.com/nomadkaraoke/python-audio-separator](https://github.com/nomadkaraoke/python-audio-separator) |
| Skład nut (MusicXML + PDF) | **MuseScore 3** + **music21** | [musescore.org](https://musescore.org) |
| Pobieranie audio z YouTube | **yt-dlp** | [github.com/yt-dlp/yt-dlp](https://github.com/yt-dlp/yt-dlp) |
| Interfejs graficzny i audio | **CustomTkinter**, **PyTorch**, **FFmpeg**, **librosa** | Open-Source |

---

## Instalacja na Windowsie (10 / 11)

1. Zainstaluj darmowy **[MuseScore 3.6.2](https://github.com/musescore/MuseScore/releases/tag/v3.6.2)**.
2. Uruchom instalator **`NutySetup.exe`** (nie wymaga uprawnień administratora):
   - instalator sam pobierze przenośne `uv`, Pythona 3.11, `ffmpeg` oraz PyTorch (automatycznie dobierze wersję **CUDA** dla kart NVIDIA lub **CPU**),
   - utworzy skrót **Nuty AI** na Pulpicie i w Menu Start.
3. **Odinstalowanie:** przez **Ustawienia Windows → Aplikacje → Nuty AI** albo skrót **Odinstaluj Nuty AI** w Menu Start.

---

## Kompilacja instalatora Windows (`NutySetup.exe`) na Linuxie

```bash
sudo apt update && sudo apt install -y nsis
bash installer/build_installer.sh
```

Gotowy plik pojawi się w `dist/NutySetup.exe`.

---

## Autor i kontakt

- **Autor:** Konrad Frączek
- **Kontakt:** konrad.fraczek@protonmail.com
- **Repozytorium:** [github.com/alternator0/nuty](https://github.com/alternator0/nuty)
- **Licencja:** MIT (zobacz plik [LICENSE](LICENSE))
