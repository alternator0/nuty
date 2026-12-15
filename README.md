# Nuty

> [!IMPORTANT]
> **Wymaganie wstępne — MuseScore Studio:**
> Do automatycznego generowania plików **PDF** oraz wygodnego otwierania i poprawiania wygenerowanych nut `.musicxml` wymagany jest darmowy, otwarty program **MuseScore Studio**:
> - Pobierz MuseScore Studio (Windows / macOS / Linux): [musescore.org/pl/download](https://musescore.org/pl/download)
>
> *(Bez MuseScore aplikacja nadal wygeneruje pliki `.musicxml` oraz `.mid`, ale nie wyrenderuje automatycznie `.pdf`).*

---

## Opis programu

**Nuty** to lokalna aplikacja desktopowa (Windows 10/11 i Linux) z interfejsem graficznym, która zamienia nagrania muzyczne (`MP3`, `WAV`, `FLAC`, `OGG`, `M4A`), gotowe pliki `MIDI` oraz linki **YouTube** w gotowy zapis nutowy w formacie **PDF** oraz **MusicXML** (do ewentualnych ręcznych poprawek w MuseScore).

Wszystkie modele AI działają **lokalnie na komputerze użytkownika** — automatycznie wykorzystują kartę graficzną **NVIDIA (CUDA)**, a w razie jej braku działają również na procesorze (**CPU**).

---

## Główne funkcje

- **Obsługiwane źródła:** pliki audio (`MP3`, `WAV`, `FLAC`, `OGG`, `M4A`), pliki `MIDI` (`.mid`/`.midi`) oraz bezpośrednie linki **YouTube**.
- **7 instrumentów + tryb „Wszystkie instrumenty (pełna partytura)”:**
  - **Pianino**, **Wokal**, **Gitara**, **Bas**, **Skrzypce**, **Dęte / Saksofon**, **Perkusja** — oraz tryb **Wszystkie instrumenty** (jednorazowa 6-stemowa separacja `BS-RoFormer-SW`, automatyczne pomijanie pustych ścieżek, osobne nuty dla każdego instrumentu + jedna zsynchronizowana partytura PDF/MusicXML/MIDI!).
- **3 tryby wyrównywania rytmu i metrum (`Automatyczne`, `4/4`, `3/4`, `6/8`, `2/4`):**
  1. **Równy puls (PLL Zero-Drift)** — usuwa dryf tempa w żywych nagraniach (pop, rock, filmowa),
  2. **Klasyka / Rubato (`MIDI2ScoreTransformer`)** — model Transformer (ISMIR 2024) do utworów klasycznych ze swobodnym tempem i rubato,
  3. **Standardowy** — stała siatka BPM + automatyczne obcinanie ciszy początkowej.
- **3 metody podziału nut pianina na prawą i lewą rękę:**
  1. **Model AI (BiLSTM + Transformer)** — wytrenowany na >30 tys. partytur fortepianowych,
  2. **Algorytm Viterbi** — optymalizacja ergonomii dłoni,
  3. **Stały próg (np. `C4`, `C3`)** — z automatycznym pilnowaniem rozpiętości oktawy w obu rękach.
- **Separacja ścieżek z pełnego miksu (BS-RoFormer):** wycinanie wybranego instrumentu z nagrań wieloinstrumentalnych + opcja zapisu obu plików audio (przed i po izolacji).
- **Renowacja starych/zaszumionych nagrań (np. z płyt winylowych):** odszumianie (De-Noise), usuwanie pogłosu (De-Reverb) oraz automatyczna korekta stroju do `A4 = 440 Hz`.
- **Symbole akordów nad pięciolinią:** opcjonalne automatyczne wykrywanie i dopisywanie akordów.

---

## Z jakich modeli i narzędzi korzysta program

| Zastosowanie | Model / Narzędzie | Źródło |
| --- | --- | --- |
| Transkrypcja pianina (Audio → MIDI) | **Transkun v2** (Transformer + Semi-CRF) | [github.com/Yujia-Yan/Transkun](https://github.com/Yujia-Yan/Transkun) |
| Zapis klasyczny / Rubato (MIDI → XML) | **MIDI2ScoreTransformer** (RoFormer, ISMIR 2024) | [github.com/TimFelixBeyer/MIDI2ScoreTransformer](https://github.com/TimFelixBeyer/MIDI2ScoreTransformer) |
| Podział na prawą i lewą rękę | **Piano Hand Assignment** (BiLSTM + Transformer) | [github.com/haveyouwantto/piano-hand-assignment](https://github.com/haveyouwantto/piano-hand-assignment) |
| Transkrypcja wokalu | **SOME** (Singing-Oriented MIDI Extractor) + **TorchFCPE** | [github.com/openvpi/SOME](https://github.com/openvpi/SOME) |
| Transkrypcja skrzypiec | **TorchFCPE** + detekcja smyczkowania | [github.com/CNChTu/FCPE](https://github.com/CNChTu/FCPE) |
| Transkrypcja gitary | **GAPS CRNN** (`hf_midi_transcription`) + Basic Pitch | [github.com/xavriley/hf_midi_transcription](https://github.com/xavriley/hf_midi_transcription) |
| Transkrypcja basu i dętych | **FiloBass CRNN** & **FiloSax CRNN** (`hf_midi_transcription`) | [github.com/xavriley/hf_midi_transcription](https://github.com/xavriley/hf_midi_transcription) |
| Transkrypcja perkusji | **ADTOF Frame_RNN** (`ADTOF-pytorch`, 2023) | [github.com/xavriley/ADTOF-pytorch](https://github.com/xavriley/ADTOF-pytorch) |
| Separacja instrumentów (6-stem / wokal) | **BS-RoFormer-SW** & **BS-RoFormer Vocals** (`audio-separator`) | [github.com/nomadkaraoke/python-audio-separator](https://github.com/nomadkaraoke/python-audio-separator) |
| Renowacja nagrań (De-Noise / De-Reverb) | **Mel-Band RoFormer De-Noise** & **BS-RoFormer De-Reverb** | [github.com/nomadkaraoke/python-audio-separator](https://github.com/nomadkaraoke/python-audio-separator) |
| Skład nut (MusicXML + PDF) | **MuseScore Studio** + **music21** | [musescore.org/pl/download](https://musescore.org/pl/download) |
| Pobieranie audio z YouTube | **yt-dlp** | [github.com/yt-dlp/yt-dlp](https://github.com/yt-dlp/yt-dlp) |
| Interfejs graficzny i audio | **CustomTkinter**, **PyTorch**, **FFmpeg**, **librosa** | Open-Source |

---

## Instalacja na Windowsie (10 / 11)

1. Zainstaluj darmowy **[MuseScore Studio](https://musescore.org/pl/download)**.
2. Uruchom instalator **`NutySetup.exe`**:
   - sam pobiera przenośne `uv`, Pythona 3.11, `ffmpeg` oraz PyTorch (automatycznie wykrywa kartę **NVIDIA CUDA** lub instaluje wersję **CPU**),
   - nie wymaga kompilatora C/C++ ani ręcznej instalacji Pythona.
3. **Odinstalowanie:** przez **Ustawienia Windows → Aplikacje → Nuty** albo skrót **Odinstaluj Nuty** w Menu Start.

---

## Uruchomienie na Linuxie

1. Zainstaluj `ffmpeg` oraz **[MuseScore Studio](https://musescore.org/pl/download)** (np. na Debian/Ubuntu: `sudo apt install ffmpeg musescore3` lub AppImage MuseScore 4).
2. Pobierz repozytorium i uruchom jednym poleceniem:
   ```bash
   git clone https://github.com/alternator0/nuty.git
   cd nuty
   ./nuty.sh
   ```
   - Przy **pierwszym uruchomieniu** skrypt `./nuty.sh` sam pobierze `uv`, stworzy środowisko Python 3.11, wykryje kartę NVIDIA (CUDA) lub zainstaluje lekką wersję CPU i uruchomi aplikację GUI (bez potrzeby kompilatora C/C++).
   - Kolejne uruchomienia (`./nuty.sh`) otwierają program od razu.
   - Aby przeinstalować środowisko od zera: `./nuty.sh --reinstall`.

---

## Autor i kontakt

- **Autor:** Konrad Frączek
- **Kontakt:** konrad.fraczek@protonmail.com
- **Repozytorium:** [github.com/alternator0/nuty](https://github.com/alternator0/nuty)
- **Licencja:** MIT (zobacz plik [LICENSE](LICENSE))
