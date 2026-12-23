# Nuty

Lokalna aplikacja zamieniająca nagrania audio (`MP3`, `WAV`, `FLAC`, `OGG`, `M4A`), pliki `MIDI` oraz linki **YouTube** na nuty w formacie **PDF**, **MusicXML** i **MuseScore (`.mscz`)**. Wszystko działa lokalnie (NVIDIA CUDA lub CPU).

> [!IMPORTANT]
> Do generowania plików **PDF** i edycji nut wymagany jest darmowy program **[MuseScore Studio](https://musescore.org/pl/download)**.

## Funkcje

- **Instrumenty:** pianino, wokal, gitara, bas, skrzypce, dęte/saksofon, perkusja oraz tryb **Wszystkie instrumenty** (pełna partytura, także z opcjonalnym silnikiem **MuScriptor AI** do orkiestry).
- **Tabulatury (TAB):** dla gitary i basu (nuty, samo TAB lub nuty + TAB).
- **Pianino:** podział na prawą i lewą rękę (AI, Viterbi lub stały próg) oraz tryb klasyczny / rubato.
- **Separacja i renowacja:** wycinanie instrumentu z pełnego miksu, odszumianie, usuwanie pogłosu i korekta stroju do 440 Hz.
- **Dodatki:** automatyczne wyrównanie rytmu, wykrywanie akordów nad pięciolinią, zapis MIDI i wyodrębnionego audio.

## Instalacja (Windows 10 / 11)

1. Zainstaluj **[MuseScore Studio](https://musescore.org/pl/download)**.
2. Pobierz i uruchom **`NutySetup.exe`** z zakładki **Releases** — instalator sam skonfiguruje środowisko i wykryje kartę NVIDIA (lub tryb CPU).

## Uruchomienie (Linux)

Wymagane: `ffmpeg` oraz **[MuseScore Studio](https://musescore.org/pl/download)** (`sudo apt install ffmpeg musescore3`).

```bash
git clone https://github.com/alternator0/nuty.git
cd nuty
./nuty.sh
```

## Wykorzystane modele

- **Orkiestra / Wieloinstrumentalny (opcjonalnie):** [MuScriptor](https://github.com/muscriptor/muscriptor) *(licencja modelu: CC BY-NC 4.0, wymaga darmowego tokena Hugging Face)* + MIT AST AudioSet
- **Pianino:** [Transkun v2](https://github.com/Yujia-Yan/Transkun), [MIDI2ScoreTransformer](https://github.com/TimFelixBeyer/MIDI2ScoreTransformer), [Piano Hand Assignment](https://github.com/haveyouwantto/piano-hand-assignment)
- **Wokal i skrzypce:** [SOME](https://github.com/openvpi/SOME), [TorchFCPE](https://github.com/CNChTu/FCPE)
- **Gitara, bas, dęte:** [hf_midi_transcription](https://github.com/xavriley/hf_midi_transcription) (GAPS, FiloBass, FiloSax), Basic Pitch
- **Perkusja:** [ADTOF-pytorch](https://github.com/xavriley/ADTOF-pytorch)
- **Separacja i renowacja:** [audio-separator](https://github.com/nomadkaraoke/python-audio-separator) (BS-RoFormer, Mel-Band RoFormer)
- **Narzędzia:** [MuseScore Studio](https://musescore.org/pl/download), [yt-dlp](https://github.com/yt-dlp/yt-dlp), FFmpeg, PyTorch

## Kontakt i licencja

- **Autor:** Konrad Frączek — konrad.fraczek@protonmail.com
- **Licencja:** MIT ([LICENSE](LICENSE))
