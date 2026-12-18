"""Cross-platform audio/MIDI/YouTube -> MusicXML + PDF pipeline for Nuty AI."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import librosa
import numpy as np
import soundfile as sf
import torch

from app.core.drum_transcriber import transcribe_drums
from app.core.melody_transcriber import (
    transcribe_bass_filobass,
    transcribe_guitar_gaps,
    transcribe_melody_fcpe,
    transcribe_vocals_some,
    transcribe_winds_filosax,
)
from app.core.sheet_builder import build_full_score_musicxml, midi_to_musicxml, render_pdf


APP_ROOT = Path(__file__).resolve().parents[2]
if sys.platform == "win32":
    ROFORMER_MODELS_DIR = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "Nuty" / "models" / "audio_separator"
else:
    ROFORMER_MODELS_DIR = Path.home() / ".cache" / "nuty" / "models" / "audio_separator"

ROFORMER_6STEM_MODEL = "BS-Roformer-SW.ckpt"
ROFORMER_VOCALS_MODEL = "model_bs_roformer_ep_317_sdr_12.9755.ckpt"
ROFORMER_DENOISE_MODEL = "denoise_mel_band_roformer_aufr33_sdr_27.9959.ckpt"
ROFORMER_DEREVERB_MODEL = "deverb_bs_roformer_8_384dim_10depth.ckpt"

ROFORMER_STEM_MAP = {
    "piano": "piano",
    "vocals": "vocals",
    "drums": "drums",
    "guitar": "guitar",
    "bass": "bass",
    "violin": "other",
    "winds": "other",
}

ALL_STEM_ORDER = [
    ("piano", "piano"),
    ("vocals", "vocals"),
    ("guitar", "guitar"),
    ("bass", "bass"),
    ("winds", "other"),
    ("drums", "drums"),
]

BASIC_PITCH_PRESETS = {
    "vocals": {"onset_threshold": 0.55, "frame_threshold": 0.35, "minimum_note_length": 100.0, "minimum_frequency": 80.0, "maximum_frequency": 1200.0},
    "violin": {"onset_threshold": 0.50, "frame_threshold": 0.35, "minimum_note_length": 80.0, "minimum_frequency": 196.0, "maximum_frequency": 3520.0},
    "guitar": {"onset_threshold": 0.50, "frame_threshold": 0.30, "minimum_note_length": 60.0, "minimum_frequency": 82.0, "maximum_frequency": 1320.0},
}


@dataclass
class JobConfig:
    source: str
    output_base_dir: Path
    instrument: str = "piano"
    separate: bool = False
    restore: bool = False
    title: str = ""
    composer: str = ""
    hand_split: str = "ai"
    split_pitch: str = "C4"
    time_sig: str = "auto"
    rhythm_mode: str = "pll"
    trim_silence: bool = True
    tab_mode: str = "notation"
    bpm: Optional[float] = None
    add_chords: bool = False
    use_muscriptor: bool = False
    muscriptor_size: str = "auto"
    keep_midi: bool = True
    keep_audio: bool = False
    device: str = "auto"


@dataclass
class JobResult:
    output_dir: Path
    musicxml_path: Path
    pdf_path: Optional[Path]
    pdf_message: str
    midi_path: Optional[Path]
    saved_audios: list[Path]
    split_info: str


def _subprocess_flags() -> int:
    if sys.platform == "win32":
        return getattr(subprocess, "CREATE_NO_WINDOW", 0)
    return 0


def find_ffmpeg() -> Optional[str]:
    """Locate ffmpeg in local app bin/ folder (Windows portable) or system PATH."""
    local_bin = APP_ROOT / "bin"
    for name in ("ffmpeg.exe", "ffmpeg"):
        candidate = local_bin / name
        if candidate.exists():
            return str(candidate)
    return shutil.which("ffmpeg")


def _find_venv_tool(name: str) -> str:
    scripts_dir = Path(sys.executable).parent
    for suffix in (".exe", ""):
        cand = scripts_dir / f"{name}{suffix}"
        if cand.exists():
            return str(cand)
    return shutil.which(name) or name


def sanitize_filename(title: str) -> str:
    cleaned = title.strip()
    if not cleaned:
        return f"nuty_{datetime.now().strftime('%Y-%m-%d_%H%M')}"
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "", cleaned)
    cleaned = re.sub(r"\s+", "_", cleaned).strip("._")
    return cleaned or f"nuty_{datetime.now().strftime('%Y-%m-%d_%H%M')}"


def is_url(source: str) -> bool:
    low = source.strip().lower()
    return low.startswith("http://") or low.startswith("https://")


def resolve_device(device_arg: str) -> str:
    if device_arg == "cpu":
        return "cpu"
    if device_arg == "cuda":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return "cuda" if torch.cuda.is_available() else "cpu"


class JobCancelledError(Exception):
    """Raised when the user cancels a running transcription job."""


def _check_cancel(cancel_event: Optional[threading.Event]) -> None:
    if cancel_event is not None and cancel_event.is_set():
        raise JobCancelledError("Przerwano przez użytkownika.")


def _kill_process_tree(proc: subprocess.Popen) -> None:
    """Terminate a subprocess and all its children cleanly on Windows and Linux."""
    if proc.poll() is not None:
        return
    if sys.platform == "win32":
        try:
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                capture_output=True,
                creationflags=_subprocess_flags(),
                timeout=5,
            )
            return
        except Exception:
            pass
    proc.terminate()
    try:
        proc.wait(timeout=3)
    except subprocess.TimeoutExpired:
        proc.kill()


def _run_cancellable(
    cmd: list[str],
    cancel_event: Optional[threading.Event] = None,
    env: Optional[dict] = None,
) -> subprocess.CompletedProcess:
    """Run a subprocess with temp-file output (zero pipe deadlocks) and instant cancellation."""
    with tempfile.TemporaryFile(mode="w+", encoding="utf-8", errors="replace") as f_out, \
         tempfile.TemporaryFile(mode="w+", encoding="utf-8", errors="replace") as f_err:
        proc = subprocess.Popen(
            cmd,
            stdout=f_out,
            stderr=f_err,
            env=env,
            creationflags=_subprocess_flags(),
        )
        try:
            while proc.poll() is None:
                if cancel_event is not None and cancel_event.is_set():
                    _kill_process_tree(proc)
                    raise JobCancelledError("Przerwano przez użytkownika.")
                time.sleep(0.12)
            f_out.seek(0)
            f_err.seek(0)
            return subprocess.CompletedProcess(cmd, proc.returncode, f_out.read(), f_err.read())
        except JobCancelledError:
            raise
        except Exception:
            _kill_process_tree(proc)
            raise


def run_pipeline(
    cfg: JobConfig,
    log: Callable[[str], None] = print,
    progress: Callable[[float], None] = lambda _: None,
    cancel_event: Optional[threading.Event] = None,
) -> JobResult:
    """Execute the full transcription pipeline with progress, log & cancellation support."""
    _check_cancel(cancel_event)
    source_str = cfg.source.strip()
    source_is_url = is_url(source_str)
    input_path: Optional[Path] = None
    from_midi = False

    if not source_is_url:
        input_path = Path(source_str).expanduser().resolve()
        if not input_path.exists():
            raise FileNotFoundError(f"Plik nie istnieje: {input_path}")
        from_midi = input_path.suffix.lower() in {".mid", ".midi"}

    base_name = sanitize_filename(cfg.title)
    output_dir = cfg.output_base_dir.expanduser().resolve() / base_name
    output_dir.mkdir(parents=True, exist_ok=True)

    musicxml_out = output_dir / f"{base_name}.musicxml"
    pdf_out = output_dir / f"{base_name}.pdf"
    midi_out = output_dir / f"{base_name}.mid"

    device = resolve_device(cfg.device)
    gpu_label = torch.cuda.get_device_name(0) if device == "cuda" else "CPU"
    log(f"Urządzenie obliczeniowe: {gpu_label}")
    log(f"Folder wynikowy: {output_dir}")
    progress(0.05)

    # Ensure local bin/ is on PATH for ffmpeg/ffprobe used by yt-dlp & audio-separator
    local_bin = APP_ROOT / "bin"
    if local_bin.exists():
        os.environ["PATH"] = str(local_bin) + os.pathsep + os.environ.get("PATH", "")

    saved_audios: list[Path] = []
    saved_midi: Optional[Path] = None

    with tempfile.TemporaryDirectory(prefix="nuty_work_") as tmp:
        tmp_dir = Path(tmp)

        if from_midi and input_path is not None:
            tmp_midi = input_path
            target_wav = None
            progress(0.55)
        else:
            if source_is_url:
                _check_cancel(cancel_event)
                log("Pobieranie audio z linku (yt-dlp)...")
                ffmpeg_path = find_ffmpeg()
                out_tmpl = str(tmp_dir / "downloaded.%(ext)s")
                base_cmd = [
                    sys.executable, "-m", "yt_dlp",
                    "--no-playlist",
                    "--force-ipv4",
                    "--retries", "3",
                    "--fragment-retries", "3",
                    "-f", "bestaudio/best",
                    "--no-warnings",
                ]
                if ffmpeg_path:
                    base_cmd.extend(["--ffmpeg-location", str(Path(ffmpeg_path).parent)])

                # Try default yt-dlp client first, then fallback player clients if YouTube returns 403
                strategies = [
                    [],
                    ["--extractor-args", "youtube:player_client=tv_embedded,android_vr,web_safari"],
                    ["--extractor-args", "youtube:player_client=android_vr,android,ios,web"],
                    ["--extractor-args", "youtube:player_client=mweb,ios"],
                ]
                last_err = ""
                downloaded_ok = False
                for idx, extra_args in enumerate(strategies):
                    _check_cancel(cancel_event)
                    for stale in tmp_dir.glob("downloaded*"):
                        try:
                            stale.unlink()
                        except Exception:
                            pass
                    if idx > 0:
                        log(f"Ponawiam pobieranie z innym klientem YouTube (próba {idx + 1}/{len(strategies)})...")
                    cmd = [*base_cmd, *extra_args, "-o", out_tmpl, source_str]
                    res = _run_cancellable(cmd, cancel_event=cancel_event)
                    matches = [p for p in tmp_dir.glob("downloaded*") if not p.name.endswith(".part")]
                    if res.returncode == 0 and matches:
                        raw_audio = matches[0]
                        downloaded_ok = True
                        break
                    last_err = res.stderr.strip() or res.stdout.strip()

                if not downloaded_ok:
                    raise RuntimeError(f"Błąd pobierania yt-dlp: {last_err}")
            else:
                assert input_path is not None
                raw_audio = input_path

            _check_cancel(cancel_event)
            progress(0.12)
            log("Konwertowanie audio do WAV 44.1 kHz...")
            wav_path = tmp_dir / "input.wav"
            ffmpeg = find_ffmpeg()
            converted = False
            if ffmpeg:
                r = _run_cancellable(
                    [ffmpeg, "-y", "-v", "error", "-i", str(raw_audio), "-ar", "44100", "-ac", "2", str(wav_path)],
                    cancel_event=cancel_event,
                )
                converted = r.returncode == 0 and wav_path.exists()
            if not converted:
                y, sr = librosa.load(str(raw_audio), sr=44100, mono=False)
                if y.ndim == 1:
                    y = y[None, :]
                sf.write(str(wav_path), y.T, sr)

            pre_sep_wav = wav_path
            if cfg.restore:
                _check_cancel(cancel_event)
                progress(0.20)
                pre_sep_wav = _run_restore(wav_path, tmp_dir, log)

            # --- FULL BAND / ALL INSTRUMENTS MODE ---
            if cfg.instrument == "all":
                _check_cancel(cancel_event)
                progress(0.32)
                if cfg.use_muscriptor:
                    import numpy as np
                    import soundfile as sf
                    from app.core.muscriptor_engine import transcribe_all_muscriptor
                    from app.core.sheet_builder import find_musescore, _postprocess_musicxml

                    def _sep_piano(in_wav: Path) -> tuple[Path, Path]:
                        smap = _run_separation_all_stems(in_wav, tmp_dir / "sep_piano_musc")
                        p_w = smap["piano"]
                        acc = None
                        sr_s = 44100
                        for k_s, p_s in smap.items():
                            if k_s == "piano" or not p_s.exists():
                                continue
                            d_s, sr_s = sf.read(str(p_s), always_2d=True)
                            if acc is None:
                                acc = d_s.astype(np.float64)
                            else:
                                ml = min(len(acc), len(d_s))
                                acc = acc[:ml] + d_s[:ml].astype(np.float64)
                        no_p = tmp_dir / "no_piano.wav"
                        if acc is not None:
                            pk = float(np.max(np.abs(acc)))
                            if pk > 0.98:
                                acc = acc * (0.98 / pk)
                            sf.write(str(no_p), acc.astype(np.float32), sr_s)
                        return p_w, no_p

                    if cfg.keep_audio:
                        b_out = output_dir / f"{base_name}_przed_izolacja.wav"
                        shutil.copy2(pre_sep_wav, b_out)
                        saved_audios.append(b_out)

                    tmp_full_mid = tmp_dir / "muscriptor_all.mid"
                    stems_dir = (output_dir / "stems_midi") if cfg.keep_midi else None
                    _, summary = transcribe_all_muscriptor(
                        orig_wav=pre_sep_wav,
                        midi_out=tmp_full_mid,
                        stems_out_dir=stems_dir,
                        separate_piano_fn=_sep_piano,
                        device=device,
                        model_size=cfg.muscriptor_size,
                        log=log,
                    )
                    if cfg.keep_midi and tmp_full_mid.exists():
                        shutil.copy2(tmp_full_mid, midi_out)
                        saved_midi = midi_out

                    _check_cancel(cancel_event)
                    progress(0.84)
                    inst_summary_str = ", ".join(f"{k} ({v})" for k, v in summary.items())
                    log(f"MuScriptor rozpisał: {inst_summary_str}")
                    ms = find_musescore()
                    if ms:
                        import subprocess as _sp
                        env = os.environ.copy()
                        if sys.platform != "win32":
                            env["QT_QPA_PLATFORM"] = "offscreen"
                        _sp.run(
                            [ms, "-o", str(musicxml_out), str(tmp_full_mid)],
                            check=True,
                            stdout=_sp.DEVNULL,
                            stderr=_sp.DEVNULL,
                            env=env,
                        )
                        if musicxml_out.exists():
                            _postprocess_musicxml(
                                musicxml_out,
                                title=cfg.title.strip(),
                                composer=cfg.composer.strip(),
                                is_piano=False,
                                bpm=cfg.bpm or 120.0,
                                add_chords=cfg.add_chords,
                            )
                    else:
                        import music21
                        sc = music21.converter.parse(str(tmp_full_mid))
                        sc.write("musicxml", fp=str(musicxml_out))

                    _check_cancel(cancel_event)
                    progress(0.92)
                    log("Renderowanie wspólnej partytury PDF...")
                    pdf_ok, pdf_msg = render_pdf(musicxml_out, pdf_out)
                    if pdf_ok:
                        log(f"Zapisano PDF: {pdf_out.name} ({pdf_msg})")
                    else:
                        log(f"Uwaga PDF: {pdf_msg}")
                    progress(1.0)
                    return JobResult(
                        output_dir=output_dir,
                        musicxml_path=musicxml_out,
                        pdf_path=pdf_out if pdf_ok else None,
                        pdf_message=pdf_msg,
                        midi_path=saved_midi,
                        saved_audios=saved_audios,
                        split_info=f"MuScriptor ({cfg.muscriptor_size}) + AST AudioSet",
                    )

                log("Tryb WSZYSTKIE INSTRUMENTY: separacja 6-stemowa (BS-RoFormer-SW)...")
                stems_map = _run_separation_all_stems(pre_sep_wav, tmp_dir / "sep_all")
                if cfg.keep_audio:
                    b_out = output_dir / f"{base_name}_przed_izolacja.wav"
                    shutil.copy2(pre_sep_wav, b_out)
                    saved_audios.append(b_out)
                    for st_key, st_wav in stems_map.items():
                        a_out = output_dir / f"{base_name}_stem_{st_key}.wav"
                        shutil.copy2(st_wav, a_out)
                        saved_audios.append(a_out)

                active_tracks: list[tuple[str, Path]] = []
                total_stems = len(ALL_STEM_ORDER)
                for idx_s, (inst_name, stem_key) in enumerate(ALL_STEM_ORDER):
                    _check_cancel(cancel_event)
                    progress(0.40 + 0.38 * (idx_s / max(total_stems, 1)))
                    stem_wav = stems_map.get(stem_key)
                    if stem_wav is None or not stem_wav.exists():
                        continue
                    if not _is_stem_active(stem_wav):
                        log(f"  Pomijam ścieżkę '{inst_name}' (cisza / brak instrumentu w nagraniu).")
                        continue
                    inst_mid = tmp_dir / f"track_{inst_name}.mid"
                    try:
                        _transcribe_single_instrument(
                            inst_name, stem_wav, inst_mid, device, log, cancel_event
                        )
                        if inst_mid.exists() and inst_mid.stat().st_size > 0:
                            active_tracks.append((inst_name, inst_mid))
                            if cfg.keep_midi:
                                per_mid = output_dir / f"{base_name}_{inst_name}.mid"
                                shutil.copy2(inst_mid, per_mid)
                            # Also save individual MusicXML per instrument
                            per_xml = output_dir / f"{base_name}_{inst_name}.musicxml"
                            try:
                                midi_to_musicxml(
                                    midi_path=inst_mid,
                                    musicxml_path=per_xml,
                                    instrument_name=inst_name,
                                    title=f"{cfg.title.strip()} ({inst_name})" if cfg.title.strip() else inst_name,
                                    composer=cfg.composer.strip(),
                                    bpm=cfg.bpm,
                                    audio_path=pre_sep_wav,
                                    time_sig=cfg.time_sig,
                                    split_pitch=cfg.split_pitch,
                                    hand_split=cfg.hand_split,
                                    device=device,
                                    add_chords=(cfg.add_chords and inst_name != "drums"),
                                    rhythm_mode=cfg.rhythm_mode,
                                    trim_silence=cfg.trim_silence,
                                    log=log,
                                )
                            except Exception as exc_part:
                                log(f"  Uwaga: nie zapisano osobnego XML dla {inst_name}: {exc_part}")
                    except JobCancelledError:
                        raise
                    except Exception as exc_t:
                        log(f"  Uwaga: transkrypcja '{inst_name}' nie powiodła się ({exc_t}).")

                if not active_tracks:
                    raise RuntimeError("Nie wykryto żadnych aktywnych instrumentów w tym nagraniu.")

                _check_cancel(cancel_event)
                progress(0.82)
                log(f"Łączenie {len(active_tracks)} instrumentów w wspólną partyturę...")
                _, split_info = build_full_score_musicxml(
                    tracks=active_tracks,
                    musicxml_path=musicxml_out,
                    combined_midi_path=(midi_out if cfg.keep_midi else None),
                    title=cfg.title.strip(),
                    composer=cfg.composer.strip(),
                    bpm=cfg.bpm,
                    audio_path=pre_sep_wav,
                    time_sig=cfg.time_sig,
                    rhythm_mode=cfg.rhythm_mode,
                    trim_silence=cfg.trim_silence,
                    add_chords=cfg.add_chords,
                )
                if cfg.keep_midi and midi_out.exists():
                    saved_midi = midi_out
                if split_info:
                    log(f"Zapis nutowy: {split_info}")

                _check_cancel(cancel_event)
                progress(0.92)
                log("Renderowanie wspólnej partytury PDF...")
                pdf_ok, pdf_msg = render_pdf(musicxml_out, pdf_out)
                if pdf_ok:
                    log(f"Zapisano PDF ({pdf_msg}): {pdf_out.name}")
                else:
                    log(f"Uwaga — nie wygenerowano PDF: {pdf_msg}")

                progress(1.0)
                log("Gotowe!")
                return JobResult(
                    output_dir=output_dir,
                    musicxml_path=musicxml_out,
                    pdf_path=pdf_out if pdf_ok else None,
                    pdf_message=pdf_msg,
                    midi_path=saved_midi,
                    saved_audios=saved_audios,
                    split_info=split_info,
                )

            target_wav = pre_sep_wav
            if cfg.separate:
                _check_cancel(cancel_event)
                progress(0.38)
                target_wav = _run_separation(pre_sep_wav, cfg.instrument, tmp_dir, log)

            if cfg.keep_audio:
                if cfg.separate:
                    b_out = output_dir / f"{base_name}_przed_izolacja.wav"
                    a_out = output_dir / f"{base_name}_po_izolacji_{cfg.instrument}.wav"
                    shutil.copy2(pre_sep_wav, b_out)
                    shutil.copy2(target_wav, a_out)
                    saved_audios.extend([b_out, a_out])
                elif cfg.restore:
                    b_out = output_dir / f"{base_name}_przed_renowacja.wav"
                    a_out = output_dir / f"{base_name}_po_renowacji.wav"
                    shutil.copy2(wav_path, b_out)
                    shutil.copy2(target_wav, a_out)
                    saved_audios.extend([b_out, a_out])
                else:
                    s_out = output_dir / f"{base_name}_audio.wav"
                    shutil.copy2(target_wav, s_out)
                    saved_audios.append(s_out)

            _check_cancel(cancel_event)
            progress(0.55)
            tmp_midi = tmp_dir / "transcribed.mid"
            if cfg.use_muscriptor:
                from app.core.muscriptor_engine import transcribe_single_muscriptor
                transcribe_single_muscriptor(
                    target_wav,
                    tmp_midi,
                    cfg.instrument,
                    device=device,
                    model_size=cfg.muscriptor_size,
                    log=log,
                )
            else:
                _transcribe_single_instrument(cfg.instrument, target_wav, tmp_midi, device, log, cancel_event)

            if cfg.keep_midi:
                shutil.copy2(tmp_midi, midi_out)
                saved_midi = midi_out

        _check_cancel(cancel_event)
        progress(0.78)
        log("Budowanie zapisu nutowego (MusicXML, podział rąk, akordy)...")
        _, split_info = midi_to_musicxml(
            midi_path=tmp_midi,
            musicxml_path=musicxml_out,
            instrument_name=cfg.instrument,
            title=cfg.title.strip(),
            composer=cfg.composer.strip(),
            bpm=cfg.bpm,
            audio_path=target_wav,
            time_sig=cfg.time_sig,
            split_pitch=cfg.split_pitch,
            hand_split=cfg.hand_split,
            device=device,
            add_chords=cfg.add_chords,
            rhythm_mode=cfg.rhythm_mode,
            trim_silence=cfg.trim_silence,
            tab_mode=cfg.tab_mode,
            log=log,
        )
        if split_info:
            log(f"Zapis nutowy: {split_info}")

        _check_cancel(cancel_event)
        progress(0.90)
        log("Renderowanie pliku PDF...")
        pdf_ok, pdf_msg = render_pdf(musicxml_out, pdf_out)
        if pdf_ok:
            log(f"Zapisano PDF ({pdf_msg}): {pdf_out.name}")
        else:
            log(f"Uwaga — nie wygenerowano PDF: {pdf_msg}")

        progress(1.0)
        log("Gotowe!")

        return JobResult(
            output_dir=output_dir,
            musicxml_path=musicxml_out,
            pdf_path=pdf_out if pdf_ok else None,
            pdf_message=pdf_msg,
            midi_path=saved_midi,
            saved_audios=saved_audios,
            split_info=split_info,
        )


def _is_stem_active(wav_path: Path) -> bool:
    """Return True if a separated stem contains meaningful musical energy (not silence/bleed)."""
    try:
        y, _ = librosa.load(str(wav_path), sr=16000, mono=True)
        if len(y) == 0:
            return False
        rms = float(np.sqrt(np.mean(y ** 2)))
        peak = float(np.max(np.abs(y)))
        return rms >= 0.008 and peak >= 0.03
    except Exception:
        return True


def _run_separation_all_stems(wav_path: Path, out_dir: Path) -> dict[str, Path]:
    """Run BS-RoFormer-SW (6-stem) once and return dict mapping stem keyword -> WAV path."""
    from audio_separator.separator import Separator

    ROFORMER_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    separator = Separator(
        output_dir=str(out_dir),
        output_format="WAV",
        model_file_dir=str(ROFORMER_MODELS_DIR),
        log_level=40,
    )
    separator.load_model(model_filename=ROFORMER_6STEM_MODEL)
    output_files = separator.separate(str(wav_path))
    resolved = [Path(f) if Path(f).is_absolute() else (out_dir / f) for f in output_files]

    stems: dict[str, Path] = {}
    for kw in ("piano", "vocals", "drums", "guitar", "bass", "other"):
        for p in resolved:
            if f"({kw})" in p.name.lower() or kw in p.name.lower():
                stems[kw] = p
                break
    return stems


def _transcribe_single_instrument(
    instrument: str,
    target_wav: Path,
    out_midi: Path,
    device: str,
    log: Callable[[str], None],
    cancel_event: Optional[threading.Event] = None,
) -> None:
    """Dispatch audio-to-MIDI transcription to the dedicated SOTA model for each instrument."""
    if instrument == "piano":
        log(f"Transkrypcja pianina (Transkun v2) na {device.upper()}...")
        transkun_bin = _find_venv_tool("transkun")
        res = _run_cancellable(
            [transkun_bin, str(target_wav), str(out_midi), "--device", device],
            cancel_event=cancel_event,
        )
        if res.returncode != 0 or not out_midi.exists():
            raise RuntimeError(f"Błąd Transkun: {res.stderr.strip()}")
    elif instrument == "drums":
        log(f"Transkrypcja perkusji (ADTOF Frame_RNN) na {device.upper()}...")
        _, eng = transcribe_drums(target_wav, out_midi, device=device, log=log)
        log(f"Silnik perkusyjny: {eng}")
    elif instrument == "vocals":
        log(f"Transkrypcja wokalu (SOME Conformer) na {device.upper()}...")
        try:
            transcribe_vocals_some(target_wav, out_midi, device=device, log=log)
        except Exception as exc:
            log(f"SOME nie powiódł się ({exc}), przełączam na TorchFCPE...")
            try:
                transcribe_melody_fcpe(target_wav, out_midi, instrument="vocals", device=device)
            except Exception as exc2:
                log(f"FCPE nie powiódł się ({exc2}), przełączam na Basic Pitch...")
                _run_basic_pitch(target_wav, out_midi, "vocals")
    elif instrument == "violin":
        log(f"Transkrypcja skrzypiec (TorchFCPE + detekcja smyczkowania) na {device.upper()}...")
        try:
            transcribe_melody_fcpe(target_wav, out_midi, instrument="violin", device=device)
        except Exception as exc:
            log(f"FCPE nie powiódł się ({exc}), przełączam na Basic Pitch...")
            _run_basic_pitch(target_wav, out_midi, "violin")
    elif instrument == "guitar":
        log(f"Transkrypcja gitary (GAPS CRNN) na {device.upper()}...")
        try:
            transcribe_guitar_gaps(target_wav, out_midi, device=device, log=log)
        except Exception as exc:
            log(f"Model gitarowy GAPS nie powiódł się ({exc}), przełączam na Basic Pitch...")
            _run_basic_pitch(target_wav, out_midi, "guitar")
    elif instrument == "bass":
        log(f"Transkrypcja basu (FiloBass CRNN) na {device.upper()}...")
        try:
            transcribe_bass_filobass(target_wav, out_midi, device=device, log=log)
        except Exception as exc:
            log(f"Model basowy FiloBass nie powiódł się ({exc}), przełączam na TorchFCPE...")
            transcribe_melody_fcpe(target_wav, out_midi, instrument="bass", device=device)
    elif instrument == "winds":
        log(f"Transkrypcja instrumentów dętych (FiloSax CRNN) na {device.upper()}...")
        try:
            transcribe_winds_filosax(target_wav, out_midi, device=device, log=log)
        except Exception as exc:
            log(f"Model dęty FiloSax nie powiódł się ({exc}), przełączam na TorchFCPE...")
            transcribe_melody_fcpe(target_wav, out_midi, instrument="winds", device=device)
    else:
        log(f"Transkrypcja ({instrument}) modelem Basic Pitch...")
        _run_basic_pitch(target_wav, out_midi, instrument)


def _run_audio_separator(wav_path: Path, model_filename: str, target_stem_keyword: str, out_dir: Path) -> Path:
    from audio_separator.separator import Separator

    ROFORMER_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    separator = Separator(
        output_dir=str(out_dir),
        output_format="WAV",
        model_file_dir=str(ROFORMER_MODELS_DIR),
        log_level=40,
    )
    separator.load_model(model_filename=model_filename)
    output_files = separator.separate(str(wav_path))
    resolved = [Path(f) if Path(f).is_absolute() else (out_dir / f) for f in output_files]
    kw = target_stem_keyword.lower()
    for p in resolved:
        if f"({kw})" in p.name.lower():
            return p
    for p in resolved:
        if kw in p.name.lower():
            return p
    if resolved:
        return resolved[0]
    raise RuntimeError(f"audio-separator nie wygenerował ścieżki '{target_stem_keyword}'.")


def _run_restore(wav_path: Path, tmp_dir: Path, log: Callable[[str], None]) -> Path:
    log("Renowacja 1/3: Mel-Band RoFormer De-Noise (odszumianie)...")
    denoised = _run_audio_separator(wav_path, ROFORMER_DENOISE_MODEL, "dry", tmp_dir / "restore_denoise")
    log("Renowacja 2/3: BS-RoFormer De-Reverb (usuwanie pogłosu)...")
    dereverbed = _run_audio_separator(denoised, ROFORMER_DEREVERB_MODEL, "noreverb", tmp_dir / "restore_dereverb")

    y_mono, sr_m = librosa.load(str(dereverbed), sr=22050, mono=True)
    tuning_st = float(librosa.estimate_tuning(y=y_mono, sr=sr_m))
    cents = int(round(tuning_st * 100.0))
    if abs(tuning_st) < 0.12:
        log(f"Renowacja 3/3: strój w normie ({cents:+d} centów względem A4=440 Hz).")
        return dereverbed

    log(f"Renowacja 3/3: korekta stroju ({cents:+d} centów → A4=440 Hz)...")
    y_st, sr = sf.read(str(dereverbed), always_2d=True)
    shifted = [librosa.effects.pitch_shift(y_st[:, c].astype(np.float32), sr=sr, n_steps=-tuning_st) for c in range(y_st.shape[1])]
    min_len = min(len(c) for c in shifted)
    out_wav = tmp_dir / "restored_tuned.wav"
    sf.write(str(out_wav), np.column_stack([c[:min_len] for c in shifted]), sr)
    return out_wav


def _run_separation(wav_path: Path, instrument: str, tmp_dir: Path, log: Callable[[str], None]) -> Path:
    stem = ROFORMER_STEM_MAP[instrument]
    model = ROFORMER_VOCALS_MODEL if instrument == "vocals" else ROFORMER_6STEM_MODEL
    label = "BS-RoFormer Vocals" if instrument == "vocals" else "BS-RoFormer-SW (6-stem)"
    log(f"Separacja ścieżek ({label} → {stem})...")
    return _run_audio_separator(wav_path, model, stem, tmp_dir / "sep_out")


def _run_basic_pitch(wav_path: Path, midi_path: Path, instrument: str) -> None:
    import logging

    root_logger = logging.getLogger()
    prev_level = root_logger.level
    root_logger.setLevel(logging.ERROR)
    try:
        import basic_pitch
        from basic_pitch.inference import predict
    finally:
        root_logger.setLevel(prev_level)

    onnx_model = Path(basic_pitch.ICASSP_2022_MODEL_PATH).with_suffix(".onnx")
    model_path = str(onnx_model) if onnx_model.exists() else basic_pitch.ICASSP_2022_MODEL_PATH
    preset = BASIC_PITCH_PRESETS[instrument]
    _, midi_data, _ = predict(
        str(wav_path),
        model_or_model_path=model_path,
        onset_threshold=preset["onset_threshold"],
        frame_threshold=preset["frame_threshold"],
        minimum_note_length=preset["minimum_note_length"],
        minimum_frequency=preset["minimum_frequency"],
        maximum_frequency=preset["maximum_frequency"],
    )
    midi_data.write(str(midi_path))
