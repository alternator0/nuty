"""High-accuracy transcription for vocals (SOME + TorchFCPE), violin (TorchFCPE + bow-onset),
and guitar (hf_midi_transcription GAPS CRNN)."""

from __future__ import annotations

import os
import sys
import urllib.request
import zipfile
from pathlib import Path
from typing import Callable

import librosa
import numpy as np
import pretty_midi
import torch
from scipy.ndimage import median_filter


SOME_ZIP_URL = (
    "https://github.com/openvpi/SOME/releases/download/"
    "v1.0.0-baseline/0119_continuous128_5spk.zip"
)
GUITAR_GAPS_REPO = "xavriley/midi-transcription-models"
GUITAR_GAPS_FILE = "guitar-gaps.pth"
BASS_FILO_FILE = "filobass_20000_iterations.pth"
WINDS_FILO_FILE = "filosax_25k.pth"

PRESETS = {
    "vocals": {
        "f0_min": 75.0,
        "f0_max": 1150.0,
        "threshold": 0.012,
        "min_note_sec": 0.09,
        "onset_delta": 0.35,
        "onset_wait": 16,
        "energy_ratio": 1.45,
        "program": 52,
        "name": "Vocals",
    },
    "violin": {
        "f0_min": 190.0,
        "f0_max": 3200.0,
        "threshold": 0.008,
        "min_note_sec": 0.06,
        "onset_delta": 0.22,
        "onset_wait": 10,
        "energy_ratio": 1.25,
        "program": 40,
        "name": "Violin",
    },
    "bass": {
        "f0_min": 35.0,
        "f0_max": 420.0,
        "threshold": 0.015,
        "min_note_sec": 0.08,
        "onset_delta": 0.28,
        "onset_wait": 12,
        "energy_ratio": 1.35,
        "program": 33,
        "name": "Bass",
    },
    "winds": {
        "f0_min": 130.0,
        "f0_max": 2200.0,
        "threshold": 0.012,
        "min_note_sec": 0.07,
        "onset_delta": 0.28,
        "onset_wait": 12,
        "energy_ratio": 1.35,
        "program": 65,
        "name": "Saxophone",
    },
}


def _models_cache_root() -> Path:
    if sys.platform == "win32":
        return Path(os.environ.get("LOCALAPPDATA", Path.home())) / "Nuty" / "models"
    return Path.home() / ".cache" / "nuty" / "models"


def _ensure_some_checkpoint(log: Callable[[str], None] = print) -> tuple[Path, Path]:
    """Lazy-download SOME V1 baseline checkpoint (~435 MB) and return (ckpt_path, config_path)."""
    cache_dir = _models_cache_root() / "some_vocal"
    cache_dir.mkdir(parents=True, exist_ok=True)

    existing_ckpts = list(cache_dir.rglob("*.ckpt"))
    if existing_ckpts:
        ckpt = existing_ckpts[0]
        cfg = ckpt.with_name("config.yaml")
        if cfg.exists():
            return ckpt, cfg

    log("Pobieranie wag modelu wokalnego SOME (435 MB, jednorazowo)...")
    zip_path = cache_dir / "some_v1.zip.part"
    req = urllib.request.Request(SOME_ZIP_URL, headers={"User-Agent": "Nuty/1.2"})
    with urllib.request.urlopen(req, timeout=240) as resp, open(zip_path, "wb") as f:
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            f.write(chunk)

    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(cache_dir)
    try:
        zip_path.unlink()
    except Exception:
        pass

    ckpts = list(cache_dir.rglob("*.ckpt"))
    if not ckpts:
        raise RuntimeError("Nie znaleziono pliku .ckpt w pobranym archiwum SOME.")
    ckpt = ckpts[0]
    cfg = ckpt.with_name("config.yaml")
    if not cfg.exists():
        raise RuntimeError("Nie znaleziono pliku config.yaml obok checkpointu SOME.")
    log("Pobrano wagi modelu wokalnego SOME.")
    return ckpt, cfg


def transcribe_vocals_some(
    audio_path: Path,
    output_midi: Path,
    device: str = "auto",
    log: Callable[[str], None] = print,
) -> Path:
    """Transcribe singing voice to MIDI using SOME (Singing-Oriented MIDI Extractor)."""
    import yaml

    ckpt_path, cfg_path = _ensure_some_checkpoint(log=log)
    dev = "cuda" if (device == "cuda" or (device == "auto" and torch.cuda.is_available())) else "cpu"

    some_dir = str(Path(__file__).resolve().parent / "some_vocal")
    saved_modules: dict[str, object] = {}
    conflict_prefixes = ("inference", "modules", "utils")
    for mod_name in list(sys.modules.keys()):
        if mod_name in conflict_prefixes or any(mod_name.startswith(p + ".") for p in conflict_prefixes):
            saved_modules[mod_name] = sys.modules.pop(mod_name)

    added_path = False
    if some_dir not in sys.path:
        sys.path.insert(0, some_dir)
        added_path = True

    try:
        from inference.me_infer import MIDIExtractionInference
        from utils.infer_utils import build_midi_file
        from utils.slicer2 import Slicer

        with open(cfg_path, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)

        log(f"Transkrypcja wokalu (SOME Conformer) na {dev.upper()}...")
        infer_ins = MIDIExtractionInference(config=config, model_path=ckpt_path, device=dev)
        sr = int(config.get("audio_sample_rate", 44100))
        waveform, _ = librosa.load(str(audio_path), sr=sr, mono=True)
        if len(waveform) == 0:
            raise ValueError("Plik audio jest pusty.")

        slicer = Slicer(sr=sr, max_sil_kept=1000)
        chunks = slicer.slice(waveform)
        if not chunks:
            chunks = [{"offset": 0.0, "waveform": waveform}]

        midis = infer_ins.infer([c["waveform"] for c in chunks])
        midi_file = build_midi_file([c["offset"] for c in chunks], midis, tempo=120.0)
        midi_file.save(str(output_midi))
        return output_midi
    finally:
        if added_path and some_dir in sys.path:
            sys.path.remove(some_dir)
        for mod_name in list(sys.modules.keys()):
            if mod_name in conflict_prefixes or any(mod_name.startswith(p + ".") for p in conflict_prefixes):
                sys.modules.pop(mod_name, None)
        sys.modules.update(saved_modules)


def _transcribe_hf_midi_model(
    audio_path: Path,
    output_midi: Path,
    hf_instrument: str,
    ckpt_filename: str,
    cache_subdir: str,
    label_pl: str,
    device: str = "auto",
    log: Callable[[str], None] = print,
) -> Path:
    """Generic runner for xavriley/midi-transcription-models (guitar, bass, saxophone)."""
    from hf_midi_transcription import MidiTranscriptionModel
    from huggingface_hub import hf_hub_download

    cache_dir = _models_cache_root() / cache_subdir
    cache_dir.mkdir(parents=True, exist_ok=True)
    ckpt_local = cache_dir / ckpt_filename
    if not (ckpt_local.exists() and ckpt_local.stat().st_size > 20_000_000):
        log(f"Pobieranie wag modelu {label_pl} (~99 MB, jednorazowo)...")
        downloaded = hf_hub_download(
            repo_id=GUITAR_GAPS_REPO,
            filename=ckpt_filename,
            local_dir=str(cache_dir),
        )
        ckpt_local = Path(downloaded)
        log(f"Pobrano wagi modelu {label_pl}.")

    dev = "cuda" if (device == "cuda" or (device == "auto" and torch.cuda.is_available())) else "cpu"
    log(f"Transkrypcja ({label_pl}) na {dev.upper()}...")

    # PyTorch 2.6 defaults weights_only=True; .pth checkpoint needs weights_only=False
    _orig_load = torch.load

    def _patched_load(*args, **kwargs):
        kwargs["weights_only"] = False
        return _orig_load(*args, **kwargs)

    torch.load = _patched_load
    try:
        model = MidiTranscriptionModel(
            instrument=hf_instrument,
            checkpoint_path=str(ckpt_local),
            device=dev,
        )
        model.transcribe(str(audio_path), str(output_midi))
    finally:
        torch.load = _orig_load
    return output_midi


def transcribe_guitar_gaps(
    audio_path: Path,
    output_midi: Path,
    device: str = "auto",
    log: Callable[[str], None] = print,
) -> Path:
    """Transcribe guitar audio using dedicated GAPS CRNN (hf_midi_transcription)."""
    return _transcribe_hf_midi_model(
        audio_path, output_midi, "guitar", GUITAR_GAPS_FILE, "guitar_gaps", "gitary (GAPS CRNN)", device, log
    )


def transcribe_bass_filobass(
    audio_path: Path,
    output_midi: Path,
    device: str = "auto",
    log: Callable[[str], None] = print,
) -> Path:
    """Transcribe electric/acoustic/synth bass using dedicated FiloBass CRNN."""
    return _transcribe_hf_midi_model(
        audio_path, output_midi, "bass", BASS_FILO_FILE, "bass_filo", "basu (FiloBass CRNN)", device, log
    )


def transcribe_winds_filosax(
    audio_path: Path,
    output_midi: Path,
    device: str = "auto",
    log: Callable[[str], None] = print,
) -> Path:
    """Transcribe saxophone / wind instruments using dedicated FiloSax CRNN."""
    return _transcribe_hf_midi_model(
        audio_path, output_midi, "saxophone", WINDS_FILO_FILE, "winds_filosax", "instrumentów dętych (FiloSax CRNN)", device, log
    )


def _extract_f0_chunked(
    y: np.ndarray,
    sr: int,
    device: str,
    f0_min: float,
    f0_max: float,
    threshold: float,
    chunk_sec: float = 30.0,
) -> np.ndarray:
    import torchfcpe

    model = torchfcpe.spawn_bundled_infer_model(device=device)
    chunk_samples = int(chunk_sec * sr)
    hop_samples = int(0.01 * sr)
    f0_parts: list[np.ndarray] = []

    with torch.no_grad():
        for start in range(0, len(y), chunk_samples):
            seg = y[start:start + chunk_samples]
            if len(seg) < hop_samples * 4:
                break
            tensor = torch.from_numpy(seg).float().unsqueeze(0).unsqueeze(-1).to(device)
            f0 = model.infer(
                tensor,
                sr=sr,
                decoder_mode="local_argmax",
                threshold=threshold,
                f0_min=f0_min,
                f0_max=f0_max,
            )
            f0_parts.append(f0.squeeze().detach().cpu().numpy())

    if not f0_parts:
        return np.zeros(0, dtype=np.float32)
    return np.concatenate(f0_parts, axis=0)


def transcribe_melody_fcpe(
    audio_path: Path,
    output_midi: Path,
    instrument: str = "vocals",
    device: str = "auto",
) -> Path:
    """Transcribe monophonic melody (violin / vocals fallback) with TorchFCPE + bow/articulation onset splitting."""
    preset = PRESETS.get(instrument, PRESETS["vocals"])
    dev = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device

    sr = 16000
    y, _ = librosa.load(str(audio_path), sr=sr, mono=True)
    if len(y) == 0:
        raise ValueError("Plik audio jest pusty.")

    f0_hz = _extract_f0_chunked(
        y,
        sr=sr,
        device=dev,
        f0_min=preset["f0_min"],
        f0_max=preset["f0_max"],
        threshold=preset["threshold"],
    )
    if len(f0_hz) == 0:
        raise ValueError("Model FCPE nie wykrył żadnych dźwięków.")

    frame_sec = 0.01
    hop_length = 160
    rms = librosa.feature.rms(y=y, frame_length=1024, hop_length=hop_length)[0]
    n_frames = min(len(f0_hz), len(rms))
    f0_hz = f0_hz[:n_frames]
    rms = rms[:n_frames]
    max_rms = float(np.max(rms)) if n_frames > 0 else 1.0
    rms_norm = rms / max(max_rms, 1e-6)

    voiced = (f0_hz >= preset["f0_min"]) & (rms_norm >= 0.04)
    midi_cont = np.full(n_frames, np.nan, dtype=np.float64)
    midi_cont[voiced] = 69.0 + 12.0 * np.log2(f0_hz[voiced] / 440.0)

    midi_quant = np.full(n_frames, -1, dtype=np.int32)
    i = 0
    while i < n_frames:
        if not voiced[i]:
            i += 1
            continue
        j = i
        while j < n_frames and voiced[j]:
            j += 1
        seg_pitch = midi_cont[i:j]
        # Slightly tighter smoothing for violin so fast ornaments stay crisp
        med_win = 3 if instrument == "violin" else 5
        smoothed = median_filter(seg_pitch, size=med_win, mode="nearest") if len(seg_pitch) >= med_win else seg_pitch
        midi_quant[i:j] = np.round(smoothed).astype(np.int32)
        i = j

    # Spectral flux onset envelope (sensitive to violin bow-changes on repeated pitches)
    onset_env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop_length, aggregate=np.median)[:n_frames]
    onset_max = float(np.max(onset_env)) if len(onset_env) else 1.0
    raw_peaks = librosa.util.peak_pick(
        onset_env / max(onset_max, 1e-6),
        pre_max=4,
        post_max=4,
        pre_avg=7,
        post_avg=7,
        delta=preset["onset_delta"],
        wait=preset["onset_wait"],
    )
    onset_peaks: set[int] = set()
    e_ratio = preset["energy_ratio"]
    for p_idx in raw_peaks.tolist():
        if p_idx >= 4 and p_idx + 3 < n_frames:
            pre_min = float(np.min(rms_norm[p_idx - 4:p_idx]))
            post_max = float(np.max(rms_norm[p_idx:p_idx + 4]))
            # For violin, accept either energy rise OR strong spectral flux dip (bow-change)
            if post_max > pre_min * e_ratio or (
                instrument == "violin" and (onset_env[p_idx] / max(onset_max, 1e-6)) > 0.35
            ):
                onset_peaks.add(p_idx)

    min_frames = max(3, int(round(preset["min_note_sec"] / frame_sec)))
    notes: list[pretty_midi.Note] = []

    i = 0
    while i < n_frames:
        p = int(midi_quant[i])
        if p < 0:
            i += 1
            continue
        j = i + 1
        while j < n_frames and int(midi_quant[j]) == p:
            if j in onset_peaks and (j - i) >= min_frames:
                break
            j += 1

        if (j - i) >= min_frames:
            raw_vals = midi_cont[i:j]
            raw_vals = raw_vals[~np.isnan(raw_vals)]
            final_pitch = int(round(float(np.median(raw_vals)))) if len(raw_vals) else p
            final_pitch = max(21, min(108, final_pitch))
            mean_e = float(np.mean(rms_norm[i:j]))
            vel = max(45, min(120, int(45 + mean_e * 75)))
            notes.append(
                pretty_midi.Note(
                    velocity=vel,
                    pitch=final_pitch,
                    start=i * frame_sec,
                    end=j * frame_sec,
                )
            )
        i = j

    pm = pretty_midi.PrettyMIDI(initial_tempo=120.0)
    inst = pretty_midi.Instrument(program=preset["program"], name=preset["name"])
    inst.notes = notes
    pm.instruments.append(inst)
    pm.write(str(output_midi))
    return output_midi
