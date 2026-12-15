"""Local drum transcription (Audio -> GM Drum MIDI).

Primary SOTA neural model: ADTOF-pytorch (Frame_RNN, Zehren et al. 2023 / xavriley)
with bundled lightweight weights (zero extra downloads, fast on GPU & CPU).
Fallback: multi-band spectral onset & transient classifier using librosa/scipy.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import librosa
import numpy as np
import pretty_midi
import torch
from scipy.signal import butter, sosfiltfilt


def _transcribe_drums_adtof_pytorch(
    audio_path: Path,
    output_midi: Path,
    device: str = "auto",
    log: Callable[[str], None] = print,
) -> Path:
    """Transcribe drum audio using ADTOF-pytorch (Frame_RNN 2023)."""
    from adtof_pytorch import transcribe_to_midi

    dev = "cuda" if (device == "cuda" or (device == "auto" and torch.cuda.is_available())) else "cpu"
    log(f"Transkrypcja perkusji (ADTOF Frame_RNN) na {dev.upper()}...")

    # PyTorch 2.6+ defaults weights_only=True; bundled .pth needs weights_only=False
    _orig_load = torch.load

    def _patched_load(*args, **kwargs):
        kwargs["weights_only"] = False
        return _orig_load(*args, **kwargs)

    torch.load = _patched_load
    try:
        transcribe_to_midi(audio_path, output_midi, device=dev)
    finally:
        torch.load = _orig_load
    return output_midi


def _bandpass(y: np.ndarray, sr: int, low: float, high: float) -> np.ndarray:
    nyq = 0.5 * sr
    low_n = max(1e-4, low / nyq)
    high_n = min(0.999, high / nyq)
    sos = butter(4, [low_n, high_n], btype="band", output="sos")
    return sosfiltfilt(sos, y)


def _highpass(y: np.ndarray, sr: int, cutoff: float) -> np.ndarray:
    nyq = 0.5 * sr
    sos = butter(4, min(0.999, cutoff / nyq), btype="high", output="sos")
    return sosfiltfilt(sos, y)


def _detect_band_onsets(
    y_band: np.ndarray,
    sr: int,
    hop_length: int = 256,
    delta: float = 0.12,
    wait_frames: int = 5,
) -> list[tuple[float, float]]:
    """Return list of (time_sec, normalized_strength) for onsets in a frequency band."""
    env = librosa.onset.onset_strength(y=y_band, sr=sr, hop_length=hop_length)
    max_val = float(np.max(env)) if len(env) else 0.0
    if max_val < 1e-6:
        return []
    env_norm = env / max_val
    peaks = librosa.util.peak_pick(
        env_norm,
        pre_max=3,
        post_max=3,
        pre_avg=5,
        post_avg=5,
        delta=delta,
        wait=wait_frames,
    )
    times = librosa.frames_to_time(peaks, sr=sr, hop_length=hop_length)
    return [(float(t), float(env_norm[p])) for t, p in zip(times, peaks)]


def _transcribe_drums_spectral(audio_path: Path, output_midi: Path) -> Path:
    """Fallback multi-band percussive onset & spectral drum transcriber."""
    y, sr = librosa.load(str(audio_path), sr=44100, mono=True)
    _, y_perc = librosa.effects.hpss(y, margin=2.0)

    y_kick = _bandpass(y_perc, sr, 35.0, 130.0)
    y_tom = _bandpass(y_perc, sr, 130.0, 280.0)
    y_snare = _bandpass(y_perc, sr, 180.0, 2800.0)
    y_hihat = _highpass(y_perc, sr, 5500.0)
    y_crash = _bandpass(y_perc, sr, 3000.0, 8000.0)

    pm = pretty_midi.PrettyMIDI(initial_tempo=120.0)
    drum_inst = pretty_midi.Instrument(program=0, is_drum=True, name="Drums")

    hop = 256
    kick_hits = _detect_band_onsets(y_kick, sr, hop, delta=0.16, wait_frames=8)
    snare_hits = _detect_band_onsets(y_snare, sr, hop, delta=0.18, wait_frames=8)
    hihat_hits = _detect_band_onsets(y_hihat, sr, hop, delta=0.12, wait_frames=5)
    tom_hits = _detect_band_onsets(y_tom, sr, hop, delta=0.22, wait_frames=10)
    crash_hits = _detect_band_onsets(y_crash, sr, hop, delta=0.28, wait_frames=20)

    def add_hits(hits: list[tuple[float, float]], pitch: int, dur: float = 0.1) -> None:
        for t, strength in hits:
            vel = max(40, min(127, int(45 + strength * 80)))
            drum_inst.notes.append(
                pretty_midi.Note(velocity=vel, pitch=pitch, start=t, end=t + dur)
            )

    kick_times = [t for t, _ in kick_hits]
    filtered_snare = []
    for t, s in snare_hits:
        sample_idx = int(t * sr)
        win = y_perc[max(0, sample_idx - 512):min(len(y_perc), sample_idx + 2048)]
        if len(win) > 0:
            centroid = float(np.mean(librosa.feature.spectral_centroid(y=win, sr=sr)))
            if centroid > 900.0 or not any(abs(t - kt) < 0.03 for kt in kick_times):
                filtered_snare.append((t, s))

    snare_times = [t for t, _ in filtered_snare]
    filtered_toms = [
        (t, s) for t, s in tom_hits
        if not any(abs(t - kt) < 0.04 for kt in kick_times)
        and not any(abs(t - st) < 0.04 for st in snare_times)
    ]

    add_hits(kick_hits, 36, 0.12)
    add_hits(filtered_snare, 38, 0.10)
    add_hits(hihat_hits, 42, 0.08)
    add_hits(filtered_toms, 45, 0.12)
    add_hits(crash_hits, 49, 0.25)

    pm.instruments.append(drum_inst)
    pm.write(str(output_midi))
    return output_midi


def transcribe_drums(
    audio_path: Path,
    output_midi: Path,
    device: str = "auto",
    log: Callable[[str], None] = print,
) -> tuple[Path, str]:
    """Transcribe drum audio to GM MIDI. Returns (midi_path, engine_name)."""
    try:
        _transcribe_drums_adtof_pytorch(audio_path, output_midi, device=device, log=log)
        if output_midi.exists() and output_midi.stat().st_size > 0:
            return output_midi, "ADTOF Frame_RNN (PyTorch)"
    except Exception as exc:
        log(f"ADTOF-pytorch nie powiódł się ({exc}), przełączam na zapasowy detektor...")

    _transcribe_drums_spectral(audio_path, output_midi)
    return output_midi, "Multi-band Percussive ADT (fallback)"
