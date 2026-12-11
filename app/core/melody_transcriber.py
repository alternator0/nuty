"""High-accuracy monophonic melody transcription for vocals & violin using TorchFCPE."""

from __future__ import annotations

from pathlib import Path

import librosa
import numpy as np
import pretty_midi
import torch
from scipy.ndimage import median_filter


PRESETS = {
    "vocals": {
        "f0_min": 75.0,
        "f0_max": 1150.0,
        "threshold": 0.012,
        "min_note_sec": 0.09,
        "program": 52,
        "name": "Vocals",
    },
    "violin": {
        "f0_min": 190.0,
        "f0_max": 3200.0,
        "threshold": 0.008,
        "min_note_sec": 0.07,
        "program": 40,
        "name": "Violin",
    },
}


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
        smoothed = median_filter(seg_pitch, size=5, mode="nearest") if len(seg_pitch) >= 5 else seg_pitch
        midi_quant[i:j] = np.round(smoothed).astype(np.int32)
        i = j

    onset_env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop_length)[:n_frames]
    onset_max = float(np.max(onset_env)) if len(onset_env) else 1.0
    raw_peaks = librosa.util.peak_pick(
        onset_env / max(onset_max, 1e-6),
        pre_max=5,
        post_max=5,
        pre_avg=8,
        post_avg=8,
        delta=0.38,
        wait=18,
    )
    onset_peaks: set[int] = set()
    for p_idx in raw_peaks.tolist():
        if p_idx >= 4 and p_idx + 3 < n_frames:
            pre_min = float(np.min(rms_norm[p_idx - 4:p_idx]))
            post_max = float(np.max(rms_norm[p_idx:p_idx + 4]))
            if post_max > pre_min * 1.45:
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
