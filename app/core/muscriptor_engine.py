"""MuScriptor AI multi-instrument engine, AST auto-instrument detector, and encrypted HF token storage."""

from __future__ import annotations

import base64
import getpass
import hashlib
import hmac
import os
import platform
import secrets
import sys
from pathlib import Path
from typing import Callable, Optional


# ---------------------------------------------------------------------------
# Encrypted local Hugging Face token storage (Windows DPAPI / Linux PBKDF2)
# ---------------------------------------------------------------------------

def _token_file_path() -> Path:
    if sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "Nuty"
    else:
        base = Path.home() / ".config" / "nuty"
    return base / "hf_token.enc"


def _hf_cli_token_path() -> Path:
    return Path.home() / ".cache" / "huggingface" / "token"


def _machine_secret_bytes() -> bytes:
    """Derive a stable per-user, per-machine secret for non-Windows local encryption."""
    parts = [getpass.getuser(), platform.node(), str(Path.home())]
    for p in ("/etc/machine-id", "/var/lib/dbus/machine-id"):
        try:
            txt = Path(p).read_text(encoding="utf-8").strip()
            if txt:
                parts.append(txt)
                break
        except Exception:
            pass
    return "|".join(parts).encode("utf-8")


def _xor_keystream(data: bytes, key: bytes, nonce: bytes) -> bytes:
    out = bytearray(len(data))
    counter = 0
    pos = 0
    while pos < len(data):
        block = hashlib.sha256(key + nonce + counter.to_bytes(4, "big")).digest()
        take = min(len(block), len(data) - pos)
        for i in range(take):
            out[pos + i] = data[pos + i] ^ block[i]
        pos += take
        counter += 1
    return bytes(out)


def _dpapi_protect(raw: bytes) -> bytes:
    import ctypes
    from ctypes import wintypes

    class DATA_BLOB(ctypes.Structure):
        _fields_ = [("cbData", wintypes.DWORD), ("pbData", ctypes.POINTER(ctypes.c_char))]

    crypt32 = ctypes.windll.crypt32
    kernel32 = ctypes.windll.kernel32
    buf = ctypes.create_string_buffer(raw, len(raw))
    blob_in = DATA_BLOB(len(raw), buf)
    blob_out = DATA_BLOB()
    if not crypt32.CryptProtectData(ctypes.byref(blob_in), "NutyHFToken", None, None, None, 0, ctypes.byref(blob_out)):
        raise OSError("Windows DPAPI CryptProtectData failed")
    try:
        return ctypes.string_at(blob_out.pbData, blob_out.cbData)
    finally:
        kernel32.LocalFree(blob_out.pbData)


def _dpapi_unprotect(enc: bytes) -> bytes:
    import ctypes
    from ctypes import wintypes

    class DATA_BLOB(ctypes.Structure):
        _fields_ = [("cbData", wintypes.DWORD), ("pbData", ctypes.POINTER(ctypes.c_char))]

    crypt32 = ctypes.windll.crypt32
    kernel32 = ctypes.windll.kernel32
    buf = ctypes.create_string_buffer(enc, len(enc))
    blob_in = DATA_BLOB(len(enc), buf)
    blob_out = DATA_BLOB()
    if not crypt32.CryptUnprotectData(ctypes.byref(blob_in), None, None, None, None, 0, ctypes.byref(blob_out)):
        raise OSError("Windows DPAPI CryptUnprotectData failed")
    try:
        return ctypes.string_at(blob_out.pbData, blob_out.cbData)
    finally:
        kernel32.LocalFree(blob_out.pbData)


def save_hf_token(token: str) -> Path:
    """Encrypt and save a Hugging Face token locally for this user."""
    token = token.strip()
    if not token:
        raise ValueError("Token Hugging Face nie może być pusty.")
    path = _token_file_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = token.encode("utf-8")

    if sys.platform == "win32":
        try:
            payload = b"DPAPI1:" + base64.b64encode(_dpapi_protect(raw))
        except Exception:
            payload = _encrypt_portable(raw)
    else:
        payload = _encrypt_portable(raw)

    path.write_bytes(payload)
    if sys.platform != "win32":
        try:
            os.chmod(path, 0o600)
        except Exception:
            pass
    os.environ["HF_TOKEN"] = token
    return path


def _encrypt_portable(raw: bytes) -> bytes:
    salt = secrets.token_bytes(16)
    nonce = secrets.token_bytes(16)
    key = hashlib.pbkdf2_hmac("sha256", _machine_secret_bytes(), salt, 100_000, dklen=32)
    ct = _xor_keystream(raw, key, nonce)
    mac = hmac.new(key, salt + nonce + ct, hashlib.sha256).digest()
    return b"PBKDF1:" + base64.b64encode(salt + nonce + mac + ct)


def _decrypt_portable(blob: bytes) -> bytes:
    decoded = base64.b64decode(blob)
    if len(decoded) < 64:
        raise ValueError("Uszkodzony plik tokena.")
    salt, nonce, mac, ct = decoded[:16], decoded[16:32], decoded[32:64], decoded[64:]
    key = hashlib.pbkdf2_hmac("sha256", _machine_secret_bytes(), salt, 100_000, dklen=32)
    expected = hmac.new(key, salt + nonce + ct, hashlib.sha256).digest()
    if not hmac.compare_digest(mac, expected):
        raise ValueError("Nieprawidłowa suma kontrolna tokena.")
    return _xor_keystream(ct, key, nonce)


def get_saved_hf_token() -> Optional[str]:
    """Return HF token from env, encrypted Nuty store, or standard HF CLI cache."""
    env_tok = os.environ.get("HF_TOKEN", "").strip()
    if env_tok:
        return env_tok

    path = _token_file_path()
    if path.exists():
        try:
            data = path.read_bytes().strip()
            if data.startswith(b"DPAPI1:") and sys.platform == "win32":
                tok = _dpapi_unprotect(base64.b64decode(data[7:])).decode("utf-8").strip()
                if tok:
                    return tok
            elif data.startswith(b"PBKDF1:"):
                tok = _decrypt_portable(data[7:]).decode("utf-8").strip()
                if tok:
                    return tok
        except Exception:
            pass

    cli_tok = _hf_cli_token_path()
    if cli_tok.exists():
        try:
            tok = cli_tok.read_text(encoding="utf-8").strip()
            if tok:
                return tok
        except Exception:
            pass
    return None


def has_hf_token() -> bool:
    return bool(get_saved_hf_token())


def clear_hf_token() -> None:
    path = _token_file_path()
    if path.exists():
        try:
            path.unlink()
        except Exception:
            pass
    os.environ.pop("HF_TOKEN", None)


# ---------------------------------------------------------------------------
# AST AudioSet automatic instrument detection -> MuScriptor group names
# ---------------------------------------------------------------------------

AUDIOSET_TO_MUSCRIPTOR: dict[str, list[str]] = {
    "Piano": ["acoustic_piano"],
    "Electric piano": ["electric_piano"],
    "Violin, fiddle": ["violin", "viola", "string_ensemble"],
    "Bowed string instrument": ["violin", "viola", "cello", "string_ensemble"],
    "String section": ["violin", "viola", "cello", "contrabass", "string_ensemble"],
    "Cello": ["cello", "contrabass"],
    "Double bass": ["contrabass", "acoustic_bass"],
    "Pizzicato": ["violin", "cello", "contrabass"],
    "Harp": ["orchestral_harp"],
    "Orchestra": [
        "violin", "viola", "cello", "contrabass", "string_ensemble",
        "flutes", "clarinet", "oboe", "french_horn", "trumpet",
    ],
    "Brass instrument": ["trumpet", "trombone", "french_horn", "brass_section"],
    "Trumpet": ["trumpet", "brass_section"],
    "Trombone": ["trombone", "brass_section"],
    "French horn": ["french_horn", "brass_section"],
    "Tuba": ["tuba"],
    "Wind instrument, woodwind instrument": ["flutes", "clarinet", "oboe", "bassoon"],
    "Flute": ["flutes"],
    "Clarinet": ["clarinet"],
    "Oboe": ["oboe"],
    "Bassoon": ["bassoon"],
    "Saxophone": ["soprano_and_alto_sax", "tenor_sax"],
    "Acoustic guitar": ["acoustic_guitar"],
    "Guitar": ["acoustic_guitar", "clean_electric_guitar"],
    "Electric guitar": ["clean_electric_guitar", "distorted_electric_guitar"],
    "Bass guitar": ["electric_bass"],
    "Drum kit": ["drums"],
    "Drum": ["drums", "timpani"],
    "Timpani": ["timpani"],
    "Cymbal": ["drums"],
    "Snare drum": ["drums"],
    "Percussion": ["drums", "timpani", "chromatic_percussion"],
    "Mallet percussion": ["chromatic_percussion"],
    "Marimba, xylophone": ["chromatic_percussion"],
    "Glockenspiel": ["chromatic_percussion"],
    "Vibraphone": ["chromatic_percussion"],
    "Organ": ["organ"],
    "Accordion": ["organ"],
    "Singing": ["voice"],
    "Choir": ["voice"],
    "Synthesizer": ["synth_lead", "synth_pad"],
}

SINGLE_INSTRUMENT_GROUPS: dict[str, list[str]] = {
    "piano": ["acoustic_piano", "electric_piano"],
    "vocals": ["voice"],
    "guitar": ["acoustic_guitar", "clean_electric_guitar", "distorted_electric_guitar"],
    "bass": ["acoustic_bass", "electric_bass", "contrabass"],
    "violin": ["violin", "viola", "cello", "string_ensemble"],
    "winds": [
        "flutes", "clarinet", "oboe", "bassoon", "trumpet", "trombone",
        "french_horn", "tuba", "brass_section", "soprano_and_alto_sax",
        "tenor_sax", "baritone_sax",
    ],
    "drums": ["drums", "timpani"],
}


def detect_instruments_ast(
    wav_path: Path,
    device: str = "cpu",
    exclude_piano: bool = False,
    log: Callable[[str], None] = print,
) -> tuple[list[str], float]:
    """Detect active MuScriptor instrument groups via MIT AST AudioSet.

    Returns (sorted_group_names, max_piano_probability).
    """
    import librosa
    import numpy as np
    import torch
    from transformers import ASTForAudioClassification, AutoFeatureExtractor

    model_id = "MIT/ast-finetuned-audioset-10-10-0.4593"
    log("Wykrywanie instrumentów w nagraniu (AST AudioSet)...")
    fe = AutoFeatureExtractor.from_pretrained(model_id)
    model = ASTForAudioClassification.from_pretrained(model_id).to(device)
    model.eval()
    id2label = model.config.id2label

    y, sr = librosa.load(str(wav_path), sr=16000, mono=True)
    win = 10 * sr
    hop = 10 * sr
    max_probs: dict[str, float] = {}

    for start in range(0, len(y), hop):
        chunk = y[start:start + win]
        if len(chunk) < 2 * sr:
            break
        if float(np.sqrt(np.mean(chunk ** 2))) < 0.008:
            continue
        inputs = fe(chunk, sampling_rate=16000, return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.no_grad():
            probs = torch.sigmoid(model(**inputs).logits)[0].cpu().numpy()
        for idx, p in enumerate(probs):
            lbl = id2label[idx]
            if lbl in AUDIOSET_TO_MUSCRIPTOR and p > max_probs.get(lbl, 0.0):
                max_probs[lbl] = float(p)

    piano_prob = max(max_probs.get("Piano", 0.0), max_probs.get("Electric piano", 0.0))
    detected: set[str] = set()
    for lbl, p in sorted(max_probs.items(), key=lambda x: x[1], reverse=True):
        if p >= 0.12:
            for g in AUDIOSET_TO_MUSCRIPTOR[lbl]:
                if exclude_piano and g in ("acoustic_piano", "electric_piano"):
                    continue
                detected.add(g)

    if not detected:
        detected = {
            "violin", "viola", "cello", "contrabass", "string_ensemble",
            "flutes", "clarinet", "oboe", "trumpet", "french_horn", "drums",
        }
        if not exclude_piano:
            detected.add("acoustic_piano")

    result = sorted(detected)
    log(f"AST wykrył {len(result)} grup instrumentów: {', '.join(result[:10])}{'...' if len(result) > 10 else ''}")
    return result, piano_prob


# ---------------------------------------------------------------------------
# MuScriptor model loading (low-VRAM fp16 trick) & transcription
# ---------------------------------------------------------------------------

def resolve_muscriptor_size(requested: str = "auto", device: str = "cpu") -> str:
    req = (requested or "auto").strip().lower()
    if req in ("small", "medium", "large"):
        return req
    if device == "cuda":
        try:
            import torch
            vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
            if vram_gb >= 6.5:
                return "large"
            if vram_gb >= 3.5:
                return "medium"
        except Exception:
            pass
    return "small"


def _load_muscriptor_model(size: str, device: str, log: Callable[[str], None] = print):
    import torch
    from muscriptor.transcription_model import TranscriptionModel

    token = get_saved_hf_token()
    if not token:
        raise RuntimeError(
            "Brak zapisanego tokena Hugging Face. Aby użyć modelu MuScriptor, "
            "zaakceptuj licencję CC BY-NC 4.0 na https://huggingface.co/MuScriptor/muscriptor-"
            f"{size} i wpisz swój darmowy token HF."
        )
    os.environ["HF_TOKEN"] = token

    if device == "cuda":
        try:
            vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
            if size == "large" and vram_gb < 5.5:
                log(f"GPU ma tylko {vram_gb:.1f} GB VRAM (za mało dla Large) — uruchamiam MuScriptor Large na CPU (będzie wolniej)...")
                return TranscriptionModel.load_model(weights_path=size, device="cpu", dtype="float32")
            # Load on CPU in fp16 first to avoid the 11 GB fp32 VRAM spike during safetensors loading
            log(f"Ładowanie MuScriptor ({size}, float16) na GPU...")
            tm = TranscriptionModel.load_model(weights_path=size, device="cpu", dtype="float16")
            tm._model.to("cuda")
            tm._device = torch.device("cuda")
            for mod in tm._model.modules():
                if hasattr(mod, "device") and isinstance(mod.device, (torch.device, str)):
                    try:
                        mod.device = torch.device("cuda")
                    except Exception:
                        pass
                if hasattr(mod, "_device") and isinstance(mod._device, (torch.device, str)):
                    try:
                        mod._device = torch.device("cuda")
                    except Exception:
                        pass
            return tm
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            log(f"Brak pamięci VRAM dla MuScriptor ({size}) na GPU — przełączam na CPU (będzie wolniej)...")
            return TranscriptionModel.load_model(weights_path=size, device="cpu", dtype="float32")

    log(f"Ładowanie MuScriptor ({size}) na CPU...")
    return TranscriptionModel.load_model(weights_path=size, device="cpu", dtype="float32")


def _events_to_notes(tm, events):
    from muscriptor.events import NoteEndEvent, NoteStartEvent
    from muscriptor.tokenizer.notes import DRUM_PROGRAM, Note

    open_notes: dict[int, Note] = {}
    notes: list[Note] = []
    program_names: dict[int, str] = {}
    for ev in events:
        if isinstance(ev, NoteStartEvent):
            is_drum = ev.instrument == "drums"
            program = DRUM_PROGRAM if is_drum else tm._program_for_instrument(ev.instrument)
            program_names[program] = ev.instrument.replace("_", " ")
            open_notes[ev.index] = Note(
                is_drum=is_drum,
                program=program,
                onset=ev.start_time,
                offset=ev.start_time,
                pitch=ev.pitch,
            )
        elif isinstance(ev, NoteEndEvent):
            note = open_notes.pop(ev.start_event_index, None)
            if note is not None:
                note.offset = ev.end_time
                notes.append(note)
    return notes, program_names


def _detect_shared_beat_grid(wav_path: Path):
    import soundfile as sf
    import torch
    from muscriptor.utils.beats import detect_grid

    data, sr = sf.read(str(wav_path), dtype="float32")
    if data.ndim == 2:
        data = data.mean(axis=1)
    try:
        return detect_grid(torch.from_numpy(data).unsqueeze(0), sr)
    except Exception:
        return None


def transcribe_single_muscriptor(
    wav_path: Path,
    midi_out: Path,
    instrument: str,
    device: str = "cpu",
    model_size: str = "auto",
    log: Callable[[str], None] = print,
) -> Path:
    """Transcribe a single target instrument (or family) with MuScriptor."""
    from muscriptor.tokenizer.notes import trim_overlapping_notes, validate_notes
    from muscriptor.utils.midi import ExportOptions, notes_to_midi

    size = resolve_muscriptor_size(model_size, device)
    groups = SINGLE_INSTRUMENT_GROUPS.get(instrument)
    tm = _load_muscriptor_model(size, device, log=log)
    beat_grid = _detect_shared_beat_grid(wav_path)

    log(f"Transkrypcja '{instrument}' (MuScriptor {size})...")
    notes, prog_names = _events_to_notes(tm, tm.transcribe(wav_path, instruments=groups))
    if not notes:
        raise RuntimeError(f"MuScriptor nie wykrył żadnych nut dla instrumentu '{instrument}'.")

    onsets = [n.onset for n in notes]
    if beat_grid is not None:
        beat_grid = beat_grid.with_onset_delay(onsets)
    notes = validate_notes(notes, fix=True)
    notes = trim_overlapping_notes(notes, sort=True)
    m = notes_to_midi(notes, program_names=prog_names, beat_grid=beat_grid, options=ExportOptions())
    m.save(str(midi_out))
    return midi_out


def transcribe_all_muscriptor(
    orig_wav: Path,
    midi_out: Path,
    stems_out_dir: Optional[Path] = None,
    separate_piano_fn: Optional[Callable[[Path], tuple[Path, Path]]] = None,
    device: str = "cpu",
    model_size: str = "auto",
    log: Callable[[str], None] = print,
) -> tuple[Path, dict[str, int]]:
    """Full orchestral / multi-instrument transcription with MuScriptor + AST + shared BeatGrid.

    If AST detects prominent piano and `separate_piano_fn` is provided, runs 2-pass
    (isolated piano + non-piano orchestra) merged onto ONE shared BeatGrid from `orig_wav`.
    """
    import numpy as np
    import soundfile as sf
    from muscriptor.tokenizer.notes import trim_overlapping_notes, validate_notes
    from muscriptor.utils.midi import ExportOptions, notes_to_midi

    size = resolve_muscriptor_size(model_size, device)
    ast_groups, piano_prob = detect_instruments_ast(orig_wav, device=device, exclude_piano=False, log=log)
    beat_grid = _detect_shared_beat_grid(orig_wav)

    use_two_pass = False
    piano_wav: Optional[Path] = None
    no_piano_wav: Optional[Path] = None

    if piano_prob >= 0.25 and separate_piano_fn is not None:
        log(f"Wykryto silną partię pianina (AST={piano_prob:.2f}) — uruchamiam tryb 2-pass (pianino + orkiestra)...")
        try:
            piano_wav, no_piano_wav = separate_piano_fn(orig_wav)
            p_data, _ = sf.read(str(piano_wav), dtype="float32")
            p_rms = float(np.sqrt(np.mean(p_data ** 2)))
            p_peak = float(np.max(np.abs(p_data)))
            if p_rms >= 0.008 and p_peak >= 0.05:
                use_two_pass = True
            else:
                log("Ścieżka pianina jest cicha — przełączam na szybszy tryb 1-pass.")
        except Exception as exc:
            log(f"Uwaga: separacja pianina nie powiodła się ({exc}) — używam trybu 1-pass.")

    tm = _load_muscriptor_model(size, device, log=log)
    all_notes = []
    program_names: dict[int, str] = {}

    if use_two_pass and piano_wav is not None and no_piano_wav is not None:
        orch_groups, _ = detect_instruments_ast(no_piano_wav, device=device, exclude_piano=True, log=log)
        log(f"Transkrypcja pianina (MuScriptor {size}, 1/2)...")
        p_notes, p_names = _events_to_notes(tm, tm.transcribe(piano_wav, instruments=["acoustic_piano"]))
        all_notes.extend(p_notes)
        program_names.update(p_names)

        log(f"Transkrypcja orkiestry / pozostałych instrumentów (MuScriptor {size}, 2/2)...")
        o_notes, o_names = _events_to_notes(tm, tm.transcribe(no_piano_wav, instruments=orch_groups))
        all_notes.extend(o_notes)
        program_names.update(o_names)
    else:
        log(f"Transkrypcja wszystkich instrumentów (MuScriptor {size}, 1-pass)...")
        o_notes, o_names = _events_to_notes(tm, tm.transcribe(orig_wav, instruments=ast_groups))
        all_notes.extend(o_notes)
        program_names.update(o_names)

    if not all_notes:
        raise RuntimeError("MuScriptor nie wykrył żadnych nut w tym nagraniu.")

    counts: dict[int, int] = {}
    for n in all_notes:
        counts[n.program] = counts.get(n.program, 0) + 1

    keep_progs = {p for p, c in counts.items() if c >= 15}
    clean_notes = [n for n in all_notes if n.program in keep_progs] if keep_progs else all_notes

    onsets = [n.onset for n in clean_notes]
    if beat_grid is not None:
        beat_grid = beat_grid.with_onset_delay(onsets)
    clean_notes = validate_notes(clean_notes, fix=True)
    clean_notes = trim_overlapping_notes(clean_notes, sort=True)

    m_full = notes_to_midi(clean_notes, program_names=program_names, beat_grid=beat_grid, options=ExportOptions())
    m_full.save(str(midi_out))

    summary: dict[str, int] = {}
    if stems_out_dir is not None:
        stems_out_dir.mkdir(parents=True, exist_ok=True)
    for prog in sorted(keep_progs or set(counts.keys())):
        p_only = [n for n in clean_notes if n.program == prog]
        nm = program_names.get(prog, f"prog_{prog}")
        summary[nm] = len(p_only)
        if stems_out_dir is not None and p_only:
            safe = "".join(c if c.isalnum() else "_" for c in nm).strip("_")
            m_one = notes_to_midi(p_only, program_names=program_names, beat_grid=beat_grid, options=ExportOptions())
            m_one.save(str(stems_out_dir / f"{prog:03d}_{safe}.mid"))

    return midi_out, summary
