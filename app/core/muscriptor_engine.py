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
    del model, fe
    from app.core.score_polish import free_gpu_memory
    free_gpu_memory()
    return result, piano_prob


_SPEECH_APPLAUSE_LABELS = {
    "Speech", "Narration, monologue", "Conversation", "Male speech, man speaking",
    "Female speech, woman speaking", "Applause", "Cheering", "Clapping", "Crowd",
}

_TARGET_AST_LABELS: dict[str, set[str]] = {
    "piano": {"Piano", "Electric piano"},
    "vocals": {"Singing", "Choir"},
    "guitar": {"Guitar", "Acoustic guitar", "Electric guitar"},
    "bass": {"Bass guitar", "Double bass", "Cello"},
    "violin": {"Violin, fiddle", "Bowed string instrument", "String section"},
    "winds": {"Brass instrument", "Trumpet", "Trombone", "French horn", "Tuba", "Wind instrument, woodwind instrument", "Flute", "Clarinet", "Oboe", "Bassoon", "Saxophone"},
    "drums": {"Drum kit", "Drum", "Snare drum", "Cymbal", "Percussion", "Timpani"},
}

_BACKING_INSTRUMENT_LABELS = {
    "Singing", "Choir", "Drum kit", "Drum", "Snare drum", "Cymbal", "Percussion",
    "Bass guitar", "Guitar", "Acoustic guitar", "Electric guitar",
    "Violin, fiddle", "Bowed string instrument", "String section", "Cello", "Double bass",
    "Brass instrument", "Trumpet", "Trombone", "French horn", "Saxophone", "Flute", "Clarinet",
    "Synthesizer", "Organ", "Orchestra",
}


def analyze_audio_guard_ast(
    wav_path: Path,
    target_instrument: str = "piano",
    device: str = "cpu",
    log: Callable[[str], None] = print,
) -> dict[str, object]:
    """Scan audio with lightweight AST AudioSet to:
    1. Detect leading/trailing Speech or Applause (common in YouTube piano videos) so we trim it safely.
    2. Decide automatically whether other backing instruments are present (for `separate='auto'`).
    """
    info: dict[str, object] = {
        "trim_start_sec": 0.0,
        "trim_end_sec": None,
        "has_backing": False,
        "backing_labels": [],
    }
    try:
        import librosa
        import numpy as np
        import torch
        from transformers import ASTForAudioClassification, AutoFeatureExtractor

        model_id = "MIT/ast-finetuned-audioset-10-10-0.4593"
        fe = AutoFeatureExtractor.from_pretrained(model_id)
        model = ASTForAudioClassification.from_pretrained(model_id).to(device)
        model.eval()
        id2label = model.config.id2label

        y, sr = librosa.load(str(wav_path), sr=16000, mono=True)
        total_sec = len(y) / float(sr)
        if total_sec < 6.0:
            del model, fe
            from app.core.score_polish import free_gpu_memory
            free_gpu_memory()
            return info

        win_sec = 4.0
        win = int(win_sec * sr)
        hop = win
        target_lbls = _TARGET_AST_LABELS.get(target_instrument, {"Piano", "Electric piano"})
        other_lbls = (_BACKING_INSTRUMENT_LABELS | {"Piano", "Electric piano"}) - target_lbls

        win_stats: list[tuple[float, float, float, float, dict[str, float]]] = []
        # (start_s, end_s, speech_applause_p, music_p, backing_probs)
        for start_i in range(0, len(y), hop):
            chunk = y[start_i: start_i + win]
            if len(chunk) < int(1.5 * sr):
                break
            rms = float(np.sqrt(np.mean(chunk ** 2)))
            s_t = start_i / float(sr)
            e_t = (start_i + len(chunk)) / float(sr)
            if rms < 0.004:
                win_stats.append((s_t, e_t, 0.0, 0.0, {}))
                continue
            inputs = fe(chunk, sampling_rate=16000, return_tensors="pt")
            inputs = {k: v.to(device) for k, v in inputs.items()}
            with torch.no_grad():
                probs = torch.sigmoid(model(**inputs).logits)[0].cpu().numpy()

            sp_p = 0.0
            mus_p = 0.0
            bk: dict[str, float] = {}
            for idx, p in enumerate(probs):
                lbl = id2label[idx]
                pf = float(p)
                if lbl in _SPEECH_APPLAUSE_LABELS and pf > sp_p:
                    sp_p = pf
                if (lbl in target_lbls or lbl in ("Music", "Musical instrument")) and pf > mus_p:
                    mus_p = pf
                if lbl in other_lbls and pf >= 0.16:
                    bk[lbl] = max(bk.get(lbl, 0.0), pf)
            win_stats.append((s_t, e_t, sp_p, mus_p, bk))

        del model, fe
        from app.core.score_polish import free_gpu_memory
        free_gpu_memory()

        if not win_stats:
            return info

        # 1. Trim leading Speech/Applause windows (only when music probability is very low!)
        trim_s = 0.0
        for s_t, e_t, sp_p, mus_p, _ in win_stats:
            if sp_p >= 0.35 and mus_p < 0.14:
                trim_s = e_t
            elif mus_p < 0.06 and sp_p < 0.05:
                # pure silence before speech/music
                continue
            else:
                break

        # 2. Trim trailing Speech/Applause windows
        trim_e: Optional[float] = None
        for s_t, e_t, sp_p, mus_p, _ in reversed(win_stats):
            if sp_p >= 0.35 and mus_p < 0.14:
                trim_e = s_t
            elif mus_p < 0.06 and sp_p < 0.05:
                continue
            else:
                break

        # Safety: never trim away the whole audio!
        eff_end = trim_e if trim_e is not None else total_sec
        if eff_end - trim_s >= max(4.0, total_sec * 0.25):
            info["trim_start_sec"] = trim_s
            info["trim_end_sec"] = trim_e

        # 3. Check backing instruments across musical windows
        backing_counts: dict[str, int] = {}
        backing_peaks: dict[str, float] = {}
        for s_t, e_t, sp_p, mus_p, bk in win_stats:
            if s_t < trim_s or (trim_e is not None and e_t > trim_e):
                continue
            for lbl, pf in bk.items():
                if pf >= 0.22:
                    backing_counts[lbl] = backing_counts.get(lbl, 0) + 1
                backing_peaks[lbl] = max(backing_peaks.get(lbl, 0.0), pf)

        detected_bk = [
            lbl for lbl, pk in sorted(backing_peaks.items(), key=lambda x: x[1], reverse=True)
            if pk >= 0.36 or backing_counts.get(lbl, 0) >= 2
        ]
        info["has_backing"] = bool(detected_bk)
        info["backing_labels"] = detected_bk[:5]
    except Exception:
        from app.core.score_polish import free_gpu_memory
        free_gpu_memory()
    return info


def classify_other_stem_ast(
    other_wav: Path,
    device: str = "cpu",
    log: Callable[[str], None] = print,
) -> str:
    """Classify the 6-stem BS-RoFormer 'other' track using AST AudioSet -> 'violin' | 'winds' | 'piano'."""
    try:
        groups, _ = detect_instruments_ast(other_wav, device=device, exclude_piano=False, log=lambda _: None)
        gset = set(groups)
        strings = {"violin", "viola", "cello", "string_ensemble"}
        winds = {"flutes", "clarinet", "oboe", "bassoon", "trumpet", "trombone", "french_horn", "tuba", "brass_section", "soprano_and_alto_sax", "tenor_sax", "baritone_sax"}
        synths = {"synth_lead", "synth_pad", "organ", "electric_piano", "acoustic_piano"}
        s_cnt = len(gset & strings)
        w_cnt = len(gset & winds)
        k_cnt = len(gset & synths)
        if s_cnt > w_cnt and s_cnt >= k_cnt:
            log("  AST rozpoznał w ścieżce 'other' głównie smyczki → używam modelu skrzypiec/smyczków.")
            return "violin"
        if w_cnt >= s_cnt and w_cnt > 0:
            log("  AST rozpoznał w ścieżce 'other' instrumenty dęte → używam modelu FiloSax.")
            return "winds"
        if k_cnt > 0:
            log("  AST rozpoznał w ścieżce 'other' syntezator/klawisze → używam modelu polifonicznego.")
            return "piano"
    except Exception:
        pass
    return "winds"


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


def _load_muscriptor_streaming(size: str, dev: "torch.device", weight_dtype: "torch.dtype"):
    """Load MuScriptor weights tensor-by-tensor without the 8-11 GB fp32 RAM/VRAM spike."""
    import torch
    from safetensors import safe_open
    from muscriptor.models.lm import LMModel, TorchAutocast
    from muscriptor.modules.conditioners import (
        ClassConditioner,
        ConditioningProvider,
        MelSpectrogramConditioner,
    )
    from muscriptor.tokenizer.mt3 import MT3Tokenizer
    from muscriptor.transcription_model import (
        TranscriptionModel,
        _SAMPLE_RATE,
        _resolve_config,
        _resolve_source,
    )
    from muscriptor.utils.download import download_if_necessary

    source = _resolve_source(size)
    weights_path = download_if_necessary(source)
    cfg = _resolve_config(source, weights_path)

    # 1. Build conditioners in exact float32 (mel filterbank loses precision if built in fp16)
    mel_cond = MelSpectrogramConditioner(
        output_dim=cfg.dim,
        device=dev,
        sample_rate=_SAMPLE_RATE,
        n_fft=2048,
        frame_rate=100,
        n_mel_bins=512,
        log_scale=True,
        eps=1e-6,
        normalize_audio=False,
    )
    inst_cond = ClassConditioner(num_classes=1000, output_dim=cfg.dim, device=dev)
    ds_cond = ClassConditioner(num_classes=4, output_dim=cfg.dim, device=dev)
    condition_provider = ConditioningProvider(
        conditioners={
            "self_wav": mel_cond,
            "instrument_group": inst_cond,
            "dataset_name": ds_cond,
        },
        device=dev,
    )

    autocast = (
        TorchAutocast(enabled=True, device_type="cuda", dtype=torch.float16)
        if dev.type == "cuda"
        else TorchAutocast(enabled=False)
    )

    # 2. Allocate Transformer directly in target dtype & device (2.55 GB VRAM for Large, ~0 heap RAM)
    prev_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(weight_dtype)
        model = LMModel(
            condition_provider=condition_provider,
            card=cfg.card,
            dim=cfg.dim,
            num_heads=cfg.num_heads,
            hidden_scale=4,
            cfg_coef=1.0,
            autocast=autocast,
            num_layers=cfg.num_layers,
            max_period=10000,
            device=dev,
        )
    finally:
        torch.set_default_dtype(prev_dtype)

    model.eval()
    model.to(dev)
    model.condition_provider.to(device=dev, dtype=torch.float32)

    # 3. Stream safetensors one tensor at a time into the allocated parameters
    state_params = dict(model.named_parameters())
    state_bufs = dict(model.named_buffers())
    matched = 0
    with torch.no_grad(), safe_open(str(weights_path), framework="pt", device="cpu") as sf_handle:
        for key in sf_handle.keys():
            if key.startswith(("emb.1.", "linears.1.")):
                raise ValueError("Unsupported multi-codebook MuScriptor checkpoint.")
            mapped = key
            if key.startswith("emb.0."):
                mapped = "emb." + key[len("emb.0."):]
            elif key.startswith("linears.0."):
                mapped = "linear." + key[len("linears.0."):]
            tensor = sf_handle.get_tensor(key)
            if mapped in state_params:
                p = state_params[mapped]
                p.copy_(tensor.to(device=p.device, dtype=p.dtype))
                matched += 1
            elif mapped in state_bufs:
                b = state_bufs[mapped]
                b.copy_(tensor.to(device=b.device, dtype=b.dtype))
                matched += 1
            del tensor

    if matched < len(state_params):
        raise RuntimeError(f"Incomplete streaming load ({matched}/{len(state_params)} tensors).")

    tokenizer = MT3Tokenizer(
        instrument_vocabulary="MT3_FULL_PLUS",
        max_shift_steps=1001,
    )
    return TranscriptionModel(model=model, tokenizer=tokenizer, device=dev)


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
                try:
                    return _load_muscriptor_streaming(size, torch.device("cpu"), torch.float32)
                except Exception:
                    return TranscriptionModel.load_model(weights_path=size, device="cpu", dtype="float32")
            # Stream fp16 weights directly to GPU (2.55 GB VRAM, minimal CPU RAM)
            log(f"Ładowanie MuScriptor ({size}, float16) na GPU...")
            try:
                return _load_muscriptor_streaming(size, torch.device("cuda"), torch.float16)
            except torch.cuda.OutOfMemoryError:
                raise
            except Exception:
                # Fallback for future muscriptor versions with altered internal class names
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
            try:
                return _load_muscriptor_streaming(size, torch.device("cpu"), torch.float32)
            except Exception:
                return TranscriptionModel.load_model(weights_path=size, device="cpu", dtype="float32")

    log(f"Ładowanie MuScriptor ({size}) na CPU...")
    try:
        return _load_muscriptor_streaming(size, torch.device("cpu"), torch.float32)
    except Exception:
        return TranscriptionModel.load_model(weights_path=size, device="cpu", dtype="float32")


def _fmt_eta(seconds: float) -> str:
    sec = max(0, int(round(seconds)))
    if sec < 60:
        return f"~{sec} s"
    mins, rem = divmod(sec, 60)
    if mins < 10:
        return f"~{mins} min {rem:02d} s"
    return f"~{mins} min"


def _events_to_notes(
    tm,
    events,
    stage_label: str = "MuScriptor",
    on_progress: Optional[Callable[[float, str], None]] = None,
    cancel_event=None,
):
    import time
    from muscriptor.events import NoteEndEvent, NoteStartEvent, ProgressEvent
    from muscriptor.tokenizer.notes import DRUM_PROGRAM, Note

    open_notes: dict[int, Note] = {}
    notes: list[Note] = []
    program_names: dict[int, str] = {}
    t_start: Optional[float] = None

    for ev in events:
        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("Anulowano przez użytkownika.")
        if isinstance(ev, ProgressEvent):
            completed = int(getattr(ev, "completed", 0))
            total = max(1, int(getattr(ev, "total", 1)))
            if completed == 0 or t_start is None:
                t_start = time.monotonic()
                if on_progress is not None:
                    on_progress(0.0, f"{stage_label}: 0/{total} (0%)...")
            else:
                frac = min(1.0, completed / float(total))
                elapsed = max(0.01, time.monotonic() - t_start)
                eta = (elapsed / completed) * max(0, total - completed)
                pct = int(round(frac * 100))
                if on_progress is not None:
                    if completed < total:
                        on_progress(frac, f"{stage_label}: {completed}/{total} ({pct}%) — zostało {_fmt_eta(eta)}")
                    else:
                        on_progress(1.0, f"{stage_label}: {total}/{total} (100%)")
            continue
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
    finally:
        from app.core.score_polish import free_gpu_memory
        free_gpu_memory()


def _reorder_midi_orchestrally(mid, prog_sort_key: dict[int, int]) -> None:
    """Sort instrument tracks of a mido.MidiFile into standard orchestral score order (keeping tempo track 0)."""
    if len(mid.tracks) <= 2:
        return
    # Detect whether track 0 is a pure meta/tempo track (no note_on messages)
    has_notes_t0 = any(msg.type == "note_on" for msg in mid.tracks[0])
    head = [] if has_notes_t0 else [mid.tracks[0]]
    inst_tracks = mid.tracks if has_notes_t0 else mid.tracks[1:]

    def _track_key(tr) -> int:
        is_drum = any(getattr(m, "channel", None) == 9 for m in tr if m.type == "note_on")
        if is_drum:
            return prog_sort_key.get(128, 58)
        for m in tr:
            if m.type == "program_change":
                return prog_sort_key.get(m.program, 80)
        return 80

    mid.tracks = head + sorted(inst_tracks, key=_track_key)


def _clean_sheet_midi_meta(mid, bpm: Optional[float], time_sig_tuple: Optional[tuple[int, int]]) -> None:
    """Inject explicit time signature into track 0 of MuScriptor's sheet MIDI (preserving its BeatGrid tempo map so MuseScore honors the meter)."""
    import mido

    if not mid.tracks or time_sig_tuple is None:
        return

    for tr in mid.tracks:
        new_msgs = []
        carried_dt = 0
        for msg in tr:
            if msg.type == "time_signature":
                carried_dt += msg.time
            else:
                if carried_dt > 0:
                    msg = msg.copy(time=msg.time + carried_dt)
                    carried_dt = 0
                new_msgs.append(msg)
        tr[:] = new_msgs

    num, den = time_sig_tuple
    mid.tracks[0].insert(0, mido.MetaMessage("time_signature", numerator=num, denominator=den, time=0))


def transcribe_single_muscriptor(
    wav_path: Path,
    midi_out: Path,
    instrument: str,
    device: str = "cpu",
    model_size: str = "auto",
    log: Callable[[str], None] = print,
    on_progress: Optional[Callable[[float, str], None]] = None,
    cancel_event=None,
) -> Path:
    """Transcribe a single target instrument (or family) with MuScriptor."""
    from app.core.score_polish import free_gpu_memory
    from muscriptor.tokenizer.notes import trim_overlapping_notes, validate_notes
    from muscriptor.utils.midi import ExportOptions, notes_to_midi

    size = resolve_muscriptor_size(model_size, device)
    groups = SINGLE_INSTRUMENT_GROUPS.get(instrument)
    beat_grid = _detect_shared_beat_grid(wav_path)
    tm = _load_muscriptor_model(size, device, log=log)
    try:
        log(f"Transkrypcja '{instrument}' (MuScriptor {size})...")
        notes, prog_names = _events_to_notes(
            tm,
            tm.transcribe(wav_path, instruments=groups),
            stage_label=f"MuScriptor {size} ({instrument})",
            on_progress=on_progress,
            cancel_event=cancel_event,
        )
    finally:
        del tm
        free_gpu_memory()

    if not notes:
        raise RuntimeError(f"MuScriptor nie wykrył żadnych nut dla instrumentu '{instrument}'.")

    onsets = [n.onset for n in notes]
    if beat_grid is not None:
        beat_grid = beat_grid.with_onset_delay(onsets)
    notes = validate_notes(notes, fix=True)
    notes = trim_overlapping_notes(notes, sort=True)
    m = notes_to_midi(notes, program_names=prog_names, beat_grid=beat_grid, options=ExportOptions(fill_gaps=0.20))
    m.save(str(midi_out))
    return midi_out


def transcribe_all_muscriptor(
    orig_wav: Path,
    midi_out: Path,
    sheet_midi_out: Optional[Path] = None,
    stems_out_dir: Optional[Path] = None,
    separate_piano_fn: Optional[Callable[[Path], tuple[Path, Path]]] = None,
    device: str = "cpu",
    model_size: str = "auto",
    log: Callable[[str], None] = print,
    on_progress: Optional[Callable[[float, str], None]] = None,
    cancel_event=None,
) -> dict[str, object]:
    """Full orchestral / multi-instrument transcription with MuScriptor + AST + shared BeatGrid.

    If AST detects prominent piano and `separate_piano_fn` is provided, runs 2-pass
    (isolated piano + non-piano orchestra) merged onto ONE shared BeatGrid from `orig_wav`.
    """
    import numpy as np
    import soundfile as sf
    from muscriptor.tokenizer.notes import trim_overlapping_notes, validate_notes
    from muscriptor.utils.midi import ExportOptions, notes_to_midi

    size = resolve_muscriptor_size(model_size, device)
    if on_progress:
        on_progress(0.02, "Wykrywanie instrumentów (AST AudioSet)...")
    ast_groups, piano_prob = detect_instruments_ast(orig_wav, device=device, exclude_piano=False, log=log)
    beat_grid = _detect_shared_beat_grid(orig_wav)

    use_two_pass = False
    piano_wav: Optional[Path] = None
    no_piano_wav: Optional[Path] = None

    if piano_prob >= 0.25 and separate_piano_fn is not None:
        log(f"Wykryto silną partię pianina (AST={piano_prob:.2f}) — uruchamiam tryb 2-pass (pianino + orkiestra)...")
        if on_progress:
            on_progress(0.08, "Separacja pianina od orkiestry (BS-RoFormer-SW)...")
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

    all_notes: list = []
    program_names: dict[int, str] = {}

    if use_two_pass and piano_wav is not None and no_piano_wav is not None:
        orch_groups, _ = detect_instruments_ast(no_piano_wav, device=device, exclude_piano=True, log=log)
        tm = _load_muscriptor_model(size, device, log=log)
        try:
            log(f"Transkrypcja pianina (MuScriptor {size}, 1/2)...")
            p_notes, p_names = _events_to_notes(
                tm,
                tm.transcribe(piano_wav, instruments=["acoustic_piano"]),
                stage_label=f"MuScriptor {size} (1/2 pianino)",
                on_progress=(lambda f, m: on_progress(0.20 + 0.35 * f, m)) if on_progress else None,
                cancel_event=cancel_event,
            )
            all_notes.extend(p_notes)
            program_names.update(p_names)

            log(f"Transkrypcja orkiestry / pozostałych instrumentów (MuScriptor {size}, 2/2)...")
            o_notes, o_names = _events_to_notes(
                tm,
                tm.transcribe(no_piano_wav, instruments=orch_groups),
                stage_label=f"MuScriptor {size} (2/2 orkiestra)",
                on_progress=(lambda f, m: on_progress(0.55 + 0.43 * f, m)) if on_progress else None,
                cancel_event=cancel_event,
            )
            all_notes.extend(o_notes)
            program_names.update(o_names)
        finally:
            del tm
            from app.core.score_polish import free_gpu_memory
            free_gpu_memory()
    else:
        tm = _load_muscriptor_model(size, device, log=log)
        try:
            log(f"Transkrypcja wszystkich instrumentów (MuScriptor {size}, 1-pass)...")
            o_notes, o_names = _events_to_notes(
                tm,
                tm.transcribe(orig_wav, instruments=ast_groups),
                stage_label=f"MuScriptor {size}",
                on_progress=(lambda f, m: on_progress(0.10 + 0.88 * f, m)) if on_progress else None,
                cancel_event=cancel_event,
            )
            all_notes.extend(o_notes)
            program_names.update(o_names)
        finally:
            del tm
            from app.core.score_polish import free_gpu_memory
            free_gpu_memory()

    if not all_notes:
        raise RuntimeError("MuScriptor nie wykrył żadnych nut w tym nagraniu.")

    from app.core.score_polish import format_instrument_display
    from muscriptor.tokenizer.notes import DRUM_PROGRAM

    counts: dict[int, int] = {}
    for n in all_notes:
        counts[n.program] = counts.get(n.program, 0) + 1

    keep_progs = {p for p, c in counts.items() if c >= 15}
    active_progs = keep_progs or set(counts.keys())
    clean_notes = [n for n in all_notes if n.program in active_progs]

    # Map every program to orchestral sort order + clean Polish display name
    _PL_ASCII = str.maketrans("ąćęłńóśźżĄĆĘŁŃÓŚŹŻ", "acelnoszzACELNOSZZ")
    prog_sort: dict[int, int] = {}
    polish_names: dict[int, str] = {}
    midi_ascii_names: dict[int, str] = {}
    for prog in active_progs:
        is_d = (prog == DRUM_PROGRAM)
        raw_nm = program_names.get(prog, "drums" if is_d else f"prog_{prog}")
        order_key, disp_nm = format_instrument_display(raw_nm, program=(0 if is_d else prog), is_drum=is_d)
        prog_sort[prog] = order_key
        polish_names[prog] = disp_nm
        midi_ascii_names[prog] = disp_nm.translate(_PL_ASCII)

    onsets = [n.onset for n in clean_notes]
    if beat_grid is not None:
        beat_grid = beat_grid.with_onset_delay(onsets)
    detected_bpm = float(beat_grid.bpm) if (beat_grid is not None and getattr(beat_grid, "bpm", None)) else None

    # Determine reliable time signature (BeatGrid first, fallback to our regularized beat-this meter detector!)
    ts_tuple: Optional[tuple[int, int]] = None
    if beat_grid is not None and getattr(beat_grid, "beats_per_bar", None):
        bpb_bg = int(beat_grid.beats_per_bar)
        if bpb_bg in (2, 3, 4):
            ts_tuple = (bpb_bg, 4)
        elif bpb_bg == 6:
            ts_tuple = (6, 8)
    if ts_tuple is None:
        try:
            from app.core.rhythm_engine import analyze_audio_rhythm
            import pretty_midi as _pm
            dummy_n = [_pm.Note(80, 60, float(n.onset), float(n.offset)) for n in clean_notes[:64]]
            r_info = analyze_audio_rhythm(orig_wav, dummy_n, device=device)
            ts_str = str(r_info.get("time_sig") or "")
            if "/" in ts_str:
                a, b = ts_str.split("/", 1)
                if a.isdigit() and b.isdigit():
                    ts_tuple = (int(a), int(b))
            if detected_bpm is None and r_info.get("bpm"):
                detected_bpm = float(r_info["bpm"])
        except Exception:
            pass

    clean_notes = validate_notes(clean_notes, fix=True)
    clean_notes = trim_overlapping_notes(clean_notes, sort=True)

    # Save natural playback MIDI (ordered orchestrally, ASCII-safe track names for MIDI 1.0)
    m_full = notes_to_midi(clean_notes, program_names=midi_ascii_names, beat_grid=beat_grid, options=ExportOptions())
    _reorder_midi_orchestrally(m_full, prog_sort)
    m_full.save(str(midi_out))

    # Optionally save gap-filled MIDI for cleaner sheet engraving (explicit time sig + clean single BPM)
    if sheet_midi_out is not None:
        m_sheet = notes_to_midi(
            clean_notes,
            program_names=midi_ascii_names,
            beat_grid=beat_grid,
            options=ExportOptions(fill_gaps=0.20),
        )
        _reorder_midi_orchestrally(m_sheet, prog_sort)
        _clean_sheet_midi_meta(m_sheet, detected_bpm, ts_tuple)
        m_sheet.save(str(sheet_midi_out))

    # Export per-instrument MIDIs (both playback & sheet-ready) in orchestral order
    ordered_progs = sorted(active_progs, key=lambda p: (prog_sort.get(p, 80), p))
    summary: dict[str, int] = {}
    parts_midis: list[tuple[str, bool, Path, Path]] = []
    if stems_out_dir is not None:
        stems_out_dir.mkdir(parents=True, exist_ok=True)
    used_names: dict[str, int] = {}
    for prog in ordered_progs:
        p_only = [n for n in clean_notes if n.program == prog]
        if not p_only:
            continue
        is_d = (prog == DRUM_PROGRAM)
        base_disp = polish_names[prog]
        cnt_dup = used_names.get(base_disp, 0) + 1
        used_names[base_disp] = cnt_dup
        disp_nm = base_disp if cnt_dup == 1 else f"{base_disp} {cnt_dup}"
        summary[disp_nm] = len(p_only)
        if stems_out_dir is not None:
            safe = "".join(c if (c.isalnum() or c in " _-") else "_" for c in disp_nm).strip().replace(" ", "_")
            play_p = stems_out_dir / f"{safe}_play.mid"
            sheet_p = stems_out_dir / f"{safe}_sheet.mid"
            notes_to_midi(p_only, program_names=midi_ascii_names, beat_grid=beat_grid, options=ExportOptions()).save(str(play_p))
            m_part_sheet = notes_to_midi(p_only, program_names=midi_ascii_names, beat_grid=beat_grid, options=ExportOptions(fill_gaps=0.20))
            _clean_sheet_midi_meta(m_part_sheet, detected_bpm, ts_tuple)
            m_part_sheet.save(str(sheet_p))
            parts_midis.append((disp_nm, is_d, play_p, sheet_p))

    return {
        "midi_path": midi_out,
        "summary": summary,
        "detected_bpm": detected_bpm,
        "parts_midis": parts_midis,
    }
