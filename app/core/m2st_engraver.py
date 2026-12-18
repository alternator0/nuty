"""MIDI2ScoreTransformer (Tim Beyer, ISMIR 2024) inference wrapper for Nuty.

Lazy-downloads the official MIDI2ScoreTF.ckpt (~372 MB) on first use into
the user's local models cache, supports optional time-signature decoder locking,
and works cleanly with both transformers 4.x and 5.x + standard music21.
"""

from __future__ import annotations

import os
import sys
import tempfile
import urllib.request
from pathlib import Path
from typing import Callable, Optional

import pretty_midi
import torch
import torch.nn.functional as F


M2ST_CKPT_URL = (
    "https://github.com/TimFelixBeyer/MIDI2ScoreTransformer/"
    "releases/download/v0.0.1/MIDI2ScoreTF.ckpt"
)
M2ST_CKPT_NAME = "MIDI2ScoreTF.ckpt"

# Supported meter locks -> measure length in quarter-note beats
TIME_SIG_BEATS: dict[str, float] = {
    "4/4": 4.0,
    "3/4": 3.0,
    "6/8": 3.0,
    "2/4": 2.0,
}


def get_m2st_cache_dir() -> Path:
    if sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "Nuty" / "models"
    else:
        base = Path.home() / ".cache" / "nuty" / "models"
    return base / "midi2scoretransformer"


def ensure_m2st_checkpoint(log: Callable[[str], None] = print) -> Path:
    cache_dir = get_m2st_cache_dir()
    cache_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = cache_dir / M2ST_CKPT_NAME
    if ckpt_path.exists() and ckpt_path.stat().st_size > 100_000_000:
        return ckpt_path

    log("Pobieranie wag MIDI2ScoreTransformer (372 MB, jednorazowo)...")
    tmp_path = cache_dir / f"{M2ST_CKPT_NAME}.part"
    req = urllib.request.Request(M2ST_CKPT_URL, headers={"User-Agent": "Nuty/1.1"})
    with urllib.request.urlopen(req, timeout=180) as resp, open(tmp_path, "wb") as f:
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            f.write(chunk)
    tmp_path.replace(ckpt_path)
    log("Pobrano wagi MIDI2ScoreTransformer.")
    return ckpt_path


def _load_m2st_modules():
    """Add vendored m2st folder to sys.path so internal imports resolve cleanly."""
    m2st_dir = str(Path(__file__).resolve().parent / "m2st")
    if m2st_dir not in sys.path:
        sys.path.insert(0, m2st_dir)

    from config import MyModelConfig
    # Compatibility shims for transformers 5.x loading 4.x pickled configs
    if not hasattr(MyModelConfig, "_attn_implementation_internal"):
        MyModelConfig._attn_implementation_internal = "eager"
    if not hasattr(MyModelConfig, "_experts_implementation_internal"):
        MyModelConfig._experts_implementation_internal = "eager"

    from models.roformer import Roformer
    from score_utils import postprocess_score
    from tokenizer import MultistreamTokenizer, PARAMS, one_hot_bucketing

    return Roformer, MultistreamTokenizer, postprocess_score, PARAMS, one_hot_bucketing


def _make_locked_generate(model, db_idx: int, off_max: int):
    """Wrap model.generate to constrain measures to a fixed quarter-note length."""
    impossible_accidentals = {
        0: [1, 4], 1: [0, 2, 5], 2: [1, 3], 3: [2, 4, 5], 4: [0, 3], 5: [1, 4],
        6: [0, 2, 5], 7: [1, 3], 8: [0, 2, 4, 5], 9: [1, 3], 10: [2, 4, 5], 11: [0, 3],
    }
    never_allowed = [0, 4, 6]

    @torch.no_grad()
    def _generate(x, y=None, max_length=512, temperature=1.0, top_k=1, kv_cache=False):
        B, _, _ = x["pitch"].shape
        dev = x["pitch"].device
        conf = model.dec_config
        y_start_token = {
            "offset": torch.zeros((B, 1, conf.out_offset_vocab_size), device=dev),
            "downbeat": torch.zeros((B, 1, conf.out_downbeat_vocab_size), device=dev),
            "duration": torch.zeros((B, 1, conf.out_duration_vocab_size), device=dev),
            "pitch": torch.zeros((B, 1, conf.out_pitch_vocab_size), device=dev),
            "accidental": torch.zeros((B, 1, conf.out_accidental_vocab_size), device=dev),
            "keysignature": torch.zeros((B, 1, conf.out_keysignature_vocab_size), device=dev),
            "velocity": torch.zeros((B, 1, conf.out_velocity_vocab_size), device=dev),
            "grace": torch.zeros((B, 1, conf.out_grace_vocab_size), device=dev),
            "trill": torch.zeros((B, 1, conf.out_trill_vocab_size), device=dev),
            "staccato": torch.zeros((B, 1, conf.out_staccato_vocab_size), device=dev),
            "voice": torch.zeros((B, 1, conf.out_voice_vocab_size), device=dev),
            "stem": torch.zeros((B, 1, conf.out_stem_vocab_size), device=dev),
            "hand": torch.zeros((B, 1, conf.out_hand_vocab_size), device=dev),
            "pad": torch.zeros((B, 1), device=dev).long(),
        }
        encoder_hidden_states = model.forward_enc(x, attention_mask=x["pad"])
        encoder_attention_mask = x["pad"]
        if y is None:
            y = y_start_token
            past_key_values = None
        else:
            y = {k: torch.cat([y_start_token[k], y[k]], dim=1) for k in y.keys()}
            past_key_values = model.forward_dec(
                input_streams={k: torch.roll(v[:, :-1], -1, 1) for k, v in y.items()},
                encoder_hidden_states=encoder_hidden_states,
                encoder_attention_mask=encoder_attention_mask,
                past_key_values=None,
                use_cache=True,
            )[1]

        for _ in range(max_length + 1 - y["pad"].shape[1]):
            if kv_cache:
                y_pred, past_key_values = model.forward_dec(
                    input_streams={k: v[:, -1:] for k, v in y.items()},
                    encoder_hidden_states=encoder_hidden_states,
                    encoder_attention_mask=encoder_attention_mask,
                    past_key_values=past_key_values,
                    use_cache=True,
                )
            else:
                shifted_y = {k: torch.roll(v, -1, 1) for k, v in y.items()}
                y_pred = model.forward_dec(
                    input_streams=shifted_y,
                    encoder_hidden_states=encoder_hidden_states,
                    encoder_attention_mask=encoder_attention_mask,
                )
            for k in y.keys():
                logits = y_pred[k][:, -1, :] / temperature
                if k == "offset":
                    logits[:, off_max:] = -float("Inf")
                elif k == "downbeat":
                    allowed_mask = torch.ones_like(logits, dtype=torch.bool)
                    allowed_mask[:, 0] = False
                    allowed_mask[:, db_idx] = False
                    logits[allowed_mask] = -float("Inf")
                    if y["offset"].shape[1] > 1:
                        pred_off = y_pred["offset"][:, -1, :off_max].argmax(-1)
                        prev_off = y["offset"][:, -2].argmax(-1)
                        logits[pred_off < prev_off, 0] = -float("Inf")
                elif k == "accidental":
                    for i in range(logits.shape[0]):
                        predicted_pitch = y["pitch"][i, -1].argmax()
                        logits[i, impossible_accidentals[predicted_pitch.item() % 12] + never_allowed] = float("-inf")
                if top_k is not None:
                    v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                    logits[logits < v[:, [-1]]] = -float("Inf")
                probs = (
                    F.softmax(logits, dim=-1)
                    if k != "pad"
                    else torch.cat([1 - F.sigmoid(logits), F.sigmoid(logits)], dim=-1)
                )
                next_token = torch.multinomial(probs, num_samples=1)
                if k == "pad":
                    y[k] = torch.cat([y[k], probs.argmax(-1, keepdim=True)], dim=1)
                else:
                    y[k] = torch.cat([y[k], F.one_hot(next_token, num_classes=y_pred[k].shape[-1])], dim=1)
            mask = y["pad"][:, -1] == 0
            for k in y.keys():
                if k != "pad":
                    y[k][mask, -1] = 0

        for k in y.keys():
            y[k] = y[k][:, 1:]
        y["pad"] = y["pad"].unsqueeze(-1).float()
        return y

    return _generate


def _infer_chunked(x: dict[str, torch.Tensor], model, overlap: int = 64, chunk: int = 512) -> dict[str, torch.Tensor]:
    single = x["pitch"].ndim == 2
    if single:
        x = {k: v.unsqueeze(0) for k, v in x.items()}
    dev = next(model.parameters()).device
    dev_type = "cuda" if dev.type == "cuda" else "cpu"
    x = {k: v.to(dev) for k, v in x.items()}

    y_full = None
    for i in range(0, max(x["pitch"].shape[1] - overlap, 1), chunk - overlap):
        x_chunk = {k: v[:, i : i + chunk] for k, v in x.items()}
        if i == 0 or overlap == 0:
            y_hat = model.generate(x=x_chunk, top_k=1, max_length=chunk, kv_cache=True)
        else:
            y_hat_prev = {
                k: v[:, -overlap:] if k != "pad" else v[:, -overlap:, 0]
                for k, v in y_full.items()
            }
            with torch.autocast(device_type=dev_type, enabled=(dev_type == "cuda")):
                y_hat = model.generate(x=x_chunk, y=y_hat_prev, top_k=1, max_length=chunk, kv_cache=True)
            y_hat = {k: v[:, overlap:] for k, v in y_hat.items()}

        if y_full is None:
            y_full = y_hat
        else:
            for k in y_full:
                y_full[k] = torch.cat((y_full[k], y_hat[k]), dim=1)

    if single:
        return {k: v[0].cpu() for k, v in y_full.items()}
    return {k: v.cpu() for k, v in y_full.items()}


def engrave_piano_m2st(
    midi_path: Path,
    musicxml_out: Path,
    device: str = "auto",
    time_sig: str = "auto",
    trim_silence: bool = True,
    user_bpm: Optional[float] = None,
    log: Callable[[str], None] = print,
) -> tuple[Path, float, str]:
    """Run MIDI2ScoreTransformer on piano MIDI and write raw MusicXML + estimated playback BPM."""
    ckpt_path = ensure_m2st_checkpoint(log=log)
    Roformer, MultistreamTokenizer, postprocess_score, PARAMS, one_hot_bucketing = _load_m2st_modules()

    dev = "cuda" if (device == "cuda" or (device == "auto" and torch.cuda.is_available())) else "cpu"
    log(f"MIDI2ScoreTransformer (Klasyka / Rubato) na {dev.upper()}...")

    # PyTorch 2.6+ defaults weights_only=True; Lightning ckpt stores MyModelConfig pickled under transformers 4.x
    from config import MyModelConfig
    _orig_load = torch.load

    def _refresh_config(obj):
        if isinstance(obj, MyModelConfig):
            raw = {k: v for k, v in obj.__dict__.items() if not k.startswith("_")}
            return MyModelConfig(**raw)
        return obj

    def _patched_load(*args, **kwargs):
        kwargs["weights_only"] = False
        ckpt = _orig_load(*args, **kwargs)
        if isinstance(ckpt, dict) and isinstance(ckpt.get("hyper_parameters"), dict):
            hp = ckpt["hyper_parameters"]
            for key in ("enc_configuration", "dec_configuration"):
                if key in hp:
                    hp[key] = _refresh_config(hp[key])
        return ckpt

    torch.load = _patched_load
    try:
        model = Roformer.load_from_checkpoint(str(ckpt_path), map_location=dev)
    finally:
        torch.load = _orig_load

    model.eval()
    model.to(dev)

    raw_notes = MultistreamTokenizer.midi_to_list(str(midi_path))
    if not raw_notes:
        raise ValueError("Plik MIDI nie zawiera żadnych nut.")

    t0 = raw_notes[0].start
    orig_span = max(1.0, max(n.end for n in raw_notes) - t0)

    # Optionally trim leading silence so note 1 starts cleanly at t = 0.0
    with tempfile.TemporaryDirectory(prefix="nuty_m2st_") as tmp:
        work_midi = midi_path
        if trim_silence and t0 > 0.05:
            pm_trim = pretty_midi.PrettyMIDI(initial_tempo=120.0)
            inst = pretty_midi.Instrument(program=0, name="Piano")
            for n in raw_notes:
                inst.notes.append(
                    pretty_midi.Note(
                        n.velocity,
                        n.pitch,
                        max(0.0, n.start - t0),
                        max(0.04, n.end - t0),
                    )
                )
            pm_trim.instruments.append(inst)
            work_midi = Path(tmp) / "trimmed.mid"
            pm_trim.write(str(work_midi))

        ts_clean = (time_sig or "auto").strip().lower()
        lock_note = ""
        if ts_clean in TIME_SIG_BEATS:
            beats_len = TIME_SIG_BEATS[ts_clean]
            db_idx = int(one_hot_bucketing([beats_len], **PARAMS["downbeat"]).argmax().item())
            off_max = int(one_hot_bucketing([beats_len], **PARAMS["offset"]).argmax().item())
            model.generate = _make_locked_generate(model, db_idx, off_max)
            lock_note = f", metrum {ts_clean}"

        x = MultistreamTokenizer.tokenize_midi(str(work_midi))
        y_hat = _infer_chunked(x, model)
        mxl = MultistreamTokenizer.detokenize_mxl(y_hat)
        mxl = postprocess_score(mxl)
        mxl.write("musicxml", fp=str(musicxml_out), makeNotation=False)

    score_ql = float(mxl.highestTime) if getattr(mxl, "highestTime", 0) else 0.0
    if user_bpm and user_bpm > 0:
        playback_bpm = float(user_bpm)
    elif score_ql > 0:
        playback_bpm = float(max(40, min(220, round((score_ql / orig_span) * 60.0))))
    else:
        playback_bpm = 120.0

    info = f"MIDI2ScoreTransformer (Klasyka / Rubato{lock_note}, tempo ~{int(round(playback_bpm))} BPM)"
    return musicxml_out, playback_bpm, info
