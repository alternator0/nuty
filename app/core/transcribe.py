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
from dataclasses import dataclass, field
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
    separate: bool | str = "auto"
    restore: bool = False
    title: str = ""
    composer: str = ""
    hand_split: str = "viterbi"
    split_pitch: str = "C4"
    time_sig: str = "auto"
    rhythm_mode: str = "auto"
    swing_mode: str = "auto"
    trim_silence: bool = True
    tab_mode: str = "notation"
    transpose: str = "C"
    quantize_grid: str = "auto"
    renderer: str = "auto"
    from_midi: bool = False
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
    mscz_path: Optional[Path] = None
    detected_key: str = ""
    key_changes: int = 0
    detected_bpm: Optional[float] = None
    detected_time_sig: str = ""
    elapsed_sec: float = 0.0
    part_dirs: list[Path] = field(default_factory=list)
    cache_path: Optional[Path] = None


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


from contextlib import contextmanager


def _fmt_live_eta(seconds: float) -> str:
    sec = max(0, int(round(seconds)))
    if sec < 60:
        return f"~{sec} s"
    mins, rem = divmod(sec, 60)
    if mins < 10:
        return f"~{mins} min {rem:02d} s"
    return f"~{mins} min"


@contextmanager
def _capture_tqdm_progress(
    label: str,
    p_start: float,
    p_end: float,
    progress_cb: Callable[[float], None],
    status_cb: Callable[[str], None],
    cancel_event: Optional[threading.Event] = None,
):
    """Hook tqdm.update temporarily so BS-RoFormer reports live chunk progress, ETA, and respects Cancel."""
    try:
        import tqdm.std as _tqdm_std
    except Exception:
        yield
        return

    orig_update = _tqdm_std.tqdm.update
    t0_map: dict[int, float] = {}

    def _hooked_update(self, n=1):
        if cancel_event is not None and cancel_event.is_set():
            raise JobCancelledError("Przerwano przez użytkownika.")
        res = orig_update(self, n)
        try:
            tot = getattr(self, "total", None)
            cur = getattr(self, "n", 0)
            if tot and tot > 1:
                oid = id(self)
                now = time.monotonic()
                t0 = t0_map.setdefault(oid, now)
                frac = min(1.0, max(0.0, cur / float(tot)))
                progress_cb(p_start + (p_end - p_start) * frac)
                pct = int(round(frac * 100))
                if cur > 0 and cur < tot:
                    eta = ((now - t0) / cur) * (tot - cur)
                    status_cb(f"{label}: {int(cur)}/{int(tot)} ({pct}%) — zostało {_fmt_live_eta(eta)}")
                elif cur >= tot:
                    status_cb(f"{label}: {int(tot)}/{int(tot)} (100%)")
        except JobCancelledError:
            raise
        except Exception:
            pass
        return res

    _tqdm_std.tqdm.update = _hooked_update
    try:
        yield
    finally:
        _tqdm_std.tqdm.update = orig_update


def _unique_output_dir(base_dir: Path, base_name: str) -> tuple[Path, str]:
    """Return a clean output folder without overwriting an existing non-empty run."""
    cand = base_dir / base_name
    if not cand.exists() or not any(cand.iterdir()):
        cand.mkdir(parents=True, exist_ok=True)
        return cand, base_name
    idx = 2
    while True:
        name_i = f"{base_name}_{idx}"
        cand_i = base_dir / name_i
        if not cand_i.exists() or not any(cand_i.iterdir()):
            cand_i.mkdir(parents=True, exist_ok=True)
            return cand_i, name_i
        idx += 1


def _build_summary_line(meta: dict[str, object], elapsed_sec: float, n_parts: int = 0) -> str:
    bits = []
    if meta.get("key"):
        k_str = str(meta["key"])
        kc = int(meta.get("key_changes") or 0)
        if kc > 0:
            k_str += f" (modulacje: {kc})"
        bits.append(f"Tonacja: {k_str}")
    if meta.get("bpm"):
        bits.append(f"Tempo: {int(round(float(meta['bpm'])))} BPM")
    if meta.get("time_sig"):
        bits.append(f"Metrum: {meta['time_sig']}")
    if n_parts > 0:
        bits.append(f"Osobne głosy: {n_parts} (folder instrumenty/)")
    bits.append(f"Czas: {_fmt_live_eta(elapsed_sec).lstrip('~')}")
    return " • ".join(bits)


def run_pipeline(
    cfg: JobConfig,
    log: Callable[[str], None] = print,
    progress: Callable[[float], None] = lambda _: None,
    cancel_event: Optional[threading.Event] = None,
    status: Optional[Callable[[str], None]] = None,
) -> JobResult:
    """Execute the full transcription pipeline with progress, log, live ETA & cancellation support."""
    from app.core.score_polish import extract_score_summary, format_instrument_display, free_gpu_memory

    t_job_start = time.monotonic()
    status_cb = status or (lambda _: None)
    _check_cancel(cancel_event)
    source_str = cfg.source.strip()
    source_is_url = is_url(source_str)
    input_path: Optional[Path] = None
    from_midi = bool(cfg.from_midi)

    if not source_is_url:
        input_path = Path(source_str).expanduser().resolve()
        if not input_path.exists():
            raise FileNotFoundError(f"Plik nie istnieje: {input_path}")
        if input_path.suffix.lower() in {".mid", ".midi"}:
            from_midi = True

    device = resolve_device(cfg.device)
    gpu_label = torch.cuda.get_device_name(0) if device == "cuda" else "CPU"
    log(f"Urządzenie obliczeniowe: {gpu_label}")
    progress(0.05)

    # Ensure local bin/ is on PATH for ffmpeg/ffprobe used by yt-dlp & audio-separator
    local_bin = APP_ROOT / "bin"
    if local_bin.exists():
        os.environ["PATH"] = str(local_bin) + os.pathsep + os.environ.get("PATH", "")

    saved_audios: list[Path] = []
    saved_midi: Optional[Path] = None
    part_dirs: list[Path] = []

    with tempfile.TemporaryDirectory(prefix="nuty_work_") as tmp:
        tmp_dir = Path(tmp)
        inferred_name = cfg.title.strip()

        if from_midi and input_path is not None:
            if not inferred_name:
                inferred_name = input_path.stem
            base_name = sanitize_filename(inferred_name)
            output_dir, _ = _unique_output_dir(cfg.output_base_dir.expanduser().resolve(), base_name)
            log(f"Folder wynikowy: {output_dir}")
            musicxml_out = output_dir / f"{base_name}.musicxml"
            pdf_out = output_dir / f"{base_name}.pdf"
            mscz_out = output_dir / f"{base_name}.mscz"
            midi_out = output_dir / f"{base_name}.mid"
            tmp_midi = input_path
            target_wav = None
            progress(0.55)
        else:
            if source_is_url:
                _check_cancel(cancel_event)
                status_cb("Pobieranie audio z linku (yt-dlp)...")
                log("Pobieranie audio z linku (yt-dlp)...")
                ffmpeg_path = find_ffmpeg()
                dl_dir = tmp_dir / "yt_dl"
                dl_dir.mkdir(parents=True, exist_ok=True)
                out_tmpl = str(dl_dir / "%(title).80B.%(ext)s")
                base_cmd = [
                    sys.executable, "-m", "yt_dlp",
                    "--no-playlist",
                    "--force-ipv4",
                    "--retries", "3",
                    "--fragment-retries", "3",
                    "--restrict-filenames",
                    "-f", "bestaudio/best",
                    "--no-warnings",
                ]
                if ffmpeg_path:
                    base_cmd.extend(["--ffmpeg-location", str(Path(ffmpeg_path).parent)])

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
                    for stale in dl_dir.glob("*"):
                        try:
                            stale.unlink()
                        except Exception:
                            pass
                    if idx > 0:
                        log(f"Ponawiam pobieranie z innym klientem YouTube (próba {idx + 1}/{len(strategies)})...")
                    cmd = [*base_cmd, *extra_args, "-o", out_tmpl, source_str]
                    res = _run_cancellable(cmd, cancel_event=cancel_event)
                    matches = [p for p in dl_dir.glob("*") if p.is_file() and not p.name.endswith(".part") and not p.name.endswith(".ytdl")]
                    if res.returncode == 0 and matches:
                        raw_audio = matches[0]
                        downloaded_ok = True
                        break
                    last_err = res.stderr.strip() or res.stdout.strip()

                if not downloaded_ok:
                    raise RuntimeError(f"Błąd pobierania yt-dlp: {last_err}")
                if not inferred_name:
                    inferred_name = raw_audio.stem
            else:
                assert input_path is not None
                raw_audio = input_path
                if not inferred_name:
                    inferred_name = input_path.stem

            base_name = sanitize_filename(inferred_name)
            output_dir, _ = _unique_output_dir(cfg.output_base_dir.expanduser().resolve(), base_name)
            log(f"Folder wynikowy: {output_dir}")
            musicxml_out = output_dir / f"{base_name}.musicxml"
            pdf_out = output_dir / f"{base_name}.pdf"
            mscz_out = output_dir / f"{base_name}.mscz"
            midi_out = output_dir / f"{base_name}.mid"

            _check_cancel(cancel_event)
            progress(0.12)
            status_cb("Konwertowanie audio do WAV 44.1 kHz...")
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

            # Zero-config AST Audio Guard: trim intro/outro Speech & Applause (YouTube videos) + detect backing mix
            ast_has_backing: Optional[bool] = None
            sep_setting = cfg.separate
            sep_is_auto = (isinstance(sep_setting, str) and sep_setting.strip().lower() == "auto")
            if cfg.instrument != "all" and (source_is_url or sep_is_auto):
                _check_cancel(cancel_event)
                progress(0.15)
                status_cb("Analiza nagrania (AST: mowa/oklaski i tło)...")
                try:
                    from app.core.muscriptor_engine import analyze_audio_guard_ast
                    guard = analyze_audio_guard_ast(
                        pre_sep_wav, target_instrument=cfg.instrument, device=device, log=log
                    )
                    t_s = float(guard.get("trim_start_sec") or 0.0)
                    t_e = guard.get("trim_end_sec")
                    if t_s > 0.5 or t_e is not None:
                        y_g, sr_g = sf.read(str(pre_sep_wav), always_2d=True)
                        s_idx = int(t_s * sr_g)
                        e_idx = int(float(t_e) * sr_g) if t_e is not None else len(y_g)
                        if e_idx - s_idx >= int(3.0 * sr_g):
                            trimmed_wav = tmp_dir / "trimmed_guard.wav"
                            sf.write(str(trimmed_wav), y_g[s_idx:e_idx], sr_g)
                            pre_sep_wav = trimmed_wav
                            trim_bits = []
                            if t_s > 0.5:
                                trim_bits.append(f"początek {t_s:.0f}s")
                            if t_e is not None:
                                trim_bits.append(f"koniec od {float(t_e):.0f}s")
                            log(f"Auto-przycięcie mowy/oklasków (AST): {', '.join(trim_bits)}.")
                    ast_has_backing = bool(guard.get("has_backing"))
                    if sep_is_auto and not cfg.use_muscriptor:
                        bk_lbls = guard.get("backing_labels") or []
                        if ast_has_backing:
                            log(f"Auto-separacja (AST): wykryto inne instrumenty w tle ({', '.join(bk_lbls)}) → włączam BS-RoFormer.")
                        else:
                            log("Auto-separacja (AST): czyste nagranie solo → pomijam BS-RoFormer (maksymalna ostrość i szybkość).")
                except Exception:
                    pass

            if cfg.restore:
                _check_cancel(cancel_event)
                progress(0.20)
                with _capture_tqdm_progress("Renowacja nagrania (RoFormer)", 0.16, 0.24, progress, status_cb, cancel_event):
                    pre_sep_wav = _run_restore(pre_sep_wav, tmp_dir, log)
                free_gpu_memory()

            # --- FULL BAND / ALL INSTRUMENTS MODE ---
            if cfg.instrument == "all":
                _check_cancel(cancel_event)
                progress(0.26)
                if cfg.use_muscriptor:
                    from app.core.muscriptor_engine import transcribe_all_muscriptor
                    from app.core.sheet_builder import _run_mscore, find_musescore, _postprocess_musicxml

                    def _sep_piano(in_wav: Path) -> tuple[Path, Path]:
                        with _capture_tqdm_progress(
                            "Separacja pianina (BS-RoFormer)", 0.22, 0.38, progress, status_cb, cancel_event
                        ):
                            smap = _run_separation_all_stems(in_wav, tmp_dir / "sep_piano_musc")
                        free_gpu_memory()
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
                    tmp_sheet_mid = tmp_dir / "muscriptor_all_sheet.mid"
                    parts_tmp_dir = tmp_dir / "musc_parts_mid"

                    def _musc_prog(frac: float, msg: str) -> None:
                        progress(0.20 + 0.60 * frac)
                        status_cb(msg)

                    try:
                        musc_res = transcribe_all_muscriptor(
                            orig_wav=pre_sep_wav,
                            midi_out=tmp_full_mid,
                            sheet_midi_out=tmp_sheet_mid,
                            stems_out_dir=parts_tmp_dir,
                            separate_piano_fn=_sep_piano,
                            device=device,
                            model_size=cfg.muscriptor_size,
                            log=log,
                            on_progress=_musc_prog,
                            cancel_event=cancel_event,
                        )
                    except InterruptedError:
                        raise JobCancelledError("Przerwano przez użytkownika.")

                    summary = musc_res["summary"]
                    musc_bpm = musc_res.get("detected_bpm")
                    eff_bpm = cfg.bpm if cfg.bpm else musc_bpm
                    parts_midis = musc_res.get("parts_midis", [])

                    if cfg.keep_midi and tmp_full_mid.exists():
                        shutil.copy2(tmp_full_mid, midi_out)
                        saved_midi = midi_out

                    _check_cancel(cancel_event)
                    progress(0.82)
                    status_cb("Budowanie głównej partytury (pauzy, tonacja, MusicXML)...")
                    inst_summary_str = ", ".join(f"{k} ({v})" for k, v in summary.items())
                    log(f"MuScriptor rozpisał (porządek orkiestrowy): {inst_summary_str}")
                    engrave_mid = tmp_sheet_mid if tmp_sheet_mid.exists() else tmp_full_mid
                    ms = find_musescore()
                    if ms:
                        _run_mscore(ms, ["-o", str(musicxml_out), str(engrave_mid)], tmp_dir, timeout=120)
                        if musicxml_out.exists():
                            _postprocess_musicxml(
                                musicxml_out,
                                title=cfg.title.strip(),
                                composer=cfg.composer.strip(),
                                is_piano=False,
                                bpm=eff_bpm,
                                add_chords=cfg.add_chords,
                                part_names=list(summary.keys()),
                            )
                            from app.core.score_polish import apply_orchestral_part_clefs
                            apply_orchestral_part_clefs(musicxml_out)
                    else:
                        import music21
                        sc = music21.converter.parse(str(engrave_mid))
                        sc.write("musicxml", fp=str(musicxml_out))

                    _check_cancel(cancel_event)
                    progress(0.87)
                    status_cb("Renderowanie głównej partytury PDF i .mscz...")
                    log("Renderowanie głównej partytury PDF i .mscz (ukrywanie pustych pięciolinii)...")
                    pdf_ok, pdf_msg = render_pdf(musicxml_out, pdf_out, renderer=cfg.renderer, mscz_path=mscz_out)
                    if pdf_ok:
                        log(f"Zapisano partyturę PDF: {pdf_out.name} ({pdf_msg})")
                    else:
                        log(f"Uwaga PDF: {pdf_msg}")

                    # Export separate per-instrument folders under output_dir/instrumenty/<Instrument>/
                    if parts_midis:
                        inst_root = output_dir / "instrumenty"
                        inst_root.mkdir(parents=True, exist_ok=True)
                        n_p = len(parts_midis)
                        for p_i, (disp_nm, is_d, play_p, sheet_p) in enumerate(parts_midis):
                            _check_cancel(cancel_event)
                            progress(0.88 + 0.11 * (p_i / max(n_p, 1)))
                            status_cb(f"Generowanie osobnego głosu ({p_i + 1}/{n_p}): {disp_nm}...")
                            safe_dir = sanitize_filename(disp_nm)
                            p_dir = inst_root / safe_dir
                            p_dir.mkdir(parents=True, exist_ok=True)
                            part_dirs.append(p_dir)
                            if cfg.keep_midi and play_p.exists():
                                shutil.copy2(play_p, p_dir / f"{safe_dir}.mid")
                            p_xml = p_dir / f"{safe_dir}.musicxml"
                            p_pdf = p_dir / f"{safe_dir}.pdf"
                            p_mscz = p_dir / f"{safe_dir}.mscz"
                            try:
                                p_title = f"{cfg.title.strip()} — {disp_nm}" if cfg.title.strip() else disp_nm
                                if disp_nm.lower() == "fortepian" and play_p.exists():
                                    # Use our clean Viterbi 2-hand piano engraver so RH/LH never invert or put bass on treble staff
                                    from app.core.score_polish import extract_score_summary as _ess
                                    full_ts = str(_ess(musicxml_out).get("time_sig") or cfg.time_sig or "auto")
                                    midi_to_musicxml(
                                        midi_path=play_p,
                                        musicxml_path=p_xml,
                                        instrument_name="piano",
                                        title=p_title,
                                        composer=cfg.composer.strip(),
                                        bpm=eff_bpm,
                                        audio_path=None,
                                        time_sig=full_ts,
                                        split_pitch=cfg.split_pitch,
                                        hand_split=cfg.hand_split,
                                        device=device,
                                        add_chords=cfg.add_chords,
                                        rhythm_mode="standard",
                                        trim_silence=False,
                                        log=lambda _: None,
                                    )
                                    render_pdf(
                                        p_xml, p_pdf, renderer=cfg.renderer, mscz_path=p_mscz, multi_measure_rests=True
                                    )
                                elif ms and sheet_p.exists():
                                    _run_mscore(ms, ["-o", str(p_xml), str(sheet_p)], tmp_dir, timeout=90)
                                    if p_xml.exists():
                                        _postprocess_musicxml(
                                            p_xml,
                                            title=p_title,
                                            composer=cfg.composer.strip(),
                                            is_piano=False,
                                            bpm=eff_bpm,
                                            add_chords=(cfg.add_chords and not is_d),
                                        )
                                        from app.core.score_polish import apply_orchestral_part_clefs
                                        if not is_d:
                                            apply_orchestral_part_clefs(p_xml, part_display_name=disp_nm)
                                        render_pdf(
                                            p_xml, p_pdf, renderer=cfg.renderer, mscz_path=p_mscz, multi_measure_rests=True
                                        )
                            except Exception as exc_p:
                                log(f"  Uwaga: nie wygenerowano osobnego PDF dla {disp_nm}: {exc_p}")

                    elapsed = time.monotonic() - t_job_start
                    meta = extract_score_summary(musicxml_out)
                    log(f"Podsumowanie: {_build_summary_line(meta, elapsed, len(part_dirs))}")
                    progress(1.0)
                    status_cb("Gotowe!")
                    return JobResult(
                        output_dir=output_dir,
                        musicxml_path=musicxml_out,
                        pdf_path=pdf_out if pdf_ok else None,
                        pdf_message=pdf_msg,
                        midi_path=saved_midi,
                        saved_audios=saved_audios,
                        split_info=f"MuScriptor ({cfg.muscriptor_size}) + AST AudioSet",
                        mscz_path=mscz_out if mscz_out.exists() else None,
                        detected_key=str(meta.get("key") or ""),
                        key_changes=int(meta.get("key_changes") or 0),
                        detected_bpm=meta.get("bpm") if isinstance(meta.get("bpm"), (int, float)) else eff_bpm,
                        detected_time_sig=str(meta.get("time_sig") or ""),
                        elapsed_sec=elapsed,
                        part_dirs=part_dirs,
                    )

                log("Tryb WSZYSTKIE INSTRUMENTY: separacja 6-stemowa (BS-RoFormer-SW)...")
                with _capture_tqdm_progress("Separacja 6-stemowa (BS-RoFormer)", 0.25, 0.48, progress, status_cb, cancel_event):
                    stems_map = _run_separation_all_stems(pre_sep_wav, tmp_dir / "sep_all")
                free_gpu_memory()
                if cfg.keep_audio:
                    b_out = output_dir / f"{base_name}_przed_izolacja.wav"
                    shutil.copy2(pre_sep_wav, b_out)
                    saved_audios.append(b_out)
                    for st_key, st_wav in stems_map.items():
                        a_out = output_dir / f"{base_name}_stem_{st_key}.wav"
                        shutil.copy2(st_wav, a_out)
                        saved_audios.append(a_out)

                active_tracks: list[tuple[str, Path]] = []
                inst_root = output_dir / "instrumenty"
                total_stems = len(ALL_STEM_ORDER)
                for idx_s, (inst_name, stem_key) in enumerate(ALL_STEM_ORDER):
                    _check_cancel(cancel_event)
                    progress(0.48 + 0.34 * (idx_s / max(total_stems, 1)))
                    stem_wav = stems_map.get(stem_key)
                    if stem_wav is None or not stem_wav.exists():
                        continue
                    if not _is_stem_active(stem_wav):
                        log(f"  Pomijam ścieżkę '{inst_name}' (cisza / brak instrumentu w nagraniu).")
                        continue
                    eff_inst = inst_name
                    if stem_key == "other":
                        from app.core.muscriptor_engine import classify_other_stem_ast
                        eff_inst = classify_other_stem_ast(stem_wav, device=device, log=log)
                    _, disp_nm = format_instrument_display(eff_inst, is_drum=(eff_inst == "drums"))
                    status_cb(f"Transkrypcja instrumentu ({idx_s + 1}/{total_stems}): {disp_nm}...")
                    inst_mid = tmp_dir / f"track_{eff_inst}_{idx_s}.mid"
                    try:
                        _transcribe_single_instrument(
                            eff_inst, stem_wav, inst_mid, device, log, cancel_event
                        )
                        free_gpu_memory()
                        if inst_mid.exists() and inst_mid.stat().st_size > 0:
                            active_tracks.append((eff_inst, inst_mid))
                            safe_dir = sanitize_filename(disp_nm)
                            p_dir = inst_root / safe_dir
                            p_dir.mkdir(parents=True, exist_ok=True)
                            part_dirs.append(p_dir)
                            if cfg.keep_midi:
                                shutil.copy2(inst_mid, p_dir / f"{safe_dir}.mid")
                            per_xml = p_dir / f"{safe_dir}.musicxml"
                            per_pdf = p_dir / f"{safe_dir}.pdf"
                            per_mscz = p_dir / f"{safe_dir}.mscz"
                            try:
                                midi_to_musicxml(
                                    midi_path=inst_mid,
                                    musicxml_path=per_xml,
                                    instrument_name=eff_inst,
                                    title=f"{cfg.title.strip()} — {disp_nm}" if cfg.title.strip() else disp_nm,
                                    composer=cfg.composer.strip(),
                                    bpm=cfg.bpm,
                                    audio_path=pre_sep_wav,
                                    time_sig=cfg.time_sig,
                                    split_pitch=cfg.split_pitch,
                                    hand_split=cfg.hand_split,
                                    device=device,
                                    add_chords=(cfg.add_chords and eff_inst != "drums"),
                                    rhythm_mode=cfg.rhythm_mode,
                                    swing_mode=cfg.swing_mode,
                                    trim_silence=cfg.trim_silence,
                                    log=log,
                                )
                                render_pdf(
                                    per_xml, per_pdf, renderer=cfg.renderer, mscz_path=per_mscz, multi_measure_rests=True
                                )
                            except Exception as exc_part:
                                log(f"  Uwaga: nie zapisano osobnych nut dla {disp_nm}: {exc_part}")
                    except JobCancelledError:
                        raise
                    except Exception as exc_t:
                        log(f"  Uwaga: transkrypcja '{inst_name}' nie powiodła się ({exc_t}).")

                if not active_tracks:
                    raise RuntimeError("Nie wykryto żadnych aktywnych instrumentów w tym nagraniu.")

                _check_cancel(cancel_event)
                progress(0.84)
                status_cb("Łączenie instrumentów w wspólną partyturę...")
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
                status_cb("Renderowanie głównej partytury PDF i .mscz...")
                log("Renderowanie wspólnej partytury PDF i .mscz...")
                pdf_ok, pdf_msg = render_pdf(musicxml_out, pdf_out, renderer=cfg.renderer, mscz_path=mscz_out)
                if pdf_ok:
                    log(f"Zapisano PDF ({pdf_msg}): {pdf_out.name}")
                else:
                    log(f"Uwaga — nie wygenerowano PDF: {pdf_msg}")

                elapsed = time.monotonic() - t_job_start
                meta = extract_score_summary(musicxml_out)
                log(f"Podsumowanie: {_build_summary_line(meta, elapsed, len(part_dirs))}")
                progress(1.0)
                status_cb("Gotowe!")
                return JobResult(
                    output_dir=output_dir,
                    musicxml_path=musicxml_out,
                    pdf_path=pdf_out if pdf_ok else None,
                    pdf_message=pdf_msg,
                    midi_path=saved_midi,
                    saved_audios=saved_audios,
                    split_info=split_info,
                    mscz_path=mscz_out if mscz_out.exists() else None,
                    detected_key=str(meta.get("key") or ""),
                    key_changes=int(meta.get("key_changes") or 0),
                    detected_bpm=meta.get("bpm") if isinstance(meta.get("bpm"), (int, float)) else cfg.bpm,
                    detected_time_sig=str(meta.get("time_sig") or ""),
                    elapsed_sec=elapsed,
                    part_dirs=part_dirs,
                )

            target_wav = pre_sep_wav
            do_separate = (
                bool(ast_has_backing)
                if (sep_is_auto and not cfg.use_muscriptor)
                else (
                    sep_setting.strip().lower() in ("1", "true", "on", "yes", "tak")
                    if isinstance(sep_setting, str)
                    else bool(sep_setting)
                )
            )
            if do_separate:
                _check_cancel(cancel_event)
                progress(0.28)
                with _capture_tqdm_progress("Separacja instrumentu (BS-RoFormer)", 0.28, 0.52, progress, status_cb, cancel_event):
                    target_wav = _run_separation(pre_sep_wav, cfg.instrument, tmp_dir, log)
                free_gpu_memory()

            if cfg.keep_audio:
                if do_separate:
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

                def _musc_single_prog(frac: float, msg: str) -> None:
                    progress(0.55 + 0.22 * frac)
                    status_cb(msg)

                try:
                    transcribe_single_muscriptor(
                        target_wav,
                        tmp_midi,
                        cfg.instrument,
                        device=device,
                        model_size=cfg.muscriptor_size,
                        log=log,
                        on_progress=_musc_single_prog,
                        cancel_event=cancel_event,
                    )
                except InterruptedError:
                    raise JobCancelledError("Przerwano przez użytkownika.")
            else:
                status_cb(f"Transkrypcja AI ({cfg.instrument})...")
                _transcribe_single_instrument(cfg.instrument, target_wav, tmp_midi, device, log, cancel_event)
            free_gpu_memory()

            if cfg.keep_midi:
                shutil.copy2(tmp_midi, midi_out)
                saved_midi = midi_out

        _check_cancel(cancel_event)
        progress(0.78)
        status_cb("Budowanie zapisu nutowego (metrum, swing, pauzy, tonacja, podział rąk)...")
        log("Budowanie zapisu nutowego (MusicXML, podział rąk, akordy)...")
        rhythm_cache_data: dict = {}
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
            swing_mode=cfg.swing_mode,
            trim_silence=cfg.trim_silence,
            tab_mode=cfg.tab_mode,
            transpose=cfg.transpose,
            rhythm_out=rhythm_cache_data,
            log=log,
        )
        if split_info:
            log(f"Zapis nutowy: {split_info}")

        # Save lightweight rebuild cache (.nuty_cache.json + raw MIDI) for 2-second sheet re-engraving
        cache_path: Optional[Path] = None
        try:
            import json
            raw_cache_mid = saved_midi if (saved_midi and saved_midi.exists()) else (output_dir / ".nuty_raw.mid")
            if raw_cache_mid != saved_midi:
                shutil.copy2(tmp_midi, raw_cache_mid)
            cache_obj = {
                "base_name": base_name,
                "instrument": cfg.instrument,
                "raw_midi": raw_cache_mid.name,
                "rhythm": {
                    "beats": rhythm_cache_data.get("beats") or [],
                    "downbeats": rhythm_cache_data.get("downbeats") or [],
                },
            }
            cache_path = output_dir / ".nuty_cache.json"
            cache_path.write_text(json.dumps(cache_obj), encoding="utf-8")
        except Exception:
            cache_path = None

        _check_cancel(cancel_event)
        progress(0.90)
        status_cb("Renderowanie pliku PDF i .mscz (MuseScore)...")
        log("Renderowanie pliku PDF i .mscz...")
        pdf_ok, pdf_msg = render_pdf(musicxml_out, pdf_out, renderer=cfg.renderer, mscz_path=mscz_out)
        if pdf_ok:
            log(f"Zapisano PDF ({pdf_msg}): {pdf_out.name}")
        else:
            log(f"Uwaga — nie wygenerowano PDF: {pdf_msg}")

        elapsed = time.monotonic() - t_job_start
        meta = extract_score_summary(musicxml_out)
        log(f"Podsumowanie: {_build_summary_line(meta, elapsed)}")
        progress(1.0)
        status_cb("Gotowe!")

        return JobResult(
            output_dir=output_dir,
            musicxml_path=musicxml_out,
            pdf_path=pdf_out if pdf_ok else None,
            pdf_message=pdf_msg,
            midi_path=saved_midi,
            saved_audios=saved_audios,
            split_info=split_info,
            mscz_path=mscz_out if mscz_out.exists() else None,
            detected_key=str(meta.get("key") or ""),
            key_changes=int(meta.get("key_changes") or 0),
            detected_bpm=meta.get("bpm") if isinstance(meta.get("bpm"), (int, float)) else cfg.bpm,
            detected_time_sig=str(meta.get("time_sig") or ""),
            elapsed_sec=elapsed,
            part_dirs=part_dirs,
            cache_path=cache_path,
        )


def rebuild_sheet_from_cache(
    output_dir: Path,
    cfg: JobConfig,
    log: Callable[[str], None] = print,
    progress: Callable[[float], None] = lambda _: None,
    status: Optional[Callable[[str], None]] = None,
) -> JobResult:
    """Fast 2-second sheet-only rebuild from cached raw MIDI + beat-this rhythm (skips all AI audio models)."""
    import json
    from app.core.score_polish import extract_score_summary

    t0 = time.monotonic()
    status_cb = status or (lambda _: None)
    out_dir = output_dir.expanduser().resolve()
    cache_path = out_dir / ".nuty_cache.json"
    if not cache_path.exists():
        raise FileNotFoundError(f"Brak pliku cache w {out_dir} (.nuty_cache.json). Najpierw wygeneruj nuty z audio.")

    data = json.loads(cache_path.read_text(encoding="utf-8"))
    base_name = str(data.get("base_name") or out_dir.name)
    raw_mid = out_dir / str(data.get("raw_midi") or "")
    if not raw_mid.exists():
        raise FileNotFoundError(f"Brak zapisanego pliku surowego MIDI: {raw_mid}")
    cached_rhythm = data.get("rhythm") or None
    inst = cfg.instrument if cfg.instrument != "all" else str(data.get("instrument") or "piano")

    musicxml_out = out_dir / f"{base_name}.musicxml"
    pdf_out = out_dir / f"{base_name}.pdf"
    mscz_out = out_dir / f"{base_name}.mscz"
    midi_out = out_dir / f"{base_name}.mid"

    progress(0.25)
    status_cb("Szybka przebudowa nut z cache (bez ponownego AI)...")
    log(f"Szybka przebudowa nut z cache: {out_dir}")
    _, split_info = midi_to_musicxml(
        midi_path=raw_mid,
        musicxml_path=musicxml_out,
        instrument_name=inst,
        title=cfg.title.strip(),
        composer=cfg.composer.strip(),
        bpm=cfg.bpm,
        audio_path=None,
        time_sig=cfg.time_sig,
        split_pitch=cfg.split_pitch,
        hand_split=cfg.hand_split,
        device=resolve_device(cfg.device),
        add_chords=cfg.add_chords,
        rhythm_mode=cfg.rhythm_mode,
        swing_mode=cfg.swing_mode,
        trim_silence=cfg.trim_silence,
        tab_mode=cfg.tab_mode,
        transpose=cfg.transpose,
        cached_rhythm=cached_rhythm,
        log=log,
    )
    if split_info:
        log(f"Zapis nutowy: {split_info}")

    progress(0.75)
    status_cb("Renderowanie nowego PDF i .mscz...")
    pdf_ok, pdf_msg = render_pdf(musicxml_out, pdf_out, renderer=cfg.renderer, mscz_path=mscz_out)
    elapsed = time.monotonic() - t0
    meta = extract_score_summary(musicxml_out)
    log(f"Przebudowano w {elapsed:.1f} s • {_build_summary_line(meta, elapsed)}")
    progress(1.0)
    status_cb("Gotowe (przebudowano z cache)!")

    return JobResult(
        output_dir=out_dir,
        musicxml_path=musicxml_out,
        pdf_path=pdf_out if pdf_ok else None,
        pdf_message=pdf_msg,
        midi_path=midi_out if midi_out.exists() else raw_mid,
        saved_audios=[],
        split_info=split_info,
        mscz_path=mscz_out if mscz_out.exists() else None,
        detected_key=str(meta.get("key") or ""),
        key_changes=int(meta.get("key_changes") or 0),
        detected_bpm=meta.get("bpm") if isinstance(meta.get("bpm"), (int, float)) else cfg.bpm,
        detected_time_sig=str(meta.get("time_sig") or ""),
        elapsed_sec=elapsed,
        cache_path=cache_path,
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
    del separator
    from app.core.score_polish import free_gpu_memory
    free_gpu_memory()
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
    del separator
    from app.core.score_polish import free_gpu_memory
    free_gpu_memory()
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
