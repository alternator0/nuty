"""Modern cross-platform desktop GUI for Nuty (CustomTkinter)."""

from __future__ import annotations

import ctypes
import os
import subprocess
import sys
import threading
import tkinter as tk
import webbrowser
from pathlib import Path
from tkinter import filedialog, messagebox
from typing import Optional

import customtkinter as ctk
import torch

from app.core.sheet_builder import find_musescore, render_first_page_preview_png, render_preview_wav
from app.core.transcribe import (
    APP_ROOT,
    JobCancelledError,
    JobConfig,
    JobResult,
    rebuild_sheet_from_cache,
    run_pipeline,
)
from app.updater import apply_update, check_for_update, load_meta, restart_app


INSTRUMENT_OPTIONS = [
    ("Pianino", "piano"),
    ("Wszystkie instrumenty (pełna partytura)", "all"),
    ("Wokal", "vocals"),
    ("Gitara", "guitar"),
    ("Bas", "bass"),
    ("Skrzypce", "violin"),
    ("Dęte / Saksofon", "winds"),
    ("Perkusja", "drums"),
]

HAND_SPLIT_OPTIONS = [
    ("Algorytm Viterbi (ergonomia dłoni — domyślne)", "viterbi"),
    ("Stały próg (np. C4 / C3)", "threshold"),
    ("Model AI (BiLSTM + Transformer)", "ai"),
]

RHYTHM_MODE_OPTIONS = [
    ("Automatyczny (beat-this: synkopy + rubato)", "auto"),
    ("Równy puls (PLL Zero-Drift)", "pll"),
    ("Klasyka / Rubato (MIDI2ScoreTransformer)", "rubato"),
    ("Standardowy (stałe BPM)", "standard"),
]

SWING_MODE_OPTIONS = [
    ("Swing: Auto", "auto"),
    ("Swing: Wł.", "on"),
    ("Swing: Wył.", "off"),
]

SEPARATE_OPTIONS = [
    ("Auto (AI wykrywa inne instrumenty w tle)", "auto"),
    ("Zawsze (odseparuj BS-RoFormer)", "on"),
    ("Wyłączona (czyste nagranie solo)", "off"),
]

TIME_SIG_OPTIONS = [
    ("Automatyczne", "auto"),
    ("4/4", "4/4"),
    ("3/4", "3/4"),
    ("6/8", "6/8"),
    ("2/4", "2/4"),
]

TAB_MODE_OPTIONS = [
    ("Nuty (pięciolinia)", "notation"),
    ("Tylko tabulatura (TAB)", "tab"),
    ("Nuty + tabulatura (TAB)", "both"),
]

TRANSPOSE_OPTIONS = [
    ("Strój C — brzmienie (domyślne)", "C"),
    ("Strój B — klarnet B, trąbka B, saksofon tenor. (+2)", "Bb"),
    ("Strój Es — saksofon altowy / baryton. (+9)", "Eb"),
    ("Strój F — waltornia (+7)", "F"),
]

MUSCRIPTOR_SIZE_OPTIONS = [
    ("Large (1.3B — najlepszy)", "large"),
    ("Medium (300M — średni)", "medium"),
    ("Small (100M — najszybszy)", "small"),
]

MODEL_CREDITS = [
    ("Orkiestra / Wieloinstrumentalny", "MuScriptor (Kyutai & Mirelo AI, CC BY-NC 4.0) + MIT AST AudioSet", "https://github.com/muscriptor/muscriptor"),
    ("Pianino (Audio → MIDI)", "Transkun v2 (Transformer + Semi-CRF)", "https://github.com/Yujia-Yan/Transkun"),
    ("Zapis klasyczny / Rubato", "MIDI2ScoreTransformer (RoFormer, ISMIR 2024)", "https://github.com/TimFelixBeyer/MIDI2ScoreTransformer"),
    ("Wyrównanie rytmu (Zero-Drift)", "Tracker PLL (Phase-Locked Loop)", "https://github.com/alternator0/nuty"),
    ("Podział rąk (L / P)", "Piano Hand Assignment (BiLSTM + Transformer)", "https://github.com/haveyouwantto/piano-hand-assignment"),
    ("Wokal (Audio → MIDI)", "SOME (Singing-Oriented MIDI Extractor) + TorchFCPE", "https://github.com/openvpi/SOME"),
    ("Skrzypce (Audio → MIDI)", "TorchFCPE + detekcja smyczkowania", "https://github.com/CNChTu/FCPE"),
    ("Gitara (Audio → MIDI)", "GAPS CRNN (hf_midi_transcription) + Basic Pitch", "https://github.com/xavriley/hf_midi_transcription"),
    ("Bas (Audio → MIDI)", "FiloBass CRNN (hf_midi_transcription)", "https://github.com/xavriley/hf_midi_transcription"),
    ("Dęte / Saksofon (Audio → MIDI)", "FiloSax CRNN (hf_midi_transcription)", "https://github.com/xavriley/hf_midi_transcription"),
    ("Perkusja (Audio → MIDI)", "ADTOF Frame_RNN (PyTorch, 2023)", "https://github.com/xavriley/ADTOF-pytorch"),
    ("Separacja instrumentów", "BS-RoFormer-SW (6-stem) & BS-RoFormer Vocals", "https://github.com/nomadkaraoke/python-audio-separator"),
    ("Renowacja nagrań", "Mel-Band RoFormer De-Noise + BS-RoFormer De-Reverb", "https://github.com/nomadkaraoke/python-audio-separator"),
    ("Skład nut (PDF / XML)", "MuseScore Studio + music21", "https://musescore.org/pl/download"),
    ("Pobieranie z YouTube", "yt-dlp", "https://github.com/yt-dlp/yt-dlp"),
]


class HFTokenDialog(ctk.CTkToplevel):
    """Modal dialog explaining why a free Hugging Face token is needed for MuScriptor and saving it encrypted."""

    def __init__(self, master: ctk.CTk, current_size: str = "auto", on_saved=None) -> None:
        super().__init__(master)
        self.title("Konfiguracja MuScriptor (Token Hugging Face)")
        self.geometry("610x490")
        self.resizable(False, False)
        self.transient(master)
        self.grab_set()
        self.on_saved = on_saved
        self.saved_ok = False
        self.selected_size = current_size

        from app.core.muscriptor_engine import has_hf_token

        pad = {"padx": 18, "pady": 6}
        ctk.CTkLabel(
            self,
            text="Model MuScriptor AI — darmowy token Hugging Face",
            font=ctk.CTkFont(size=16, weight="bold"),
        ).pack(anchor="w", padx=18, pady=(16, 4))

        explanation = (
            "Dlaczego potrzebny jest token?\n"
            "Model MuScriptor (Kyutai & Mirelo AI) jest darmowy do użytku niekomercyjnego (CC BY-NC 4.0),\n"
            "ale autorzy wymagają jednorazowego zaakceptowania licencji na darmowym koncie Hugging Face.\n\n"
            "Instrukcja krok po kroku (ok. 1 min):\n"
            "1. Załóż darmowe konto na huggingface.co (lub zaloguj się).\n"
            "2. Kliknij poniżej link do wybranego rozmiaru (Large / Medium / Small) i kliknij 'Agree and access repository'.\n"
            "3. Kliknij 'Wygeneruj token HF' → 'Create new token' → wybierz typ 'Read' → skopiuj kod (hf_...).\n"
            "4. Wklej token poniżej — zapisujemy go ZASZYFROWANY lokalnie na tym komputerze (Windows DPAPI /\n"
            "   PBKDF2-SHA256 + HMAC-SHA256) i nie trzeba go wpisywać ponownie."
        )
        ctk.CTkLabel(self, text=explanation, justify="left", wraplength=570).pack(anchor="w", **pad)

        links_row = ctk.CTkFrame(self, fg_color="transparent")
        links_row.pack(fill="x", padx=18, pady=(4, 6))
        for lbl, url in [
            ("Licencja Large", "https://huggingface.co/MuScriptor/muscriptor-large"),
            ("Licencja Medium", "https://huggingface.co/MuScriptor/muscriptor-medium"),
            ("Licencja Small", "https://huggingface.co/MuScriptor/muscriptor-small"),
            ("Wygeneruj token HF", "https://huggingface.co/settings/tokens"),
        ]:
            ctk.CTkButton(
                links_row,
                text=lbl,
                width=128,
                height=28,
                fg_color="#2a4d69",
                command=lambda u=url: webbrowser.open(u),
            ).pack(side="left", padx=(0, 8))

        size_row = ctk.CTkFrame(self, fg_color="transparent")
        size_row.pack(fill="x", padx=18, pady=(6, 4))
        ctk.CTkLabel(size_row, text="Rozmiar modelu MuScriptor:").pack(side="left", padx=(0, 10))
        cur_lbl = next((l for l, c in MUSCRIPTOR_SIZE_OPTIONS if c == current_size), MUSCRIPTOR_SIZE_OPTIONS[0][0])
        self.size_var = ctk.StringVar(value=cur_lbl)
        ctk.CTkOptionMenu(
            size_row,
            variable=self.size_var,
            values=[l for l, _ in MUSCRIPTOR_SIZE_OPTIONS],
            width=260,
        ).pack(side="left")

        status_txt = (
            "Status: Token Hugging Face jest już zapisany (zaszyfrowany lokalnie)."
            if has_hf_token()
            else "Status: Brak zapisanego tokena."
        )
        ctk.CTkLabel(
            self,
            text=status_txt,
            text_color="#4caf50" if has_hf_token() else "#ffb74d",
        ).pack(anchor="w", padx=18, pady=(6, 2))

        self.token_var = ctk.StringVar()
        self.token_entry = ctk.CTkEntry(
            self,
            textvariable=self.token_var,
            placeholder_text="Wklej nowy token hf_... (zostaw puste, jeśli chcesz zachować obecny)",
            show="*",
            width=570,
        )
        self.token_entry.pack(padx=18, pady=(2, 10))

        btns = ctk.CTkFrame(self, fg_color="transparent")
        btns.pack(fill="x", padx=18, pady=(6, 14))
        ctk.CTkButton(btns, text="Zapisz", width=130, command=self._save).pack(side="left", padx=(0, 8))
        ctk.CTkButton(
            btns,
            text="Usuń zapisany token",
            width=155,
            fg_color="#6e2c2c",
            hover_color="#8a3838",
            command=self._delete_token,
        ).pack(side="left", padx=(0, 8))
        ctk.CTkButton(btns, text="Anuluj", width=100, fg_color="gray35", command=self.destroy).pack(side="right")

    def _save(self) -> None:
        from app.core.muscriptor_engine import has_hf_token, save_hf_token

        tok = self.token_var.get().strip()
        self.selected_size = dict(MUSCRIPTOR_SIZE_OPTIONS).get(self.size_var.get(), "auto")
        if tok:
            if not tok.startswith("hf_"):
                if not messagebox.askyesno(
                    "Sprawdź token",
                    "Tokeny Hugging Face zwykle zaczynają się od 'hf_'. Czy na pewno chcesz zapisać ten ciąg?",
                    parent=self,
                ):
                    return
            try:
                save_hf_token(tok)
            except Exception as exc:
                messagebox.showerror("Błąd zapisu tokena", str(exc), parent=self)
                return
        elif not has_hf_token():
            messagebox.showwarning("Brak tokena", "Wklej swój darmowy token Hugging Face (hf_...).", parent=self)
            return

        self.saved_ok = True
        if self.on_saved:
            self.on_saved(self.selected_size)
        self.destroy()

    def _delete_token(self) -> None:
        from app.core.muscriptor_engine import clear_hf_token

        clear_hf_token()
        if self.on_saved:
            self.on_saved(self.selected_size)
        messagebox.showinfo("Usunięto", "Zapisany token Hugging Face został usunięty z tego komputera.", parent=self)
        self.destroy()


class ToolTip:
    """Delayed hover tooltip (appears after 450ms of mouse hover)."""

    def __init__(self, widget: tk.Widget, text: str, delay_ms: int = 450) -> None:
        self.widget = widget
        self.text = text
        self.delay_ms = delay_ms
        self._after_id: Optional[str] = None
        self._tip_win: Optional[tk.Toplevel] = None
        self.widget.bind("<Enter>", self._on_enter, add="+")
        self.widget.bind("<Leave>", self._on_leave, add="+")
        self.widget.bind("<ButtonPress>", self._on_leave, add="+")

    def _on_enter(self, _event=None) -> None:
        self._cancel()
        self._after_id = self.widget.after(self.delay_ms, self._show)

    def _on_leave(self, _event=None) -> None:
        self._cancel()
        self._hide()

    def _cancel(self) -> None:
        if self._after_id is not None:
            try:
                self.widget.after_cancel(self._after_id)
            except Exception:
                pass
            self._after_id = None

    def _show(self) -> None:
        if self._tip_win is not None or not self.widget.winfo_viewable():
            return
        x = self.widget.winfo_rootx() + 18
        y = self.widget.winfo_rooty() + self.widget.winfo_height() + 6
        tw = tk.Toplevel(self.widget)
        tw.wm_overrideredirect(True)
        tw.wm_geometry(f"+{x}+{y}")
        tw.attributes("-topmost", True)
        lbl = tk.Label(
            tw,
            text=self.text,
            justify="left",
            background="#1e293b",
            foreground="#f1f5f9",
            relief="solid",
            borderwidth=1,
            padx=10,
            pady=6,
            wraplength=340,
            font=("Segoe UI", 9) if sys.platform == "win32" else ("Sans", 9),
        )
        lbl.pack()
        self._tip_win = tw

    def _hide(self) -> None:
        if self._tip_win is not None:
            try:
                self._tip_win.destroy()
            except Exception:
                pass
            self._tip_win = None


def _default_output_dir() -> Path:
    home = Path.home()
    docs = home / "Documents"
    if sys.platform == "win32" and docs.exists():
        return docs / "Nuty"
    return home / "Nuty"


def _open_path(path: Path) -> None:
    if sys.platform == "win32":
        os.startfile(str(path))  # type: ignore[attr-defined]
    elif sys.platform == "darwin":
        subprocess.Popen(["open", str(path)])
    else:
        subprocess.Popen(["xdg-open", str(path)])


class NutyApp(ctk.CTk):
    def __init__(self) -> None:
        if sys.platform == "win32":
            try:
                ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("KonradFraczek.Nuty.App")
            except Exception:
                pass
        super().__init__()

        ctk.set_appearance_mode("System")
        ctk.set_default_color_theme("blue")

        self.meta = load_meta()
        self.version = self.meta.get("version", "1.1.0")
        self.title("Nuty")
        self.geometry("780x810")
        self.minsize(700, 720)
        self._apply_window_icon()

        self.last_result: Optional[JobResult] = None
        self.worker_thread: Optional[threading.Thread] = None
        self.cancel_event: Optional[threading.Event] = None
        self._audio_proc: Optional[subprocess.Popen] = None
        self._playing_audio: bool = False

        self._build_ui()
        self._setup_drag_and_drop()
        self.after(1500, lambda: self._check_updates(silent=True))

    def _setup_drag_and_drop(self) -> None:
        """Enable dropping MP3/WAV/MIDI files directly onto the window on Windows."""
        if sys.platform != "win32":
            return
        try:
            import windnd

            def _on_drop(files: list[bytes]) -> None:
                if not files:
                    return
                raw = files[0]
                try:
                    path_str = raw.decode("utf-8")
                except UnicodeDecodeError:
                    path_str = raw.decode("mbcs", errors="replace")
                if path_str:
                    self.after(0, lambda p=path_str: self.source_var.set(p))

            windnd.hook_dropfiles(self, func=_on_drop)
        except Exception:
            pass

    def _apply_window_icon(self) -> None:
        assets = APP_ROOT / "assets"
        try:
            ico = assets / "icon.ico"
            png = assets / "icon.png"
            if sys.platform == "win32" and ico.exists():
                self.iconbitmap(str(ico))
            elif png.exists():
                photo = tk.PhotoImage(file=str(png))
                self.iconphoto(True, photo)
                self._icon_photo = photo
        except Exception:
            pass

    def _build_ui(self) -> None:
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(4, weight=1)

        # --- Header ---
        header = ctk.CTkFrame(self, fg_color="transparent")
        header.grid(row=0, column=0, padx=20, pady=(16, 8), sticky="ew")
        header.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            header,
            text=f"Nuty  v{self.version}",
            font=ctk.CTkFont(size=22, weight="bold"),
        ).grid(row=0, column=0, sticky="w")

        top_btns = ctk.CTkFrame(header, fg_color="transparent")
        top_btns.grid(row=0, column=1, rowspan=2, sticky="e")
        ctk.CTkButton(
            top_btns,
            text="Aktualizacje",
            width=105,
            height=30,
            fg_color="transparent",
            border_width=1,
            text_color=("gray15", "gray90"),
            command=lambda: self._check_updates(silent=False),
        ).pack(side="left", padx=(0, 6))
        ctk.CTkButton(
            top_btns,
            text="Info / Modele",
            width=110,
            height=30,
            fg_color="transparent",
            border_width=1,
            text_color=("gray15", "gray90"),
            command=self._show_info_dialog,
        ).pack(side="left")

        gpu_text = (
            f"GPU: {torch.cuda.get_device_name(0)}"
            if torch.cuda.is_available()
            else "Tryb CPU (brak GPU NVIDIA)"
        )
        mscore = find_musescore()
        ms_text = "MuseScore: OK" if mscore else "MuseScore Studio: nie znaleziono (kliknij, aby pobrać)"

        status_frame = ctk.CTkFrame(header, fg_color="transparent")
        status_frame.grid(row=1, column=0, sticky="w", pady=(2, 0))
        ctk.CTkLabel(status_frame, text=gpu_text, text_color="gray", font=ctk.CTkFont(size=12)).pack(side="left")
        ctk.CTkLabel(status_frame, text="  •  ", text_color="gray", font=ctk.CTkFont(size=12)).pack(side="left")
        ms_lbl = ctk.CTkLabel(
            status_frame,
            text=ms_text,
            text_color=("#1f8b4c" if mscore else "#d97706"),
            font=ctk.CTkFont(size=12, underline=not bool(mscore)),
            cursor="hand2" if not mscore else "",
        )
        ms_lbl.pack(side="left")
        if not mscore:
            ms_lbl.bind("<Button-1>", lambda _: webbrowser.open("https://musescore.org/pl/download"))

        # --- Source Frame ---
        src_frame = ctk.CTkFrame(self)
        src_frame.grid(row=1, column=0, padx=20, pady=6, sticky="ew")
        src_frame.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            src_frame,
            text="Plik muzyczny (MP3 / WAV / MIDI) lub link YouTube:",
            font=ctk.CTkFont(weight="bold"),
        ).grid(row=0, column=0, columnspan=2, padx=12, pady=(10, 4), sticky="w")

        self.source_var = ctk.StringVar()
        self.source_entry = ctk.CTkEntry(
            src_frame,
            textvariable=self.source_var,
            placeholder_text="Przeciągnij plik tutaj, wybierz z dysku albo wklej link YouTube...",
        )
        self.source_entry.grid(row=1, column=0, padx=(12, 6), pady=(0, 12), sticky="ew")
        ctk.CTkButton(src_frame, text="Wybierz plik...", width=130, command=self._pick_file).grid(
            row=1, column=1, padx=(0, 12), pady=(0, 12)
        )

        # --- Main Settings Frame ---
        cfg_frame = ctk.CTkFrame(self)
        cfg_frame.grid(row=2, column=0, padx=20, pady=6, sticky="ew")
        cfg_frame.grid_columnconfigure(1, weight=1)
        cfg_frame.grid_columnconfigure(3, weight=1)

        # Row 0: Title & Composer
        ctk.CTkLabel(cfg_frame, text="Tytuł utworu:").grid(row=0, column=0, padx=(12, 6), pady=(10, 6), sticky="w")
        self.title_var = ctk.StringVar()
        ctk.CTkEntry(cfg_frame, textvariable=self.title_var, placeholder_text="Puste = nazwa z datą").grid(
            row=0, column=1, padx=(0, 12), pady=(10, 6), sticky="ew"
        )
        ctk.CTkLabel(cfg_frame, text="Autor:").grid(row=0, column=2, padx=(6, 6), pady=(10, 6), sticky="w")
        self.composer_var = ctk.StringVar()
        ctk.CTkEntry(cfg_frame, textvariable=self.composer_var, placeholder_text="Opcjonalnie").grid(
            row=0, column=3, padx=(0, 12), pady=(10, 6), sticky="ew"
        )

        # Row 1: Instrument & Tempo BPM / Metrum
        inst_lbl = ctk.CTkLabel(cfg_frame, text="Instrument:")
        inst_lbl.grid(row=1, column=0, padx=(12, 6), pady=6, sticky="w")
        self.instrument_var = ctk.StringVar(value="Pianino")
        self.inst_menu = ctk.CTkOptionMenu(
            cfg_frame,
            values=[lbl for lbl, _ in INSTRUMENT_OPTIONS],
            variable=self.instrument_var,
            command=self._on_instrument_change,
        )
        self.inst_menu.grid(row=1, column=1, padx=(0, 12), pady=6, sticky="ew")
        inst_tip = "Wybierz główny instrument do zapisania w nutach.\nDla każdego instrumentu używany jest dedykowany model AI."
        ToolTip(inst_lbl, inst_tip)
        ToolTip(self.inst_menu, inst_tip)

        bpm_lbl = ctk.CTkLabel(cfg_frame, text="Tempo BPM:")
        bpm_lbl.grid(row=1, column=2, padx=(6, 6), pady=6, sticky="w")
        bpm_box = ctk.CTkFrame(cfg_frame, fg_color="transparent")
        bpm_box.grid(row=1, column=3, padx=(0, 12), pady=6, sticky="ew")
        bpm_box.grid_columnconfigure(0, weight=1)
        self.bpm_var = ctk.StringVar()
        self.bpm_entry = ctk.CTkEntry(bpm_box, textvariable=self.bpm_var, placeholder_text="Automatyczne")
        self.bpm_entry.grid(row=0, column=0, sticky="ew", padx=(0, 6))
        self.ts_var = ctk.StringVar(value=TIME_SIG_OPTIONS[0][0])
        self.ts_menu = ctk.CTkOptionMenu(
            bpm_box,
            values=[lbl for lbl, _ in TIME_SIG_OPTIONS],
            variable=self.ts_var,
            width=122,
        )
        self.ts_menu.grid(row=0, column=1)
        bpm_tip = "Tempo utworu w uderzeniach na minutę.\nPozostaw puste, aby program wykrył tempo automatycznie z nagrania."
        ToolTip(bpm_lbl, bpm_tip)
        ToolTip(self.bpm_entry, bpm_tip)
        ToolTip(
            self.ts_menu,
            "Metrum taktu (np. 4/4, 3/4, 6/8, 2/4 lub Automatyczne).\n"
            "Wybrane metrum jest wpisywane do MIDI oraz blokuje dekoder MIDI2ScoreTransformer.",
        )

        # Row 2: Rhythm Mode (Auto / PLL / Rubato M2ST / Standard) + Swing selector
        self.rhythm_lbl = ctk.CTkLabel(cfg_frame, text="Tryb rytmu:")
        self.rhythm_lbl.grid(row=2, column=0, padx=(12, 6), pady=6, sticky="w")
        rhythm_box = ctk.CTkFrame(cfg_frame, fg_color="transparent")
        rhythm_box.grid(row=2, column=1, columnspan=3, padx=(0, 12), pady=6, sticky="ew")
        rhythm_box.grid_columnconfigure(0, weight=1)
        self.rhythm_mode_var = ctk.StringVar(value=RHYTHM_MODE_OPTIONS[0][0])
        self.rhythm_menu = ctk.CTkOptionMenu(
            rhythm_box,
            values=[lbl for lbl, _ in RHYTHM_MODE_OPTIONS],
            variable=self.rhythm_mode_var,
            command=self._on_rhythm_mode_change,
        )
        self.rhythm_menu.grid(row=0, column=0, sticky="ew", padx=(0, 6))
        self.swing_mode_var = ctk.StringVar(value=SWING_MODE_OPTIONS[0][0])
        self.swing_menu = ctk.CTkOptionMenu(
            rhythm_box,
            values=[lbl for lbl, _ in SWING_MODE_OPTIONS],
            variable=self.swing_mode_var,
            width=128,
        )
        self.swing_menu.grid(row=0, column=1)
        rhythm_tip = (
            "Sposób wyrównywania rytmu i taktów:\n"
            "• Automatyczny (zalecany) — kotwiczy rytm w bitach beat-this (zachowuje synkopy, triole, zmiany tempa i rit.),\n"
            "• Równy puls (PLL Zero-Drift) — usuwa dryf tempa w żywych nagraniach,\n"
            "• Klasyka / Rubato (MIDI2ScoreTransformer) — dla Chopina i ballad (wagi 372 MB),\n"
            "• Standardowy — stała siatka BPM."
        )
        ToolTip(self.rhythm_lbl, rhythm_tip)
        ToolTip(self.rhythm_menu, rhythm_tip)
        ToolTip(
            self.swing_menu,
            "Wykrywanie i zapis Swingu:\n"
            "• Auto — automatycznie wykrywa swing, prostuje zapis do czystych ósemek i dopisuje 'Swing',\n"
            "• Wł. — wymusza zapis swingowy,\n"
            "• Wył. — zawsze proste podziały.",
        )

        # Row 3: Piano Hand Split (dynamically shown/hidden)
        self.hand_lbl = ctk.CTkLabel(cfg_frame, text="Podział rąk:")
        self.hand_lbl.grid(row=3, column=0, padx=(12, 6), pady=6, sticky="w")
        self.hand_split_var = ctk.StringVar(value=HAND_SPLIT_OPTIONS[0][0])
        self.hand_menu = ctk.CTkOptionMenu(
            cfg_frame,
            values=[lbl for lbl, _ in HAND_SPLIT_OPTIONS],
            variable=self.hand_split_var,
            command=self._on_hand_split_change,
        )
        self.hand_menu.grid(row=3, column=1, padx=(0, 12), pady=6, sticky="ew")
        hand_tip = (
            "Sposób rozdzielenia nut pianina między prawą i lewą rękę:\n"
            "• Model AI — sieć neuronowa uczona na 30 tys. partytur,\n"
            "• Viterbi — optymalizacja ergonomii dłoni,\n"
            "• Stały próg — podział na wybranej nucie (z ochroną rozpiętości oktawy)."
        )
        ToolTip(self.hand_lbl, hand_tip)
        ToolTip(self.hand_menu, hand_tip)

        self.pitch_lbl = ctk.CTkLabel(cfg_frame, text="Próg podziału:")
        self.pitch_lbl.grid(row=3, column=2, padx=(6, 6), pady=6, sticky="w")
        self.split_pitch_var = ctk.StringVar(value="C4")
        self.pitch_entry = ctk.CTkEntry(cfg_frame, textvariable=self.split_pitch_var, placeholder_text="np. C4, C3")
        self.pitch_entry.grid(row=3, column=3, padx=(0, 12), pady=6, sticky="ew")
        pitch_tip = (
            "Nuta graniczna między lewą a prawą ręką (np. C4 = środkowe C, C3 = oktawę niżej).\n"
            "Dźwięki poniżej trafiają do lewej ręki, a od tej nuty w górę — do prawej."
        )
        ToolTip(self.pitch_lbl, pitch_tip)
        ToolTip(self.pitch_entry, pitch_tip)

        # Row 3 (alternate): Guitar / Bass Tablature selector (shown only for Guitar or Bass)
        self.tab_lbl = ctk.CTkLabel(cfg_frame, text="Zapis (TAB):")
        self.tab_lbl.grid(row=3, column=0, padx=(12, 6), pady=6, sticky="w")
        self.tab_mode_var = ctk.StringVar(value=TAB_MODE_OPTIONS[0][0])
        self.tab_menu = ctk.CTkOptionMenu(
            cfg_frame,
            values=[lbl for lbl, _ in TAB_MODE_OPTIONS],
            variable=self.tab_mode_var,
        )
        self.tab_menu.grid(row=3, column=1, columnspan=3, padx=(0, 12), pady=6, sticky="ew")
        tab_tip = (
            "Format zapisu dla gitary (6 strun E-A-D-G-B-E) lub basu (4 struny E-A-D-G):\n"
            "• Nuty — klasyczna pięciolinia,\n"
            "• Tylko tabulatura (TAB) — progi i struny dobrane ergonomicznie algorytmem Viterbiego,\n"
            "• Nuty + tabulatura — pięciolinia na górze i zsynchronizowany TAB pod spodem."
        )
        ToolTip(self.tab_lbl, tab_tip)
        ToolTip(self.tab_menu, tab_tip)

        # Row 3 (alternate): Wind / Brass Transposition selector (shown only for Winds)
        self.transpose_lbl = ctk.CTkLabel(cfg_frame, text="Strój (dęte):")
        self.transpose_lbl.grid(row=3, column=0, padx=(12, 6), pady=6, sticky="w")
        self.transpose_var = ctk.StringVar(value=TRANSPOSE_OPTIONS[0][0])
        self.transpose_menu = ctk.CTkOptionMenu(
            cfg_frame,
            values=[lbl for lbl, _ in TRANSPOSE_OPTIONS],
            variable=self.transpose_var,
        )
        self.transpose_menu.grid(row=3, column=1, columnspan=3, padx=(0, 12), pady=6, sticky="ew")
        tr_tip = (
            "Transpozycja zapisu nutowego dla instrumentów dętych:\n"
            "• C — zapis w brzmieniu (fortepianowy),\n"
            "• B — klarnet B, trąbka B, saksofon tenorowy/sopranowy (+2 półtony),\n"
            "• Es — saksofon altowy / barytonowy (+9 półtonów),\n"
            "• F — waltornia (+7 półtonów)."
        )
        ToolTip(self.transpose_lbl, tr_tip)
        ToolTip(self.transpose_menu, tr_tip)

        # Row 4: Output Folder
        ctk.CTkLabel(cfg_frame, text="Folder zapisu:").grid(row=4, column=0, padx=(12, 6), pady=(6, 10), sticky="w")
        self.out_dir_var = ctk.StringVar(value=str(_default_output_dir()))
        ctk.CTkEntry(cfg_frame, textvariable=self.out_dir_var).grid(
            row=4, column=1, columnspan=2, padx=(0, 6), pady=(6, 10), sticky="ew"
        )
        ctk.CTkButton(cfg_frame, text="Zmień...", width=100, command=self._pick_output_dir).grid(
            row=4, column=3, padx=(0, 12), pady=(6, 10), sticky="e"
        )

        # --- Checkboxes Frame ---
        opt_frame = ctk.CTkFrame(self)
        opt_frame.grid(row=3, column=0, padx=20, pady=6, sticky="ew")
        opt_frame.grid_columnconfigure((0, 1), weight=1)

        self.separate_mode_var = ctk.StringVar(value=SEPARATE_OPTIONS[0][0])
        self.restore_var = ctk.BooleanVar(value=False)
        self.chords_var = ctk.BooleanVar(value=False)
        self.use_muscriptor_var = ctk.BooleanVar(value=False)
        self._hw_info = self._detect_hardware_profile()
        default_msize = (
            "large" if (self._hw_info["has_cuda"] and self._hw_info["vram_gb"] >= 6.5)
            else ("medium" if (self._hw_info["has_cuda"] and self._hw_info["vram_gb"] >= 3.5) else "small")
        )
        self.muscriptor_size = default_msize
        default_msize_lbl = next((l for l, c in MUSCRIPTOR_SIZE_OPTIONS if c == default_msize), MUSCRIPTOR_SIZE_OPTIONS[0][0])
        self.muscriptor_size_var = ctk.StringVar(value=default_msize_lbl)
        self.keep_midi_var = ctk.BooleanVar(value=True)
        self.keep_audio_var = ctk.BooleanVar(value=False)
        self.trim_silence_var = ctk.BooleanVar(value=True)

        sep_row = ctk.CTkFrame(opt_frame, fg_color="transparent")
        sep_row.grid(row=0, column=0, columnspan=2, padx=12, pady=(10, 4), sticky="ew")
        sep_row.grid_columnconfigure(1, weight=1)
        sep_lbl = ctk.CTkLabel(sep_row, text="Separacja tła (BS-RoFormer):")
        sep_lbl.grid(row=0, column=0, padx=(0, 8), sticky="w")
        self.sep_menu = ctk.CTkOptionMenu(
            sep_row,
            values=[lbl for lbl, _ in SEPARATE_OPTIONS],
            variable=self.separate_mode_var,
            command=lambda _: self._update_eta_label(),
        )
        self.sep_menu.grid(row=0, column=1, sticky="ew")
        sep_tip = (
            "Czy wycinać instrument z wieloinstrumentalnego miksu:\n"
            "• Auto (zalecane) — AI (AST) samo wykrywa, czy to czyste solo, czy grają inne instrumenty w tle\n"
            "  (dodatkowo automatycznie odcina gadanie i oklaski na początku/końcu filmów z YouTube),\n"
            "• Zawsze — zawsze uruchamia BS-RoFormer,\n"
            "• Wyłączona — omija separację (najszybsze dla czystych nagrań solo)."
        )
        ToolTip(sep_lbl, sep_tip)
        ToolTip(self.sep_menu, sep_tip)

        rest_cb = ctk.CTkCheckBox(
            opt_frame,
            text="Renowacja starego nagrania (odszumianie + de-reverb + strój 440 Hz)",
            variable=self.restore_var,
            command=self._update_eta_label,
        )
        rest_cb.grid(row=1, column=0, columnspan=2, padx=12, pady=4, sticky="w")
        ToolTip(
            rest_cb,
            "Przydatne dla starych płyt winylowych, kaset i zaszumionych nagrań na żywo.\n"
            "Usuwa szum i pogłos oraz automatycznie dostraja nagranie do A4 = 440 Hz.",
        )

        self.chords_cb = ctk.CTkCheckBox(
            opt_frame,
            text="Dopisz symbole akordów nad pięciolinią (Em, G, D)",
            variable=self.chords_var,
        )
        self.chords_cb.grid(row=2, column=0, columnspan=2, padx=12, pady=4, sticky="w")
        ToolTip(
            self.chords_cb,
            "Analizuje harmonię utworu takt po takcie i dopisuje nazwy akordów (np. Em, G, D, A7)\n"
            "bezpośrednio nad górną pięciolinią w pliku MusicXML i PDF.",
        )

        musc_row = ctk.CTkFrame(opt_frame, fg_color="transparent")
        musc_row.grid(row=3, column=0, columnspan=2, padx=12, pady=4, sticky="ew")
        self.muscriptor_cb = ctk.CTkCheckBox(
            musc_row,
            text="Użyj modelu MuScriptor AI (token HF)",
            variable=self.use_muscriptor_var,
            command=self._on_muscriptor_toggle,
        )
        self.muscriptor_cb.pack(side="left")
        ToolTip(
            self.muscriptor_cb,
            "Używa modelu MuScriptor (Kyutai & Mirelo AI) + automatycznego wykrywania instrumentów (AST AudioSet).\n"
            "Świetny do orkiestry, smyczków i złożonych miksów (wymaga jednorazowego darmowego tokena Hugging Face).\n"
            "Działa dla każdego wybranego instrumentu oraz w trybie 'Wszystkie instrumenty'.",
        )
        self.hf_token_btn = ctk.CTkButton(
            musc_row,
            text="Token HF...",
            width=100,
            height=26,
            fg_color="gray32",
            command=self._open_hf_token_dialog,
        )
        self.hf_token_btn.pack(side="right", padx=(6, 0))
        self.musc_size_menu = ctk.CTkOptionMenu(
            musc_row,
            variable=self.muscriptor_size_var,
            values=[l for l, _ in MUSCRIPTOR_SIZE_OPTIONS],
            width=195,
            height=26,
            command=self._on_muscriptor_size_change,
        )
        self.musc_size_menu.pack(side="right", padx=(8, 0))
        ToolTip(
            self.musc_size_menu,
            "Rozmiar modelu MuScriptor dostępny na każdym sprzęcie:\n"
            "• Large (1.3B) — najlepsza jakość (ok. 2.6 GB VRAM w fp16, wolniejszy na CPU)\n"
            "• Medium (300M) — zbalansowany\n"
            "• Small (100M) — najszybszy (polecany na słabsze GPU / CPU)",
        )
        self._refresh_hf_btn()

        midi_cb = ctk.CTkCheckBox(opt_frame, text="Zachowaj plik MIDI (.mid)", variable=self.keep_midi_var)
        midi_cb.grid(row=4, column=0, padx=12, pady=4, sticky="w")
        ToolTip(midi_cb, "Zapisuje również surowy plik .mid w folderze wynikowym utworu.")

        audio_cb = ctk.CTkCheckBox(
            opt_frame,
            text="Zachowaj audio przed i po izolacji (.wav)",
            variable=self.keep_audio_var,
        )
        audio_cb.grid(row=4, column=1, padx=12, pady=4, sticky="w")
        ToolTip(
            audio_cb,
            "Zapisuje dwa pliki .wav w folderze utworu: nagranie przed izolacją oraz wyodrębnioną ścieżkę instrumentu.",
        )

        trim_cb = ctk.CTkCheckBox(
            opt_frame,
            text="Obetnij ciszę na początku (czysty start od taktu 1)",
            variable=self.trim_silence_var,
        )
        trim_cb.grid(row=5, column=0, columnspan=2, padx=12, pady=(4, 10), sticky="w")
        ToolTip(
            trim_cb,
            "Usuwa początkową ciszę w nagraniu/MIDI, dzięki czemu pierwsza nuta zaczyna się równo w takcie 1\n"
            "bez zbędnych pauz i przesunięcia rytmicznego.",
        )

        # --- Progress & Log Frame ---
        log_frame = ctk.CTkFrame(self)
        log_frame.grid(row=4, column=0, padx=20, pady=6, sticky="nsew")
        log_frame.grid_columnconfigure(0, weight=1)
        log_frame.grid_rowconfigure(2, weight=1)

        self.progress_status_lbl = ctk.CTkLabel(
            log_frame,
            text="Gotowy do transkrypcji.",
            font=ctk.CTkFont(size=12),
            text_color="gray75",
            anchor="w",
        )
        self.progress_status_lbl.grid(row=0, column=0, padx=12, pady=(8, 2), sticky="ew")

        self.progress_bar = ctk.CTkProgressBar(log_frame)
        self.progress_bar.grid(row=1, column=0, padx=12, pady=(2, 6), sticky="ew")
        self.progress_bar.set(0.0)

        self.log_box = ctk.CTkTextbox(
            log_frame,
            height=125,
            state="disabled",
            font=ctk.CTkFont(family="Consolas", size=12),
        )
        self.log_box.grid(row=2, column=0, padx=12, pady=(0, 10), sticky="nsew")

        # --- Bottom Action Buttons ---
        btn_frame = ctk.CTkFrame(self, fg_color="transparent")
        btn_frame.grid(row=5, column=0, padx=20, pady=(6, 16), sticky="ew")
        btn_frame.grid_columnconfigure(0, weight=1)

        self.run_btn = ctk.CTkButton(
            btn_frame,
            text="Generuj nuty",
            height=42,
            font=ctk.CTkFont(size=15, weight="bold"),
            command=self._start_job,
        )
        self.run_btn.grid(row=0, column=0, sticky="ew", padx=(0, 6))

        self.cancel_btn = ctk.CTkButton(
            btn_frame,
            text="Anuluj",
            height=42,
            width=95,
            fg_color="#dc2626",
            hover_color="#b91c1c",
            state="disabled",
            command=self._cancel_job,
        )
        self.cancel_btn.grid(row=0, column=1, padx=4)

        self.open_dir_btn = ctk.CTkButton(btn_frame, text="Folder", height=42, width=72, state="disabled", command=self._open_out_dir)
        self.open_dir_btn.grid(row=0, column=2, padx=3)

        self.open_pdf_btn = ctk.CTkButton(btn_frame, text="PDF", height=42, width=60, state="disabled", command=self._open_pdf)
        self.open_pdf_btn.grid(row=0, column=3, padx=3)

        self.open_xml_btn = ctk.CTkButton(btn_frame, text="MuseScore", height=42, width=92, state="disabled", command=self._open_xml)
        self.open_xml_btn.grid(row=0, column=4, padx=(3, 0))

        # Second row of quick post-generation tools: fast rebuild, page 1 preview, audio playback
        tools_row = ctk.CTkFrame(btn_frame, fg_color="transparent")
        tools_row.grid(row=1, column=0, columnspan=5, sticky="ew", pady=(6, 0))
        self.rebuild_btn = ctk.CTkButton(
            tools_row,
            text="Przebuduj nuty (2 s)",
            height=30,
            width=155,
            fg_color="#2a4d69",
            state="disabled",
            command=self._start_rebuild,
        )
        self.rebuild_btn.pack(side="left", padx=(0, 6))
        ToolTip(
            self.rebuild_btn,
            "Przelicza sam zapis nutowy (PDF/MusicXML/MSCZ) z nowymi ustawieniami (akordy, metrum, swing, podział rąk, TAB)\n"
            "w ok. 2-3 sekundy bez ponownego uruchamiania modeli AI!",
        )
        self.preview_btn = ctk.CTkButton(
            tools_row,
            text="Podgląd 1. str.",
            height=30,
            width=120,
            fg_color="gray32",
            state="disabled",
            command=self._show_page1_preview,
        )
        self.preview_btn.pack(side="left", padx=(0, 6))
        self.play_btn = ctk.CTkButton(
            tools_row,
            text="Odsłuch MIDI",
            height=30,
            width=118,
            fg_color="gray32",
            state="disabled",
            command=self._toggle_audio_preview,
        )
        self.play_btn.pack(side="left")

        self.eta_label = ctk.CTkLabel(
            btn_frame,
            text="",
            font=ctk.CTkFont(size=12),
            text_color="gray75",
            anchor="w",
        )
        self.eta_label.grid(row=2, column=0, columnspan=5, sticky="w", pady=(6, 0))

        self._on_instrument_change(self.instrument_var.get())
        self._on_hand_split_change(self.hand_split_var.get())
        self._update_eta_label()

    def _on_instrument_change(self, choice: str) -> None:
        inst_code = dict(INSTRUMENT_OPTIONS).get(choice, "piano")
        is_piano = inst_code in ("piano", "all")
        is_drums = inst_code == "drums"
        is_all = inst_code == "all"
        self.rhythm_lbl.grid()
        self.rhythm_menu.grid()
        allowed_rhythm = [lbl for lbl, code in RHYTHM_MODE_OPTIONS if inst_code == "piano" or code != "rubato"]
        self.rhythm_menu.configure(values=allowed_rhythm)
        if self.rhythm_mode_var.get() not in allowed_rhythm:
            self.rhythm_mode_var.set(allowed_rhythm[0])
        self._on_rhythm_mode_change(self.rhythm_mode_var.get())
        self.chords_cb.configure(state="disabled" if is_drums else "normal")
        if is_drums:
            self.chords_var.set(False)
        if is_all:
            self.separate_mode_var.set(SEPARATE_OPTIONS[1][0])
            self.sep_menu.configure(state="disabled")
        else:
            self.sep_menu.configure(state="normal")
        if inst_code in ("guitar", "bass"):
            self.tab_lbl.grid()
            self.tab_menu.grid()
        else:
            self.tab_lbl.grid_remove()
            self.tab_menu.grid_remove()
        if inst_code == "winds":
            self.transpose_lbl.grid()
            self.transpose_menu.grid()
        else:
            self.transpose_lbl.grid_remove()
            self.transpose_menu.grid_remove()
        self._update_eta_label()

    def _on_rhythm_mode_change(self, choice: str) -> None:
        inst_code = dict(INSTRUMENT_OPTIONS).get(self.instrument_var.get(), "piano")
        is_piano = inst_code in ("piano", "all")
        is_rubato = dict(RHYTHM_MODE_OPTIONS).get(choice) == "rubato"
        if is_piano and not is_rubato:
            self.hand_lbl.grid()
            self.hand_menu.grid()
        else:
            self.hand_lbl.grid_remove()
            self.hand_menu.grid_remove()
        self._on_hand_split_change(self.hand_split_var.get())

    def _on_hand_split_change(self, choice: str) -> None:
        inst_code = dict(INSTRUMENT_OPTIONS).get(self.instrument_var.get(), "piano")
        is_piano = inst_code in ("piano", "all")
        is_rubato = dict(RHYTHM_MODE_OPTIONS).get(self.rhythm_mode_var.get()) == "rubato"
        is_thresh = "próg" in choice.lower()
        if is_piano and not is_rubato and is_thresh:
            self.pitch_lbl.grid()
            self.pitch_entry.grid()
        else:
            self.pitch_lbl.grid_remove()
            self.pitch_entry.grid_remove()

    def _pick_file(self) -> None:
        path = filedialog.askopenfilename(
            title="Wybierz plik muzyczny lub MIDI",
            filetypes=[
                ("Pliki muzyczne i MIDI", "*.mp3 *.wav *.flac *.ogg *.m4a *.aac *.mid *.midi"),
                ("Wszystkie pliki", "*.*"),
            ],
        )
        if path:
            self.source_var.set(path)

    def _pick_output_dir(self) -> None:
        folder = filedialog.askdirectory(title="Wybierz folder zapisu nut")
        if folder:
            self.out_dir_var.set(folder)

    def _append_log(self, text: str) -> None:
        def _do() -> None:
            self.log_box.configure(state="normal")
            self.log_box.insert("end", text + "\n")
            self.log_box.see("end")
            self.log_box.configure(state="disabled")
        self.after(0, _do)

    def _set_progress(self, val: float) -> None:
        self.after(0, lambda: self.progress_bar.set(max(0.0, min(1.0, val))))

    def _cancel_job(self) -> None:
        if self.cancel_event is not None:
            self.cancel_event.set()
            self.cancel_btn.configure(state="disabled", text="Anuluję...")
            self._append_log("Anulowanie zadania...")

    def _reset_controls(self) -> None:
        self.run_btn.configure(state="normal", text="Generuj nuty")
        self.cancel_btn.configure(state="disabled", text="Anuluj")
        self.cancel_event = None

    def _detect_hardware_profile(self) -> dict:
        info = {"has_cuda": False, "gpu_name": "", "vram_gb": 0.0, "cpu_cores": os.cpu_count() or 4}
        try:
            import torch
            if torch.cuda.is_available():
                props = torch.cuda.get_device_properties(0)
                info["has_cuda"] = True
                info["gpu_name"] = props.name
                info["vram_gb"] = props.total_memory / (1024 ** 3)
        except Exception:
            pass
        return info

    def _on_muscriptor_size_change(self, choice: str) -> None:
        self.muscriptor_size = dict(MUSCRIPTOR_SIZE_OPTIONS).get(choice, "large")
        self._refresh_hf_btn()
        self._update_eta_label()

    def _update_eta_label(self) -> None:
        if not hasattr(self, "eta_label"):
            return
        hw = self._hw_info
        has_gpu = hw["has_cuda"]
        vram = hw["vram_gb"]
        cores = max(1, hw["cpu_cores"])
        inst_code = dict(INSTRUMENT_OPTIONS).get(self.instrument_var.get(), "piano")
        sep_code = dict(SEPARATE_OPTIONS).get(self.separate_mode_var.get(), "auto")
        use_sep = (sep_code != "off") or inst_code == "all"
        use_rest = self.restore_var.get()
        use_musc = self.use_muscriptor_var.get()
        msize = self.muscriptor_size

        # Base estimate in seconds for a typical 3-4 minute track
        cpu_scale = max(0.6, 8.0 / cores)
        low_s = 0.0
        high_s = 0.0

        if use_rest:
            low_s += 40 if has_gpu else 260 * cpu_scale
            high_s += 70 if has_gpu else 420 * cpu_scale

        if use_musc:
            # MuScriptor (Small / Medium / Large) + optional 2-pass piano separation
            if inst_code == "all":
                low_s += 25 if has_gpu else 160 * cpu_scale
                high_s += 75 if has_gpu else 320 * cpu_scale
            if msize == "large":
                if has_gpu and vram >= 6.0:
                    low_s += 70 if inst_code != "all" else 110
                    high_s += 130 if inst_code != "all" else 220
                else:
                    low_s += 900 * cpu_scale
                    high_s += 1800 * cpu_scale
            elif msize == "medium":
                if has_gpu:
                    low_s += 35 if inst_code != "all" else 55
                    high_s += 65 if inst_code != "all" else 110
                else:
                    low_s += 300 * cpu_scale
                    high_s += 600 * cpu_scale
            else:  # small
                if has_gpu:
                    low_s += 15 if inst_code != "all" else 25
                    high_s += 30 if inst_code != "all" else 55
                else:
                    low_s += 90 * cpu_scale
                    high_s += 180 * cpu_scale
        else:
            if use_sep:
                low_s += 25 if has_gpu else 160 * cpu_scale
                high_s += 55 if has_gpu else 300 * cpu_scale
            if inst_code == "all":
                low_s += 30 if has_gpu else 150 * cpu_scale
                high_s += 60 if has_gpu else 280 * cpu_scale
            else:
                low_s += 10 if has_gpu else 45 * cpu_scale
                high_s += 25 if has_gpu else 100 * cpu_scale

        def _fmt(sec: float) -> str:
            if sec < 60:
                return f"{int(round(sec))} s"
            mins = sec / 60.0
            if mins < 10:
                return f"{mins:.1f} min".replace(".0 ", " ")
            return f"{int(round(mins))} min"

        hw_str = f"{hw['gpu_name']} ({vram:.0f} GB VRAM)" if has_gpu else f"CPU ({cores} wątków)"
        warn = ""
        color = "gray75"
        if high_s >= 600:
            warn = "  ⚠ długi czas na tym sprzęcie"
            color = "#ffb74d"
        self.eta_label.configure(
            text=f"Szacowany czas (~3–4 min utworu): ~{_fmt(low_s)} – {_fmt(high_s)}  •  {hw_str}{warn}",
            text_color=color,
        )

    def _refresh_hf_btn(self) -> None:
        try:
            from app.core.muscriptor_engine import has_hf_token
            ok = has_hf_token()
        except Exception:
            ok = False
        if ok:
            self.hf_token_btn.configure(text="Token HF ✓", fg_color="#2e6b3e")
        else:
            self.hf_token_btn.configure(text="Token HF...", fg_color="gray32")

    def _open_hf_token_dialog(self) -> bool:
        def _on_saved(sz: str) -> None:
            self.muscriptor_size = sz
            lbl = next((l for l, c in MUSCRIPTOR_SIZE_OPTIONS if c == sz), MUSCRIPTOR_SIZE_OPTIONS[0][0])
            self.muscriptor_size_var.set(lbl)
            self._refresh_hf_btn()
            self._update_eta_label()

        dlg = HFTokenDialog(self, current_size=self.muscriptor_size, on_saved=_on_saved)
        self.wait_window(dlg)
        self._refresh_hf_btn()
        self._update_eta_label()
        return dlg.saved_ok

    def _on_muscriptor_toggle(self) -> None:
        if not self.use_muscriptor_var.get():
            self._update_eta_label()
            return
        from app.core.muscriptor_engine import has_hf_token
        if not has_hf_token():
            ok = self._open_hf_token_dialog()
            if not ok and not has_hf_token():
                self.use_muscriptor_var.set(False)
        self._update_eta_label()

    def _start_job(self) -> None:
        src = self.source_var.get().strip()
        if not src:
            messagebox.showwarning("Brak pliku", "Wybierz plik muzyczny albo wklej link YouTube.")
            return

        bpm_val: Optional[float] = None
        bpm_txt = self.bpm_var.get().strip()
        if bpm_txt and bpm_txt.lower() not in ("auto", "automatyczne"):
            try:
                bpm_val = float(bpm_txt.replace(",", "."))
            except ValueError:
                messagebox.showerror("Błędne tempo", "Tempo BPM musi być liczbą (albo zostaw puste dla automatycznego).")
                return

        inst_code = dict(INSTRUMENT_OPTIONS)[self.instrument_var.get()]
        split_code = dict(HAND_SPLIT_OPTIONS)[self.hand_split_var.get()]
        rhythm_code = dict(RHYTHM_MODE_OPTIONS).get(self.rhythm_mode_var.get(), "auto")
        swing_code = dict(SWING_MODE_OPTIONS).get(self.swing_mode_var.get(), "auto")
        sep_code = dict(SEPARATE_OPTIONS).get(self.separate_mode_var.get(), "auto")
        ts_code = dict(TIME_SIG_OPTIONS).get(self.ts_var.get(), "auto")
        tab_code = dict(TAB_MODE_OPTIONS).get(self.tab_mode_var.get(), "notation")

        use_muscriptor = self.use_muscriptor_var.get()
        if use_muscriptor:
            from app.core.muscriptor_engine import has_hf_token
            if not has_hf_token():
                ok = self._open_hf_token_dialog()
                if not ok and not has_hf_token():
                    self.use_muscriptor_var.set(False)
                    return

        cfg = JobConfig(
            source=src,
            output_base_dir=Path(self.out_dir_var.get().strip() or str(_default_output_dir())),
            instrument=inst_code,
            separate=sep_code,
            restore=self.restore_var.get(),
            title=self.title_var.get().strip(),
            composer=self.composer_var.get().strip(),
            hand_split=split_code,
            split_pitch=self.split_pitch_var.get().strip() or "C4",
            time_sig=ts_code,
            rhythm_mode=rhythm_code,
            swing_mode=swing_code,
            trim_silence=self.trim_silence_var.get(),
            tab_mode=tab_code,
            transpose=(dict(TRANSPOSE_OPTIONS).get(self.transpose_var.get(), "C") if inst_code == "winds" else "C"),
            bpm=bpm_val,
            add_chords=self.chords_var.get(),
            use_muscriptor=use_muscriptor,
            muscriptor_size=self.muscriptor_size,
            keep_midi=self.keep_midi_var.get(),
            keep_audio=self.keep_audio_var.get(),
        )

        self._stop_audio_preview()
        self.last_result = None
        self.cancel_event = threading.Event()
        self.run_btn.configure(state="disabled", text="Przetwarzanie...")
        self.cancel_btn.configure(state="normal", text="Anuluj")
        self.open_dir_btn.configure(state="disabled")
        self.open_pdf_btn.configure(state="disabled")
        self.open_xml_btn.configure(state="disabled")
        self.rebuild_btn.configure(state="disabled")
        self.preview_btn.configure(state="disabled")
        self.play_btn.configure(state="disabled")
        self.progress_bar.set(0.0)
        self.progress_status_lbl.configure(text="Uruchamianie...", text_color="gray85")
        self.log_box.configure(state="normal")
        self.log_box.delete("1.0", "end")
        self.log_box.configure(state="disabled")

        ev = self.cancel_event

        def _set_status(msg: str) -> None:
            self.after(0, lambda m=msg: self.progress_status_lbl.configure(text=m))

        def _worker() -> None:
            try:
                res = run_pipeline(
                    cfg,
                    log=self._append_log,
                    progress=self._set_progress,
                    cancel_event=ev,
                    status=_set_status,
                )
                self.after(0, lambda: self._on_success(res))
            except JobCancelledError:
                self._append_log("Zadanie zostało anulowane.")
                self.after(0, self._on_cancelled)
            except Exception as exc:
                self._append_log(f"\nBŁĄD: {exc}")
                self.after(0, lambda: self._on_error(str(exc)))

        self.worker_thread = threading.Thread(target=_worker, daemon=True)
        self.worker_thread.start()

    def _on_success(self, res: JobResult) -> None:
        self.last_result = res
        self._reset_controls()
        self.progress_status_lbl.configure(text="Gotowe!", text_color="#4caf50")
        self.open_dir_btn.configure(state="normal")
        self.open_xml_btn.configure(state="normal")
        if res.pdf_path and res.pdf_path.exists():
            self.open_pdf_btn.configure(state="normal")
        if res.cache_path and res.cache_path.exists():
            self.rebuild_btn.configure(state="normal")
        if find_musescore() and (res.mscz_path or res.musicxml_path):
            self.preview_btn.configure(state="normal")
            self.play_btn.configure(state="normal")
        details = [f"Folder wyników:\n{res.output_dir}"]
        meta_bits = []
        if res.detected_key:
            ks = res.detected_key + (f" (modulacje: {res.key_changes})" if res.key_changes > 0 else "")
            meta_bits.append(f"Tonacja: {ks}")
        if res.detected_bpm:
            meta_bits.append(f"Tempo: {int(round(res.detected_bpm))} BPM")
        if res.detected_time_sig:
            meta_bits.append(f"Metrum: {res.detected_time_sig}")
        if meta_bits:
            details.append("\n" + " • ".join(meta_bits))
        if res.part_dirs:
            details.append(f"\nOsobne głosy ({len(res.part_dirs)}): podfolder instrumenty/")
        messagebox.showinfo("Gotowe!", "\n".join(details))

    def _on_cancelled(self) -> None:
        self._reset_controls()
        self.progress_bar.set(0.0)
        self.progress_status_lbl.configure(text="Anulowano.", text_color="#ffb74d")

    def _on_error(self, err: str) -> None:
        self._reset_controls()
        self.progress_bar.set(0.0)
        self.progress_status_lbl.configure(text="Wystąpił błąd.", text_color="#ef5350")
        messagebox.showerror("Błąd transkrypcji", err)

    def _open_out_dir(self) -> None:
        if self.last_result:
            _open_path(self.last_result.output_dir)

    def _open_pdf(self) -> None:
        if self.last_result and self.last_result.pdf_path:
            _open_path(self.last_result.pdf_path)

    def _open_xml(self) -> None:
        if not self.last_result:
            return
        if self.last_result.mscz_path and self.last_result.mscz_path.exists():
            _open_path(self.last_result.mscz_path)
        elif self.last_result.musicxml_path:
            _open_path(self.last_result.musicxml_path)

    def _start_rebuild(self) -> None:
        if not self.last_result or not self.last_result.cache_path:
            return
        bpm_val: Optional[float] = None
        bpm_txt = self.bpm_var.get().strip()
        if bpm_txt and bpm_txt.lower() not in ("auto", "automatyczne"):
            try:
                bpm_val = float(bpm_txt.replace(",", "."))
            except ValueError:
                messagebox.showerror("Błędne tempo", "Tempo BPM musi być liczbą.")
                return

        inst_code = dict(INSTRUMENT_OPTIONS)[self.instrument_var.get()]
        cfg = JobConfig(
            source="",
            output_base_dir=self.last_result.output_dir.parent,
            instrument=inst_code,
            title=self.title_var.get().strip(),
            composer=self.composer_var.get().strip(),
            hand_split=dict(HAND_SPLIT_OPTIONS)[self.hand_split_var.get()],
            split_pitch=self.split_pitch_var.get().strip() or "C4",
            time_sig=dict(TIME_SIG_OPTIONS).get(self.ts_var.get(), "auto"),
            rhythm_mode=dict(RHYTHM_MODE_OPTIONS).get(self.rhythm_mode_var.get(), "auto"),
            swing_mode=dict(SWING_MODE_OPTIONS).get(self.swing_mode_var.get(), "auto"),
            trim_silence=self.trim_silence_var.get(),
            tab_mode=dict(TAB_MODE_OPTIONS).get(self.tab_mode_var.get(), "notation"),
            transpose=(dict(TRANSPOSE_OPTIONS).get(self.transpose_var.get(), "C") if inst_code == "winds" else "C"),
            bpm=bpm_val,
            add_chords=self.chords_var.get(),
        )
        out_dir = self.last_result.output_dir
        self._stop_audio_preview()
        self.run_btn.configure(state="disabled")
        self.rebuild_btn.configure(state="disabled", text="Przebudowuję...")
        self.progress_bar.set(0.1)

        def _set_status(msg: str) -> None:
            self.after(0, lambda m=msg: self.progress_status_lbl.configure(text=m))

        def _worker() -> None:
            try:
                res = rebuild_sheet_from_cache(
                    out_dir, cfg, log=self._append_log, progress=self._set_progress, status=_set_status
                )
                self.after(0, lambda: (
                    self.rebuild_btn.configure(text="Przebuduj nuty (2 s)"),
                    self._on_success(res),
                ))
            except Exception as exc:
                self._append_log(f"\nBŁĄD przebudowy: {exc}")
                self.after(0, lambda: (
                    self.rebuild_btn.configure(state="normal", text="Przebuduj nuty (2 s)"),
                    self._on_error(str(exc)),
                ))

        threading.Thread(target=_worker, daemon=True).start()

    def _show_page1_preview(self) -> None:
        if not self.last_result:
            return
        score_src = (
            self.last_result.mscz_path
            if (self.last_result.mscz_path and self.last_result.mscz_path.exists())
            else self.last_result.musicxml_path
        )
        if not score_src or not score_src.exists():
            return
        self.preview_btn.configure(state="disabled", text="Renderuję...")

        def _worker() -> None:
            png_out = self.last_result.output_dir / ".preview_p1.png"
            rendered = render_first_page_preview_png(score_src, png_out)
            self.after(0, lambda: self._open_preview_window(rendered))

        threading.Thread(target=_worker, daemon=True).start()

    def _open_preview_window(self, png_path: Optional[Path]) -> None:
        self.preview_btn.configure(state="normal", text="Podgląd 1. str.")
        if not png_path or not png_path.exists():
            messagebox.showwarning("Podgląd", "Nie udało się wygenerować podglądu 1. strony (sprawdź MuseScore).")
            return
        try:
            from PIL import Image
            img = Image.open(png_path)
            max_w, max_h = 700, 860
            img.thumbnail((max_w, max_h))
            ctk_img = ctk.CTkImage(light_image=img, dark_image=img, size=img.size)
            win = ctk.CTkToplevel(self)
            win.title("Podgląd 1. strony nut")
            win.geometry(f"{img.size[0] + 32}x{img.size[1] + 58}")
            win.transient(self)
            lbl = ctk.CTkLabel(win, image=ctk_img, text="")
            lbl.image = ctk_img  # keep ref
            lbl.pack(padx=12, pady=(12, 6))
            ctk.CTkButton(win, text="Zamknij", width=110, command=win.destroy).pack(pady=(0, 10))
        except Exception:
            _open_path(png_path)

    def _stop_audio_preview(self) -> None:
        self._playing_audio = False
        if sys.platform == "win32":
            try:
                import winsound
                winsound.PlaySound(None, winsound.SND_PURGE)
            except Exception:
                pass
        if self._audio_proc is not None and self._audio_proc.poll() is None:
            try:
                self._audio_proc.terminate()
            except Exception:
                pass
        self._audio_proc = None
        if hasattr(self, "play_btn"):
            try:
                self.play_btn.configure(text="Odsłuch MIDI")
            except Exception:
                pass

    def _toggle_audio_preview(self) -> None:
        if self._playing_audio:
            self._stop_audio_preview()
            return
        if not self.last_result:
            return
        score_src = (
            self.last_result.mscz_path
            if (self.last_result.mscz_path and self.last_result.mscz_path.exists())
            else (self.last_result.midi_path or self.last_result.musicxml_path)
        )
        if not score_src or not score_src.exists():
            return
        self.play_btn.configure(state="disabled", text="Przygotowuję...")

        def _worker() -> None:
            wav_out = self.last_result.output_dir / ".preview_audio.wav"
            rendered = wav_out if (wav_out.exists() and wav_out.stat().st_mtime >= score_src.stat().st_mtime) else render_preview_wav(score_src, wav_out)
            if not rendered or not rendered.exists():
                self.after(0, lambda: (
                    self.play_btn.configure(state="normal", text="Odsłuch MIDI"),
                    messagebox.showwarning("Odsłuch", "Nie udało się wyrenderować odsłuchu WAV (wymagany MuseScore)."),
                ))
                return
            self._playing_audio = True
            self.after(0, lambda: self.play_btn.configure(state="normal", text="⏹ Stop odsłuch"))
            try:
                if sys.platform == "win32":
                    import winsound
                    winsound.PlaySound(str(rendered), winsound.SND_FILENAME | winsound.SND_ASYNC)
                else:
                    import shutil as _sh
                    player = _sh.which("paplay") or _sh.which("aplay") or _sh.which("ffplay")
                    if player:
                        cmd = [player, "-nodisp", "-autoexit", str(rendered)] if "ffplay" in player else [player, str(rendered)]
                        self._audio_proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                        self._audio_proc.wait()
                    else:
                        _open_path(rendered)
                    self.after(0, self._stop_audio_preview)
            except Exception:
                self.after(0, self._stop_audio_preview)

        threading.Thread(target=_worker, daemon=True).start()

    def _check_updates(self, silent: bool = False) -> None:
        repo = (self.meta.get("github_repo") or "").strip()
        if not repo:
            if not silent:
                messagebox.showinfo(
                    "Aktualizacje",
                    "Automatyczne aktualizacje nie są jeszcze skonfigurowane.\n"
                    "Wpisz adres repozytorium w pliku version.json (pole 'github_repo').",
                )
            return

        def _bg() -> None:
            info = check_for_update()
            self.after(0, lambda: self._handle_update_result(info, silent))

        threading.Thread(target=_bg, daemon=True).start()

    def _handle_update_result(self, info: Optional[dict], silent: bool) -> None:
        if not info:
            if not silent:
                messagebox.showinfo("Aktualizacje", f"Masz już najnowszą wersję (v{self.version}).")
            return

        answer = messagebox.askyesno(
            "Dostępna aktualizacja",
            f"Dostępna jest nowa wersja Nuty: v{info['latest']} (obecna: v{info['current']}).\n\n"
            "Czy pobrać i zainstalować aktualizację teraz?",
        )
        if not answer:
            return

        self.run_btn.configure(state="disabled", text="Aktualizowanie...")

        def _do_upd() -> None:
            try:
                apply_update(info, log=self._append_log)
                self.after(0, restart_app)
            except Exception as exc:
                self._append_log(f"Błąd aktualizacji: {exc}")
                self.after(0, lambda: (
                    self.run_btn.configure(state="normal", text="Generuj nuty"),
                    messagebox.showerror("Błąd aktualizacji", str(exc)),
                ))

        threading.Thread(target=_do_upd, daemon=True).start()

    def _show_info_dialog(self) -> None:
        win = ctk.CTkToplevel(self)
        win.title(f"O programie — Nuty v{self.version}")
        win.geometry("620x540")
        win.resizable(False, False)
        win.transient(self)

        scroll = ctk.CTkScrollableFrame(win)
        scroll.pack(fill="both", expand=True, padx=16, pady=16)

        ctk.CTkLabel(scroll, text=f"Nuty  v{self.version}", font=ctk.CTkFont(size=20, weight="bold")).pack(anchor="w", pady=(0, 4))
        ctk.CTkLabel(
            scroll,
            text="Lokalna aplikacja konwertująca nagrania (MP3, WAV, MIDI, YouTube) na nuty PDF i MusicXML.",
            wraplength=550,
            justify="left",
            text_color="gray",
        ).pack(anchor="w", pady=(0, 12))

        repo = (self.meta.get("github_repo") or "").strip()
        author = (self.meta.get("author") or "").strip()
        contact = (self.meta.get("contact") or "").strip()

        info_box = ctk.CTkFrame(scroll)
        info_box.pack(fill="x", pady=(0, 14))
        ctk.CTkLabel(info_box, text="Autor i kontakt", font=ctk.CTkFont(weight="bold")).pack(anchor="w", padx=12, pady=(8, 4))
        if author:
            ctk.CTkLabel(info_box, text=f"Autor: {author}").pack(anchor="w", padx=12, pady=1)
        if contact:
            ctk.CTkLabel(info_box, text=f"Kontakt: {contact}").pack(anchor="w", padx=12, pady=1)
        if repo:
            repo_url = f"https://github.com/{repo}"
            link = ctk.CTkLabel(
                info_box,
                text=f"GitHub: {repo_url}",
                text_color=("#1d4ed8", "#60a5fa"),
                font=ctk.CTkFont(underline=True),
                cursor="hand2",
            )
            link.pack(anchor="w", padx=12, pady=(2, 8))
            link.bind("<Button-1>", lambda _, u=repo_url: webbrowser.open(u))

        ctk.CTkLabel(scroll, text="Używane modele AI i narzędzia open-source", font=ctk.CTkFont(size=15, weight="bold")).pack(
            anchor="w", pady=(0, 8)
        )

        for role, model_name, url in MODEL_CREDITS:
            row = ctk.CTkFrame(scroll)
            row.pack(fill="x", pady=3)
            ctk.CTkLabel(row, text=f"{role}:  {model_name}", font=ctk.CTkFont(weight="bold")).pack(anchor="w", padx=10, pady=(6, 0))
            url_lbl = ctk.CTkLabel(
                row,
                text=url,
                text_color=("#1d4ed8", "#60a5fa"),
                font=ctk.CTkFont(size=12, underline=True),
                cursor="hand2",
            )
            url_lbl.pack(anchor="w", padx=10, pady=(0, 6))
            url_lbl.bind("<Button-1>", lambda _, u=url: webbrowser.open(u))

        ctk.CTkButton(win, text="Zamknij", width=110, command=win.destroy).pack(pady=(0, 12))


def launch() -> None:
    app = NutyApp()
    app.mainloop()
