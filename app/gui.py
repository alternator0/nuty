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

from app.core.sheet_builder import find_musescore
from app.core.transcribe import APP_ROOT, JobCancelledError, JobConfig, JobResult, run_pipeline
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
    ("Model AI (BiLSTM + Transformer)", "ai"),
    ("Algorytm Viterbi (ergonomia dłoni)", "viterbi"),
    ("Stały próg (np. C4 / C3)", "threshold"),
]

RHYTHM_MODE_OPTIONS = [
    ("Równy puls (PLL Zero-Drift)", "pll"),
    ("Klasyka / Rubato (MIDI2ScoreTransformer)", "rubato"),
    ("Standardowy (stałe BPM)", "standard"),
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

MODEL_CREDITS = [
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

        # Row 2: Rhythm Mode (PLL / Rubato M2ST / Standard)
        self.rhythm_lbl = ctk.CTkLabel(cfg_frame, text="Tryb rytmu:")
        self.rhythm_lbl.grid(row=2, column=0, padx=(12, 6), pady=6, sticky="w")
        self.rhythm_mode_var = ctk.StringVar(value=RHYTHM_MODE_OPTIONS[0][0])
        self.rhythm_menu = ctk.CTkOptionMenu(
            cfg_frame,
            values=[lbl for lbl, _ in RHYTHM_MODE_OPTIONS],
            variable=self.rhythm_mode_var,
            command=self._on_rhythm_mode_change,
        )
        self.rhythm_menu.grid(row=2, column=1, columnspan=3, padx=(0, 12), pady=6, sticky="ew")
        rhythm_tip = (
            "Sposób wyrównywania rytmu i taktów:\n"
            "• Równy puls (PLL Zero-Drift) — usuwa dryf tempa w żywych nagraniach (pop, rock, filmowa),\n"
            "• Klasyka / Rubato (MIDI2ScoreTransformer) — dla Chopina i ballad (pobiera wagi 372 MB przy 1. użyciu; sam dzieli ręce),\n"
            "• Standardowy — stała siatka BPM bez korekty dryfu."
        )
        ToolTip(self.rhythm_lbl, rhythm_tip)
        ToolTip(self.rhythm_menu, rhythm_tip)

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

        self.separate_var = ctk.BooleanVar(value=False)
        self.restore_var = ctk.BooleanVar(value=False)
        self.chords_var = ctk.BooleanVar(value=False)
        self.keep_midi_var = ctk.BooleanVar(value=True)
        self.keep_audio_var = ctk.BooleanVar(value=False)
        self.trim_silence_var = ctk.BooleanVar(value=True)

        self.sep_cb = ctk.CTkCheckBox(
            opt_frame,
            text="Separacja instrumentu z pełnego miksu (BS-RoFormer)",
            variable=self.separate_var,
        )
        self.sep_cb.grid(row=0, column=0, columnspan=2, padx=12, pady=(10, 4), sticky="w")
        ToolTip(
            self.sep_cb,
            "Zaznacz, jeśli w nagraniu gra wiele instrumentów (np. wokal, perkusja, gitara i pianino).\n"
            "Model BS-RoFormer wytnie wybrany instrument przed odczytaniem nut.\n"
            "(W trybie 'Wszystkie instrumenty' separacja 6-stemowa włącza się automatycznie).",
        )

        rest_cb = ctk.CTkCheckBox(
            opt_frame,
            text="Renowacja starego nagrania (odszumianie + de-reverb + strój 440 Hz)",
            variable=self.restore_var,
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

        midi_cb = ctk.CTkCheckBox(opt_frame, text="Zachowaj plik MIDI (.mid)", variable=self.keep_midi_var)
        midi_cb.grid(row=3, column=0, padx=12, pady=4, sticky="w")
        ToolTip(midi_cb, "Zapisuje również surowy plik .mid w folderze wynikowym utworu.")

        audio_cb = ctk.CTkCheckBox(
            opt_frame,
            text="Zachowaj audio przed i po izolacji (.wav)",
            variable=self.keep_audio_var,
        )
        audio_cb.grid(row=3, column=1, padx=12, pady=4, sticky="w")
        ToolTip(
            audio_cb,
            "Zapisuje dwa pliki .wav w folderze utworu: nagranie przed izolacją oraz wyodrębnioną ścieżkę instrumentu.",
        )

        trim_cb = ctk.CTkCheckBox(
            opt_frame,
            text="Obetnij ciszę na początku (czysty start od taktu 1)",
            variable=self.trim_silence_var,
        )
        trim_cb.grid(row=4, column=0, columnspan=2, padx=12, pady=(4, 10), sticky="w")
        ToolTip(
            trim_cb,
            "Usuwa początkową ciszę w nagraniu/MIDI, dzięki czemu pierwsza nuta zaczyna się równo w takcie 1\n"
            "bez zbędnych pauz i przesunięcia rytmicznego.",
        )

        # --- Progress & Log Frame ---
        log_frame = ctk.CTkFrame(self)
        log_frame.grid(row=4, column=0, padx=20, pady=6, sticky="nsew")
        log_frame.grid_columnconfigure(0, weight=1)
        log_frame.grid_rowconfigure(1, weight=1)

        self.progress_bar = ctk.CTkProgressBar(log_frame)
        self.progress_bar.grid(row=0, column=0, padx=12, pady=(10, 6), sticky="ew")
        self.progress_bar.set(0.0)

        self.log_box = ctk.CTkTextbox(
            log_frame,
            height=130,
            state="disabled",
            font=ctk.CTkFont(family="Consolas", size=12),
        )
        self.log_box.grid(row=1, column=0, padx=12, pady=(0, 10), sticky="nsew")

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

        self.open_dir_btn = ctk.CTkButton(btn_frame, text="Folder", height=42, width=85, state="disabled", command=self._open_out_dir)
        self.open_dir_btn.grid(row=0, column=2, padx=4)

        self.open_pdf_btn = ctk.CTkButton(btn_frame, text="PDF", height=42, width=75, state="disabled", command=self._open_pdf)
        self.open_pdf_btn.grid(row=0, column=3, padx=4)

        self.open_xml_btn = ctk.CTkButton(btn_frame, text="MuseScore", height=42, width=100, state="disabled", command=self._open_xml)
        self.open_xml_btn.grid(row=0, column=4, padx=(4, 0))

        self._on_instrument_change(self.instrument_var.get())
        self._on_hand_split_change(self.hand_split_var.get())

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
            self.separate_var.set(True)
            self.sep_cb.configure(state="disabled")
        else:
            self.sep_cb.configure(state="normal")
        if inst_code in ("guitar", "bass"):
            self.tab_lbl.grid()
            self.tab_menu.grid()
        else:
            self.tab_lbl.grid_remove()
            self.tab_menu.grid_remove()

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
        rhythm_code = dict(RHYTHM_MODE_OPTIONS).get(self.rhythm_mode_var.get(), "pll")
        ts_code = dict(TIME_SIG_OPTIONS).get(self.ts_var.get(), "auto")
        tab_code = dict(TAB_MODE_OPTIONS).get(self.tab_mode_var.get(), "notation")

        cfg = JobConfig(
            source=src,
            output_base_dir=Path(self.out_dir_var.get().strip() or str(_default_output_dir())),
            instrument=inst_code,
            separate=self.separate_var.get(),
            restore=self.restore_var.get(),
            title=self.title_var.get().strip(),
            composer=self.composer_var.get().strip(),
            hand_split=split_code,
            split_pitch=self.split_pitch_var.get().strip() or "C4",
            time_sig=ts_code,
            rhythm_mode=rhythm_code,
            trim_silence=self.trim_silence_var.get(),
            tab_mode=tab_code,
            bpm=bpm_val,
            add_chords=self.chords_var.get(),
            keep_midi=self.keep_midi_var.get(),
            keep_audio=self.keep_audio_var.get(),
        )

        self.last_result = None
        self.cancel_event = threading.Event()
        self.run_btn.configure(state="disabled", text="Przetwarzanie...")
        self.cancel_btn.configure(state="normal", text="Anuluj")
        self.open_dir_btn.configure(state="disabled")
        self.open_pdf_btn.configure(state="disabled")
        self.open_xml_btn.configure(state="disabled")
        self.progress_bar.set(0.0)
        self.log_box.configure(state="normal")
        self.log_box.delete("1.0", "end")
        self.log_box.configure(state="disabled")

        ev = self.cancel_event

        def _worker() -> None:
            try:
                res = run_pipeline(cfg, log=self._append_log, progress=self._set_progress, cancel_event=ev)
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
        self.open_dir_btn.configure(state="normal")
        self.open_xml_btn.configure(state="normal")
        if res.pdf_path and res.pdf_path.exists():
            self.open_pdf_btn.configure(state="normal")
        messagebox.showinfo("Gotowe!", f"Nuty zostały zapisane w folderze:\n{res.output_dir}")

    def _on_cancelled(self) -> None:
        self._reset_controls()
        self.progress_bar.set(0.0)

    def _on_error(self, err: str) -> None:
        self._reset_controls()
        self.progress_bar.set(0.0)
        messagebox.showerror("Błąd transkrypcji", err)

    def _open_out_dir(self) -> None:
        if self.last_result:
            _open_path(self.last_result.output_dir)

    def _open_pdf(self) -> None:
        if self.last_result and self.last_result.pdf_path:
            _open_path(self.last_result.pdf_path)

    def _open_xml(self) -> None:
        if self.last_result and self.last_result.musicxml_path:
            _open_path(self.last_result.musicxml_path)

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
