"""Convert MIDI to clean MusicXML + PDF (Windows & Linux, MuseScore 3/4 + music21/LilyPond fallback)."""

from __future__ import annotations

import math
import os
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Callable, Optional

import librosa
import music21
import numpy as np
import pretty_midi

from app.core.hand_splitter import split_hands_ai, split_hands_threshold, split_hands_viterbi


NOTE_NAME_TO_MIDI = {
    "C": 0, "C#": 1, "DB": 1, "D": 2, "D#": 3, "EB": 3,
    "E": 4, "F": 5, "F#": 6, "GB": 6, "G": 7, "G#": 8,
    "AB": 8, "A": 9, "A#": 10, "BB": 10, "B": 11, "H": 11,
}

_STEP_TO_PC = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
_PC_SHARPS = [
    ("C", 0), ("C", 1), ("D", 0), ("D", 1), ("E", 0), ("F", 0),
    ("F", 1), ("G", 0), ("G", 1), ("A", 0), ("A", 1), ("B", 0),
]
_PC_FLATS = [
    ("C", 0), ("D", -1), ("D", 0), ("E", -1), ("E", 0), ("F", 0),
    ("G", -1), ("G", 0), ("A", -1), ("A", 0), ("B", -1), ("B", 0),
]

_CHORD_TEMPLATES = [
    ("major", "", {0, 4, 7}, 0.0),
    ("minor", "m", {0, 3, 7}, 0.0),
    ("dominant", "7", {0, 4, 7, 10}, 0.14),
    ("minor-seventh", "m7", {0, 3, 7, 10}, 0.14),
    ("major-seventh", "maj7", {0, 4, 7, 11}, 0.16),
    ("diminished", "dim", {0, 3, 6}, 0.18),
    ("suspended-fourth", "sus4", {0, 5, 7}, 0.18),
]


def _subprocess_flags() -> int:
    if sys.platform == "win32":
        return getattr(subprocess, "CREATE_NO_WINDOW", 0)
    return 0


def parse_pitch(pitch_spec: str) -> int:
    spec = pitch_spec.strip().upper()
    if spec.isdigit():
        return max(21, min(108, int(spec)))
    if len(spec) >= 2 and spec[-1].isdigit():
        octave = int(spec[-1])
        note_part = spec[:-1]
        if note_part in NOTE_NAME_TO_MIDI:
            return (octave + 1) * 12 + NOTE_NAME_TO_MIDI[note_part]
    return 60


def _tempo_ioi_error(iois_sec: list[float], bpm: float) -> float:
    if not iois_sec or bpm <= 0:
        return float("inf")
    bps = bpm / 60.0
    errs = []
    for dt in iois_sec:
        db = dt * bps
        snapped_8 = max(0.5, round(db / 0.5) * 0.5)
        err_8 = abs(db - snapped_8) / 0.5
        snapped_16 = max(0.25, round(db / 0.25) * 0.25)
        err_16 = abs(db - snapped_16) / 0.25
        errs.append(min(err_8, err_16 + 0.12))
    return sum(errs) / len(errs)


def estimate_bpm(
    audio_path: Optional[Path],
    pm: pretty_midi.PrettyMIDI,
    notes: Optional[list[pretty_midi.Note]] = None,
) -> float:
    candidates: list[float] = []
    if audio_path is not None and audio_path.exists():
        try:
            y, sr = librosa.load(str(audio_path), sr=22050, mono=True)
            tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
            raw_bpm = float(tempo[0]) if hasattr(tempo, "__len__") else float(tempo)
            if 30.0 <= raw_bpm <= 260.0:
                for mult in (1.0, 1.5, 2.0, 0.5, 2.0 / 3.0, 0.75, 4.0 / 3.0):
                    c = raw_bpm * mult
                    if 55.0 <= c <= 210.0:
                        candidates.append(c)
        except Exception:
            pass

    _, tempi = pm.get_tempo_changes()
    if len(tempi) > 0 and 40.0 <= tempi[0] <= 220.0:
        if audio_path is None:
            return round(float(tempi[0]))
        candidates.append(float(tempi[0]))

    if notes and len(notes) >= 8:
        raw_onsets = sorted(n.start for n in notes)
        onsets: list[float] = [raw_onsets[0]]
        for t in raw_onsets[1:]:
            if t - onsets[-1] >= 0.035:
                onsets.append(t)
        iois = [
            onsets[i + 1] - onsets[i]
            for i in range(min(500, len(onsets) - 1))
            if 0.07 <= (onsets[i + 1] - onsets[i]) <= 1.2
        ]
        if iois:
            bins: dict[int, list[float]] = {}
            for d in iois:
                bins.setdefault(int(round(d * 100)), []).append(d)
            for grp in sorted(bins.values(), key=len, reverse=True)[:4]:
                pulse = sum(grp) / len(grp)
                for beats_per_pulse in (0.5, 1.0, 0.25):
                    c = (60.0 / pulse) * beats_per_pulse
                    if 55.0 <= c <= 210.0:
                        candidates.append(c)
            if candidates:
                uniq: list[float] = []
                for c in candidates:
                    if not any(abs(c - u) < 1.5 for u in uniq):
                        uniq.append(c)
                best_bpm = min(
                    uniq,
                    key=lambda b: _tempo_ioi_error(iois, b) + (0.0 if 75.0 <= b <= 175.0 else 0.03),
                )
                return round(best_bpm)

    return round(candidates[0]) if candidates else 120.0


def clean_monophonic(notes: list[pretty_midi.Note]) -> list[pretty_midi.Note]:
    if not notes:
        return []
    sorted_notes = sorted(notes, key=lambda n: (n.start, -n.velocity, -n.pitch))
    cleaned: list[pretty_midi.Note] = []
    for note in sorted_notes:
        if not cleaned:
            cleaned.append(note)
            continue
        prev = cleaned[-1]
        if note.start < prev.end:
            if note.start - prev.start >= 0.05:
                prev.end = note.start
                cleaned.append(note)
            elif note.velocity > prev.velocity:
                cleaned[-1] = note
        else:
            cleaned.append(note)
    return cleaned


def find_musescore() -> Optional[str]:
    """Find installed MuseScore 3 or 4 binary on Windows or Linux."""
    if sys.platform == "win32":
        program_files = [
            os.environ.get("ProgramFiles", r"C:\Program Files"),
            os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"),
            os.path.join(os.environ.get("LOCALAPPDATA", ""), "Programs"),
        ]
        win_candidates = [
            ("MuseScore 3", "bin", "MuseScore3.exe"),
            ("MuseScore 4", "bin", "MuseScore4.exe"),
            ("MuseScore", "bin", "MuseScore3.exe"),
            ("MuseScore", "bin", "MuseScore4.exe"),
        ]
        for base in program_files:
            if not base:
                continue
            for rel in win_candidates:
                p = Path(base).joinpath(*rel)
                if p.exists():
                    return str(p)

    for candidate in ("mscore3", "musescore3", "MuseScore3", "mscore4", "musescore4", "MuseScore4", "mscore", "musescore"):
        path = shutil.which(candidate)
        if path:
            return path
    return None


def _run_mscore(mscore_bin: str, args: list[str], tmp_dir: Path, timeout: int = 90) -> subprocess.CompletedProcess:
    """Run MuseScore 3 or MuseScore Studio 4 headless on Windows or Linux."""
    is_ms4 = "4" in Path(mscore_bin).name
    env = os.environ.copy()

    if sys.platform == "win32":
        if is_ms4:
            # MuseScore Studio 4 uses clean '-o out in' without legacy v3 flags
            cmd = [mscore_bin, *args]
        else:
            cfg_dir = tmp_dir / "ms_cfg"
            cfg_dir.mkdir(parents=True, exist_ok=True)
            cmd = [mscore_bin, "-s", "-m", "-w", "-F", "-f", "-c", str(cfg_dir), *args]
    else:
        cfg_dir = tmp_dir / "ms_cfg"
        cfg_dir.mkdir(parents=True, exist_ok=True)
        env["QT_QPA_PLATFORM"] = "offscreen"
        env["HOME"] = str(tmp_dir)
        env["XDG_RUNTIME_DIR"] = str(tmp_dir)
        if is_ms4:
            cmd = [mscore_bin, *args]
        else:
            cmd = [mscore_bin, "-s", "-m", "-w", "-F", "-f", "-c", str(cfg_dir), *args]

    return subprocess.run(
        cmd,
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
        creationflags=_subprocess_flags(),
    )


def _merge_two_parts_into_piano(root: ET.Element) -> None:
    """Merge P1 (RH) and P2 (LH) into a single Grand Staff Piano (<staves>2</staves>)."""
    parts = root.findall("part")
    if len(parts) != 2:
        return
    p1, p2 = parts[0], parts[1]
    m1_list = p1.findall("measure")
    m2_list = p2.findall("measure")
    if len(m1_list) != len(m2_list) or not m1_list:
        return

    div1, div2 = 1, 1

    def _get_div(measure: ET.Element, cur: int) -> int:
        d = measure.findtext("attributes/divisions")
        return int(d) if d and d.isdigit() else cur

    def _scale_durations(elem: ET.Element, num: int, den: int) -> None:
        if num == den:
            return
        for dur_el in elem.findall(".//duration"):
            if dur_el.text and dur_el.text.strip().isdigit():
                dur_el.text = str(int(dur_el.text.strip()) * num // den)

    def _set_staff_and_voice(note_el: ET.Element, staff_num: str, voice_offset: int) -> None:
        v_el = note_el.find("voice")
        if v_el is not None and v_el.text and v_el.text.strip().isdigit():
            v_el.text = str(int(v_el.text.strip()) + voice_offset)
        else:
            v_el = ET.Element("voice")
            v_el.text = str(1 + voice_offset)
            dur_el = note_el.find("duration")
            idx = (list(note_el).index(dur_el) + 1) if dur_el is not None else len(list(note_el))
            note_el.insert(idx, v_el)

        st_el = note_el.find("staff")
        if st_el is None:
            st_el = ET.Element("staff")
            insert_before = None
            for i, ch in enumerate(list(note_el)):
                if ch.tag in ("beam", "notations", "lyric", "play"):
                    insert_before = i
                    break
            if insert_before is not None:
                note_el.insert(insert_before, st_el)
            else:
                note_el.append(st_el)
        st_el.text = staff_num

    for m_idx, (m1, m2) in enumerate(zip(m1_list, m2_list)):
        div1 = _get_div(m1, div1)
        div2 = _get_div(m2, div2)
        common_div = math.lcm(div1, div2)
        if common_div != div1:
            _scale_durations(m1, common_div, div1)
            d1_el = m1.find("attributes/divisions")
            if d1_el is not None:
                d1_el.text = str(common_div)
        if common_div != div2:
            _scale_durations(m2, common_div, div2)

        for ch in list(m1):
            if ch.tag == "note":
                _set_staff_and_voice(ch, "1", 0)
            elif ch.tag == "attributes":
                for clef in ch.findall("clef"):
                    clef.set("number", "1")
            elif ch.tag == "direction":
                if ch.find("staff") is None:
                    st = ET.Element("staff")
                    st.text = "1"
                    sound_el = ch.find("sound")
                    if sound_el is not None:
                        ch.insert(list(ch).index(sound_el), st)
                    else:
                        ch.append(st)

        if m_idx == 0:
            attr1 = m1.find("attributes")
            if attr1 is None:
                attr1 = ET.Element("attributes")
                m1.insert(0, attr1)
            staves_el = attr1.find("staves")
            if staves_el is None:
                staves_el = ET.Element("staves")
                clef1 = attr1.find("clef")
                if clef1 is not None:
                    attr1.insert(list(attr1).index(clef1), staves_el)
                else:
                    attr1.append(staves_el)
            staves_el.text = "2"

            attr2 = m2.find("attributes")
            if attr2 is not None:
                for clef2 in attr2.findall("clef"):
                    c2_copy = ET.fromstring(ET.tostring(clef2))
                    c2_copy.set("number", "2")
                    attr1.append(c2_copy)

        p1_end = 0
        for ch in list(m1):
            if ch.tag == "note" and ch.find("chord") is None and ch.find("grace") is None:
                d = ch.findtext("duration")
                if d and d.isdigit():
                    p1_end += int(d)
            elif ch.tag == "backup":
                d = ch.findtext("duration")
                if d and d.isdigit():
                    p1_end -= int(d)
            elif ch.tag == "forward":
                d = ch.findtext("duration")
                if d and d.isdigit():
                    p1_end += int(d)

        barlines = [ch for ch in list(m1) if ch.tag == "barline"]
        for bl in barlines:
            m1.remove(bl)

        if p1_end > 0:
            bk = ET.Element("backup")
            bk_d = ET.SubElement(bk, "duration")
            bk_d.text = str(p1_end)
            m1.append(bk)

        for ch in list(m2):
            if ch.tag == "note":
                n_copy = ET.fromstring(ET.tostring(ch))
                _set_staff_and_voice(n_copy, "2", 4)
                m1.append(n_copy)
            elif ch.tag in ("backup", "forward"):
                m1.append(ET.fromstring(ET.tostring(ch)))
            elif ch.tag == "attributes" and m_idx > 0:
                clefs2 = ch.findall("clef")
                if clefs2:
                    new_attr = ET.Element("attributes")
                    for c2 in clefs2:
                        c2_copy = ET.fromstring(ET.tostring(c2))
                        c2_copy.set("number", "2")
                        new_attr.append(c2_copy)
                    m1.append(new_attr)

        for bl in barlines:
            m1.append(bl)

    root.remove(p2)
    part_list = root.find("part-list")
    if part_list is not None:
        for pg in list(part_list.findall("part-group")):
            part_list.remove(pg)
        score_parts = part_list.findall("score-part")
        if len(score_parts) == 2:
            part_list.remove(score_parts[1])


def _add_chord_symbols(root: ET.Element) -> None:
    first_part = root.find("part")
    if first_part is None:
        return

    cur_fifths = 0
    prev_chord: Optional[tuple[int, str]] = None

    for measure in first_part.findall("measure"):
        fifths_txt = measure.findtext("attributes/key/fifths")
        if fifths_txt is not None:
            try:
                cur_fifths = int(fifths_txt.strip())
            except ValueError:
                pass

        pc_weights: dict[int, float] = {}
        bass_pcs: dict[int, float] = {}
        for note_el in measure.findall("note"):
            if note_el.find("rest") is not None or note_el.find("grace") is not None:
                continue
            pitch_el = note_el.find("pitch")
            if pitch_el is None:
                continue
            step = pitch_el.findtext("step", "")
            if step not in _STEP_TO_PC:
                continue
            alter = int(pitch_el.findtext("alter", "0") or "0")
            pc = (_STEP_TO_PC[step] + alter) % 12
            dur_txt = note_el.findtext("duration", "1")
            dur = float(dur_txt) if dur_txt and dur_txt.isdigit() else 1.0
            staff = note_el.findtext("staff", "1")
            pc_weights[pc] = pc_weights.get(pc, 0.0) + dur * (1.25 if staff == "2" else 1.0)
            if staff == "2":
                bass_pcs[pc] = bass_pcs.get(pc, 0.0) + dur

        if len(pc_weights) < 2:
            continue
        total_w = sum(pc_weights.values())
        if total_w <= 0:
            continue
        dominant_bass = max(bass_pcs, key=bass_pcs.get) if bass_pcs else None

        best_score = -1e9
        best_match: Optional[tuple[int, str, str]] = None
        for root_pc in range(12):
            for kind_name, disp_text, intervals, penalty in _CHORD_TEMPLATES:
                chord_pcs = {(root_pc + iv) % 12 for iv in intervals}
                in_w = sum(w for pc, w in pc_weights.items() if pc in chord_pcs)
                out_w = total_w - in_w
                coverage = sum(1 for cp in chord_pcs if cp in pc_weights) / len(chord_pcs)
                bass_bonus = 0.18 if dominant_bass == root_pc else 0.0
                root_bonus = 0.08 if root_pc in pc_weights else -0.25
                score = (in_w / total_w) - 0.65 * (out_w / total_w) + 0.35 * coverage + bass_bonus + root_bonus - penalty
                if score > best_score:
                    best_score = score
                    best_match = (root_pc, kind_name, disp_text)

        if best_match is None or best_score < 0.45:
            continue
        root_pc, kind_name, disp_text = best_match
        if (root_pc, kind_name) == prev_chord:
            continue
        prev_chord = (root_pc, kind_name)

        table = _PC_FLATS if cur_fifths < 0 else _PC_SHARPS
        root_step, root_alter = table[root_pc]

        harmony = ET.Element("harmony", {"print-frame": "no"})
        r_el = ET.SubElement(harmony, "root")
        ET.SubElement(r_el, "root-step").text = root_step
        if root_alter != 0:
            ET.SubElement(r_el, "root-alter").text = str(root_alter)
        ET.SubElement(harmony, "kind", {"text": disp_text}).text = kind_name

        children = list(measure)
        ins_idx = next((idx for idx, ch in enumerate(children) if ch.tag == "note"), len(children))
        measure.insert(ins_idx, harmony)


def _postprocess_musicxml(
    xml_path: Path,
    title: str,
    composer: str,
    is_piano: bool,
    bpm: Optional[float] = None,
    add_chords: bool = False,
) -> None:
    tree = ET.parse(xml_path)
    root = tree.getroot()

    if title:
        work = root.find("work")
        if work is None:
            work = ET.Element("work")
            root.insert(0, work)
        wt = work.find("work-title")
        if wt is None:
            wt = ET.SubElement(work, "work-title")
        wt.text = title

    if composer:
        ident = root.find("identification")
        if ident is None:
            ident = ET.Element("identification")
            root.insert(1 if root.find("work") is not None else 0, ident)
        comp_el = next((c for c in ident.findall("creator") if c.get("type") == "composer"), None)
        if comp_el is None:
            comp_el = ET.Element("creator", {"type": "composer"})
            ident.insert(0, comp_el)
        comp_el.text = composer

    for old_credit in list(root.findall("credit")):
        root.remove(old_credit)

    part_list = root.find("part-list")
    pl_idx = list(root).index(part_list) if part_list is not None else len(list(root))

    if title:
        cr = ET.Element("credit", {"page": "1"})
        ET.SubElement(cr, "credit-type").text = "title"
        cw = ET.SubElement(cr, "credit-words", {
            "default-x": "595.275", "default-y": "1626.67",
            "justify": "center", "valign": "top", "font-size": "24",
        })
        cw.text = title
        root.insert(pl_idx, cr)
        pl_idx += 1

    if composer:
        cr = ET.Element("credit", {"page": "1"})
        ET.SubElement(cr, "credit-type").text = "composer"
        cw = ET.SubElement(cr, "credit-words", {
            "default-x": "1133.86", "default-y": "1526.67",
            "justify": "right", "valign": "bottom", "font-size": "12",
        })
        cw.text = composer
        root.insert(pl_idx, cr)
        pl_idx += 1

    if part_list is not None:
        score_parts = part_list.findall("score-part")
        is_multi = (len(score_parts) > 1) and not is_piano
        for sp in score_parts:
            if not is_multi:
                for tag in ("part-name", "part-abbreviation"):
                    el = sp.find(tag)
                    if el is not None:
                        el.text = ""
                        el.set("print-object", "no")
            if is_piano:
                for mp in sp.findall(".//midi-program"):
                    mp.text = "1"
                for si in sp.findall(".//instrument-name"):
                    si.text = "Piano"

        if is_piano and len(score_parts) == 2:
            _merge_two_parts_into_piano(root)

    for pr in root.findall(".//measure/print"):
        for attr in ("new-page", "new-system"):
            if attr in pr.attrib:
                del pr.attrib[attr]

    if bpm and bpm > 0:
        first_part = root.find("part")
        if first_part is not None:
            first_measure = first_part.find("measure")
            if first_measure is not None:
                bpm_int = str(int(round(bpm)))
                existing_pm = first_measure.find(".//metronome/per-minute")
                if existing_pm is not None:
                    existing_pm.text = bpm_int
                else:
                    direction = ET.Element("direction", {"placement": "above"})
                    dt = ET.SubElement(direction, "direction-type")
                    met = ET.SubElement(dt, "metronome", {"parentheses": "no"})
                    ET.SubElement(met, "beat-unit").text = "quarter"
                    ET.SubElement(met, "per-minute").text = bpm_int
                    ET.SubElement(direction, "sound", {"tempo": bpm_int})
                    attrs = first_measure.find("attributes")
                    ins_idx = (list(first_measure).index(attrs) + 1) if attrs is not None else 0
                    first_measure.insert(ins_idx, direction)

    if add_chords:
        _add_chord_symbols(root)

    ET.indent(tree, space="  ")
    tree.write(xml_path, encoding="UTF-8", xml_declaration=True)


def _clean_midi_notes_for_engraving(notes: list[pretty_midi.Note], bpm: float) -> list[pretty_midi.Note]:
    """
    Clean and beat-align MIDI notes before MuseScore import so expressive rubato
    never explodes into 1/128, 1/64, 1/32 rest spam or messy multi-voice clutter:
    - Keeps 100% of musical notes (never drops notes or ornaments).
    - Groups rolled-chord staggers (<= 35ms for distinct pitches, <= 12ms same pitch).
    - Snaps chord onsets & durations cleanly to 1/16 beat (allowing 1/32 only for
      genuinely fast runs/ornaments where consecutive onsets are < 0.19 beats apart).
    - Strictly prevents overlap between consecutive slices in the same hand ->
      guarantees 1 clean voice per staff (zero Voice 2/6 stacked rests!).
    - Bridges tiny accidental gaps (<= 0.25 beat) into clean note values.
    """
    if not notes:
        return []
    copied = [
        pretty_midi.Note(
            velocity=n.velocity,
            pitch=n.pitch,
            start=n.start,
            end=max(n.start + 0.04, n.end),
        )
        for n in notes
    ]
    copied.sort(key=lambda n: (n.start, n.pitch))

    slices: list[list[pretty_midi.Note]] = [[copied[0]]]
    for n in copied[1:]:
        dt = n.start - slices[-1][0].start
        same_pitch = any(existing.pitch == n.pitch for existing in slices[-1])
        if (not same_pitch and dt <= 0.035) or (same_pitch and dt <= 0.012):
            slices[-1].append(n)
        else:
            slices.append([n])

    beat_sec = 60.0 / max(bpm, 40.0)
    raw_starts_b = [grp[0].start / beat_sec for grp in slices]
    n_slices = len(slices)

    # Adaptive beat snap: 1/16 (0.25) normally, 1/32 (0.125) only for genuine fast runs
    snapped_starts_b: list[float] = []
    for i, sb in enumerate(raw_starts_b):
        prev_gap = (sb - raw_starts_b[i - 1]) if i > 0 else 9.0
        next_gap = (raw_starts_b[i + 1] - sb) if i + 1 < n_slices else 9.0
        step = 0.125 if min(prev_gap, next_gap) < 0.19 else 0.25
        q_start = round(sb / step) * step
        if snapped_starts_b and q_start <= snapped_starts_b[-1]:
            # Preserve fast run separation without colliding onto previous slice
            q_start = snapped_starts_b[-1] + 0.125
        snapped_starts_b.append(q_start)

    cleaned: list[pretty_midi.Note] = []
    for i, grp in enumerate(slices):
        sb = snapped_starts_b[i]
        next_sb = snapped_starts_b[i + 1] if i + 1 < n_slices else None

        # Use 70th-percentile release time of the chord slice in beats
        raw_ends_b = sorted(n.end / beat_sec for n in grp)
        eb_raw = raw_ends_b[int(len(raw_ends_b) * 0.7)]
        step = 0.125 if (next_sb is not None and (next_sb - sb) < 0.25) else 0.25
        eb = max(sb + step, round(eb_raw / step) * step)

        if next_sb is not None:
            if eb > next_sb:
                eb = max(sb + 0.125, next_sb)
            else:
                gap_b = next_sb - eb
                # Bridge tiny <= 1/16th rest gaps so MuseScore doesn't spam micro-rests
                if 0.0 < gap_b <= 0.25:
                    eb = next_sb

        start_s = sb * beat_sec
        end_s = max(start_s + 0.02, eb * beat_sec)
        for n in grp:
            cleaned.append(
                pretty_midi.Note(
                    velocity=n.velocity,
                    pitch=n.pitch,
                    start=start_s,
                    end=end_s,
                )
            )
    return cleaned


def _parse_time_sig(time_sig: str) -> Optional[tuple[int, int]]:
    """Parse '4/4', '3/4', '6/8', '2/4' -> (num, den), or None for 'auto'."""
    ts = (time_sig or "auto").strip().lower()
    if not ts or ts in ("auto", "automatyczne"):
        return None
    if "/" in ts:
        parts = ts.split("/", 1)
        if parts[0].strip().isdigit() and parts[1].strip().isdigit():
            num, den = int(parts[0].strip()), int(parts[1].strip())
            if 1 <= num <= 16 and den in (2, 4, 8, 16):
                return (num, den)
    return None


def _build_pll_warp(
    notes: list[pretty_midi.Note],
    est_bpm: float,
) -> tuple[Callable[[float], float], float]:
    """Phase-Locked Loop (PLL) tracker eliminating live tempo drift across a song.

    Returns (warp_time_fn, exact_target_bpm). Maps the first note to t = 0.0 and
    tracks subtle human tempo breathing (+/-15%) onto a rock-solid beat grid.
    """
    if len(notes) < 12:
        t0 = min(n.start for n in notes) if notes else 0.0
        return (lambda t: max(0.0, t - t0)), est_bpm

    sorted_notes = sorted(notes, key=lambda n: (n.start, n.pitch))
    onsets = [sorted_notes[0].start]
    for n in sorted_notes[1:]:
        if n.start - onsets[-1] >= 0.04:
            onsets.append(n.start)

    if len(onsets) < 8:
        t0 = onsets[0]
        return (lambda t: max(0.0, t - t0)), est_bpm

    iois = np.diff(onsets)
    expected_8th = 60.0 / (max(est_bpm, 40.0) * 2.0)
    valid_iois = iois[(iois >= 0.65 * expected_8th) & (iois <= 1.45 * expected_8th)]
    pulse0 = float(np.median(valid_iois)) if len(valid_iois) >= 8 else expected_8th
    bpm0 = float(max(40, min(220, round(60.0 / (pulse0 * 2.0)))))

    t_cur = onsets[0]
    pulse = pulse0
    tick_times = [t_cur]
    oi = 1
    t_end = max(n.end for n in sorted_notes) + 1.0
    while t_cur < t_end:
        t_pred = t_cur + pulse
        while oi < len(onsets) - 1 and onsets[oi] < t_pred - 0.5 * pulse:
            oi += 1
        best_err: Optional[float] = None
        for j in (oi - 1, oi, oi + 1):
            if 0 <= j < len(onsets):
                err = onsets[j] - t_pred
                if abs(err) <= 0.30 * pulse and (best_err is None or abs(err) < abs(best_err)):
                    best_err = err
        if best_err is not None:
            t_cur = t_pred + 0.25 * best_err
            pulse = float(np.clip(pulse + 0.04 * best_err, 0.85 * pulse0, 1.15 * pulse0))
        else:
            t_cur = t_pred
        tick_times.append(t_cur)

    tick_arr = np.asarray(tick_times, dtype=float)
    target_beat_sec = 60.0 / bpm0
    tick_targets = np.arange(len(tick_arr), dtype=float) * 0.5 * target_beat_sec

    def _warp(t: float) -> float:
        return max(0.0, float(np.interp(t, tick_arr, tick_targets)))

    return _warp, bpm0


def _clean_drum_notes_for_engraving(
    notes: list[pretty_midi.Note],
    bpm: float,
    fill_gaps_beats: float = 1.0,
) -> list[pretty_midi.Note]:
    """Snap drum hits to a clean 1/16th beat grid with crisp beam durations (zero 32nd/64th rest spam)."""
    if not notes:
        return []
    beat_sec = 60.0 / max(bpm, 40.0)
    sorted_n = sorted(notes, key=lambda n: (n.start, n.pitch))
    slices: list[list[pretty_midi.Note]] = [[sorted_n[0]]]
    for n in sorted_n[1:]:
        if (n.start - slices[-1][0].start) <= 0.035:
            slices[-1].append(n)
        else:
            slices.append([n])

    snapped_b: list[float] = []
    for grp in slices:
        sb = grp[0].start / beat_sec
        s8 = round(sb * 2.0) / 2.0
        s16 = round(sb * 4.0) / 4.0
        q_sb = s8 if abs(sb - s8) <= 0.10 else s16
        if snapped_b and q_sb <= snapped_b[-1]:
            slices[len(snapped_b) - 1].extend(grp)
            snapped_b.append(-1.0)
        else:
            snapped_b.append(max(0.0, q_sb))

    valid_slices = [(sb, grp) for sb, grp in zip(snapped_b, slices) if sb >= 0.0]
    cleaned: list[pretty_midi.Note] = []
    for i, (sb, grp) in enumerate(valid_slices):
        next_sb = valid_slices[i + 1][0] if i + 1 < len(valid_slices) else None
        if next_sb is not None:
            gap = next_sb - sb
            dur_b = gap if gap <= fill_gaps_beats else (0.5 if gap >= 0.5 else 0.25)
        else:
            dur_b = 0.5

        start_s = sb * beat_sec
        end_s = max(start_s + 0.03, (sb + dur_b) * beat_sec)
        by_pitch: dict[int, int] = {}
        for n in grp:
            by_pitch[n.pitch] = max(by_pitch.get(n.pitch, 0), n.velocity)
        for pitch, vel in sorted(by_pitch.items()):
            cleaned.append(pretty_midi.Note(velocity=vel, pitch=pitch, start=start_s, end=end_s))
    return cleaned


def _write_prepared_midi(
    out_midi: Path,
    instrument_name: str,
    bpm: float,
    rh_notes: list[pretty_midi.Note],
    lh_notes: Optional[list[pretty_midi.Note]] = None,
    time_sig: str = "auto",
    clean_drums: bool = True,
) -> None:
    pm = pretty_midi.PrettyMIDI(initial_tempo=bpm)
    ts_tuple = _parse_time_sig(time_sig)
    if ts_tuple is not None:
        pm.time_signature_changes.append(pretty_midi.TimeSignature(ts_tuple[0], ts_tuple[1], 0.0))
    if instrument_name == "piano":
        rh_inst = pretty_midi.Instrument(program=48, name="Right Hand")
        lh_inst = pretty_midi.Instrument(program=48, name="Left Hand")
        rh_inst.notes = _clean_midi_notes_for_engraving(rh_notes, bpm)
        lh_inst.notes = _clean_midi_notes_for_engraving(lh_notes or [], bpm)
        if rh_inst.notes:
            pm.instruments.append(rh_inst)
        if lh_inst.notes:
            pm.instruments.append(lh_inst)
    else:
        program_map = {"vocals": 52, "guitar": 24, "violin": 40, "bass": 33, "winds": 65, "drums": 0}
        is_drum = instrument_name == "drums"
        inst = pretty_midi.Instrument(
            program=program_map.get(instrument_name, 0),
            is_drum=is_drum,
            name=instrument_name.capitalize(),
        )
        inst.notes = (
            (_clean_drum_notes_for_engraving(rh_notes, bpm) if clean_drums else sorted(rh_notes, key=lambda n: (n.start, n.pitch)))
            if is_drum
            else _clean_midi_notes_for_engraving(rh_notes, bpm)
        )
        pm.instruments.append(inst)
    pm.write(str(out_midi))


def midi_to_musicxml(
    midi_path: Path,
    musicxml_path: Path,
    instrument_name: str = "piano",
    title: str = "",
    composer: str = "",
    bpm: Optional[float] = None,
    audio_path: Optional[Path] = None,
    time_sig: str = "auto",
    split_pitch: str = "C4",
    hand_split: str = "ai",
    device: str = "auto",
    add_chords: bool = False,
    rhythm_mode: str = "pll",
    trim_silence: bool = True,
    tab_mode: str = "notation",
    log: Callable[[str], None] = print,
) -> tuple[Path, str]:
    """Convert MIDI to clean MusicXML via MuseScore (primary), M2ST (rubato), or music21 (fallback)."""
    pm = pretty_midi.PrettyMIDI(str(midi_path))
    all_notes: list[pretty_midi.Note] = []
    for inst in pm.instruments:
        all_notes.extend(inst.notes)

    if not all_notes:
        raise ValueError("Model nie wykrył żadnych nut w tym nagraniu.")

    # Classical / Rubato mode (MIDI2ScoreTransformer) for piano
    if instrument_name == "piano" and rhythm_mode == "rubato":
        from app.core.m2st_engraver import engrave_piano_m2st

        _, playback_bpm, m2st_info = engrave_piano_m2st(
            midi_path=midi_path,
            musicxml_out=musicxml_path,
            device=device,
            time_sig=time_sig,
            trim_silence=trim_silence,
            user_bpm=bpm,
            log=log,
        )
        _postprocess_musicxml(
            musicxml_path,
            title=title,
            composer=composer,
            is_piano=True,
            bpm=playback_bpm,
            add_chords=add_chords,
        )
        return musicxml_path, m2st_info

    detected_bpm = float(bpm) if bpm else estimate_bpm(audio_path, pm, notes=all_notes)
    min_start = min(n.start for n in all_notes)
    shift = min_start if (trim_silence and min_start > 0.05) else 0.0

    use_pll = rhythm_mode == "pll"
    if use_pll:
        pll_warp, pll_bpm = _build_pll_warp(all_notes, detected_bpm)
        if not bpm:
            detected_bpm = pll_bpm
        # If user disabled trim_silence, preserve the original leading silence offset
        lead_offset = 0.0 if trim_silence else min_start

        def _scalar_time(t: float) -> float:
            return pll_warp(t) + lead_offset

        def _transform_notes(note_list: list[pretty_midi.Note]) -> None:
            for n in note_list:
                ns = _scalar_time(n.start)
                ne = max(ns + 0.04, _scalar_time(n.end))
                n.start = ns
                n.end = ne
    else:
        def _scalar_time(t: float) -> float:
            return max(0.0, t - shift)

        def _transform_notes(note_list: list[pretty_midi.Note]) -> None:
            if shift > 0.0:
                for n in note_list:
                    n.start = max(0.0, n.start - shift)
                    n.end = max(n.start + 0.04, n.end - shift)

    split_info = ""
    rh_notes: list[pretty_midi.Note] = []
    lh_notes: list[pretty_midi.Note] = []

    if instrument_name == "piano":
        split_midi = parse_pitch(split_pitch)
        if hand_split == "ai":
            try:
                rh_notes, lh_notes, stats = split_hands_ai(midi_path, device=device)
                _transform_notes(rh_notes)
                _transform_notes(lh_notes)
                conf_pct = round(stats.get("mean_confidence", 0.0) * 100, 1)
                split_info = f"Model AI (pewność {conf_pct}%)"
            except Exception as exc:
                _transform_notes(all_notes)
                try:
                    rh_notes, lh_notes = split_hands_viterbi(all_notes, split_midi=split_midi)
                    split_info = f"Algorytm Viterbi (fallback po błędzie AI: {exc})"
                except Exception:
                    rh_notes, lh_notes = split_hands_threshold(all_notes, split_midi=split_midi)
                    split_info = f"Stały próg {split_pitch.upper()} (fallback po błędzie AI)"
        elif hand_split == "viterbi":
            _transform_notes(all_notes)
            try:
                rh_notes, lh_notes = split_hands_viterbi(all_notes, split_midi=split_midi)
                split_info = "Algorytm Viterbi"
            except Exception:
                rh_notes, lh_notes = split_hands_threshold(all_notes, split_midi=split_midi)
                split_info = f"Stały próg {split_pitch.upper()} (fallback po błędzie Viterbi)"
        else:
            _transform_notes(all_notes)
            rh_notes, lh_notes = split_hands_threshold(all_notes, split_midi=split_midi)
            split_info = f"Stały próg ({split_pitch.upper()})"
    else:
        _transform_notes(all_notes)
        if instrument_name == "vocals":
            all_notes = clean_monophonic(all_notes)
        rh_notes = all_notes

    if use_pll:
        split_info = f"{split_info} + PLL Zero-Drift" if split_info else "PLL Zero-Drift"

    mscore = find_musescore()
    if mscore:
        with tempfile.TemporaryDirectory(prefix="nuty_ms_") as tmp:
            tmp_dir = Path(tmp)
            prepared_mid = tmp_dir / "prepared.mid"
            _write_prepared_midi(
                prepared_mid,
                instrument_name=instrument_name,
                bpm=detected_bpm,
                rh_notes=rh_notes,
                lh_notes=lh_notes if instrument_name == "piano" else None,
                time_sig=time_sig,
                clean_drums=use_pll,
            )
            try:
                res = _run_mscore(mscore, ["-o", str(musicxml_path), str(prepared_mid)], tmp_dir, timeout=90)
                if res.returncode == 0 and musicxml_path.exists() and musicxml_path.stat().st_size > 0:
                    _postprocess_musicxml(
                        musicxml_path,
                        title=title,
                        composer=composer,
                        is_piano=(instrument_name == "piano"),
                        bpm=detected_bpm,
                        add_chords=(add_chords and instrument_name != "drums"),
                    )
                    if instrument_name in ("guitar", "bass") and tab_mode in ("tab", "both"):
                        from app.core.tab_builder import apply_tablature_to_musicxml
                        apply_tablature_to_musicxml(musicxml_path, instrument_name, tab_mode=tab_mode)
                        tab_lbl = "TAB" if tab_mode == "tab" else "Nuty + TAB"
                        split_info = f"{split_info} + {tab_lbl}" if split_info else tab_lbl
                    engine_note = f"{split_info} + MuseScore" if split_info else "MuseScore"
                    return musicxml_path, engine_note
            except Exception:
                pass

    # Fallback: music21 direct conversion from prepared MIDI
    with tempfile.TemporaryDirectory(prefix="nuty_m21_") as tmp:
        prepared_mid = Path(tmp) / "prepared.mid"
        _write_prepared_midi(
            prepared_mid,
            instrument_name=instrument_name,
            bpm=detected_bpm,
            rh_notes=rh_notes,
            lh_notes=lh_notes if instrument_name == "piano" else None,
            time_sig=time_sig,
        )
        score = music21.converter.parse(str(prepared_mid))
        md = music21.metadata.Metadata()
        md.movementName = title if title else ""
        md.composer = composer if composer else ""
        score.insert(0, md)
        score.write("musicxml", fp=str(musicxml_path))
        _postprocess_musicxml(
            musicxml_path,
            title=title,
            composer=composer,
            is_piano=(instrument_name == "piano"),
            bpm=detected_bpm,
            add_chords=(add_chords and instrument_name != "drums"),
        )
        if instrument_name in ("guitar", "bass") and tab_mode in ("tab", "both"):
            from app.core.tab_builder import apply_tablature_to_musicxml
            apply_tablature_to_musicxml(musicxml_path, instrument_name, tab_mode=tab_mode)
    return musicxml_path, f"{split_info} + music21 (brak MuseScore)"


def build_full_score_musicxml(
    tracks: list[tuple[str, Path]],
    musicxml_path: Path,
    combined_midi_path: Optional[Path] = None,
    title: str = "",
    composer: str = "",
    bpm: Optional[float] = None,
    audio_path: Optional[Path] = None,
    time_sig: str = "auto",
    rhythm_mode: str = "pll",
    trim_silence: bool = True,
    add_chords: bool = False,
) -> tuple[Path, str]:
    """Combine multiple transcribed instrument MIDIs into one synchronized multi-instrument score."""
    loaded_tracks: list[tuple[str, list[pretty_midi.Note]]] = []
    all_notes_global: list[pretty_midi.Note] = []
    first_pm: Optional[pretty_midi.PrettyMIDI] = None

    for inst_name, mid_p in tracks:
        if not mid_p.exists():
            continue
        pm_t = pretty_midi.PrettyMIDI(str(mid_p))
        if first_pm is None:
            first_pm = pm_t
        t_notes = [n for ins in pm_t.instruments for n in ins.notes]
        if not t_notes:
            continue
        loaded_tracks.append((inst_name, t_notes))
        all_notes_global.extend(t_notes)

    if not loaded_tracks or first_pm is None:
        raise ValueError("Nie wykryto żadnych nut na żadnym z instrumentów.")

    detected_bpm = float(bpm) if bpm else estimate_bpm(audio_path, first_pm, notes=all_notes_global)
    min_start = min(n.start for n in all_notes_global)
    shift = min_start if (trim_silence and min_start > 0.05) else 0.0
    use_pll = rhythm_mode == "pll"

    if use_pll:
        pll_warp, pll_bpm = _build_pll_warp(all_notes_global, detected_bpm)
        if not bpm:
            detected_bpm = pll_bpm
        lead_offset = 0.0 if trim_silence else min_start

        def _scalar_full(t: float) -> float:
            return pll_warp(t) + lead_offset

        def _transform(note_list: list[pretty_midi.Note]) -> list[pretty_midi.Note]:
            out = []
            for n in note_list:
                ns = _scalar_full(n.start)
                ne = max(ns + 0.04, _scalar_full(n.end))
                out.append(pretty_midi.Note(n.velocity, n.pitch, ns, ne))
            return out
    else:
        def _scalar_full(t: float) -> float:
            return max(0.0, t - shift)

        def _transform(note_list: list[pretty_midi.Note]) -> list[pretty_midi.Note]:
            out = []
            for n in note_list:
                ns = _scalar_full(n.start)
                ne = max(ns + 0.04, _scalar_full(n.end))
                out.append(pretty_midi.Note(n.velocity, n.pitch, ns, ne))
            return out

    program_map = {
        "piano": (0, "Piano", False),
        "vocals": (52, "Vocals", False),
        "guitar": (24, "Guitar", False),
        "bass": (33, "Bass", False),
        "winds": (65, "Saxophone", False),
        "violin": (40, "Violin", False),
        "drums": (0, "Drums", True),
    }

    pm_combined = pretty_midi.PrettyMIDI(initial_tempo=detected_bpm)
    ts_tuple = _parse_time_sig(time_sig)
    if ts_tuple is not None:
        pm_combined.time_signature_changes.append(pretty_midi.TimeSignature(ts_tuple[0], ts_tuple[1], 0.0))

    pm_raw_combined = pretty_midi.PrettyMIDI(initial_tempo=detected_bpm)
    for inst_name, raw_t_notes in loaded_tracks:
        prog, label, is_drum = program_map.get(inst_name, (0, inst_name.capitalize(), False))
        raw_ins = pretty_midi.Instrument(program=prog, is_drum=is_drum, name=label)
        raw_ins.notes = sorted(raw_t_notes, key=lambda n: (n.start, n.pitch))
        pm_raw_combined.instruments.append(raw_ins)

        warped_notes = _transform(raw_t_notes)
        if inst_name == "vocals":
            warped_notes = clean_monophonic(warped_notes)
        clean_ins = pretty_midi.Instrument(program=prog, is_drum=is_drum, name=label)
        if is_drum:
            clean_ins.notes = _clean_drum_notes_for_engraving(warped_notes, detected_bpm) if use_pll else sorted(warped_notes, key=lambda n: (n.start, n.pitch))
        else:
            clean_ins.notes = _clean_midi_notes_for_engraving(warped_notes, detected_bpm)
        if clean_ins.notes:
            pm_combined.instruments.append(clean_ins)

    if combined_midi_path is not None:
        pm_raw_combined.write(str(combined_midi_path))

    inst_names_str = ", ".join(name for name, _ in loaded_tracks)
    mscore = find_musescore()
    if mscore:
        with tempfile.TemporaryDirectory(prefix="nuty_full_") as tmp:
            tmp_dir = Path(tmp)
            prep_mid = tmp_dir / "full_score.mid"
            pm_combined.write(str(prep_mid))
            res = _run_mscore(mscore, ["-o", str(musicxml_path), str(prep_mid)], tmp_dir, timeout=120)
            if res.returncode == 0 and musicxml_path.exists() and musicxml_path.stat().st_size > 0:
                _postprocess_musicxml(
                    musicxml_path,
                    title=title,
                    composer=composer,
                    is_piano=False,
                    bpm=detected_bpm,
                    add_chords=add_chords,
                )
                return musicxml_path, f"Pełna partytura ({inst_names_str}) + MuseScore"

    with tempfile.TemporaryDirectory(prefix="nuty_full_m21_") as tmp:
        prep_mid = Path(tmp) / "full_score.mid"
        pm_combined.write(str(prep_mid))
        score = music21.converter.parse(str(prep_mid))
        score.write("musicxml", fp=str(musicxml_path))
        _postprocess_musicxml(
            musicxml_path,
            title=title,
            composer=composer,
            is_piano=False,
            bpm=detected_bpm,
            add_chords=add_chords,
        )
    return musicxml_path, f"Pełna partytura ({inst_names_str}) + music21"


def render_pdf(musicxml_path: Path, pdf_path: Path, renderer: str = "auto") -> tuple[bool, str]:
    """Render MusicXML to PDF using MuseScore (primary) or LilyPond (fallback)."""
    mscore = find_musescore()
    lilypond = shutil.which("lilypond")
    musicxml2ly = shutil.which("musicxml2ly")

    order = ["musescore", "lilypond"] if renderer == "auto" else [renderer]
    errors: list[str] = []

    for backend in order:
        if backend == "musescore" and mscore:
            with tempfile.TemporaryDirectory(prefix="nuty_mspdf_") as tmp:
                try:
                    res = _run_mscore(mscore, ["-o", str(pdf_path), str(musicxml_path)], Path(tmp), timeout=90)
                    if res.returncode == 0 and pdf_path.exists() and pdf_path.stat().st_size > 0:
                        return True, f"MuseScore ({Path(mscore).name})"
                    errors.append(f"MuseScore błąd: {res.stderr.strip()}")
                except subprocess.TimeoutExpired:
                    errors.append("MuseScore przekroczył limit czasu (90s).")

        elif backend == "lilypond" and lilypond and musicxml2ly:
            with tempfile.TemporaryDirectory(prefix="nuty_ly_") as tmp:
                ly_file = Path(tmp) / "score.ly"
                out_prefix = Path(tmp) / "score"
                try:
                    res1 = subprocess.run([musicxml2ly, "-o", str(ly_file), str(musicxml_path)], capture_output=True, text=True, timeout=45)
                    if res1.returncode != 0 or not ly_file.exists():
                        errors.append(f"musicxml2ly błąd: {res1.stderr.strip()}")
                        continue
                    res2 = subprocess.run([lilypond, "--pdf", "-o", str(out_prefix), str(ly_file)], capture_output=True, text=True, timeout=90)
                    generated_pdf = Path(f"{out_prefix}.pdf")
                    if res2.returncode == 0 and generated_pdf.exists():
                        shutil.copy2(generated_pdf, pdf_path)
                        return True, "LilyPond"
                    errors.append(f"LilyPond błąd: {res2.stderr.strip()}")
                except subprocess.TimeoutExpired:
                    errors.append("LilyPond przekroczył limit czasu.")

    if not mscore and not (lilypond and musicxml2ly):
        return False, "Nie znaleziono MuseScore (zainstaluj darmowy MuseScore z musescore.org, aby generować PDF)."
    return False, "; ".join(errors)
