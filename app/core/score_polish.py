"""MusicXML score polishing: meter-aware rest consolidation, smart key/modulation detection (>3 bars), enharmonic spelling, and Hide Empty Staves style."""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Optional


# ---------------------------------------------------------------------------
# 1. MuseScore style for Hide Empty Staves (multi-instrument full scores)
# ---------------------------------------------------------------------------

_HIDE_EMPTY_STAVES_MSS = """<?xml version="1.0" encoding="UTF-8"?>
<museScore version="3.01">
  <Style>
    <hideEmptyStaves>1</hideEmptyStaves>
    <dontHideEmptyStavesInFirstSystem>1</dontHideEmptyStavesInFirstSystem>
  </Style>
</museScore>
"""


def write_hide_empty_staves_style(directory: Path) -> Path:
    """Create a MuseScore .mss style file enabling Hide Empty Staves (keeping system 1)."""
    directory.mkdir(parents=True, exist_ok=True)
    mss_path = directory / "hide_empty_staves.mss"
    mss_path.write_text(_HIDE_EMPTY_STAVES_MSS, encoding="utf-8")
    return mss_path


def strip_hardcoded_print_breaks(musicxml_path: Path) -> int:
    """Remove fixed <print new-page/new-system> elements so MuseScore can reflow systems freely."""
    if not musicxml_path.exists():
        return 0
    tree = ET.parse(musicxml_path)
    root = tree.getroot()
    removed = 0
    for m in root.findall(".//measure"):
        for pr in list(m.findall("print")):
            if pr.get("new-page") or pr.get("new-system") or len(list(pr)) == 0:
                m.remove(pr)
                removed += 1
    if removed > 0:
        tree.write(musicxml_path, encoding="utf-8", xml_declaration=True)
    return removed


def patch_mscx_hide_empty_staves(mscx_path: Path) -> bool:
    """Inject Hide Empty Staves flags into a MuseScore .mscx <Style> block (MuseScore 3 & 4)."""
    if not mscx_path.exists():
        return False
    txt = mscx_path.read_text(encoding="utf-8")
    if "<hideEmptyStaves>" in txt:
        return True
    tags = (
        "      <hideEmptyStaves>1</hideEmptyStaves>\n"
        "      <dontHideStavesInFirstSystem>1</dontHideStavesInFirstSystem>\n"
    )
    if "</Style>" in txt:
        txt = txt.replace("</Style>", tags + "      </Style>", 1)
    elif "<Score>" in txt:
        txt = txt.replace("<Score>", f"<Score>\n    <Style>\n{tags}    </Style>", 1)
    else:
        return False
    mscx_path.write_text(txt, encoding="utf-8")
    return True


def patch_mscx_multi_measure_rests(mscx_path: Path) -> bool:
    """Enable multi-measure rests (e.g. |--- 16 ---|) in a MuseScore .mscx for individual parts."""
    if not mscx_path.exists():
        return False
    txt = mscx_path.read_text(encoding="utf-8")
    if "<createMultiMeasureRests>" in txt:
        return True
    tag = "      <createMultiMeasureRests>1</createMultiMeasureRests>\n"
    if "</Style>" in txt:
        txt = txt.replace("</Style>", tag + "      </Style>", 1)
    elif "<Score>" in txt:
        txt = txt.replace("<Score>", f"<Score>\n    <Style>\n{tag}    </Style>", 1)
    else:
        return False
    mscx_path.write_text(txt, encoding="utf-8")
    return True


def count_musicxml_parts(musicxml_path: Path) -> int:
    """Return number of <part> elements in a MusicXML file."""
    try:
        root = ET.parse(musicxml_path).getroot()
        return len(root.findall("part"))
    except Exception:
        return 1


def is_multi_instrument_score(musicxml_path: Path) -> bool:
    """Return True for multi-instrument full scores (>=2 non-TAB parts) where Hide Empty Staves helps."""
    try:
        root = ET.parse(musicxml_path).getroot()
        non_tab = 0
        for p in root.findall("part"):
            clefs = {(c.findtext("sign") or "").strip().upper() for c in p.findall(".//clef")}
            if clefs == {"TAB"}:
                continue
            non_tab += 1
        return non_tab >= 2
    except Exception:
        return False


# ---------------------------------------------------------------------------
# 2. MIDI ghost-note cleanup & gentle micro-gap filling (pre-engraving)
# ---------------------------------------------------------------------------

def clean_midi_for_engraving(
    pm,
    fill_gap_beats: float = 0.16,
    min_ghost_dur_sec: float = 0.032,
    min_ghost_vel: int = 28,
) -> None:
    """In-place gentle cleanup on a PrettyMIDI object before MuseScore engraving.

    - Removes tiny ultra-quiet ghost notes (melodic tracks only).
    - Closes tiny micro-gaps (<= fill_gap_beats) between consecutive notes in
      monophonic passages so MuseScore does not emit cluttered 16th/32nd rests.
    """
    tempos = pm.get_tempo_changes()[1]
    bpm = float(tempos[0]) if len(tempos) > 0 and tempos[0] > 20 else 120.0
    sec_per_beat = 60.0 / bpm
    max_gap_sec = min(0.14, fill_gap_beats * sec_per_beat)

    for inst in pm.instruments:
        if inst.is_drum or not inst.notes:
            continue
        # 1. Drop ultra-short quiet ghost notes
        cleaned = [
            n for n in inst.notes
            if not ((n.end - n.start) < min_ghost_dur_sec and n.velocity < min_ghost_vel)
        ]
        if cleaned:
            inst.notes = cleaned
        inst.notes.sort(key=lambda n: (n.start, n.pitch))

        # 2. Gently extend notes over tiny gaps to the next onset (when non-overlapping)
        n_count = len(inst.notes)
        for i in range(n_count - 1):
            cur = inst.notes[i]
            # Find the earliest subsequent onset strictly after cur.end
            next_start = None
            for j in range(i + 1, min(n_count, i + 8)):
                cand = inst.notes[j]
                if cand.start >= cur.end - 1e-4:
                    next_start = cand.start
                    break
            if next_start is not None:
                gap = next_start - cur.end
                if 0.002 < gap <= max_gap_sec:
                    # Only bridge if no other note is already sounding across this exact gap
                    cur.end = next_start


# ---------------------------------------------------------------------------
# 3. Meter-aware rest consolidation in MusicXML
# ---------------------------------------------------------------------------

# Supported standard rest values expressed in quarter-note multiples -> (type, dots)
_REST_QUARTER_SPECS: list[tuple[float, str, int]] = [
    (4.0, "whole", 0),
    (3.0, "half", 1),
    (2.0, "half", 0),
    (1.5, "quarter", 1),
    (1.0, "quarter", 0),
    (0.75, "eighth", 1),
    (0.5, "eighth", 0),
    (0.375, "16th", 1),
    (0.25, "16th", 0),
    (0.1875, "32nd", 1),
    (0.125, "32nd", 0),
    (0.0625, "64th", 0),
]


def _duration_to_rest_spec(dur_ticks: int, divisions: int) -> Optional[tuple[str, int]]:
    """Map an integer tick duration to (MusicXML type, dot_count), or None if non-standard."""
    if dur_ticks <= 0 or divisions <= 0:
        return None
    q = dur_ticks / float(divisions)
    for target_q, rtype, dots in _REST_QUARTER_SPECS:
        if abs(q - target_q) < 1e-4:
            return rtype, dots
    return None


def _is_valid_merged_rest(
    start_ticks: int,
    dur_ticks: int,
    divisions: int,
    beats: int,
    beat_type: int,
    measure_ticks: int,
) -> bool:
    """Return True if merging rests into [start_ticks, start_ticks + dur_ticks] obeys notation rules."""
    end_ticks = start_ticks + dur_ticks
    if dur_ticks <= 0 or end_ticks > measure_ticks + 1:
        return False

    # Full measure rest is always valid
    if start_ticks == 0 and dur_ticks == measure_ticks:
        return True

    spec = _duration_to_rest_spec(dur_ticks, divisions)
    if spec is None:
        return False
    rtype, dots = spec

    q_start = start_ticks / float(divisions)
    q_end = end_ticks / float(divisions)
    q_dur = dur_ticks / float(divisions)

    # Compound meters (6/8, 9/8, 12/8): compound beat = 1.5 quarter notes (dotted quarter)
    if beat_type == 8 and beats % 3 == 0:
        half_bar = (beats / 2.0) * 0.5  # in quarters (e.g. 1.5 for 6/8, 3.0 for 12/8)
        # Never cross middle of 6/8 or 12/8 bar unless covering whole bar or full 2-beat group
        if beats in (6, 12) and q_start < half_bar - 1e-4 and q_end > half_bar + 1e-4:
            return False
        # Dotted quarter rest (1.5q) is valid on compound beat boundaries (0, 1.5, 3.0, 4.5)
        if abs(q_dur - 1.5) < 1e-4:
            return abs((q_start % 1.5)) < 1e-3 or abs((q_start % 1.5) - 1.5) < 1e-3
        # Quarter rest (1.0q) inside a 1.5q compound beat: start at compound beat start (0, 1.5, ...)
        if abs(q_dur - 1.0) < 1e-4:
            rem = q_start % 1.5
            return rem < 1e-3 or abs(rem - 1.5) < 1e-3
        # Smaller rests: don't cross compound beat boundary
        if int((q_start + 1e-4) // 1.5) != int((q_end - 1e-4) // 1.5):
            return False
        return True

    # Simple 4/4 (common time)
    if beats == 4 and beat_type == 4:
        # Never cross the invisible barline at beat 3 (q = 2.0)
        if q_start < 2.0 - 1e-4 and q_end > 2.0 + 1e-4:
            return False
        # Half rest: only on beat 1 (0..2) or beat 3 (2..4)
        if abs(q_dur - 2.0) < 1e-4:
            return abs(q_start) < 1e-3 or abs(q_start - 2.0) < 1e-3
        # Dotted quarter rest (1.5q): valid starting on beat 1 (0.0) or beat 3 (2.0),
        # or ending cleanly on beat 3 (0.5..2.0) / beat 5 (2.5..4.0)
        if abs(q_dur - 1.5) < 1e-4:
            return any(abs(q_start - ok) < 1e-3 for ok in (0.0, 0.5, 2.0, 2.5))
        # Quarter rest (1.0q): must start on an integer beat (0, 1, 2, 3)
        if abs(q_dur - 1.0) < 1e-4:
            return abs(q_start - round(q_start)) < 1e-3
        # Dotted eighth (0.75q): must stay inside one quarter beat
        if abs(q_dur - 0.75) < 1e-4:
            return int((q_start + 1e-4) // 1.0) == int((q_end - 1e-4) // 1.0)
        # Eighth rest (0.5q): must start on a half-beat boundary (0, 0.5, 1.0, ...)
        if abs(q_dur - 0.5) < 1e-4:
            return abs((q_start * 2.0) - round(q_start * 2.0)) < 1e-3
        # Sub-eighth rests: stay inside the same eighth or quarter beat
        return int((q_start + 1e-4) // 0.5) == int((q_end - 1e-4) // 0.5)

    # Simple 3/4
    if beats == 3 and beat_type == 4:
        # Half rest: valid on beat 1 (0..2) or beat 2 (1..3)
        if abs(q_dur - 2.0) < 1e-4:
            return abs(q_start) < 1e-3 or abs(q_start - 1.0) < 1e-3
        # Dotted quarter rest (1.5q): valid on beat 1 (0..1.5), beat 2 (1..2.5), or mid-bar (1.5..3.0)
        if abs(q_dur - 1.5) < 1e-4:
            return any(abs(q_start - ok) < 1e-3 for ok in (0.0, 0.5, 1.0, 1.5))
        # Quarter rest: must start on an integer beat (0, 1, 2)
        if abs(q_dur - 1.0) < 1e-4:
            return abs(q_start - round(q_start)) < 1e-3
        # Dotted eighth rest (0.75q): cleanly inside one quarter beat (e.g. 0..0.75 or 0.25..1.0)
        if abs(q_dur - 0.75) < 1e-4:
            return int((q_start + 1e-4) // 1.0) == int((q_end - 1e-4) // 1.0)
        # Eighth rest: half-beat boundary
        if abs(q_dur - 0.5) < 1e-4:
            return abs((q_start * 2.0) - round(q_start * 2.0)) < 1e-3
        return int((q_start + 1e-4) // 0.5) == int((q_end - 1e-4) // 0.5)

    # Simple 2/4 or other simple meters
    if beat_type == 4:
        if abs(q_dur - 1.0) < 1e-4:
            return abs(q_start - round(q_start)) < 1e-3
        if abs(q_dur - 1.5) < 1e-4:
            return abs(q_start) < 1e-3 or abs(q_start - round(q_start)) < 1e-3
        if abs(q_dur - 0.75) < 1e-4:
            return int((q_start + 1e-4) // 1.0) == int((q_end - 1e-4) // 1.0)
        if abs(q_dur - 0.5) < 1e-4:
            return abs((q_start * 2.0) - round(q_start * 2.0)) < 1e-3
        return int((q_start + 1e-4) // 0.5) == int((q_end - 1e-4) // 0.5)

    # Generic fallback: stay on beat boundaries for larger rests
    if q_dur >= 1.0:
        return abs(q_start - round(q_start)) < 1e-3
    if abs(q_dur - 0.75) < 1e-4:
        return int((q_start + 1e-4) // 1.0) == int((q_end - 1e-4) // 1.0)
    return int((q_start + 1e-4) // 0.5) == int((q_end - 1e-4) // 0.5)


def _rewrite_rest_element(
    el: ET.Element,
    dur_ticks: int,
    divisions: int,
    is_full_measure: bool = False,
) -> None:
    """Update a <note><rest/>...</note> element with its consolidated duration/type/dots."""
    voice = el.findtext("voice")
    staff = el.findtext("staff")
    # Preserve <rest> display-step / display-octave only if not full measure
    old_rest = el.find("rest")
    el.clear()

    if is_full_measure:
        ET.SubElement(el, "rest", {"measure": "yes"})
        ET.SubElement(el, "duration").text = str(dur_ticks)
        if voice:
            ET.SubElement(el, "voice").text = voice
        if staff:
            ET.SubElement(el, "staff").text = staff
        return

    new_rest = ET.SubElement(el, "rest")
    if old_rest is not None:
        for child_tag in ("display-step", "display-octave"):
            val = old_rest.findtext(child_tag)
            if val is not None:
                ET.SubElement(new_rest, child_tag).text = val

    ET.SubElement(el, "duration").text = str(dur_ticks)
    if voice:
        ET.SubElement(el, "voice").text = voice

    spec = _duration_to_rest_spec(dur_ticks, divisions)
    if spec is not None:
        rtype, dots = spec
        ET.SubElement(el, "type").text = rtype
        for _ in range(dots):
            ET.SubElement(el, "dot")
    if staff:
        ET.SubElement(el, "staff").text = staff


def _optimal_rest_partition(
    run_start: int,
    run_end: int,
    divisions: int,
    beats: int,
    beat_type: int,
    measure_ticks: int,
    existing_boundaries: list[int],
) -> Optional[list[tuple[int, int, bool]]]:
    """Use exact Dynamic Programming to partition [run_start, run_end] into the minimum number of valid rests."""
    total_dur = run_end - run_start
    if total_dur <= 0:
        return None
    if run_start == 0 and total_dur == measure_ticks:
        return [(0, measure_ticks, True)]

    pts: set[int] = set(existing_boundaries)
    pts.add(run_start)
    pts.add(run_end)
    for denom in (1, 2, 4):
        if divisions % denom == 0:
            step = divisions // denom
            t = ((run_start + step - 1) // step) * step
            while t < run_end:
                pts.add(t)
                t += step

    sorted_pts = sorted(p for p in pts if run_start <= p <= run_end)
    m = len(sorted_pts)
    if m < 2:
        return None

    INF = (10**9, 1e9, -1)
    dp: list[tuple[int, float, int]] = [INF] * m
    dp[0] = (0, 0.0, -1)

    for i in range(m):
        if dp[i][0] >= 10**9:
            continue
        t_i = sorted_pts[i]
        for j in range(i + 1, m):
            t_j = sorted_pts[j]
            dur = t_j - t_i
            is_full = (t_i == 0 and dur == measure_ticks)
            if not (is_full or _is_valid_merged_rest(t_i, dur, divisions, beats, beat_type, measure_ticks)):
                continue
            spec = _duration_to_rest_spec(dur, divisions)
            dots_pen = (0.05 * spec[1]) if spec else 0.0
            beat_align_bonus = 0.0 if (t_i % max(1, divisions) == 0) else 0.02
            cand = (dp[i][0] + 1, dp[i][1] + dots_pen + beat_align_bonus, i)
            if cand[:2] < dp[j][:2]:
                dp[j] = cand

    if dp[-1][0] >= 10**9:
        return None

    segs: list[tuple[int, int, bool]] = []
    cur = m - 1
    while cur > 0:
        prev = dp[cur][2]
        t_s = sorted_pts[prev]
        t_e = sorted_pts[cur]
        dur = t_e - t_s
        segs.append((t_s, dur, (t_s == 0 and dur == measure_ticks)))
        cur = prev
    segs.reverse()
    return segs


def consolidate_rests_in_musicxml(musicxml_path: Path) -> int:
    """Optimally merge consecutive compatible rests in every measure/voice via exact DP respecting meter boundaries.

    Fixes eighth+16th -> dotted-eighth, 2x eighth -> quarter, quarter+eighth -> dotted-quarter,
    and avoids greedy left-to-right traps across 3+ consecutive rests.
    Returns the number of rest elements removed by consolidation.
    """
    if not musicxml_path.exists():
        return 0
    tree = ET.parse(musicxml_path)
    root = tree.getroot()
    merged_count = 0

    for part in root.findall("part"):
        divisions = 1
        beats = 4
        beat_type = 4

        for measure in part.findall("measure"):
            div_txt = measure.findtext("attributes/divisions")
            if div_txt and div_txt.strip().isdigit():
                divisions = max(1, int(div_txt.strip()))
            b_txt = measure.findtext("attributes/time/beats")
            bt_txt = measure.findtext("attributes/time/beat-type")
            if b_txt and b_txt.strip().isdigit() and bt_txt and bt_txt.strip().isdigit():
                beats = int(b_txt.strip())
                beat_type = int(bt_txt.strip())

            measure_ticks = int(round(divisions * beats * (4.0 / max(beat_type, 1))))

            children = list(measure)
            pos = 0
            runs: list[list[tuple[int, int, ET.Element]]] = []
            cur_run: list[tuple[int, int, ET.Element]] = []
            cur_vs: Optional[tuple[str, str]] = None

            def _flush_run() -> None:
                nonlocal cur_run, cur_vs
                if len(cur_run) >= 2:
                    runs.append(cur_run)
                cur_run = []
                cur_vs = None

            for ch in children:
                if ch.tag == "backup":
                    _flush_run()
                    d = ch.findtext("duration")
                    if d and d.strip().isdigit():
                        pos = max(0, pos - int(d.strip()))
                elif ch.tag == "forward":
                    _flush_run()
                    d = ch.findtext("duration")
                    if d and d.strip().isdigit():
                        pos += int(d.strip())
                elif ch.tag == "note":
                    is_chord = ch.find("chord") is not None
                    is_grace = ch.find("grace") is not None
                    dur_txt = ch.findtext("duration")
                    dur = int(dur_txt.strip()) if (dur_txt and dur_txt.strip().isdigit()) else 0
                    is_rest = ch.find("rest") is not None
                    is_tuplet = ch.find("time-modification") is not None
                    voice = (ch.findtext("voice") or "1").strip()
                    staff = (ch.findtext("staff") or "1").strip()

                    if is_rest and not is_chord and not is_grace and not is_tuplet and dur > 0:
                        vs = (voice, staff)
                        if cur_run and cur_vs == vs and (cur_run[-1][0] + cur_run[-1][1] == pos):
                            cur_run.append((pos, dur, ch))
                        else:
                            _flush_run()
                            cur_run = [(pos, dur, ch)]
                            cur_vs = vs
                    else:
                        _flush_run()

                    if not is_chord and not is_grace:
                        pos += dur
                elif ch.tag in ("direction", "harmony"):
                    _flush_run()

            _flush_run()

            for run in runs:
                run_start = run[0][0]
                run_end = run[-1][0] + run[-1][1]
                boundaries = [r[0] for r in run] + [run_end]
                opt = _optimal_rest_partition(
                    run_start, run_end, divisions, beats, beat_type, measure_ticks, boundaries
                )
                if opt is None or len(opt) >= len(run):
                    continue
                for seg_idx, (_, seg_dur, is_full) in enumerate(opt):
                    _rewrite_rest_element(run[seg_idx][2], seg_dur, divisions, is_full_measure=is_full)
                for rem_idx in range(len(opt), len(run)):
                    measure.remove(run[rem_idx][2])
                    merged_count += 1

    if merged_count > 0:
        tree.write(musicxml_path, encoding="utf-8", xml_declaration=True)
    return merged_count


# ---------------------------------------------------------------------------
# 4. Smart Key Signature & Modulation Detection (> 3 bars) + Enharmonic Spelling
# ---------------------------------------------------------------------------

# Krumhansl-Schmuckler key profiles (C major, C minor)
_MAJOR_PROFILE = [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88]
_MINOR_PROFILE = [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17]

# 24 candidate keys: (tonic_pc, mode, fifths, label)
# Prefer clean enharmonic equivalents (e.g., Db=-5, F#=6, Eb=-3, Bb=-2, Ab=-4)
_KEYS_24: list[tuple[int, str, int, str]] = [
    (0, "major", 0, "C major"),
    (7, "major", 1, "G major"),
    (2, "major", 2, "D major"),
    (9, "major", 3, "A major"),
    (4, "major", 4, "E major"),
    (11, "major", 5, "B major"),
    (6, "major", 6, "F# major"),
    (1, "major", -5, "Db major"),
    (8, "major", -4, "Ab major"),
    (3, "major", -3, "Eb major"),
    (10, "major", -2, "Bb major"),
    (5, "major", -1, "F major"),
    (9, "minor", 0, "A minor"),
    (4, "minor", 1, "E minor"),
    (11, "minor", 2, "B minor"),
    (6, "minor", 3, "F# minor"),
    (1, "minor", 4, "C# minor"),
    (8, "minor", 5, "G# minor"),
    (3, "minor", -6, "Eb minor"),
    (10, "minor", -5, "Bb minor"),
    (5, "minor", -4, "F minor"),
    (0, "minor", -3, "C minor"),
    (7, "minor", -2, "G minor"),
    (2, "minor", -1, "D minor"),
]

_STEP_TO_PC = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
_SHARP_ORDER = ["F", "C", "G", "D", "A", "E", "B"]
_FLAT_ORDER = ["B", "E", "A", "D", "G", "C", "F"]

# Pitch-class -> (step, alter) for sharp-leaning and flat-leaning key signatures
_PC_SPELL_SHARP: dict[int, tuple[str, int]] = {
    0: ("C", 0), 1: ("C", 1), 2: ("D", 0), 3: ("D", 1), 4: ("E", 0), 5: ("F", 0),
    6: ("F", 1), 7: ("G", 0), 8: ("G", 1), 9: ("A", 0), 10: ("A", 1), 11: ("B", 0),
}
_PC_SPELL_FLAT: dict[int, tuple[str, int]] = {
    0: ("C", 0), 1: ("D", -1), 2: ("D", 0), 3: ("E", -1), 4: ("E", 0), 5: ("F", 0),
    6: ("G", -1), 7: ("G", 0), 8: ("A", -1), 9: ("A", 0), 10: ("B", -1), 11: ("B", 0),
}


def _key_signature_alters(fifths: int) -> dict[str, int]:
    """Return {step: alter} implied by a key signature with `fifths` (-7..+7)."""
    alters = {s: 0 for s in "CDEFGAB"}
    if fifths > 0:
        for s in _SHARP_ORDER[:fifths]:
            alters[s] = 1
    elif fifths < 0:
        for s in _FLAT_ORDER[:(-fifths)]:
            alters[s] = -1
    return alters


def _spell_pc_for_key(pc: int, fifths: int, mode: str) -> tuple[str, int]:
    """Spell pitch class (0..11) cleanly in the context of (fifths, mode)."""
    # First check if pc matches any diatonic degree of the key signature directly
    sig = _key_signature_alters(fifths)
    for step, alt in sig.items():
        if (_STEP_TO_PC[step] + alt) % 12 == pc:
            return step, alt

    # Special musical case: raised 7th (leading tone) in harmonic minor
    # e.g., G minor (fifths=-2): F# (pc=6) instead of Gb; D minor (fifths=-1): C# (pc=1) instead of Db;
    # C minor (fifths=-3): B natural (already handled below); A minor (fifths=0): G# (pc=8)
    if mode == "minor":
        # Find tonic pc for this minor key
        for t_pc, m, f, _ in _KEYS_24:
            if m == "minor" and f == fifths:
                leading_pc = (t_pc - 1) % 12
                if pc == leading_pc:
                    # Spell leading tone as 7th scale degree raised by 1 semitone
                    tonic_step, _ = _spell_pc_for_key(t_pc, fifths, "major")
                    steps = "CDEFGAB"
                    lead_step = steps[(steps.index(tonic_step) - 1) % 7]
                    lead_alt = (leading_pc - _STEP_TO_PC[lead_step]) % 12
                    if lead_alt > 6:
                        lead_alt -= 12
                    if abs(lead_alt) <= 1:
                        return lead_step, lead_alt
                break

    if fifths < 0:
        return _PC_SPELL_FLAT[pc]
    if fifths > 0:
        return _PC_SPELL_SHARP[pc]
    # C major / A minor: prefer Bb for pc=10, F#/C#/G#/Eb idiomatically
    if pc == 10:
        return ("B", -1)
    if pc == 3:
        return ("E", -1)
    return _PC_SPELL_SHARP[pc]


def _normalize_profile(prof: list[float]) -> list[float]:
    mean = sum(prof) / len(prof)
    centered = [x - mean for x in prof]
    norm = math.sqrt(sum(x * x for x in centered)) or 1.0
    return [x / norm for x in centered]


_KEY_VECTORS: list[list[float]] = []
for _t_pc, _mode, _f, _lbl in _KEYS_24:
    base = _MAJOR_PROFILE if _mode == "major" else _MINOR_PROFILE
    rotated = [base[(i - _t_pc) % 12] for i in range(12)]
    _KEY_VECTORS.append(_normalize_profile(rotated))


def _correlate_pc_hist(hist: list[float]) -> list[float]:
    total = sum(hist)
    if total <= 1e-6:
        return [0.0] * len(_KEYS_24)
    norm_h = _normalize_profile(hist)
    return [sum(norm_h[i] * kv[i] for i in range(12)) for kv in _KEY_VECTORS]


def _detect_measure_keys(
    measure_hists: list[list[float]],
    min_modulation_measures: int = 4,
) -> list[int]:
    """Detect per-measure key index (into _KEYS_24) using global key + DP modulation segmentation.

    Enforces that any key change must:
      1. Persist for at least `min_modulation_measures` measures (> 3 bars by default),
      2. Actually change the visual key signature (`fifths`),
      3. Provide a clear correlation improvement over staying in the previous key.
    """
    n = len(measure_hists)
    if n == 0:
        return []

    # Global key from total weighted pitch-class histogram
    global_hist = [sum(measure_hists[m][pc] for m in range(n)) for pc in range(12)]
    global_scores = _correlate_pc_hist(global_hist)
    global_key = max(range(len(_KEYS_24)), key=lambda k: global_scores[k])

    if n < min_modulation_measures * 2:
        return [global_key] * n

    # Per-measure smoothed score (window m-2..m+2) weighted by whether the bar has notes
    n_keys = len(_KEYS_24)
    scores: list[list[float]] = []
    for m in range(n):
        lo = max(0, m - 2)
        hi = min(n, m + 3)
        win_hist = [sum(measure_hists[j][pc] for j in range(lo, hi)) for pc in range(12)]
        bar_energy = sum(measure_hists[m])
        if bar_energy <= 1e-6:
            scores.append([0.0] * n_keys)
        else:
            sc = _correlate_pc_hist(win_hist)
            # Small global-key anchor so fleeting passing chords stay in the home key
            sc[global_key] += 0.06
            scores.append(sc)

    # Viterbi DP with strong modulation penalty so only genuine sustained key changes win
    change_penalty = 2.4
    dp = [[-1e9] * n_keys for _ in range(n)]
    back = [[0] * n_keys for _ in range(n)]

    # Anchor measure 1 strongly toward the global home key unless a sustained opening key clearly dominates
    for k in range(n_keys):
        dp[0][k] = scores[0][k] + (1.4 if k == global_key else 0.0)

    for m in range(1, n):
        for k in range(n_keys):
            best_val = -1e9
            best_prev = k
            for pk in range(n_keys):
                if pk == k:
                    pen = 0.0
                elif _KEYS_24[pk][2] == _KEYS_24[k][2]:
                    # Same fifths (relative major/minor): tiny penalty, no visual key change
                    pen = 0.05
                else:
                    pen = change_penalty
                val = dp[m - 1][pk] - pen + scores[m][k]
                if val > best_val:
                    best_val = val
                    best_prev = pk
            dp[m][k] = best_val
            back[m][k] = best_prev

    path = [0] * n
    path[-1] = max(range(n_keys), key=lambda k: dp[-1][k])
    for m in range(n - 2, -1, -1):
        path[m] = back[m + 1][path[m + 1]]

    # Group into contiguous runs by visual key signature (fifths)
    def _to_runs(p: list[int]) -> list[tuple[int, int, int]]:
        runs: list[tuple[int, int, int]] = []
        s = 0
        for i in range(1, len(p) + 1):
            if i == len(p) or _KEYS_24[p[i]][2] != _KEYS_24[p[s]][2]:
                counts: dict[int, int] = {}
                for j in range(s, i):
                    counts[p[j]] = counts.get(p[j], 0) + 1
                dom_k = max(counts.items(), key=lambda x: x[1])[0]
                runs.append((s, i, dom_k))
                s = i
        return runs

    # Iteratively eliminate any modulation segment shorter than min_modulation_measures (> 3 active bars)
    # or without a meaningful correlation gain (>= 0.22) over its neighbor.
    runs = _to_runs(path)
    changed = True
    while changed and len(runs) > 1:
        changed = False
        short_idx = None
        for idx, (s, e, k) in enumerate(runs):
            active_bars = sum(1 for m in range(s, e) if sum(measure_hists[m]) > 1e-6)
            if (e - s) < min_modulation_measures or active_bars < min_modulation_measures:
                short_idx = idx
                break
        if short_idx is not None:
            s, e, _ = runs[short_idx]
            cands = []
            if short_idx > 0:
                cands.append(runs[short_idx - 1][2])
            if short_idx + 1 < len(runs):
                cands.append(runs[short_idx + 1][2])
            seg_hist = [sum(measure_hists[m][pc] for m in range(s, e)) for pc in range(12)]
            seg_sc = _correlate_pc_hist(seg_hist)
            best_nbr = max(cands, key=lambda ck: seg_sc[ck])
            for m in range(s, e):
                path[m] = best_nbr
            runs = _to_runs(path)
            changed = True
            continue

        for idx in range(1, len(runs)):
            s, e, k_new = runs[idx]
            k_prev = runs[idx - 1][2]
            seg_hist = [sum(measure_hists[m][pc] for m in range(s, e)) for pc in range(12)]
            if sum(seg_hist) <= 1e-6:
                gain = 0.0
            else:
                seg_sc = _correlate_pc_hist(seg_hist)
                gain = seg_sc[k_new] - seg_sc[k_prev]
            if gain < 0.22:
                for m in range(s, e):
                    path[m] = k_prev
                runs = _to_runs(path)
                changed = True
                break

    # Final pass: make sure every run uses its consistent dominant key
    for s, e, dom_k in runs:
        for m in range(s, e):
            path[m] = dom_k
    return path


def _is_percussion_part(root: ET.Element, part: ET.Element) -> bool:
    pid = part.get("id")
    part_list = root.find("part-list")
    if part_list is not None and pid:
        for sp in part_list.findall("score-part"):
            if sp.get("id") == pid:
                nm = (sp.findtext("part-name") or "").lower()
                if any(w in nm for w in ("drum", "perkus", "percuss", "cymbal", "snare")):
                    return True
    for clef in part.findall(".//clef"):
        if (clef.findtext("sign") or "").strip().lower() == "percussion":
            return True
    if part.find(".//unpitched") is not None and part.find(".//pitch") is None:
        return True
    return False


def _set_measure_key(measure: ET.Element, fifths: int, mode: str) -> None:
    """Insert or update <attributes><key> in the right DTD position inside a <measure>."""
    attrs = measure.find("attributes")
    if attrs is None:
        attrs = ET.Element("attributes")
        measure.insert(0, attrs)

    for old_key in list(attrs.findall("key")):
        attrs.remove(old_key)

    key_el = ET.Element("key")
    ET.SubElement(key_el, "fifths").text = str(fifths)
    ET.SubElement(key_el, "mode").text = mode

    # MusicXML DTD order inside <attributes>: footnote, level, divisions, key, time, staves, ...
    insert_idx = 0
    for i, ch in enumerate(list(attrs)):
        if ch.tag in ("footnote", "level", "divisions"):
            insert_idx = i + 1
    attrs.insert(insert_idx, key_el)


def _remove_measure_key(measure: ET.Element) -> None:
    attrs = measure.find("attributes")
    if attrs is None:
        return
    for old_key in list(attrs.findall("key")):
        attrs.remove(old_key)


def _set_note_accidental(note_el: ET.Element, acc_text: Optional[str]) -> None:
    """Set or remove <accidental> in valid MusicXML DTD order inside <note>."""
    for old in list(note_el.findall("accidental")):
        note_el.remove(old)
    if not acc_text:
        return
    acc_el = ET.Element("accidental")
    acc_el.text = acc_text
    # DTD order: ..., type, dot, accidental, time-modification, stem, notehead, ...
    after_tags = {"grace", "cue", "chord", "pitch", "unpitched", "rest", "duration", "tie", "instrument", "voice", "type", "dot"}
    insert_idx = 0
    for i, ch in enumerate(list(note_el)):
        if ch.tag in after_tags:
            insert_idx = i + 1
    note_el.insert(insert_idx, acc_el)


def apply_smart_key_signatures(
    musicxml_path: Path,
    min_modulation_measures: int = 4,
) -> tuple[str, int]:
    """Detect main key & sustained modulations (>3 bars), update <key> and respell enharmonics.

    Returns (primary_key_label, number_of_key_changes).
    """
    if not musicxml_path.exists():
        return "", 0
    tree = ET.parse(musicxml_path)
    root = tree.getroot()
    parts = root.findall("part")
    if not parts:
        return "", 0

    melodic_parts = [p for p in parts if not _is_percussion_part(root, p)]
    if not melodic_parts:
        return "", 0

    max_measures = max(len(p.findall("measure")) for p in melodic_parts)
    if max_measures == 0:
        return "", 0

    # Collect global per-measure pitch-class duration histogram across all melodic parts
    measure_hists: list[list[float]] = [[0.0] * 12 for _ in range(max_measures)]
    for part in melodic_parts:
        divisions = 1
        for m_idx, measure in enumerate(part.findall("measure")):
            div_txt = measure.findtext("attributes/divisions")
            if div_txt and div_txt.strip().isdigit():
                divisions = max(1, int(div_txt.strip()))
            for note in measure.findall("note"):
                pitch = note.find("pitch")
                if pitch is None:
                    continue
                step = (pitch.findtext("step") or "").strip().upper()
                if step not in _STEP_TO_PC:
                    continue
                alt_txt = pitch.findtext("alter")
                alter = int(round(float(alt_txt))) if alt_txt else 0
                pc = (_STEP_TO_PC[step] + alter) % 12
                dur_txt = note.findtext("duration")
                dur_q = (int(dur_txt.strip()) / float(divisions)) if (dur_txt and dur_txt.strip().isdigit()) else 0.5
                measure_hists[m_idx][pc] += max(0.1, dur_q)

    key_path = _detect_measure_keys(measure_hists, min_modulation_measures=min_modulation_measures)
    if not key_path:
        return "", 0

    primary_label = _KEYS_24[key_path[0]][3]
    key_changes = 0
    prev_fifths_count = _KEYS_24[key_path[0]][2]
    for k_idx in key_path[1:]:
        if _KEYS_24[k_idx][2] != prev_fifths_count:
            key_changes += 1
            prev_fifths_count = _KEYS_24[k_idx][2]

    # Apply key signatures + enharmonic respelling + clean accidentals to every melodic part
    for part in melodic_parts:
        prev_fifths: Optional[int] = None
        for m_idx, measure in enumerate(part.findall("measure")):
            k_idx = key_path[min(m_idx, len(key_path) - 1)]
            _, mode, fifths, _ = _KEYS_24[k_idx]

            if m_idx == 0 or fifths != prev_fifths:
                _set_measure_key(measure, fifths, mode)
                prev_fifths = fifths
            else:
                _remove_measure_key(measure)

            # Track active alteration per (staff, step, octave) within this measure
            sig_alters = _key_signature_alters(fifths)
            bar_state: dict[tuple[str, str, int], int] = {}

            for note in measure.findall("note"):
                pitch = note.find("pitch")
                if pitch is None:
                    continue
                old_step = (pitch.findtext("step") or "").strip().upper()
                old_oct_txt = pitch.findtext("octave")
                if old_step not in _STEP_TO_PC or not old_oct_txt:
                    continue
                old_oct = int(old_oct_txt.strip())
                old_alt_txt = pitch.findtext("alter")
                old_alt = int(round(float(old_alt_txt))) if old_alt_txt else 0
                midi_pitch = (old_oct + 1) * 12 + _STEP_TO_PC[old_step] + old_alt
                pc = midi_pitch % 12

                new_step, new_alt = _spell_pc_for_key(pc, fifths, mode)
                # Compute octave so that (new_oct + 1) * 12 + _STEP_TO_PC[new_step] + new_alt == midi_pitch
                new_oct = (midi_pitch - _STEP_TO_PC[new_step] - new_alt) // 12 - 1

                step_el = pitch.find("step")
                oct_el = pitch.find("octave")
                alt_el = pitch.find("alter")
                if step_el is not None:
                    step_el.text = new_step
                if oct_el is not None:
                    oct_el.text = str(new_oct)
                if new_alt == 0:
                    if alt_el is not None:
                        pitch.remove(alt_el)
                else:
                    if alt_el is None:
                        alt_el = ET.Element("alter")
                        # DTD order inside <pitch>: step, alter, octave
                        pitch.insert(1, alt_el)
                    alt_el.text = str(new_alt)

                # Tied continuation notes do not show redundant accidentals mid-bar
                is_tie_stop = any(t.get("type") == "stop" for t in note.findall("tie"))
                staff = (note.findtext("staff") or "1").strip()
                state_key = (staff, new_step, new_oct)
                expected_alt = bar_state.get(state_key, sig_alters[new_step])

                if is_tie_stop:
                    _set_note_accidental(note, None)
                elif new_alt != expected_alt:
                    acc_map = {-1: "flat", 0: "natural", 1: "sharp", -2: "flat-flat", 2: "double-sharp"}
                    _set_note_accidental(note, acc_map.get(new_alt))
                    bar_state[state_key] = new_alt
                else:
                    _set_note_accidental(note, None)

    tree.write(musicxml_path, encoding="utf-8", xml_declaration=True)
    return primary_label, key_changes


def polish_musicxml(
    musicxml_path: Path,
    apply_key: bool = True,
    min_modulation_measures: int = 4,
    strip_print_breaks_if_multi: bool = True,
) -> dict[str, object]:
    """Run all MusicXML engraving polish steps: rest consolidation + smart key/modulations."""
    rests_merged = consolidate_rests_in_musicxml(musicxml_path)
    key_label = ""
    key_changes = 0
    if apply_key:
        key_label, key_changes = apply_smart_key_signatures(
            musicxml_path, min_modulation_measures=min_modulation_measures
        )
    if strip_print_breaks_if_multi and count_musicxml_parts(musicxml_path) >= 2:
        strip_hardcoded_print_breaks(musicxml_path)
    return {
        "rests_merged": rests_merged,
        "key": key_label,
        "key_changes": key_changes,
    }


# ---------------------------------------------------------------------------
# 5. GPU VRAM cleanup helper
# ---------------------------------------------------------------------------

def free_gpu_memory() -> None:
    """Aggressively release Python objects and cached CUDA memory between pipeline stages."""
    import gc

    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            if hasattr(torch.cuda, "ipc_collect"):
                torch.cuda.ipc_collect()
    except Exception:
        pass


# ---------------------------------------------------------------------------
# 6. Orchestral score ordering & readable Polish instrument names
# ---------------------------------------------------------------------------

# Maps normalized instrument key -> (orchestral_sort_order, Polish display name)
_ORCHESTRAL_META: dict[str, tuple[int, str]] = {
    # Woodwinds (top of orchestral score)
    "flutes": (10, "Flet"),
    "flute": (10, "Flet"),
    "piccolo": (11, "Flet piccolo"),
    "oboe": (15, "Obój"),
    "english horn": (16, "Rożek angielski"),
    "english_horn": (16, "Rożek angielski"),
    "clarinet": (20, "Klarnet"),
    "bassoon": (25, "Fagot"),
    "soprano and alto sax": (28, "Saksofon altowy"),
    "soprano_and_alto_sax": (28, "Saksofon altowy"),
    "soprano sax": (27, "Saksofon sopranowy"),
    "alto sax": (28, "Saksofon altowy"),
    "tenor sax": (29, "Saksofon tenorowy"),
    "tenor_sax": (29, "Saksofon tenorowy"),
    "baritone sax": (30, "Saksofon barytonowy"),
    "baritone_sax": (30, "Saksofon barytonowy"),
    "winds": (31, "Dęte / Saksofon"),
    # Brass
    "french horn": (40, "Waltornia"),
    "french_horn": (40, "Waltornia"),
    "trumpet": (42, "Trąbka"),
    "trombone": (44, "Puzon"),
    "tuba": (46, "Tuba"),
    "brass section": (48, "Sekcja dęta blaszana"),
    "brass_section": (48, "Sekcja dęta blaszana"),
    # Percussion
    "timpani": (55, "Kotły"),
    "chromatic percussion": (56, "Dzwonki / Ksylofon"),
    "chromatic_percussion": (56, "Dzwonki / Ksylofon"),
    "drums": (58, "Perkusja"),
    # Harp, Keyboards, Plucked, Synth
    "orchestral harp": (62, "Harfa"),
    "orchestral_harp": (62, "Harfa"),
    "acoustic grand piano": (65, "Fortepian"),
    "bright acoustic piano": (65, "Fortepian"),
    "acoustic piano": (65, "Fortepian"),
    "acoustic_piano": (65, "Fortepian"),
    "piano": (65, "Fortepian"),
    "electric piano": (66, "Pianino elektryczne"),
    "electric_piano": (66, "Pianino elektryczne"),
    "organ": (67, "Organy"),
    "acoustic guitar": (70, "Gitara akustyczna"),
    "acoustic_guitar": (70, "Gitara akustyczna"),
    "acoustic guitar (nylon)": (70, "Gitara akustyczna"),
    "acoustic guitar (steel)": (70, "Gitara akustyczna"),
    "clean electric guitar": (71, "Gitara elektryczna"),
    "clean_electric_guitar": (71, "Gitara elektryczna"),
    "electric guitar (clean)": (71, "Gitara elektryczna"),
    "distorted electric guitar": (72, "Gitara przesterowana"),
    "distorted_electric_guitar": (72, "Gitara przesterowana"),
    "distortion guitar": (72, "Gitara przesterowana"),
    "guitar": (70, "Gitara"),
    "synth lead": (74, "Syntezator (lead)"),
    "synth_lead": (74, "Syntezator (lead)"),
    "synth pad": (75, "Syntezator (pad)"),
    "synth_pad": (75, "Syntezator (pad)"),
    # Vocals
    "voice": (78, "Wokal"),
    "vocals": (78, "Wokal"),
    # Strings & Bass (bottom of orchestral score)
    "violin": (82, "Skrzypce"),
    "viola": (84, "Altówka"),
    "cello": (86, "Wiolonczela"),
    "string ensemble": (88, "Smyczki"),
    "string ensemble 1": (88, "Smyczki"),
    "string_ensemble": (88, "Smyczki"),
    "synth strings": (89, "Smyczki (synth)"),
    "synth_strings": (89, "Smyczki (synth)"),
    "contrabass": (92, "Kontrabas"),
    "acoustic bass": (93, "Bas akustyczny"),
    "acoustic_bass": (93, "Bas akustyczny"),
    "electric bass": (94, "Gitara basowa"),
    "electric_bass": (94, "Gitara basowa"),
    "electric bass (finger)": (94, "Gitara basowa"),
    "electric bass (pick)": (94, "Gitara basowa"),
    "bass": (94, "Bas"),
}


def format_instrument_display(raw_name: str, program: int = 0, is_drum: bool = False) -> tuple[int, str]:
    """Return (orchestral_sort_key, clean Polish display name) for an instrument."""
    if is_drum:
        return (58, "Perkusja")
    norm = (raw_name or "").strip().lower().replace("-", " ")
    if norm in _ORCHESTRAL_META:
        return _ORCHESTRAL_META[norm]
    norm_us = norm.replace("_", " ")
    if norm_us in _ORCHESTRAL_META:
        return _ORCHESTRAL_META[norm_us]
    # Fallback by GM program family
    if 72 <= program <= 79:
        return (12, raw_name.title() if raw_name else "Flet")
    if 64 <= program <= 71:
        return (26, raw_name.title() if raw_name else "Dęte drewniane")
    if 56 <= program <= 63:
        return (45, raw_name.title() if raw_name else "Dęte blaszane")
    if 40 <= program <= 51:
        return (85, raw_name.title() if raw_name else "Smyczki")
    if 32 <= program <= 39:
        return (93, raw_name.title() if raw_name else "Bas")
    if 24 <= program <= 31:
        return (71, raw_name.title() if raw_name else "Gitara")
    if 0 <= program <= 7:
        return (65, raw_name.title() if raw_name else "Fortepian")
    return (80, raw_name.replace("_", " ").title() if raw_name else f"Instrument {program}")


# ---------------------------------------------------------------------------
# 7. Auto-meter (3/4, 4/4, 2/4, 6/8) & Anacrusis (pickup bar) via beat-this
# ---------------------------------------------------------------------------

def detect_meter_and_anacrusis(
    audio_path: Optional[Path],
    notes: list,
    device: str = "auto",
) -> dict[str, object]:
    """Use beat-this (ISMIR 2024) on audio to detect exact time signature, BPM, and pickup (anacrusis).

    Returns dict with optional keys:
      - 'time_sig': '3/4' | '4/4' | '2/4' | '6/8' | None
      - 'bpm': float | None
      - 'anacrusis_pad_sec': float (silence to prepend before note 0 so bar 1 downbeat lands on beat 1 of bar 2)
    """
    result: dict[str, object] = {"time_sig": None, "bpm": None, "anacrusis_pad_sec": 0.0}
    if audio_path is None or not Path(audio_path).exists() or not notes:
        return result

    try:
        import numpy as np
        import soundfile as sf
        import torch
        from beat_this.inference import Audio2Beats

        data, sr = sf.read(str(audio_path), dtype="float32")
        if data.ndim == 2:
            data = data.mean(axis=1)

        if device == "auto" or not device:
            bt_device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            bt_device = device

        try:
            tracker = Audio2Beats(checkpoint_path="final0", device=bt_device, dbn=False)
            beats, downbeats = tracker(data, sr)
        except Exception:
            if bt_device != "cpu":
                free_gpu_memory()
                tracker = Audio2Beats(checkpoint_path="final0", device="cpu", dbn=False)
                beats, downbeats = tracker(data, sr)
            else:
                raise
        del tracker
        free_gpu_memory()

        beats = np.asarray(beats, dtype=float)
        downbeats = np.asarray(downbeats, dtype=float)
        if len(beats) < 4:
            return result

        ibi = np.diff(beats)
        ibi = ibi[(ibi >= 0.22) & (ibi <= 1.5)]
        if len(ibi) == 0:
            return result
        med_ibi = float(np.median(ibi))
        bpm = 60.0 / med_ibi
        while bpm < 58.0:
            bpm *= 2.0
        while bpm > 195.0:
            bpm /= 2.0
        result["bpm"] = float(bpm)

        # Estimate beats per bar from consecutive downbeat intervals
        beats_per_bar = 4
        if len(downbeats) >= 3:
            db_diffs = np.diff(downbeats)
            ratios = db_diffs / med_ibi
            valid_ratios = ratios[(ratios >= 1.7) & (ratios <= 6.4)]
            if len(valid_ratios) >= 2:
                rounded = [int(round(r)) for r in valid_ratios]
                # Majority vote
                counts: dict[int, int] = {}
                for r in rounded:
                    counts[r] = counts.get(r, 0) + 1
                best_bpb, best_cnt = max(counts.items(), key=lambda x: x[1])
                total_bars = len(rounded)
                share = best_cnt / total_bars
                share_2_4 = (counts.get(2, 0) + counts.get(4, 0)) / total_bars
                if best_bpb == 3 and share >= 0.55:
                    beats_per_bar = 3
                    result["time_sig"] = "3/4"
                elif best_bpb == 6 and share >= 0.55:
                    beats_per_bar = 6
                    result["time_sig"] = "6/8"
                elif best_bpb == 4 and share >= 0.50:
                    beats_per_bar = 4
                    result["time_sig"] = "4/4"
                elif best_bpb == 2 and share >= 0.55:
                    # beat-this frequently tracks half-notes (2 beats/bar at half BPM) in fast 4/4,
                    # or double-triggers downbeats on beat 3 (mixing 2 and 4).
                    if bpm < 98.0:
                        bpm *= 2.0
                        result["bpm"] = float(bpm)
                        beats_per_bar = 4
                        result["time_sig"] = "4/4"
                    elif share >= 0.78 and (counts.get(4, 0) / total_bars) < 0.15:
                        beats_per_bar = 2
                        result["time_sig"] = "2/4"
                    else:
                        beats_per_bar = 4
                        result["time_sig"] = "4/4"
                elif share_2_4 >= 0.75:
                    beats_per_bar = 4
                    result["time_sig"] = "4/4"

        # Detect true pickup (anacrusis): first musical note arrives before the first downbeat
        if len(downbeats) >= 2:
            first_note_t = min(float(n.start) for n in notes)
            # Find first downbeat strictly after first_note_t - small tolerance
            after_dbs = downbeats[downbeats >= first_note_t - 0.08]
            if len(after_dbs) > 0:
                first_db = float(after_dbs[0])
                pickup_sec = first_db - first_note_t
                bar_sec = beats_per_bar * (60.0 / bpm)
                beat_sec = 60.0 / bpm
                # Only apply anacrusis padding if pickup is meaningful (> 0.22 beat) and < 0.88 bar
                if 0.22 * beat_sec < pickup_sec < 0.88 * bar_sec:
                    # Snap pickup to nearest eighth-beat so measure 1 padding is super clean
                    pickup_q = round((pickup_sec / beat_sec) * 2.0) / 2.0
                    bar_q = float(beats_per_bar if result["time_sig"] != "6/8" else 3.0)
                    if 0.25 <= pickup_q < bar_q:
                        result["anacrusis_pad_sec"] = (bar_q - pickup_q) * beat_sec
    except Exception:
        free_gpu_memory()
    return result


# ---------------------------------------------------------------------------
# 8. Transposition for transposing wind/brass instruments (Bb, Eb, F)
# ---------------------------------------------------------------------------

# code -> (written_semitones_above_concert, fifths_delta, Polish display tag)
TRANSPOSE_PRESETS: dict[str, tuple[int, int, str]] = {
    "C": (0, 0, "strój C (brzmienie)"),
    "Bb": (2, 2, "strój B (+2 półtony)"),
    "Eb": (9, 3, "strój Es (+9 półtonów)"),
    "F": (7, 1, "strój F (+7 półtonów)"),
}


def apply_transposition_to_musicxml(musicxml_path: Path, transpose_code: str) -> bool:
    """Transpose written pitches and key signatures for Bb/Eb/F wind instruments."""
    code = (transpose_code or "C").strip()
    if code not in TRANSPOSE_PRESETS or code == "C" or not musicxml_path.exists():
        return False

    semitones, fifths_delta, tag = TRANSPOSE_PRESETS[code]
    tree = ET.parse(musicxml_path)
    root = tree.getroot()

    melodic_parts = [p for p in root.findall("part") if not _is_percussion_part(root, p)]
    if not melodic_parts:
        return False

    for part in melodic_parts:
        cur_fifths = 0
        cur_mode = "major"
        for measure in part.findall("measure"):
            key_el = measure.find("attributes/key")
            if key_el is not None:
                f_txt = key_el.findtext("fifths")
                old_f = int(f_txt.strip()) if (f_txt and f_txt.strip().lstrip("-").isdigit()) else 0
                cur_mode = (key_el.findtext("mode") or "major").strip().lower()
                new_f = old_f + fifths_delta
                while new_f > 6:
                    new_f -= 12
                while new_f < -6:
                    new_f += 12
                cur_fifths = new_f
                f_node = key_el.find("fifths")
                if f_node is not None:
                    f_node.text = str(cur_fifths)

            sig_alters = _key_signature_alters(cur_fifths)
            bar_state: dict[tuple[str, str, int], int] = {}

            for note in measure.findall("note"):
                pitch = note.find("pitch")
                if pitch is None:
                    continue
                old_step = (pitch.findtext("step") or "").strip().upper()
                old_oct_txt = pitch.findtext("octave")
                if old_step not in _STEP_TO_PC or not old_oct_txt:
                    continue
                old_oct = int(old_oct_txt.strip())
                old_alt_txt = pitch.findtext("alter")
                old_alt = int(round(float(old_alt_txt))) if old_alt_txt else 0
                midi_pitch = (old_oct + 1) * 12 + _STEP_TO_PC[old_step] + old_alt + semitones
                midi_pitch = max(21, min(108, midi_pitch))
                pc = midi_pitch % 12

                new_step, new_alt = _spell_pc_for_key(pc, cur_fifths, cur_mode)
                new_oct = (midi_pitch - _STEP_TO_PC[new_step] - new_alt) // 12 - 1

                step_el = pitch.find("step")
                oct_el = pitch.find("octave")
                alt_el = pitch.find("alter")
                if step_el is not None:
                    step_el.text = new_step
                if oct_el is not None:
                    oct_el.text = str(new_oct)
                if new_alt == 0:
                    if alt_el is not None:
                        pitch.remove(alt_el)
                else:
                    if alt_el is None:
                        alt_el = ET.Element("alter")
                        pitch.insert(1, alt_el)
                    alt_el.text = str(new_alt)

                is_tie_stop = any(t.get("type") == "stop" for t in note.findall("tie"))
                staff = (note.findtext("staff") or "1").strip()
                state_key = (staff, new_step, new_oct)
                expected_alt = bar_state.get(state_key, sig_alters[new_step])
                if is_tie_stop:
                    _set_note_accidental(note, None)
                elif new_alt != expected_alt:
                    acc_map = {-1: "flat", 0: "natural", 1: "sharp", -2: "flat-flat", 2: "double-sharp"}
                    _set_note_accidental(note, acc_map.get(new_alt))
                    bar_state[state_key] = new_alt
                else:
                    _set_note_accidental(note, None)

        # Annotate first measure with standard MusicXML <transpose> (so MuseScore plays concert pitch)
        # and a readable transposition cue
        diatonic_map = {"Bb": -1, "Eb": -5, "F": -4}
        m1 = part.find("measure")
        if m1 is not None:
            attrs = m1.find("attributes")
            if attrs is not None:
                old_tr = attrs.find("transpose")
                if old_tr is not None:
                    attrs.remove(old_tr)
                tr_el = ET.SubElement(attrs, "transpose")
                ET.SubElement(tr_el, "diatonic").text = str(diatonic_map.get(code, 0))
                ET.SubElement(tr_el, "chromatic").text = str(-semitones)
            direction = ET.Element("direction", {"placement": "above"})
            dt = ET.SubElement(direction, "direction-type")
            words = ET.SubElement(dt, "words", {"font-style": "italic", "font-size": "10"})
            words.text = f"Zapis transponowany: {tag}"
            ins_idx = (list(m1).index(attrs) + 1) if attrs is not None else 0
            m1.insert(ins_idx, direction)

    tree.write(musicxml_path, encoding="utf-8", xml_declaration=True)
    return True


def extract_score_summary(musicxml_path: Path) -> dict[str, object]:
    """Read key signature, modulation count, time signature, and BPM from a finished MusicXML."""
    info: dict[str, object] = {"key": "", "key_changes": 0, "time_sig": "", "bpm": None}
    if not musicxml_path.exists():
        return info
    try:
        root = ET.parse(musicxml_path).getroot()
        parts = root.findall("part")
        if not parts:
            return info
        # Pick first melodic part for key, first part overall for time/bpm
        p_time = parts[0]
        m1 = p_time.find("measure")
        if m1 is not None:
            b = m1.findtext("attributes/time/beats")
            bt = m1.findtext("attributes/time/beat-type")
            if b and bt:
                info["time_sig"] = f"{b.strip()}/{bt.strip()}"
            pm_txt = m1.findtext(".//metronome/per-minute")
            if pm_txt:
                try:
                    info["bpm"] = float(pm_txt.strip())
                except Exception:
                    pass
            else:
                snd = m1.find(".//sound[@tempo]")
                if snd is not None and snd.get("tempo"):
                    try:
                        info["bpm"] = float(snd.get("tempo"))
                    except Exception:
                        pass

        melodic = [p for p in parts if not _is_percussion_part(root, p)]
        if melodic:
            p_key = melodic[0]
            fifths_seq: list[tuple[int, str]] = []
            for m in p_key.findall("measure"):
                k = m.find("attributes/key")
                if k is not None:
                    ft = k.findtext("fifths")
                    md = (k.findtext("mode") or "major").strip().lower()
                    if ft and ft.strip().lstrip("-").isdigit():
                        fifths_seq.append((int(ft.strip()), md))
            if fifths_seq:
                f0, md0 = fifths_seq[0]
                lbl = next((l for _, m, f, l in _KEYS_24 if f == f0 and m == md0), f"fifths={f0}")
                info["key"] = lbl
                info["key_changes"] = max(0, len(fifths_seq) - 1)
    except Exception:
        pass
    return info


# ---------------------------------------------------------------------------
# 9. Swing, Tempo Changes / Rit., Phrase Dynamics, Ornaments, 8va, Clefs
# ---------------------------------------------------------------------------

def apply_swing_marking(musicxml_path: Path) -> bool:
    """Add visible 'Swing' direction and standard MusicXML <swing> playback tag to measure 1."""
    if not musicxml_path.exists():
        return False
    tree = ET.parse(musicxml_path)
    root = tree.getroot()
    first_part = root.find("part")
    if first_part is None:
        return False
    m1 = first_part.find("measure")
    if m1 is None:
        return False

    direction = ET.Element("direction", {"placement": "above"})
    dt = ET.SubElement(direction, "direction-type")
    words = ET.SubElement(dt, "words", {"font-style": "italic", "font-weight": "bold", "font-size": "11"})
    words.text = "Swing"
    snd = ET.SubElement(direction, "sound")
    sw = ET.SubElement(snd, "swing")
    ET.SubElement(sw, "straight")
    ET.SubElement(sw, "first").text = "2"
    ET.SubElement(sw, "second").text = "1"

    attrs = m1.find("attributes")
    ins_idx = (list(m1).index(attrs) + 1) if attrs is not None else 0
    m1.insert(ins_idx, direction)
    tree.write(musicxml_path, encoding="utf-8", xml_declaration=True)
    return True


def apply_tempo_changes_and_rit(
    musicxml_path: Path,
    tempo_changes: Optional[list[tuple[int, int]]] = None,
    rit_measure: Optional[int] = None,
) -> None:
    """Insert mid-piece metronome tempo changes and final 'rit.' marking into MusicXML."""
    if not musicxml_path.exists() or (not tempo_changes and not rit_measure):
        return
    tree = ET.parse(musicxml_path)
    root = tree.getroot()
    first_part = root.find("part")
    if first_part is None:
        return
    measures = first_part.findall("measure")
    changed = False

    for m_num, new_bpm in (tempo_changes or []):
        if 2 <= m_num <= len(measures):
            m = measures[m_num - 1]
            direction = ET.Element("direction", {"placement": "above"})
            dt = ET.SubElement(direction, "direction-type")
            met = ET.SubElement(dt, "metronome", {"parentheses": "no"})
            ET.SubElement(met, "beat-unit").text = "quarter"
            ET.SubElement(met, "per-minute").text = str(int(new_bpm))
            ET.SubElement(direction, "sound", {"tempo": str(int(new_bpm))})
            attrs = m.find("attributes")
            ins_idx = (list(m).index(attrs) + 1) if attrs is not None else 0
            m.insert(ins_idx, direction)
            changed = True

    if rit_measure and 2 <= rit_measure <= len(measures):
        m = measures[rit_measure - 1]
        direction = ET.Element("direction", {"placement": "below"})
        dt = ET.SubElement(direction, "direction-type")
        words = ET.SubElement(dt, "words", {"font-style": "italic", "font-size": "11"})
        words.text = "rit."
        attrs = m.find("attributes")
        ins_idx = (list(m).index(attrs) + 1) if attrs is not None else 0
        m.insert(ins_idx, direction)
        changed = True

    if changed:
        tree.write(musicxml_path, encoding="utf-8", xml_declaration=True)


def _vel_to_dynamic(vel: float) -> str:
    if vel < 38:
        return "pp"
    if vel < 54:
        return "p"
    if vel < 70:
        return "mp"
    if vel < 86:
        return "mf"
    if vel < 104:
        return "f"
    return "ff"


def apply_phrase_dynamics(
    musicxml_path: Path,
    measure_velocities: list[Optional[float]],
    min_hold_measures: int = 2,
) -> int:
    """Insert clean phrase-level dynamics (pp/p/mp/mf/f/ff) from smoothed MIDI velocities without clutter."""
    if not musicxml_path.exists() or not measure_velocities:
        return 0
    tree = ET.parse(musicxml_path)
    root = tree.getroot()
    parts = root.findall("part")
    if not parts:
        return 0
    part = parts[0]
    if _is_percussion_part(root, part):
        return 0

    measures = part.findall("measure")
    if not measures:
        return 0

    # Smooth velocities across 2-bar windows and emit changes only on clear sustained shifts (>= 14 vel)
    inserted = 0
    last_vel: Optional[float] = None
    last_dyn: Optional[str] = None
    n_m = min(len(measures), len(measure_velocities))

    for m_idx in range(n_m):
        v = measure_velocities[m_idx]
        if v is None:
            continue
        if last_dyn is None:
            dyn = _vel_to_dynamic(v)
            last_dyn = dyn
            last_vel = v
            _insert_dynamic_in_measure(measures[m_idx], dyn)
            inserted += 1
            continue

        # Check sustained shift over min_hold_measures active bars
        future = [x for x in measure_velocities[m_idx: min(n_m, m_idx + min_hold_measures + 1)] if x is not None]
        if len(future) >= min_hold_measures:
            fut_avg = sum(future) / len(future)
            cand_dyn = _vel_to_dynamic(fut_avg)
            if cand_dyn != last_dyn and last_vel is not None and abs(fut_avg - last_vel) >= 13.0:
                last_dyn = cand_dyn
                last_vel = fut_avg
                _insert_dynamic_in_measure(measures[m_idx], cand_dyn)
                inserted += 1

    if inserted > 0:
        tree.write(musicxml_path, encoding="utf-8", xml_declaration=True)
    return inserted


def _insert_dynamic_in_measure(measure: ET.Element, dyn_tag: str) -> None:
    direction = ET.Element("direction", {"placement": "below"})
    dt = ET.SubElement(direction, "direction-type")
    dyns = ET.SubElement(dt, "dynamics")
    ET.SubElement(dyns, dyn_tag)
    # Place before first note
    children = list(measure)
    ins_idx = next((i for i, ch in enumerate(children) if ch.tag == "note"), len(children))
    measure.insert(ins_idx, direction)


def apply_articulations_and_ornaments(
    musicxml_path: Path,
    grace_events: Optional[list[dict]] = None,
    arpeggio_beats: Optional[list[tuple[str, float]]] = None,
    trill_beats: Optional[list[tuple[str, float]]] = None,
    staccato_beats: Optional[list[tuple[str, float]]] = None,
    accent_beats: Optional[list[tuple[str, float]]] = None,
) -> None:
    """Inject grace notes (<grace slash='yes'/>), arpeggiato, trills, staccato, and accents into MusicXML."""
    if not musicxml_path.exists():
        return
    if not any((grace_events, arpeggio_beats, trill_beats, staccato_beats, accent_beats)):
        return

    tree = ET.parse(musicxml_path)
    root = tree.getroot()
    parts = root.findall("part")
    if not parts:
        return
    part = parts[0]
    if _is_percussion_part(root, part):
        return

    arp_set = list(arpeggio_beats or [])
    trill_set = list(trill_beats or [])
    stacc_set = list(staccato_beats or [])
    acc_set = list(accent_beats or [])
    graces_left = list(grace_events or [])

    def _pop_match(ev_list: list[tuple[str, float]], staff: str, beat: float, tol: float = 0.09) -> bool:
        for i, (s, b) in enumerate(ev_list):
            if (s == staff or s == "*") and abs(b - beat) <= tol:
                ev_list.pop(i)
                return True
        return False

    def _pop_graces(staff: str, beat: float, tol: float = 0.09) -> list[dict]:
        found = []
        keep = []
        for g in graces_left:
            if (g.get("staff", "1") == staff or g.get("staff") == "*") and abs(float(g["beat"]) - beat) <= tol:
                found.append(g)
            else:
                keep.append(g)
        graces_left[:] = keep
        return found

    def _ensure_notations(note_el: ET.Element) -> ET.Element:
        n_el = note_el.find("notations")
        if n_el is None:
            n_el = ET.SubElement(note_el, "notations")
        return n_el

    divisions = 1
    beats_per_bar = 4.0
    score_beat_offset = 0.0
    cur_fifths = 0
    cur_mode = "major"
    modified = False

    for measure in part.findall("measure"):
        div_txt = measure.findtext("attributes/divisions")
        if div_txt and div_txt.strip().isdigit():
            divisions = max(1, int(div_txt.strip()))
        b_txt = measure.findtext("attributes/time/beats")
        bt_txt = measure.findtext("attributes/time/beat-type")
        if b_txt and bt_txt and b_txt.strip().isdigit() and bt_txt.strip().isdigit():
            beats_per_bar = int(b_txt.strip()) * (4.0 / max(1, int(bt_txt.strip())))
        k_el = measure.find("attributes/key")
        if k_el is not None:
            ft = k_el.findtext("fifths")
            if ft and ft.strip().lstrip("-").isdigit():
                cur_fifths = int(ft.strip())
            cur_mode = (k_el.findtext("mode") or "major").strip().lower()

        pos = 0
        pending_inserts: list[tuple[ET.Element, list[ET.Element]]] = []
        last_chord_arp = False

        for ch in list(measure):
            if ch.tag == "backup":
                d = ch.findtext("duration")
                if d and d.strip().isdigit():
                    pos = max(0, pos - int(d.strip()))
                last_chord_arp = False
            elif ch.tag == "forward":
                d = ch.findtext("duration")
                if d and d.strip().isdigit():
                    pos += int(d.strip())
                last_chord_arp = False
            elif ch.tag == "note":
                is_chord = ch.find("chord") is not None
                is_grace = ch.find("grace") is not None
                is_rest = ch.find("rest") is not None
                dur_txt = ch.findtext("duration")
                dur = int(dur_txt.strip()) if (dur_txt and dur_txt.strip().isdigit()) else 0
                staff = (ch.findtext("staff") or "1").strip()
                voice = (ch.findtext("voice") or "1").strip()

                if is_grace:
                    continue

                if is_chord:
                    if last_chord_arp and not is_rest:
                        n_el = _ensure_notations(ch)
                        if n_el.find("arpeggiate") is None:
                            ET.SubElement(n_el, "arpeggiate")
                            modified = True
                    continue

                note_beat = score_beat_offset + (pos / float(divisions))
                last_chord_arp = False

                if not is_rest:
                    # 1. Grace notes before this main note
                    matched_g = _pop_graces(staff, note_beat)
                    if matched_g:
                        g_elems = []
                        for g in matched_g[:2]:
                            g_note = ET.Element("note")
                            ET.SubElement(g_note, "grace", {"slash": "yes"})
                            g_pitch = int(g["pitch"])
                            step, alt = _spell_pc_for_key(g_pitch % 12, cur_fifths, cur_mode)
                            oct_v = (g_pitch - _STEP_TO_PC[step] - alt) // 12 - 1
                            p_el = ET.SubElement(g_note, "pitch")
                            ET.SubElement(p_el, "step").text = step
                            if alt != 0:
                                ET.SubElement(p_el, "alter").text = str(alt)
                            ET.SubElement(p_el, "octave").text = str(oct_v)
                            ET.SubElement(g_note, "voice").text = voice
                            ET.SubElement(g_note, "type").text = "eighth"
                            if ch.find("staff") is not None:
                                ET.SubElement(g_note, "staff").text = staff
                            g_elems.append(g_note)
                        pending_inserts.append((ch, g_elems))
                        modified = True

                    # 2. Arpeggiato rolled chord
                    if _pop_match(arp_set, staff, note_beat):
                        n_el = _ensure_notations(ch)
                        if n_el.find("arpeggiate") is None:
                            ET.SubElement(n_el, "arpeggiate")
                            modified = True
                        last_chord_arp = True

                    # 3. Trill
                    if _pop_match(trill_set, staff, note_beat):
                        n_el = _ensure_notations(ch)
                        orn = n_el.find("ornaments")
                        if orn is None:
                            orn = ET.SubElement(n_el, "ornaments")
                        if orn.find("trill-mark") is None:
                            ET.SubElement(orn, "trill-mark")
                            modified = True

                    # 4. Staccato
                    if _pop_match(stacc_set, staff, note_beat):
                        n_el = _ensure_notations(ch)
                        art = n_el.find("articulations")
                        if art is None:
                            art = ET.SubElement(n_el, "articulations")
                        if art.find("staccato") is None:
                            ET.SubElement(art, "staccato")
                            modified = True

                    # 5. Accent
                    if _pop_match(acc_set, staff, note_beat):
                        n_el = _ensure_notations(ch)
                        art = n_el.find("articulations")
                        if art is None:
                            art = ET.SubElement(n_el, "articulations")
                        if art.find("accent") is None:
                            ET.SubElement(art, "accent")
                            modified = True

                pos += dur

        # Apply grace-note insertions cleanly before their anchor notes
        for anchor, g_elems in pending_inserts:
            idx = list(measure).index(anchor)
            for offset, g_el in enumerate(g_elems):
                measure.insert(idx + offset, g_el)

        score_beat_offset += beats_per_bar

    if modified:
        tree.write(musicxml_path, encoding="utf-8", xml_declaration=True)


def _note_midi_pitch(note_el: ET.Element) -> Optional[int]:
    pitch = note_el.find("pitch")
    if pitch is None:
        return None
    step = (pitch.findtext("step") or "").strip().upper()
    oct_t = pitch.findtext("octave")
    if step not in _STEP_TO_PC or not oct_t or not oct_t.strip().lstrip("-").isdigit():
        return None
    alt_t = pitch.findtext("alter")
    alt = int(round(float(alt_t))) if alt_t else 0
    return (int(oct_t.strip()) + 1) * 12 + _STEP_TO_PC[step] + alt


def _shift_note_octave(note_el: ET.Element, delta_octaves: int) -> None:
    oct_el = note_el.find("pitch/octave")
    if oct_el is not None and oct_el.text and oct_el.text.strip().lstrip("-").isdigit():
        oct_el.text = str(int(oct_el.text.strip()) + delta_octaves)


def apply_octave_shifts_8va(musicxml_path: Path, min_run_notes: int = 4) -> int:
    """Wrap sustained very-high treble passages (>= D6) in 8va and very-low bass passages (<= E1) in 8vb."""
    if not musicxml_path.exists():
        return 0
    tree = ET.parse(musicxml_path)
    root = tree.getroot()
    total_spans = 0

    for part in root.findall("part"):
        if _is_percussion_part(root, part):
            continue
        measures = part.findall("measure")
        if not measures:
            continue

        # Track active clef per staff
        staff_clefs: dict[str, str] = {"1": "G"}
        m1 = measures[0]
        for c in m1.findall("attributes/clef"):
            s_num = c.get("number") or "1"
            staff_clefs[s_num] = (c.findtext("sign") or "G").strip().upper()

        # Process each staff independently
        for target_staff, clef_sign in list(staff_clefs.items()):
            if clef_sign not in ("G", "F"):
                continue

            # Collect note slices (anchor_note, all_chord_notes, measure_el, max_pitch, min_pitch)
            slices: list[tuple[ET.Element, list[ET.Element], ET.Element, int, int]] = []
            for m in measures:
                cur_anchor: Optional[ET.Element] = None
                cur_notes: list[ET.Element] = []
                cur_pitches: list[int] = []
                for ch in list(m):
                    if ch.tag != "note":
                        if cur_anchor is not None and cur_pitches:
                            slices.append((cur_anchor, cur_notes, m, max(cur_pitches), min(cur_pitches)))
                            cur_anchor, cur_notes, cur_pitches = None, [], []
                        continue
                    if (ch.findtext("staff") or "1").strip() != target_staff:
                        continue
                    mp = _note_midi_pitch(ch)
                    if mp is None:
                        if cur_anchor is not None and cur_pitches:
                            slices.append((cur_anchor, cur_notes, m, max(cur_pitches), min(cur_pitches)))
                            cur_anchor, cur_notes, cur_pitches = None, [], []
                        continue
                    if ch.find("chord") is not None and cur_anchor is not None:
                        cur_notes.append(ch)
                        cur_pitches.append(mp)
                    else:
                        if cur_anchor is not None and cur_pitches:
                            slices.append((cur_anchor, cur_notes, m, max(cur_pitches), min(cur_pitches)))
                        cur_anchor = ch
                        cur_notes = [ch]
                        cur_pitches = [mp]
                if cur_anchor is not None and cur_pitches:
                    slices.append((cur_anchor, cur_notes, m, max(cur_pitches), min(cur_pitches)))

            # Identify contiguous runs for 8va (treble: max >= 86 D6, min >= 79 G5) or 8vb (bass: min <= 28 E1, max <= 38 D2)
            spans: list[tuple[int, int, str]] = []
            i = 0
            while i < len(slices):
                if clef_sign == "G" and slices[i][3] >= 86 and slices[i][4] >= 79:
                    j = i
                    while j < len(slices) and slices[j][3] >= 81 and slices[j][4] >= 76:
                        j += 1
                    high_cnt = sum(1 for k in range(i, j) if slices[k][3] >= 86)
                    if (j - i) >= min_run_notes and high_cnt >= min_run_notes:
                        spans.append((i, j - 1, "8va"))
                        i = j
                        continue
                elif clef_sign == "F" and slices[i][4] <= 28 and slices[i][3] <= 38:
                    j = i
                    while j < len(slices) and slices[j][4] <= 33 and slices[j][3] <= 41:
                        j += 1
                    low_cnt = sum(1 for k in range(i, j) if slices[k][4] <= 28)
                    if (j - i) >= min_run_notes and low_cnt >= min_run_notes:
                        spans.append((i, j - 1, "8vb"))
                        i = j
                        continue
                i += 1

            for s_idx, e_idx, kind in spans:
                shift_type = "down" if kind == "8va" else "up"
                oct_delta = -1 if kind == "8va" else 1
                placement = "above" if kind == "8va" else "below"

                for k in range(s_idx, e_idx + 1):
                    for n_el in slices[k][1]:
                        _shift_note_octave(n_el, oct_delta)

                # Insert start direction before first slice anchor
                start_anchor, _, start_m, _, _ = slices[s_idx]
                d_start = ET.Element("direction", {"placement": placement})
                dt_s = ET.SubElement(d_start, "direction-type")
                ET.SubElement(dt_s, "octave-shift", {"type": shift_type, "size": "8", "number": "1"})
                if len(staff_clefs) > 1:
                    ET.SubElement(d_start, "staff").text = target_staff
                start_m.insert(list(start_m).index(start_anchor), d_start)

                # Insert stop direction right after last note of end slice
                _, end_notes, end_m, _, _ = slices[e_idx]
                d_stop = ET.Element("direction", {"placement": placement})
                dt_e = ET.SubElement(d_stop, "direction-type")
                ET.SubElement(dt_e, "octave-shift", {"type": "stop", "size": "8", "number": "1"})
                if len(staff_clefs) > 1:
                    ET.SubElement(d_stop, "staff").text = target_staff
                end_m.insert(list(end_m).index(end_notes[-1]) + 1, d_stop)
                total_spans += 1

    if total_spans > 0:
        tree.write(musicxml_path, encoding="utf-8", xml_declaration=True)
    return total_spans


def apply_left_hand_treble_clef(musicxml_path: Path, min_measures: int = 2) -> int:
    """Switch piano Left Hand (staff 2) temporarily to treble clef when playing high (>= C4, median >= E4) for >= 2 bars."""
    if not musicxml_path.exists():
        return 0
    tree = ET.parse(musicxml_path)
    root = tree.getroot()
    parts = root.findall("part")
    if not parts:
        return 0
    part = parts[0]
    m1 = part.find("measure")
    if m1 is None or (m1.findtext("attributes/staves") or "").strip() != "2":
        return 0

    measures = part.findall("measure")
    # Clean out ALL noisy mid-piece/mid-measure clef changes auto-inserted by MuseScore's MIDI importer:
    # Keep Right Hand (staff 1) strictly in Treble clef (G/2) and reset Staff 2 mid-piece clefs
    # before our intentional sustained-high-LH treble clef pass.
    removed_noisy = 0
    for idx_m, m in enumerate(measures):
        if idx_m == 0:
            # Ensure measure 1 starts with clean G/2 (staff 1) and F/4 (staff 2) — never upside down!
            for a_i, attrs in enumerate(list(m.findall("attributes"))):
                if a_i == 0:
                    for c_el in attrs.findall("clef"):
                        num = c_el.get("number") or "1"
                        s_el = c_el.find("sign")
                        l_el = c_el.find("line")
                        if num == "1" and s_el is not None and l_el is not None:
                            if s_el.text != "G" or l_el.text != "2":
                                s_el.text, l_el.text = "G", "2"
                                removed_noisy += 1
                        elif num == "2" and s_el is not None and l_el is not None:
                            if s_el.text != "F" or l_el.text != "4":
                                s_el.text, l_el.text = "F", "4"
                                removed_noisy += 1
                else:
                    for c_el in list(attrs.findall("clef")):
                        attrs.remove(c_el)
                        removed_noisy += 1
                    if len(list(attrs)) == 0:
                        m.remove(attrs)
            continue
        for attrs in list(m.findall("attributes")):
            for c_el in list(attrs.findall("clef")):
                attrs.remove(c_el)
                removed_noisy += 1
            if len(list(attrs)) == 0:
                m.remove(attrs)

    bar_is_high: list[Optional[bool]] = []
    for m in measures:
        lh_pitches = []
        for n in m.findall("note"):
            if (n.findtext("staff") or "1").strip() == "2":
                mp = _note_midi_pitch(n)
                if mp is not None:
                    lh_pitches.append(mp)
        if not lh_pitches:
            bar_is_high.append(None)
        else:
            lh_pitches.sort()
            med = lh_pitches[len(lh_pitches) // 2]
            bar_is_high.append(min(lh_pitches) >= 60 and med >= 64)

    # Determine desired clef per measure ('F' default, 'G' for runs of >= min_measures high bars)
    desired = ["F"] * len(measures)
    i = 0
    while i < len(measures):
        if bar_is_high[i] is True:
            j = i
            high_cnt = 0
            while j < len(measures) and bar_is_high[j] is not False:
                if bar_is_high[j] is True:
                    high_cnt += 1
                j += 1
            if high_cnt >= min_measures:
                for k in range(i, j):
                    desired[k] = "G"
            i = j
        else:
            i += 1

    def _set_staff_clef(measure: ET.Element, staff_num: str, sign: str, line: str) -> None:
        attrs = measure.find("attributes")
        if attrs is None:
            attrs = ET.Element("attributes")
            measure.insert(0, attrs)
        existing = next((c for c in attrs.findall("clef") if c.get("number") == staff_num), None)
        if existing is not None:
            s_el = existing.find("sign")
            l_el = existing.find("line")
            if s_el is not None:
                s_el.text = sign
            if l_el is not None:
                l_el.text = line
        else:
            c_el = ET.SubElement(attrs, "clef", {"number": staff_num})
            ET.SubElement(c_el, "sign").text = sign
            ET.SubElement(c_el, "line").text = line

    cur_clef = "F"
    switches = 0
    for idx, m in enumerate(measures):
        if desired[idx] != cur_clef:
            if desired[idx] == "G":
                _set_staff_clef(m, "2", "G", "2")
            else:
                _set_staff_clef(m, "2", "F", "4")
            cur_clef = desired[idx]
            switches += 1

    # Symmetrically for Right Hand (staff 1): keep Treble (G/2) by default, and switch to Bass (F/4)
    # ONLY for sustained low sections (>= 3 active bars where max <= D4 (62) and median <= A3 (57))
    # so low piano passages don't sit on 3-4 ledger lines below treble staff without choppy 1-bar flips.
    rh_is_low: list[Optional[bool]] = []
    for m in measures:
        rh_pitches = []
        for n in m.findall("note"):
            if (n.findtext("staff") or "1").strip() == "1":
                mp = _note_midi_pitch(n)
                if mp is not None:
                    rh_pitches.append(mp)
        if not rh_pitches:
            rh_is_low.append(None)
        else:
            rh_pitches.sort()
            med = rh_pitches[len(rh_pitches) // 2]
            rh_is_low.append(max(rh_pitches) <= 62 and med <= 57)

    desired_rh = ["G"] * len(measures)
    i = 0
    while i < len(measures):
        if rh_is_low[i] is True:
            j = i
            low_cnt = 0
            while j < len(measures) and rh_is_low[j] is not False:
                if rh_is_low[j] is True:
                    low_cnt += 1
                j += 1
            if low_cnt >= 3:
                for k in range(i, j):
                    desired_rh[k] = "F"
            i = j
        else:
            i += 1

    cur_rh_clef = "G"
    for idx, m in enumerate(measures):
        if desired_rh[idx] != cur_rh_clef:
            if desired_rh[idx] == "F":
                _set_staff_clef(m, "1", "F", "4")
            else:
                _set_staff_clef(m, "1", "G", "2")
            cur_rh_clef = desired_rh[idx]
            switches += 1

    if switches > 0 or removed_noisy > 0:
        tree.write(musicxml_path, encoding="utf-8", xml_declaration=True)
    return switches


def apply_standard_instrument_clefs(musicxml_path: Path, instrument_name: str) -> bool:
    """Enforce standard clefs & octave transposition (Guitar G8vb, Bass F8vb, Viola C3, Cello/Bassoon/Trombone F4)."""
    if not musicxml_path.exists():
        return False
    inst = (instrument_name or "").strip().lower()
    if inst not in ("guitar", "bass", "viola", "cello", "bassoon", "trombone", "tuba", "contrabass"):
        return False

    tree = ET.parse(musicxml_path)
    root = tree.getroot()
    parts = root.findall("part")
    if not parts:
        return False
    part = parts[0]
    m1 = part.find("measure")
    if m1 is None:
        return False
    attrs = m1.find("attributes")
    if attrs is None:
        return False
    clef = attrs.find("clef")
    if clef is None or (clef.findtext("sign") or "").upper() == "TAB":
        return False

    if inst in ("guitar", "bass"):
        target_sign = "G" if inst == "guitar" else "F"
        target_line = "2" if inst == "guitar" else "4"
        already_8vb = clef.find("clef-octave-change") is not None
        s_el = clef.find("sign")
        l_el = clef.find("line")
        if s_el is not None:
            s_el.text = target_sign
        if l_el is not None:
            l_el.text = target_line
        if not already_8vb:
            ET.SubElement(clef, "clef-octave-change").text = "-1"
            # Standard guitar/bass notation writes pitches 1 octave higher than concert sounding pitch
            for m in part.findall("measure"):
                for n in m.findall("note"):
                    _shift_note_octave(n, +1)
            # Also add matching <transpose> or rely on clef-octave-change (MuseScore uses clef-octave-change natively!)
            # Remove redundant mid-piece clef flips inserted by MIDI importer
            for m in part.findall("measure")[1:]:
                a2 = m.find("attributes")
                if a2 is not None:
                    for c2 in list(a2.findall("clef")):
                        a2.remove(c2)
        tree.write(musicxml_path, encoding="utf-8", xml_declaration=True)
        return True

    target_sign, target_line = ("C", "3") if inst == "viola" else ("F", "4")
    s_el = clef.find("sign")
    l_el = clef.find("line")
    if s_el is not None:
        s_el.text = target_sign
    if l_el is not None:
        l_el.text = target_line
    tree.write(musicxml_path, encoding="utf-8", xml_declaration=True)
    return True


def apply_orchestral_part_clefs(musicxml_path: Path, part_display_name: str = "") -> int:
    """Ensure every orchestral part in a full score (or single part) starts in its standard clef (even if bar 1 is empty)."""
    if not musicxml_path.exists():
        return 0
    tree = ET.parse(musicxml_path)
    root = tree.getroot()
    part_list = root.find("part-list")
    id_to_name: dict[str, str] = {}
    if part_list is not None:
        for sp in part_list.findall("score-part"):
            pid = sp.get("id") or ""
            id_to_name[pid] = (sp.findtext("part-name") or "").strip().lower()

    bass_keys = ("wiolonczela", "cello", "fagot", "bassoon", "puzon", "trombone", "tuba", "kontrabas", "contrabass", "bas", "bass", "kotły", "timpani")
    alto_keys = ("altówka", "altowka", "viola")
    treble_keys = ("flet", "flute", "obój", "oboj", "oboe", "klarnet", "clarinet", "saksofon", "sax", "trąbka", "trabka", "trumpet", "waltornia", "horn", "skrzypce", "violin", "smyczki", "string")

    fixed = 0
    for part in root.findall("part"):
        if _is_percussion_part(root, part):
            continue
        m1 = part.find("measure")
        if m1 is None:
            continue
        attrs = m1.find("attributes")
        if attrs is None:
            continue
        # Handle 2-staff piano part inside an orchestral score too
        if (attrs.findtext("staves") or "").strip() == "2":
            for c_el in attrs.findall("clef"):
                num = c_el.get("number") or "1"
                s_el, l_el = c_el.find("sign"), c_el.find("line")
                if num == "1" and s_el is not None and l_el is not None and (s_el.text != "G" or l_el.text != "2"):
                    s_el.text, l_el.text = "G", "2"
                    fixed += 1
                elif num == "2" and s_el is not None and l_el is not None and (s_el.text != "F" or l_el.text != "4"):
                    s_el.text, l_el.text = "F", "4"
                    fixed += 1
            continue

        pname = (part_display_name or id_to_name.get(part.get("id") or "", "")).strip().lower()
        target: Optional[tuple[str, str]] = None
        if any(k in pname for k in bass_keys):
            target = ("F", "4")
        elif any(k in pname for k in alto_keys):
            target = ("C", "3")
        elif any(k in pname for k in treble_keys):
            target = ("G", "2")
        if target is None:
            continue

        clef = attrs.find("clef")
        if clef is not None and (clef.findtext("sign") or "").upper() != "TAB":
            s_el, l_el = clef.find("sign"), clef.find("line")
            if s_el is not None and l_el is not None and (s_el.text != target[0] or l_el.text != target[1]):
                s_el.text, l_el.text = target
                fixed += 1

    if fixed > 0:
        tree.write(musicxml_path, encoding="utf-8", xml_declaration=True)
    return fixed


def hide_redundant_voice2_rests(musicxml_path: Path) -> int:
    """Clean secondary voice clutter in piano MusicXML:
    1. If a voice in a (measure, staff) contains ONLY rests while another voice has actual notes,
       hide all rests in the rest-only voice so no floating whole-measure rests appear above notes.
    2. Hide filler rests in secondary voices (Voice 2 / Voice 6) when primary voice is active.
    """
    if not musicxml_path.exists():
        return 0
    tree = ET.parse(musicxml_path)
    root = tree.getroot()
    hidden = 0
    for part in root.findall("part"):
        for m in part.findall("measure"):
            # Map (staff, voice) -> has_pitched_notes
            voice_has_notes: dict[tuple[str, str], bool] = {}
            staff_voices: dict[str, set[str]] = {}
            for n in m.findall("note"):
                st = (n.findtext("staff") or "1").strip()
                vc = (n.findtext("voice") or "1").strip()
                staff_voices.setdefault(st, set()).add(vc)
                if n.find("rest") is None:
                    voice_has_notes[(st, vc)] = True
                else:
                    voice_has_notes.setdefault((st, vc), False)

            for n in m.findall("note"):
                if n.find("rest") is None:
                    continue
                st = (n.findtext("staff") or "1").strip()
                vc = (n.findtext("voice") or "1").strip()
                voices = sorted(staff_voices.get(st, set()), key=lambda x: int(x) if x.isdigit() else 99)
                if len(voices) < 2:
                    continue
                active_voices = [v for v in voices if voice_has_notes.get((st, v), False)]
                if not active_voices:
                    continue
                # Hide rest if this voice has NO notes at all (floating empty voice) OR is a secondary active voice
                if (not voice_has_notes.get((st, vc), False)) or (vc != active_voices[0]):
                    if n.get("print-object") != "no":
                        n.set("print-object", "no")
                        hidden += 1
    if hidden > 0:
        tree.write(musicxml_path, encoding="utf-8", xml_declaration=True)
    return hidden
