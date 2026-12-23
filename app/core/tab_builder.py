"""Viterbi fretboard optimizer & MusicXML tablature builder for Guitar (6-str) and Bass (4-str)."""

from __future__ import annotations

import copy
import itertools
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Optional


# String definitions ordered by MusicXML <string> number (1 = highest pitch string).
# Each entry: (string_num, step, alter, octave, midi_pitch)
GUITAR_STRINGS = [
    (1, "E", 0, 4, 64),
    (2, "B", 0, 3, 59),
    (3, "G", 0, 3, 55),
    (4, "D", 0, 3, 50),
    (5, "A", 0, 2, 45),
    (6, "E", 0, 2, 40),
]

GUITAR_STRINGS_DROP_D = [
    (1, "E", 0, 4, 64),
    (2, "B", 0, 3, 59),
    (3, "G", 0, 3, 55),
    (4, "D", 0, 3, 50),
    (5, "A", 0, 2, 45),
    (6, "D", 0, 2, 38),
]

BASS_STRINGS = [
    (1, "G", 0, 2, 43),
    (2, "D", 0, 2, 38),
    (3, "A", 0, 1, 33),
    (4, "E", 0, 1, 28),
]

_STEP_TO_PC = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}


def _note_elem_to_midi(note_el: ET.Element) -> Optional[int]:
    pitch_el = note_el.find("pitch")
    if pitch_el is None:
        return None
    step = (pitch_el.findtext("step") or "").strip().upper()
    oct_txt = (pitch_el.findtext("octave") or "").strip()
    alt_txt = (pitch_el.findtext("alter") or "0").strip()
    if step not in _STEP_TO_PC or not oct_txt.lstrip("-").isdigit():
        return None
    try:
        alter = int(round(float(alt_txt)))
    except ValueError:
        alter = 0
    return (int(oct_txt) + 1) * 12 + _STEP_TO_PC[step] + alter


def _candidate_positions_for_pitch(
    midi_pitch: int,
    strings: list[tuple[int, str, int, int, int]],
    max_fret: int,
) -> list[tuple[int, int]]:
    """Return all playable (string_num, fret) pairs for a MIDI pitch (auto octave-clamped)."""
    low_open = strings[-1][4]
    high_max = strings[0][4] + max_fret
    p = midi_pitch
    while p < low_open:
        p += 12
    while p > high_max:
        p -= 12

    cands = []
    for s_num, _, _, _, open_midi in strings:
        fret = p - open_midi
        if 0 <= fret <= max_fret:
            cands.append((s_num, fret))
    return cands or [(strings[-1][0], 0)]


def _candidate_chords(
    pitches: list[int],
    strings: list[tuple[int, str, int, int, int]],
    max_fret: int,
) -> list[list[tuple[int, int]]]:
    """Generate playable fretboard fingerings for a simultaneous chord slice."""
    n_strings = len(strings)
    # Limit simultaneous notes to number of physical strings (keep outer/salient notes)
    trimmed = pitches[:n_strings]
    per_note = [_candidate_positions_for_pitch(p, strings, max_fret) for p in trimmed]

    valid: list[tuple[float, list[tuple[int, int]]]] = []
    for combo in itertools.product(*per_note):
        used_strings = {s for s, _ in combo}
        if len(used_strings) != len(combo):
            continue  # Cannot play 2 notes on the same string simultaneously
        fretted = [f for _, f in combo if f > 0]
        if fretted and (max(fretted) - min(fretted)) > 4:
            continue  # Unplayable finger stretch (> 4 frets)
        avg_f = sum(fretted) / len(fretted) if fretted else 0.0
        span = (max(fretted) - min(fretted)) if len(fretted) >= 2 else 0.0
        cost = 0.25 * avg_f + 0.6 * span
        valid.append((cost, list(combo)))

    if valid:
        valid.sort(key=lambda x: x[0])
        return [c for _, c in valid[:16]]

    # Relaxed fallback (allow wider span or greedy distinct strings)
    greedy: list[tuple[int, int]] = []
    used: set[int] = set()
    for cands in per_note:
        chosen = None
        for s, f in sorted(cands, key=lambda sf: sf[1]):
            if s not in used:
                chosen = (s, f)
                used.add(s)
                break
        if chosen is None:
            chosen = min(cands, key=lambda sf: sf[1])
        greedy.append(chosen)
    return [greedy]


def _viterbi_fretboard(
    slices: list[list[int]],
    strings: list[tuple[int, str, int, int, int]],
    max_fret: int,
) -> list[list[tuple[int, int]]]:
    """Choose ergonomic (string, fret) assignments across all slices using Viterbi DP."""
    if not slices:
        return []

    all_cands = [_candidate_chords(pitches, strings, max_fret) for pitches in slices]

    def _state_cost(fingering: list[tuple[int, int]]) -> float:
        fretted = [f for _, f in fingering if f > 0]
        if not fretted:
            return 0.0
        avg_f = sum(fretted) / len(fretted)
        span = (max(fretted) - min(fretted)) if len(fretted) >= 2 else 0.0
        high_pen = max(0.0, avg_f - 12.0) * 1.2
        return 0.22 * avg_f + 0.5 * span + high_pen

    def _center_fret(fingering: list[tuple[int, int]]) -> float:
        fretted = [f for _, f in fingering if f > 0]
        return (sum(fretted) / len(fretted)) if fretted else 0.0

    def _trans_cost(prev_f: list[tuple[int, int]], cur_f: list[tuple[int, int]]) -> float:
        c1 = _center_fret(prev_f)
        c2 = _center_fret(cur_f)
        # Moving to/from an open string (0) is cheap
        if c1 == 0.0 or c2 == 0.0:
            return 0.15 * abs(c2 - c1)
        return 0.65 * abs(c2 - c1)

    dp: list[list[float]] = [[_state_cost(c) for c in all_cands[0]]]
    back: list[list[int]] = [[-1] * len(all_cands[0])]

    for t in range(1, len(all_cands)):
        prev_cands = all_cands[t - 1]
        cur_cands = all_cands[t]
        dp_t: list[float] = []
        back_t: list[int] = []
        for c in cur_cands:
            sc = _state_cost(c)
            best_val = float("inf")
            best_idx = 0
            for j, pc in enumerate(prev_cands):
                val = dp[t - 1][j] + _trans_cost(pc, c) + sc
                if val < best_val:
                    best_val = val
                    best_idx = j
            dp_t.append(best_val)
            back_t.append(best_idx)
        dp.append(dp_t)
        back.append(back_t)

    # Backtrack optimal path
    best_last = min(range(len(dp[-1])), key=lambda i: dp[-1][i])
    path_idx = [best_last]
    for t in range(len(all_cands) - 1, 0, -1):
        path_idx.append(back[t][path_idx[-1]])
    path_idx.reverse()

    return [all_cands[t][idx] for t, idx in enumerate(path_idx)]


def _get_part_clef_octave_shift(part_el: ET.Element) -> int:
    """Read <clef-octave-change> on measure 1 (e.g. -1 for 8vb) -> semitone offset to concert pitch."""
    m1 = part_el.find("measure")
    if m1 is None:
        return 0
    txt = m1.findtext("attributes/clef/clef-octave-change")
    if txt and txt.strip().lstrip("-").isdigit():
        return int(txt.strip()) * 12
    return 0


def _detect_guitar_drop_d(part_el: ET.Element) -> bool:
    """Return True if guitar pitches contain low D2 (38) or Eb2 (39) without lower bass notes."""
    oct_shift = _get_part_clef_octave_shift(part_el)
    pitches = []
    for n in part_el.findall(".//note"):
        mp = _note_elem_to_midi(n)
        if mp is not None:
            pitches.append(mp + oct_shift)
    if not pitches:
        return False
    low_d_hits = sum(1 for p in pitches if p in (38, 39))
    below_d = sum(1 for p in pitches if p < 38)
    return low_d_hits >= 1 and below_d == 0


def _convert_part_to_tab(
    part_el: ET.Element,
    strings: list[tuple[int, str, int, int, int]],
    max_fret: int,
    tuning_label: str = "",
) -> None:
    """Transform a MusicXML <part> element in-place into a playable TAB staff."""
    oct_shift = _get_part_clef_octave_shift(part_el)

    # 1. Collect all simultaneous note slices across all measures
    note_slices: list[list[ET.Element]] = []
    pitch_slices: list[list[int]] = []

    for measure in part_el.findall("measure"):
        cur_els: list[ET.Element] = []
        cur_pitches: list[int] = []
        for ch in list(measure):
            if ch.tag != "note":
                if cur_els:
                    note_slices.append(cur_els)
                    pitch_slices.append(cur_pitches)
                    cur_els, cur_pitches = [], []
                continue
            midi_p = _note_elem_to_midi(ch)
            if midi_p is None:
                if cur_els:
                    note_slices.append(cur_els)
                    pitch_slices.append(cur_pitches)
                    cur_els, cur_pitches = [], []
                continue
            concert_p = midi_p + oct_shift
            if ch.find("chord") is not None and cur_els:
                cur_els.append(ch)
                cur_pitches.append(concert_p)
            else:
                if cur_els:
                    note_slices.append(cur_els)
                    pitch_slices.append(cur_pitches)
                cur_els = [ch]
                cur_pitches = [concert_p]
        if cur_els:
            note_slices.append(cur_els)
            pitch_slices.append(cur_pitches)

    fingerings = _viterbi_fretboard(pitch_slices, strings, max_fret)

    # 2. Annotate every pitched note with <notations><technical><string> & <fret>
    for el_slice, fing_slice in zip(note_slices, fingerings):
        for note_el, (s_num, fret) in zip(el_slice, fing_slice):
            notations = note_el.find("notations")
            if notations is None:
                notations = ET.SubElement(note_el, "notations")
            tech = notations.find("technical")
            if tech is None:
                tech = ET.SubElement(notations, "technical")
            else:
                for old in list(tech):
                    if old.tag in ("string", "fret"):
                        tech.remove(old)
            ET.SubElement(tech, "string").text = str(s_num)
            ET.SubElement(tech, "fret").text = str(fret)

    # 3. Replace clef with TAB and add <staff-details> + <staff-tuning> on measure 1
    n_lines = len(strings)
    for m_idx, measure in enumerate(part_el.findall("measure")):
        attrs = measure.find("attributes")
        if attrs is None:
            if m_idx == 0:
                attrs = ET.Element("attributes")
                measure.insert(0, attrs)
            else:
                continue

        # Remove key signatures from TAB staff (standard TAB convention)
        for key_el in list(attrs.findall("key")):
            attrs.remove(key_el)

        # Replace clefs with TAB clef
        clefs = attrs.findall("clef")
        if m_idx == 0:
            for c in clefs:
                attrs.remove(c)
            tab_clef = ET.SubElement(attrs, "clef")
            ET.SubElement(tab_clef, "sign").text = "TAB"
            ET.SubElement(tab_clef, "line").text = "5"

            # Remove any existing staff-details and add guitar/bass tuning
            for sd in list(attrs.findall("staff-details")):
                attrs.remove(sd)
            sd = ET.SubElement(attrs, "staff-details")
            ET.SubElement(sd, "staff-lines").text = str(n_lines)
            # In MusicXML, staff-tuning line="1" is the LOWEST pitch string!
            for line_idx, (_, step, alter, octave, _) in enumerate(reversed(strings), start=1):
                st = ET.SubElement(sd, "staff-tuning", {"line": str(line_idx)})
                ET.SubElement(st, "tuning-step").text = step
                if alter != 0:
                    ET.SubElement(st, "tuning-alter").text = str(alter)
                ET.SubElement(st, "tuning-octave").text = str(octave)

            if tuning_label:
                direction = ET.Element("direction", {"placement": "above"})
                dt = ET.SubElement(direction, "direction-type")
                words = ET.SubElement(dt, "words", {"font-style": "italic", "font-size": "10"})
                words.text = tuning_label
                ins_idx = list(measure).index(attrs) + 1
                measure.insert(ins_idx, direction)
        else:
            for c in clefs:
                attrs.remove(c)


def apply_tablature_to_musicxml(
    musicxml_path: Path,
    instrument_name: str,
    tab_mode: str = "notation",
) -> None:
    """Apply tablature ('tab' or 'both') to a Guitar or Bass MusicXML file in-place (with auto Drop D detection)."""
    mode = (tab_mode or "notation").strip().lower()
    if mode not in ("tab", "both"):
        return

    tree = ET.parse(musicxml_path)
    root = tree.getroot()
    parts = root.findall("part")
    part_list = root.find("part-list")
    if not parts or part_list is None:
        return

    p1 = parts[0]
    tuning_label = ""
    if instrument_name == "guitar":
        if _detect_guitar_drop_d(p1):
            strings, max_fret = GUITAR_STRINGS_DROP_D, 22
            tuning_label = "Strojenie: Drop D (D-A-D-G-B-E)"
        else:
            strings, max_fret = GUITAR_STRINGS, 22
        part_label = "Guitar"
    elif instrument_name == "bass":
        strings, max_fret = BASS_STRINGS, 20
        part_label = "Bass"
    else:
        return

    if mode == "tab":
        _convert_part_to_tab(p1, strings, max_fret, tuning_label=tuning_label)
    elif mode == "both":
        # Duplicate P1 as P2 (TAB staff) directly below standard notation P1
        p2 = copy.deepcopy(p1)
        p2_id = "P2"
        p2.set("id", p2_id)
        # Strip duplicate tempo markings from P2 so BPM only displays once above P1
        for m in p2.findall("measure"):
            for d in list(m.findall("direction")):
                if d.find(".//metronome") is not None:
                    m.remove(d)
        _convert_part_to_tab(p2, strings, max_fret, tuning_label=tuning_label)
        root.append(p2)

        sp1 = part_list.find("score-part")
        if sp1 is not None:
            sp2 = copy.deepcopy(sp1)
            sp2.set("id", p2_id)
            for tag in ("part-name", "part-abbreviation"):
                el = sp2.find(tag)
                if el is not None:
                    el.text = f"{part_label} TAB"
                    el.set("print-object", "no")
            for si in sp2.findall("score-instrument"):
                old_id = si.get("id", "")
                if old_id:
                    si.set("id", f"{p2_id}-I1")
            for mi in sp2.findall("midi-instrument"):
                mi.set("id", f"{p2_id}-I1")
                ch = mi.find("midi-channel")
                if ch is not None:
                    ch.text = "2"

            # Group P1 + P2 with a clean bracket
            pg_start = ET.Element("part-group", {"type": "start", "number": "1"})
            ET.SubElement(pg_start, "group-symbol").text = "bracket"
            ET.SubElement(pg_start, "group-barline").text = "yes"
            pg_stop = ET.Element("part-group", {"type": "stop", "number": "1"})

            sp1_idx = list(part_list).index(sp1)
            part_list.insert(sp1_idx, pg_start)
            part_list.insert(sp1_idx + 2, sp2)
            part_list.insert(sp1_idx + 3, pg_stop)

    tree.write(musicxml_path, encoding="utf-8", xml_declaration=True)
