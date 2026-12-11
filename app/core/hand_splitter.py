"""Piano Left/Right Hand separation strategies: AI (PyTorch), Viterbi (DP), and Threshold."""

from __future__ import annotations

import math
import os
import sys
import tempfile
from pathlib import Path

import pretty_midi


def _default_models_dir() -> Path:
    if sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "Nuty" / "models"
    else:
        base = Path.home() / ".cache" / "nuty" / "models"
    return base / "piano_hand_assignment"


DEFAULT_CHECKPOINT_DIR = _default_models_dir()


def _group_chord_slices(
    notes: list[pretty_midi.Note],
    chord_window_sec: float = 0.035,
) -> list[list[pretty_midi.Note]]:
    """Group simultaneous notes (within chord_window_sec) into sorted chord slices."""
    if not notes:
        return []
    sorted_notes = sorted(notes, key=lambda n: (n.start, n.pitch))
    groups: list[list[pretty_midi.Note]] = []
    current: list[pretty_midi.Note] = [sorted_notes[0]]
    for n in sorted_notes[1:]:
        if n.start - current[0].start <= chord_window_sec:
            current.append(n)
        else:
            groups.append(sorted(current, key=lambda x: x.pitch))
            current = [n]
    groups.append(sorted(current, key=lambda x: x.pitch))
    return groups


def _enforce_hand_span(
    rh_part: list[pretty_midi.Note],
    lh_part: list[pretty_midi.Note],
    max_span: int = 12,
) -> tuple[list[pretty_midi.Note], list[pretty_midi.Note]]:
    """Ensure neither hand is assigned an unplayable chord wider than 1 octave."""
    rh = sorted(rh_part, key=lambda n: n.pitch)
    lh = sorted(lh_part, key=lambda n: n.pitch)

    if len(rh) >= 2 and (rh[-1].pitch - rh[0].pitch) > max_span:
        top_rh = rh[-1].pitch
        new_rh = []
        for n in rh:
            if top_rh - n.pitch > max_span:
                if not lh or (n.pitch - lh[0].pitch) <= max_span:
                    lh.append(n)
                else:
                    new_rh.append(n)
            else:
                new_rh.append(n)
        rh = sorted(new_rh, key=lambda n: n.pitch)
        lh = sorted(lh, key=lambda n: n.pitch)

    if len(lh) >= 2 and (lh[-1].pitch - lh[0].pitch) > max_span:
        bot_lh = lh[0].pitch
        new_lh = []
        for n in lh:
            if n.pitch - bot_lh > max_span:
                if not rh or (rh[-1].pitch - n.pitch) <= max_span:
                    rh.append(n)
                else:
                    new_lh.append(n)
            else:
                new_lh.append(n)
        lh = sorted(new_lh, key=lambda n: n.pitch)
        rh = sorted(rh, key=lambda n: n.pitch)

    return rh, lh


def split_hands_threshold(
    notes: list[pretty_midi.Note],
    split_midi: int = 60,
    chord_window_sec: float = 0.035,
    max_span: int = 12,
) -> tuple[list[pretty_midi.Note], list[pretty_midi.Note]]:
    """Pitch-threshold splitter with close-voiced chord preservation and 1-octave hand-span guard."""
    groups = _group_chord_slices(notes, chord_window_sec)
    if not groups:
        return [], []

    rh: list[pretty_midi.Note] = []
    lh: list[pretty_midi.Note] = []
    last_rh_pitch = float(split_midi + 7)
    last_lh_pitch = float(split_midi - 7)

    for group in groups:
        pitches = [n.pitch for n in group]
        low, high = pitches[0], pitches[-1]
        span = high - low

        if low >= split_midi:
            rh_part, lh_part = list(group), []
        elif high < split_midi:
            rh_part, lh_part = [], list(group)
        elif span <= 11:
            center = sum(pitches) / len(pitches)
            dist_rh = abs(center - last_rh_pitch)
            dist_lh = abs(center - last_lh_pitch)
            if center >= split_midi or (abs(center - split_midi) <= 2 and dist_rh <= dist_lh):
                rh_part, lh_part = list(group), []
            else:
                rh_part, lh_part = [], list(group)
        else:
            rh_part = [n for n in group if n.pitch >= split_midi]
            lh_part = [n for n in group if n.pitch < split_midi]

        rh_part, lh_part = _enforce_hand_span(rh_part, lh_part, max_span=max_span)
        rh.extend(rh_part)
        lh.extend(lh_part)
        if rh_part:
            last_rh_pitch = sum(n.pitch for n in rh_part) / len(rh_part)
        if lh_part:
            last_lh_pitch = sum(n.pitch for n in lh_part) / len(lh_part)

    return rh, lh


def _hand_span_cost(pitches: list[int]) -> float:
    if len(pitches) <= 1:
        return 0.0
    span = pitches[-1] - pitches[0]
    count_penalty = max(0, len(pitches) - 5) * 40.0
    if span <= 9:
        return count_penalty
    if span <= 12:
        return count_penalty + (span - 9) * 2.5
    if span <= 14:
        return count_penalty + 7.5 + (span - 12) * 15.0
    return count_penalty + 60.0 + (span - 14) * 25.0


def split_hands_viterbi(
    notes: list[pretty_midi.Note],
    split_midi: int = 60,
    chord_window_sec: float = 0.035,
) -> tuple[list[pretty_midi.Note], list[pretty_midi.Note]]:
    """Ergonomic dynamic-programming (Viterbi) piano hand separator."""
    groups = _group_chord_slices(notes, chord_window_sec)
    if not groups:
        return [], []

    all_candidates: list[list[tuple[int, float | None, float | None, float]]] = []
    slice_times: list[float] = []

    for group in groups:
        slice_times.append(group[0].start)
        pitches = [n.pitch for n in group]
        k = len(pitches)
        cands: list[tuple[int, float | None, float | None, float]] = []

        for s in range(k + 1):
            lh_p = pitches[:s]
            rh_p = pitches[s:]
            cost = _hand_span_cost(lh_p) + _hand_span_cost(rh_p)

            if lh_p:
                lh_c = sum(lh_p) / len(lh_p)
                if lh_c > split_midi + 2:
                    cost += (lh_c - (split_midi + 2)) * 0.65
                if lh_p[-1] > split_midi + 12:
                    cost += (lh_p[-1] - (split_midi + 12)) * 1.5
            else:
                lh_c = None

            if rh_p:
                rh_c = sum(rh_p) / len(rh_p)
                if rh_c < split_midi - 2:
                    cost += ((split_midi - 2) - rh_c) * 0.65
                if rh_p[0] < split_midi - 12:
                    cost += ((split_midi - 12) - rh_p[0]) * 1.5
            else:
                rh_c = None

            cands.append((s, lh_c, rh_c, cost))

        all_candidates.append(cands)

    n_slices = len(groups)
    dp: list[list[tuple[float, int, float, float]]] = []
    init_lh = float(split_midi - 9)
    init_rh = float(split_midi + 9)
    row0 = []
    for s, lh_c, rh_c, em_cost in all_candidates[0]:
        c_lh = lh_c if lh_c is not None else init_lh
        c_rh = rh_c if rh_c is not None else init_rh
        start_bias = 0.0
        if lh_c is not None:
            start_bias += abs(lh_c - init_lh) * 0.15
        if rh_c is not None:
            start_bias += abs(rh_c - init_rh) * 0.15
        row0.append((em_cost + start_bias, -1, c_lh, c_rh))
    dp.append(row0)

    for t in range(1, n_slices):
        dt = max(0.04, slice_times[t] - slice_times[t - 1])
        speed_weight = min(2.2, 0.35 / math.sqrt(dt))
        prev_row = dp[t - 1]
        curr_row = []

        for s, lh_c, rh_c, em_cost in all_candidates[t]:
            best_cost = float("inf")
            best_prev = 0
            best_lh = init_lh
            best_rh = init_rh

            for j, (prev_cost, _, prev_lh, prev_rh) in enumerate(prev_row):
                trans = 0.0
                new_lh = prev_lh
                new_rh = prev_rh

                if lh_c is not None:
                    jump = abs(lh_c - prev_lh)
                    trans += jump * speed_weight
                    if jump > 12:
                        trans += (jump - 12) * 0.8
                    new_lh = lh_c

                if rh_c is not None:
                    jump = abs(rh_c - prev_rh)
                    trans += jump * speed_weight
                    if jump > 12:
                        trans += (jump - 12) * 0.8
                    new_rh = rh_c

                if new_lh > new_rh:
                    trans += (new_lh - new_rh) * 2.5

                total = prev_cost + em_cost + trans
                if total < best_cost:
                    best_cost = total
                    best_prev = j
                    best_lh = new_lh
                    best_rh = new_rh

            curr_row.append((best_cost, best_prev, best_lh, best_rh))
        dp.append(curr_row)

    best_last = min(range(len(dp[-1])), key=lambda i: dp[-1][i][0])
    chosen_splits = [0] * n_slices
    idx = best_last
    for t in range(n_slices - 1, -1, -1):
        chosen_splits[t] = all_candidates[t][idx][0]
        idx = dp[t][idx][1]

    rh: list[pretty_midi.Note] = []
    lh: list[pretty_midi.Note] = []
    for group, s in zip(groups, chosen_splits):
        lh.extend(group[:s])
        rh.extend(group[s:])

    return rh, lh


def split_hands_ai(
    midi_path: Path,
    device: str = "auto",
    checkpoint_dir: Path | None = None,
) -> tuple[list[pretty_midi.Note], list[pretty_midi.Note], dict]:
    """AI piano hand separation using PyTorch BiLSTM + Transformer ensemble."""
    from piano_hand_assignment import HandAssigner

    ckpt_dir = checkpoint_dir or DEFAULT_CHECKPOINT_DIR
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    assigner = HandAssigner(
        device=device,
        checkpoint_dir=ckpt_dir,
    )

    with tempfile.TemporaryDirectory(prefix="nuty_hands_") as tmp:
        out_mid = Path(tmp) / "assigned.mid"
        stats = assigner.assign_file(midi_path, out_mid)
        pm = pretty_midi.PrettyMIDI(str(out_mid))

    rh: list[pretty_midi.Note] = []
    lh: list[pretty_midi.Note] = []
    for inst in pm.instruments:
        name = (inst.name or "").lower()
        if "left" in name:
            lh.extend(inst.notes)
        elif "right" in name:
            rh.extend(inst.notes)
        else:
            for n in inst.notes:
                (rh if n.pitch >= 60 else lh).append(n)

    return rh, lh, stats
