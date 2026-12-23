"""Beat-this rhythm analysis, beat-anchored syncopation-safe warping, swing detection, per-beat triplets, and tempo changes."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Callable, Optional

import numpy as np


def _regularize_beats(beats: np.ndarray) -> np.ndarray:
    """Remove double-triggered beat peaks (< 0.65 * median IBI) from raw beat-this output."""
    if len(beats) < 4:
        return beats
    beats = np.sort(beats)
    diffs = np.diff(beats)
    valid = diffs[(diffs >= 0.22) & (diffs <= 1.50)]
    if len(valid) < 2:
        return beats
    med = float(np.median(valid))
    min_gap = 0.65 * med
    cleaned = [float(beats[0])]
    for b in beats[1:]:
        if float(b) - cleaned[-1] >= min_gap:
            cleaned.append(float(b))
    return np.asarray(cleaned, dtype=float)


def _regularize_downbeats(downbeats: np.ndarray, med_ibi: float) -> np.ndarray:
    """Remove duplicate/double-triggered downbeat peaks closer than 1.5 * med_ibi."""
    if len(downbeats) < 2:
        return downbeats
    dbs = np.sort(downbeats)
    min_gap = max(0.35, 1.45 * med_ibi)
    cleaned = [float(dbs[0])]
    for d in dbs[1:]:
        if float(d) - cleaned[-1] >= min_gap:
            cleaned.append(float(d))
    return np.asarray(cleaned, dtype=float)


def _subdivide_beats_2x(beats: np.ndarray) -> np.ndarray:
    """Insert exact midpoints between consecutive beats (used when beat-this tracks half-notes in fast 4/4)."""
    if len(beats) < 2:
        return beats
    out = np.empty(len(beats) * 2 - 1, dtype=float)
    out[0::2] = beats
    out[1::2] = 0.5 * (beats[:-1] + beats[1:])
    return out


def analyze_audio_rhythm(
    audio_path: Optional[Path],
    notes: list,
    device: str = "auto",
    cached_rhythm: Optional[dict] = None,
) -> dict[str, object]:
    """Analyze audio via beat-this (ISMIR 2024) for meter, BPM, beats/downbeats, anacrusis, rubato, tempo changes, and rit.

    If `cached_rhythm` already contains 'beats' and 'downbeats', reuses them without invoking the neural network.
    """
    result: dict[str, object] = {
        "time_sig": None,
        "bpm": None,
        "anacrusis_pad_sec": 0.0,
        "beats": [],
        "downbeats": [],
        "beats_per_bar": 4,
        "is_rubato": False,
        "tempo_changes": [],
        "rit_measure": None,
    }
    if not notes:
        return result

    beats_arr: Optional[np.ndarray] = None
    downbeats_arr: Optional[np.ndarray] = None

    if cached_rhythm and cached_rhythm.get("beats"):
        beats_arr = np.asarray(cached_rhythm["beats"], dtype=float)
        downbeats_arr = np.asarray(cached_rhythm.get("downbeats") or [], dtype=float)
    elif audio_path is not None and Path(audio_path).exists():
        from app.core.score_polish import free_gpu_memory

        try:
            import soundfile as sf
            import torch
            from beat_this.inference import Audio2Beats

            data, sr = sf.read(str(audio_path), dtype="float32")
            if data.ndim == 2:
                data = data.mean(axis=1)

            bt_device = ("cuda" if torch.cuda.is_available() else "cpu") if (device == "auto" or not device) else device
            try:
                tracker = Audio2Beats(checkpoint_path="final0", device=bt_device, dbn=False)
                beats_raw, dbs_raw = tracker(data, sr)
            except Exception:
                if bt_device != "cpu":
                    free_gpu_memory()
                    tracker = Audio2Beats(checkpoint_path="final0", device="cpu", dbn=False)
                    beats_raw, dbs_raw = tracker(data, sr)
                else:
                    raise
            del tracker
            free_gpu_memory()
            beats_arr = np.asarray(beats_raw, dtype=float)
            downbeats_arr = np.asarray(dbs_raw, dtype=float)
        except Exception:
            free_gpu_memory()
            return result
    else:
        return result

    if beats_arr is None or len(beats_arr) < 4:
        return result

    # Regularize raw beat-this peaks FIRST (eliminates 40-80ms double triggers from dbn=False!)
    beats_arr = _regularize_beats(beats_arr)
    if len(beats_arr) < 4:
        return result

    ibi = np.diff(beats_arr)
    ibi_valid = ibi[(ibi >= 0.22) & (ibi <= 1.5)]
    if len(ibi_valid) == 0:
        return result

    med_ibi = float(np.median(ibi_valid))
    if downbeats_arr is not None and len(downbeats_arr) >= 2:
        downbeats_arr = _regularize_downbeats(downbeats_arr, med_ibi)
    bpm = 60.0 / med_ibi
    halved_or_doubled = 0
    while bpm < 58.0:
        bpm *= 2.0
        halved_or_doubled += 1
    while bpm > 195.0:
        bpm /= 2.0
        halved_or_doubled -= 1

    if halved_or_doubled > 0:
        for _ in range(halved_or_doubled):
            beats_arr = _subdivide_beats_2x(beats_arr)
            med_ibi *= 0.5
    elif halved_or_doubled < 0:
        beats_arr = beats_arr[:: (2 ** (-halved_or_doubled))]
        med_ibi *= (2 ** (-halved_or_doubled))

    result["bpm"] = float(bpm)

    # Estimate meter from downbeat spacing
    beats_per_bar = 4
    meter_agreement = 0.0
    if downbeats_arr is not None and len(downbeats_arr) >= 3:
        db_diffs = np.diff(downbeats_arr)
        ratios = db_diffs / max(med_ibi, 1e-4)
        valid_ratios = ratios[(ratios >= 1.7) & (ratios <= 6.4)]
        if len(valid_ratios) >= 2:
            rounded = [int(round(r)) for r in valid_ratios]
            counts: dict[int, int] = {}
            for r in rounded:
                counts[r] = counts.get(r, 0) + 1
            best_bpb, best_cnt = max(counts.items(), key=lambda x: x[1])
            total_bars = len(rounded)
            share = best_cnt / total_bars
            meter_agreement = share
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
                    beats_arr = _subdivide_beats_2x(beats_arr)
                    med_ibi *= 0.5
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

    result["beats_per_bar"] = beats_per_bar
    result["beats"] = [float(x) for x in beats_arr]
    result["downbeats"] = [float(x) for x in (downbeats_arr if downbeats_arr is not None else [])]

    # Detect rubato vs steady pulse from IBI stability
    ibi_final = np.diff(beats_arr)
    ibi_final = ibi_final[(ibi_final >= 0.15) & (ibi_final <= 1.8)]
    if len(ibi_final) >= 8:
        q10, q50, q90 = np.percentile(ibi_final, [10, 50, 90])
        spread = (q90 - q10) / max(float(q50), 1e-4)
        cv = float(np.std(ibi_final) / max(float(np.mean(ibi_final)), 1e-4))
        result["is_rubato"] = bool((spread > 0.36 and cv > 0.14) or (result["time_sig"] is None and spread > 0.28))

    # Detect pickup bar (anacrusis)
    if downbeats_arr is not None and len(downbeats_arr) >= 2:
        first_note_t = min(float(n.start) for n in notes)
        after_dbs = downbeats_arr[downbeats_arr >= first_note_t - 0.08]
        if len(after_dbs) > 0:
            first_db = float(after_dbs[0])
            pickup_sec = first_db - first_note_t
            beat_sec = 60.0 / bpm
            bar_q = 3.0 if result["time_sig"] == "6/8" else float(beats_per_bar)
            bar_sec = bar_q * beat_sec
            if 0.22 * beat_sec < pickup_sec < 0.88 * bar_sec:
                pickup_q = round((pickup_sec / beat_sec) * 2.0) / 2.0
                if 0.25 <= pickup_q < bar_q:
                    result["anacrusis_pad_sec"] = (bar_q - pickup_q) * beat_sec

    # Detect sustained mid-piece tempo changes (>= 12 BPM for >= 4 consecutive bars) & end rit.
    bpb_step = max(2, beats_per_bar)
    if len(beats_arr) >= bpb_step * 8:
        bar_bpms: list[float] = []
        for b_idx in range(0, len(beats_arr) - bpb_step, bpb_step):
            dur = float(beats_arr[b_idx + bpb_step] - beats_arr[b_idx])
            if dur > 0.4:
                bar_bpms.append(60.0 * bpb_step / dur)
        if len(bar_bpms) >= 8:
            # Smooth 3-bar rolling median
            smooth = [
                float(np.median(bar_bpms[max(0, i - 1): min(len(bar_bpms), i + 2)]))
                for i in range(len(bar_bpms))
            ]
            tempo_changes: list[tuple[int, int]] = []
            cur_ref = float(bpm)
            i = 6
            while i <= len(smooth) - 7:
                window = smooth[i: i + 6]
                w_med = float(np.median(window))
                ratio = w_med / max(cur_ref, 1.0)
                # Ignore beat-tracker metric octave/triplet jumps (0.5x, 0.67x, 0.75x, 1.33x, 1.5x, 2.0x)
                is_tracker_jump = any(abs(ratio - m) < 0.08 for m in (0.5, 0.667, 0.75, 1.333, 1.5, 2.0))
                if (
                    not is_tracker_jump
                    and abs(w_med - cur_ref) >= 18.0
                    and all(abs(x - cur_ref) >= 14.0 for x in window)
                ):
                    new_bpm_int = int(round(max(40.0, min(210.0, w_med))))
                    if abs(new_bpm_int - round(cur_ref)) >= 18:
                        tempo_changes.append((i + 1, new_bpm_int))
                        cur_ref = float(new_bpm_int)
                        i += 6
                        continue
                i += 1
            result["tempo_changes"] = tempo_changes

            # Check for final ritardando (last 2-4 bars clearly decelerating >= 16% vs preceding 4 bars)
            if len(bar_bpms) >= 6:
                pre_avg = float(np.median(bar_bpms[-6:-2]))
                tail = bar_bpms[-3:]
                if pre_avg > 45.0 and tail[-1] <= pre_avg * 0.84 and tail[-1] < tail[0] * 0.94:
                    result["rit_measure"] = max(2, len(bar_bpms) - 2)

    return result


def build_beat_anchored_warp(
    beats: list[float],
    downbeats: list[float],
    notes: list,
    target_bpm: float,
    beats_per_bar: int = 4,
    trim_silence: bool = True,
    anacrusis_pad_sec: float = 0.0,
) -> tuple[Callable[[float], float], float]:
    """Build a piecewise-linear warp anchored to beat-this audio beats (preserves syncopations & off-beats!).

    Applies a tiny onset-delay alignment (<= 40ms) so human/model latency snaps cleanly onto beats
    without ever pulling off-beat syncopations onto the beat.
    """
    beats_arr = np.asarray(beats, dtype=float)
    target_beat_sec = 60.0 / max(target_bpm, 40.0)

    if len(beats_arr) < 4 or not notes:
        t0 = min(float(n.start) for n in notes) if (notes and trim_silence) else 0.0
        pad = anacrusis_pad_sec if trim_silence else 0.0
        return (lambda t: max(0.0, t - t0) + pad), target_bpm

    # 1. Measure fine onset-delay offset (<= 40 ms) from notes close to beat-this beats
    onsets = np.asarray(sorted(float(n.start) for n in notes), dtype=float)
    nearest_errs: list[float] = []
    idx = np.searchsorted(beats_arr, onsets)
    for t_n, bi in zip(onsets, idx):
        best_e = None
        for cand in (bi - 1, bi):
            if 0 <= cand < len(beats_arr):
                e = float(t_n - beats_arr[cand])
                if best_e is None or abs(e) < abs(best_e):
                    best_e = e
        if best_e is not None and abs(best_e) <= 0.065:
            nearest_errs.append(best_e)

    onset_delay = 0.0
    if len(nearest_errs) >= 8:
        med_err = float(np.median(nearest_errs))
        if abs(med_err) <= 0.045:
            onset_delay = med_err

    shifted_beats = beats_arr + onset_delay

    # 2. Anchor beat 0 cleanly so downbeats land on measure boundaries
    first_note_t = float(onsets[0])
    # Find the beat index closest to first_note_t (or first downbeat)
    db_arr = np.asarray(downbeats, dtype=float) + onset_delay if downbeats else np.array([], dtype=float)

    if trim_silence:
        # Pick reference beat: if a downbeat sits right at or slightly after first_note_t
        if len(db_arr) > 0:
            after_dbs = db_arr[db_arr >= first_note_t - 0.10]
            if len(after_dbs) > 0:
                first_db = float(after_dbs[0])
                # Find nearest beat index to first_db
                db_beat_idx = int(np.argmin(np.abs(shifted_beats - first_db)))
                # How many beats before first_db does first_note_t start?
                lead_beats = (first_db - first_note_t) / max(float(np.median(np.diff(shifted_beats))), 0.2)
                if lead_beats <= 0.22:
                    # Starts right on downbeat -> beat db_beat_idx maps to musical beat 0.0!
                    anchor_idx = db_beat_idx
                    base_musical_beat = 0.0
                elif lead_beats < beats_per_bar - 0.15:
                    # True pickup (anacrusis) -> first_db maps to beat 0 of measure 2 (= beats_per_bar)!
                    anchor_idx = db_beat_idx
                    base_musical_beat = float(beats_per_bar)
                else:
                    # More than a bar before first_db: align to nearest beat <= first_note_t
                    anchor_idx = int(np.argmin(np.abs(shifted_beats - first_note_t)))
                    base_musical_beat = 0.0
            else:
                anchor_idx = int(np.argmin(np.abs(shifted_beats - first_note_t)))
                base_musical_beat = 0.0
        else:
            anchor_idx = int(np.argmin(np.abs(shifted_beats - first_note_t)))
            base_musical_beat = 0.0
    else:
        anchor_idx = 0
        base_musical_beat = max(0.0, float(shifted_beats[0]) / target_beat_sec)

    musical_targets = (np.arange(len(shifted_beats), dtype=float) - anchor_idx + base_musical_beat) * target_beat_sec

    # Extrapolate cleanly before beat 0 and after last beat using local median beat spacing
    med_step = float(np.median(np.diff(shifted_beats)))
    pre_beats = []
    pre_targets = []
    t_b = float(shifted_beats[0])
    m_b = float(musical_targets[0])
    while t_b > -2.0 and m_b > -target_beat_sec * 4:
        t_b -= med_step
        m_b -= target_beat_sec
        pre_beats.append(t_b)
        pre_targets.append(m_b)
    pre_beats.reverse()
    pre_targets.reverse()

    post_beats = []
    post_targets = []
    t_end = float(max(n.end for n in notes)) + 2.0
    t_b = float(shifted_beats[-1])
    m_b = float(musical_targets[-1])
    while t_b < t_end:
        t_b += med_step
        m_b += target_beat_sec
        post_beats.append(t_b)
        post_targets.append(m_b)

    src_grid = np.concatenate([pre_beats, shifted_beats, post_beats])
    dst_grid = np.concatenate([pre_targets, musical_targets, post_targets])

    def _warp(t: float) -> float:
        return max(0.0, float(np.interp(t, src_grid, dst_grid)))

    return _warp, float(round(target_bpm))


def estimate_global_downbeat_offset(
    pll_warp: Callable[[float], float],
    downbeats: list[float],
    first_note_sec: float,
    target_bpm: float,
    beats_per_bar: int = 4,
) -> tuple[float, float]:
    """Vote across ALL regularized beat-this downbeats on the smooth PLL axis for a single global pickup offset.

    Never distorts internal beats! Returns (pad_sec, concentration_R).
    Only returns a non-zero pickup pad when downbeats strongly agree across the whole track (R >= 0.50).
    """
    if not downbeats or len(downbeats) < 4 or target_bpm <= 0 or beats_per_bar < 2:
        return 0.0, 0.0

    beat_sec = 60.0 / target_bpm
    bar_beats = float(beats_per_bar)
    phases: list[float] = []
    for db in downbeats:
        if db < first_note_sec - 0.12:
            continue
        b_pos = pll_warp(db) / beat_sec
        phases.append(b_pos % bar_beats)

    if len(phases) < 4:
        return 0.0, 0.0

    angles = np.asarray([2.0 * math.pi * (p / bar_beats) for p in phases], dtype=float)
    mean_vec = np.mean(np.exp(1j * angles))
    concentration = float(np.abs(mean_vec))
    if concentration < 0.50:
        return 0.0, concentration

    mean_angle = float(np.angle(mean_vec))
    if mean_angle < 0.0:
        mean_angle += 2.0 * math.pi
    phi_beats = (mean_angle / (2.0 * math.pi)) * bar_beats
    # Snap to nearest half-beat
    phi_snap = round(phi_beats * 2.0) / 2.0
    if phi_snap <= 0.25 or phi_snap >= bar_beats - 0.25:
        return 0.0, concentration

    # First note precedes the voted downbeat by phi_snap beats -> pad pickup measure cleanly
    pad_beats = bar_beats - phi_snap
    return pad_beats * beat_sec, concentration


def detect_swing(starts_beats: list[float]) -> tuple[bool, float]:
    """Detect whether a track uses swung 8th notes (2:1 or ~60:40 ratio) from fractional beat positions.

    Returns (is_swing, estimated_swing_ratio).
    """
    if len(starts_beats) < 24:
        return False, 0.5

    fracs = [b - math.floor(b + 1e-6) for b in starts_beats]
    swung_hits = [f for f in fracs if 0.57 <= f <= 0.74]
    straight_hits = [f for f in fracs if 0.42 <= f <= 0.55]
    first16_hits = [f for f in fracs if 0.18 <= f <= 0.34]

    n_swung = len(swung_hits)
    n_straight = len(straight_hits)
    n_first16 = len(first16_hits)

    # True swing: off-beats cluster strongly in [0.57, 0.74], while straight 0.50 and 0.25 are sparse
    if n_swung >= 14 and n_swung > 1.75 * max(1, n_straight) and n_swung > 1.8 * max(1, n_first16):
        ratio = float(np.median(swung_hits))
        return True, max(0.58, min(0.71, ratio))
    return False, 0.5


def unswing_beat(b: float, swing_ratio: float = 0.66) -> float:
    """Map swung off-beat position (`swing_ratio`) cleanly to straight 0.50 while preserving integer beats."""
    base = math.floor(b + 1e-6)
    frac = b - base
    if frac <= 0.0:
        return float(base)
    if frac <= swing_ratio:
        return float(base) + 0.5 * (frac / swing_ratio)
    return float(base) + 0.5 + 0.5 * ((frac - swing_ratio) / max(1.0 - swing_ratio, 1e-4))


def quantize_beats_with_triplets(
    raw_starts_b: list[float],
    allow_triplets: bool = True,
) -> list[float]:
    """Quantize beat positions adaptively to 1/16, 1/32 (fast runs), and per-beat 1/12 triplets (3).

    Tests each integer beat independently: if 2-3 notes inside a beat fit the triplet grid
    {0, 1/3, 2/3} markedly better than {0, 1/4, 1/2, 3/4}, snaps that beat to exact triplets.
    """
    n = len(raw_starts_b)
    if n == 0:
        return []

    # Group indices by integer beat
    by_beat: dict[int, list[int]] = {}
    for idx, sb in enumerate(raw_starts_b):
        bi = int(math.floor(sb + 1e-6))
        by_beat.setdefault(bi, []).append(idx)

    triplet_beats: set[int] = set()
    if allow_triplets:
        cand_beats: dict[int, float] = {}
        for bi, idxs in by_beat.items():
            # Require a true 3-note triplet figure (all 3 slots {0, 1, 2} present in the beat!)
            if len(idxs) != 3:
                continue
            fracs = [raw_starts_b[i] - bi for i in idxs]
            slots = {int(round(f * 3.0)) for f in fracs}
            if slots != {0, 1, 2}:
                continue
            err_trip = [abs(f - round(f * 3.0) / 3.0) for f in fracs]
            err_bin = [abs(f - round(f * 4.0) / 4.0) for f in fracs]
            rms_trip = math.sqrt(sum(e * e for e in err_trip) / len(err_trip))
            rms_bin = math.sqrt(sum(e * e for e in err_bin) / len(err_bin))
            if max(err_trip) <= 0.045 and rms_trip < 0.42 * max(rms_bin, 1e-4):
                cand_beats[bi] = max(err_trip)

        # Keep triplet beats ONLY if consistent (adjacent/nearby triplet beat within 4 beats, or >=3 ultra-tight triplets)
        sorted_cands = sorted(cand_beats.keys())
        tight_total = sum(1 for e in cand_beats.values() if e <= 0.032)
        for bi in sorted_cands:
            has_neighbor = any((other != bi and abs(other - bi) <= 4) for other in sorted_cands)
            if has_neighbor or tight_total >= 3:
                triplet_beats.add(bi)

    snapped: list[float] = []
    for i, sb in enumerate(raw_starts_b):
        bi = int(math.floor(sb + 1e-6))
        if bi in triplet_beats:
            q_start = bi + round((sb - bi) * 3.0) / 3.0
            min_step = 1.0 / 3.0
        else:
            prev_gap = (sb - raw_starts_b[i - 1]) if i > 0 else 9.0
            next_gap = (raw_starts_b[i + 1] - sb) if i + 1 < n else 9.0
            step = 0.125 if min(prev_gap, next_gap) < 0.19 else 0.25
            q_start = round(sb / step) * step
            min_step = 0.125

        if snapped and q_start <= snapped[-1] + 1e-4:
            q_start = snapped[-1] + min_step
        snapped.append(q_start)

    return snapped
