"""Speech delivery: pauses, tempo, volume, pitch and voice texture.

Detectors here run on the same machinery as the visual ones: a per-hop score in
0..1, then hysteresis into events. Everything is scored against the speaker's own
baseline, because the interesting observation is never "this is 68 dB" but "this
is 9 dB above how this person normally speaks, and it started mid-sentence".

Pauses are handled slightly differently from the rest. They are found directly
from the voice-activity runs rather than by thresholding a score, because a pause
is defined by its *boundaries* — and a pause's meaning depends heavily on what
came immediately before it, which the description reports.
"""

from __future__ import annotations

import math

import numpy as np

from avfeed.geometry import band, moving_average, percentile, ramp
from avfeed.phrasing import duration_word, join_clauses
from avfeed.segment import Detector, mean_of, travel
from avfeed.types import Event, ProsodyFrame, ProsodyTrack, SpeechBaseline

#: Pauses shorter than this are ordinary inter-word gaps, not rhetorical pauses.
MIN_PAUSE_S = 0.30
#: Above this a pause reads as deliberate to an audience.
DRAMATIC_PAUSE_S = 1.20


def _local_rate(times: np.ndarray, syllable_times: np.ndarray, window_s: float = 2.0) -> np.ndarray:
    """Syllables per second in a window centred on each hop."""
    if times.size == 0:
        return np.zeros(0)
    if syllable_times.size == 0:
        return np.zeros(times.size)
    half = window_s / 2.0
    left = np.searchsorted(syllable_times, times - half, side="left")
    right = np.searchsorted(syllable_times, times + half, side="right")
    return (right - left).astype(float) / window_s


def prosody_frames(track: ProsodyTrack, baseline: SpeechBaseline) -> list[ProsodyFrame]:
    """Convert a `ProsodyTrack` plus baseline into per-hop detector input."""
    n = track.times.size
    if n == 0:
        return []
    hop = track.hop_s or 0.01
    f0_st = track.f0_semitones
    rate = moving_average(_local_rate(track.times, track.syllable_times), 5)

    # Pitch slope and local pitch range, over ~0.5 s and ~2 s respectively.
    slope_win = max(3, int(round(0.5 / hop)))
    range_win = max(5, int(round(2.0 / hop)))
    slope = np.zeros(n)
    pitch_range = np.zeros(n)
    filled = _interpolate_voiced(f0_st, track.voiced)
    for i in range(n):
        lo, hi = max(0, i - slope_win // 2), min(n, i + slope_win // 2 + 1)
        seg = filled[lo:hi]
        if np.isfinite(seg).sum() >= 3:
            xs = track.times[lo:hi][np.isfinite(seg)]
            ys = seg[np.isfinite(seg)]
            slope[i] = float(np.polyfit(xs, ys, 1)[0]) if xs.size >= 2 else 0.0
        lo2, hi2 = max(0, i - range_win // 2), min(n, i + range_win // 2 + 1)
        seg2 = f0_st[lo2:hi2]
        seg2 = seg2[np.isfinite(seg2)]
        # NaN, not 0, when the window holds too little voicing to measure: zero
        # would be indistinguishable from a genuinely flat pitch and would make
        # every unvoiced stretch read as monotone.
        pitch_range[i] = float(seg2.max() - seg2.min()) if seg2.size >= 3 else math.nan

    accel = np.gradient(rate) / hop if n > 1 else np.zeros(n)
    accel = moving_average(accel, max(3, int(round(0.4 / hop))))

    frames: list[ProsodyFrame] = []
    for i in range(n):
        voiced = bool(track.voiced[i])
        st = float(f0_st[i]) if voiced and np.isfinite(f0_st[i]) else math.nan
        frames.append(
            ProsodyFrame(
                index=i,
                t=float(track.times[i]),
                valid=bool(track.speech[i]),
                loudness_db=float(track.loudness_db[i]),
                loudness_rel_db=float(track.loudness_db[i]) - baseline.loudness_db,
                f0_hz=float(track.f0_hz[i]) if voiced else math.nan,
                f0_st=st,
                f0_rel_st=(st - baseline.f0_st) if not math.isnan(st) else math.nan,
                voiced=voiced,
                pitch_slope_st_s=float(slope[i]),
                pitch_range_st=float(pitch_range[i]),
                rate_syl_s=float(rate[i]),
                rate_rel=float(rate[i]) / max(baseline.rate_syl_s, 1e-6),
                rate_accel_syl_s2=float(accel[i]),
                centroid_hz=float(track.centroid_hz[i]),
                flatness=float(track.flatness[i]),
                hnr_db=float(track.hnr_db[i]),
                jitter=float(track.jitter[i]),
                flatness_ratio=float(track.flatness[i]) / max(baseline.flatness, 1e-9),
                centroid_ratio=float(track.centroid_hz[i]) / max(baseline.centroid_hz, 1e-6),
                hnr_rel_db=float(track.hnr_db[i]) - baseline.hnr_db,
                jitter_rel=float(track.jitter[i]) - baseline.jitter,
                in_pause=not bool(track.speech[i]),
            )
        )
    return frames


def _interpolate_voiced(values: np.ndarray, voiced: np.ndarray) -> np.ndarray:
    """Bridge unvoiced gaps so intonation slope survives consonants."""
    out = np.array(values, dtype=float)
    ok = np.isfinite(out) & voiced
    if ok.sum() < 2:
        return out
    idx = np.arange(out.size)
    out = np.interp(idx, idx[ok], out[ok])
    return out


def estimate_speech_baseline(track: ProsodyTrack) -> SpeechBaseline:
    """Estimate the speaker's habitual loudness, pitch, rate and voice quality."""
    speech = np.asarray(track.speech, dtype=bool)
    if speech.sum() < 5:
        return SpeechBaseline(duration=track.duration, speech_fraction=0.0, valid=False)

    loud = track.loudness_db[speech]
    f0_st = track.f0_semitones
    voiced_st = f0_st[np.asarray(track.voiced, dtype=bool) & np.isfinite(f0_st)]
    rate = _local_rate(track.times, track.syllable_times)[speech]
    rate_speaking = rate[rate > 0.5]  # ignore hops inside gaps

    median_st = float(np.median(voiced_st)) if voiced_st.size else 0.0
    return SpeechBaseline(
        duration=track.duration,
        speech_fraction=float(speech.mean()),
        loudness_db=float(np.median(loud)),
        loudness_p10_db=percentile(loud, 10, default=-40.0),
        loudness_p90_db=percentile(loud, 90, default=-20.0),
        f0_st=median_st,
        f0_hz=float(100.0 * 2 ** (median_st / 12.0)) if voiced_st.size else 100.0,
        f0_iqr_st=(
            float(np.percentile(voiced_st, 75) - np.percentile(voiced_st, 25))
            if voiced_st.size > 4
            else 2.0
        ),
        rate_syl_s=float(np.median(rate_speaking)) if rate_speaking.size else 4.0,
        centroid_hz=float(np.median(track.centroid_hz[speech])),
        flatness=float(np.median(track.flatness[speech])),
        hnr_db=float(np.median(track.hnr_db[speech])),
        jitter=float(np.median(track.jitter[speech])),
        valid=True,
    )


# --- pauses -------------------------------------------------------------------


def pause_events(
    frames: list[ProsodyFrame], baseline: SpeechBaseline, *, person_id: int = 0
) -> list[Event]:
    """Find silences between speech and describe what each one is doing."""
    if not frames:
        return []
    events: list[Event] = []
    n = len(frames)
    i = 0
    while i < n:
        if frames[i].valid:
            i += 1
            continue
        j = i
        while j + 1 < n and not frames[j + 1].valid:
            j += 1
        start_t, end_t = frames[i].t, frames[j].t
        duration = end_t - start_t
        # Leading and trailing silence is not a rhetorical pause.
        if duration >= MIN_PAUSE_S and i > 0 and j < n - 1:
            events.append(_build_pause(frames, i, j, baseline, person_id))
        i = j + 1
    return events


def _build_pause(
    frames: list[ProsodyFrame],
    i0: int,
    i1: int,
    baseline: SpeechBaseline,
    person_id: int,
) -> Event:
    duration = frames[i1].t - frames[i0].t
    dramatic = duration >= DRAMATIC_PAUSE_S
    label = "pause_dramatic" if dramatic else "pause"

    # Context: what the voice was doing in the second before the silence, which
    # is what tells a hold-for-effect apart from a lost thread.
    hop = max(frames[1].t - frames[0].t, 1e-6) if len(frames) > 1 else 0.01
    look = max(1, int(round(1.0 / hop)))
    before = [f for f in frames[max(0, i0 - look) : i0] if f.valid]
    after = [f for f in frames[i1 + 1 : i1 + 1 + look] if f.valid]
    lead_loud = mean_of([f.loudness_rel_db for f in before])
    lead_pitch = mean_of([f.f0_rel_st for f in before])
    lead_slope = mean_of([f.pitch_slope_st_s for f in before])
    follow_loud = mean_of([f.loudness_rel_db for f in after])

    if not math.isnan(lead_slope) and lead_slope > 1.5:
        reading = (
            "the pitch was still rising into the silence, which leaves the thought "
            "hanging - a held beat before a payoff"
        )
    elif not math.isnan(lead_slope) and lead_slope < -1.5:
        reading = "the pitch fell into the silence, closing the thought off"
    elif not math.isnan(lead_loud) and lead_loud > 3.0:
        reading = "it follows a loud emphasis, so the silence lands as punctuation"
    else:
        reading = "the voice trailed off at ordinary level"

    follow = ""
    if not math.isnan(follow_loud) and not math.isnan(lead_loud):
        if follow_loud - lead_loud > 3.0:
            follow = "the speaker came back louder than they left off"
        elif lead_loud - follow_loud > 3.0:
            follow = "the speaker came back quieter"

    intention = (
        "a deliberate hold: long enough that an audience reads it as intentional, "
        "and the standard setup for a punchline or a turn in the argument"
        if dramatic
        else "a breath or boundary between phrases"
    )
    ev = Event(
        kind="prosody",
        label=label,
        family="pause",
        person_id=person_id,
        start_t=frames[i0].t,
        end_t=frames[i1].t,
        start_index=i0,
        end_index=i1,
        confidence=min(1.0, duration / DRAMATIC_PAUSE_S) if dramatic else 0.8,
        peak=1.0,
        peak_t=(frames[i0].t + frames[i1].t) / 2.0,
        evidence={
            "duration_s": duration,
            "lead_in_loudness_rel_db": lead_loud,
            "lead_in_pitch_rel_st": lead_pitch,
            "lead_in_pitch_slope_st_s": lead_slope,
        },
        range_of_movement={"silence_s": duration},
        intention=intention,
    )
    ev.description = join_clauses(
        [
            f"{'Dramatic pause' if dramatic else 'Pause'} of {duration:.2f}s",
            reading,
            follow,
        ]
    )
    return ev


# --- graded detectors ---------------------------------------------------------


def _rel(attr: str, lo: float, hi: float, *, require_speech: bool = True):
    def fn(f: ProsodyFrame, b: SpeechBaseline) -> float:
        if require_speech and not f.valid:
            return 0.0
        val = getattr(f, attr)
        if isinstance(val, float) and math.isnan(val):
            return 0.0
        return ramp(float(val), lo, hi)

    return fn


def _voiced_rel(attr: str, lo: float, hi: float):
    def fn(f: ProsodyFrame, b: SpeechBaseline) -> float:
        if not (f.valid and f.voiced):
            return 0.0
        val = getattr(f, attr)
        if isinstance(val, float) and math.isnan(val):
            return 0.0
        return ramp(float(val), lo, hi)

    return fn


def _measure(*attrs: str):
    def fn(feats, i0: int, i1: int) -> dict[str, float]:
        sl = feats[i0 : i1 + 1]
        out: dict[str, float] = {}
        for a in attrs:
            vals = [getattr(f, a) for f in sl]
            unit = _UNITS.get(a, "")
            out[f"{a}_range{unit}"] = travel(vals)
            out[f"{a}_peak{unit}"] = max(
                (v for v in vals if not math.isnan(v)), key=abs, default=math.nan
            )
            out[f"{a}_mean{unit}"] = mean_of(vals)
        return out

    return fn


_UNITS = {
    "loudness_rel_db": "_db",
    "f0_rel_st": "_st",
    "rate_syl_s": "_syl_s",
    "rate_accel_syl_s2": "_syl_s2",
    "pitch_slope_st_s": "_st_s",
    "pitch_range_st": "_st",
    "flatness": "",
    "hnr_db": "_db",
    "jitter": "",
    "centroid_hz": "_hz",
}


def _evidence(*attrs: str):
    def fn(feats, peak: int) -> dict[str, float]:
        f = feats[peak]
        out = {a: float(getattr(f, a)) for a in attrs}
        out["loudness_db"] = f.loudness_db
        if not math.isnan(f.f0_hz):
            out["f0_hz"] = f.f0_hz
        return out

    return fn


def _describe(head: str, *, key: str, unit: str, fmt: str = "+.1f", tail: str = ""):
    def fn(ev: Event, feats) -> str:
        peak = ev.range_of_movement.get(f"{key}_peak{_UNITS.get(key, '')}", math.nan)
        mean = ev.range_of_movement.get(f"{key}_mean{_UNITS.get(key, '')}", math.nan)
        return join_clauses(
            [
                f"{head} ({format(peak, fmt)}{unit} at the peak, "
                f"{format(mean, fmt)}{unit} on average, relative to this speaker's norm)",
                tail,
                f"{duration_word(ev.duration)}, {ev.duration:.1f}s",
            ]
        )

    return fn


def prosody_detectors() -> list[Detector]:
    """Volume, pitch, tempo and texture detectors (kind="prosody")."""
    loud_measure = _measure("loudness_rel_db", "f0_rel_st")
    rate_measure = _measure("rate_syl_s", "rate_rel", "rate_accel_syl_s2")
    pitch_measure = _measure("f0_rel_st", "pitch_slope_st_s", "pitch_range_st")
    texture_measure = _measure("flatness", "flatness_ratio", "hnr_db", "jitter", "centroid_hz")

    return [
        # --- volume ---
        Detector(
            kind="prosody",
            label="volume_loud",
            family="volume",
            intention="pushing volume to mark importance, anger or excitement",
            score=_rel("loudness_rel_db", 4.0, 10.0),
            measure=loud_measure,
            evidence=_evidence("loudness_rel_db", "f0_rel_st"),
            describe=_describe("Voice raised well above this speaker's normal level",
                               key="loudness_rel_db", unit=" dB"),
            min_duration=0.35,
            smooth=0.2,
        ),
        Detector(
            kind="prosody",
            label="volume_soft",
            family="volume",
            intention=(
                "dropping volume to draw the audience in; used well it is as "
                "commanding as shouting"
            ),
            score=_rel("loudness_rel_db", -4.0, -10.0),
            measure=loud_measure,
            evidence=_evidence("loudness_rel_db"),
            describe=_describe("Voice dropped well below this speaker's normal level",
                               key="loudness_rel_db", unit=" dB"),
            min_duration=0.40,
            smooth=0.2,
        ),
        # --- tempo ---
        Detector(
            kind="prosody",
            label="tempo_fast",
            family="tempo",
            intention="rushing ahead: urgency and energy, at the cost of intelligibility",
            score=_rel("rate_rel", 1.20, 1.60),
            measure=rate_measure,
            evidence=_evidence("rate_syl_s", "rate_rel"),
            describe=lambda ev, feats: join_clauses(
                [
                    "Speaking faster than this speaker's habitual rate "
                    f"(peak {ev.range_of_movement.get('rate_syl_s_peak_syl_s', float('nan')):.1f} "
                    f"syllables/s vs a norm of "
                    f"{ev.range_of_movement.get('rate_syl_s_mean_syl_s', float('nan')):.1f})",
                    f"{duration_word(ev.duration)}, {ev.duration:.1f}s",
                ]
            ),
            min_duration=0.80,
            smooth=0.4,
        ),
        Detector(
            kind="prosody",
            label="tempo_slow",
            family="tempo",
            intention="slowing down to give weight to each word, or losing momentum",
            score=_rel("rate_rel", 0.80, 0.50),
            measure=rate_measure,
            evidence=_evidence("rate_syl_s", "rate_rel"),
            describe=lambda ev, feats: join_clauses(
                [
                    "Speaking more slowly than this speaker's habitual rate "
                    f"({ev.range_of_movement.get('rate_syl_s_mean_syl_s', float('nan')):.1f} "
                    "syllables/s on average)",
                    f"{duration_word(ev.duration)}, {ev.duration:.1f}s",
                ]
            ),
            min_duration=0.80,
            smooth=0.4,
        ),
        Detector(
            kind="prosody",
            label="tempo_acceleration",
            family="tempo",
            intention="building momentum - a run-up, often into a punchline or a climax",
            score=_rel("rate_accel_syl_s2", 1.20, 3.50),
            measure=rate_measure,
            evidence=_evidence("rate_syl_s", "rate_accel_syl_s2"),
            describe=lambda ev, feats: join_clauses(
                [
                    "Tempo accelerating "
                    f"(up to {ev.range_of_movement.get('rate_accel_syl_s2_peak_syl_s2', float('nan')):.1f} "
                    "syllables/s per second)",
                    f"{ev.duration:.1f}s",
                ]
            ),
            enter=0.60,
            min_duration=0.50,
            smooth=0.3,
        ),
        Detector(
            kind="prosody",
            label="tempo_deceleration",
            family="tempo",
            intention="pulling up: landing a point, or handing the moment to the audience",
            score=_rel("rate_accel_syl_s2", -1.20, -3.50),
            measure=rate_measure,
            evidence=_evidence("rate_syl_s", "rate_accel_syl_s2"),
            describe=lambda ev, feats: join_clauses(
                [
                    "Tempo decelerating "
                    f"(down to {ev.range_of_movement.get('rate_accel_syl_s2_peak_syl_s2', float('nan')):.1f} "
                    "syllables/s per second)",
                    f"{ev.duration:.1f}s",
                ]
            ),
            enter=0.60,
            min_duration=0.50,
            smooth=0.3,
        ),
        # --- pitch ---
        Detector(
            kind="prosody",
            label="pitch_high",
            family="pitch",
            intention="lifted pitch: excitement, appeal, or tension",
            score=_voiced_rel("f0_rel_st", 2.5, 7.0),
            measure=pitch_measure,
            evidence=_evidence("f0_rel_st", "pitch_range_st"),
            describe=_describe("Pitch lifted above this speaker's median",
                               key="f0_rel_st", unit=" semitones"),
            min_duration=0.30,
            smooth=0.2,
        ),
        Detector(
            kind="prosody",
            label="pitch_low",
            family="pitch",
            intention="dropped pitch: gravity, finality, or confiding",
            score=_voiced_rel("f0_rel_st", -2.5, -7.0),
            measure=pitch_measure,
            evidence=_evidence("f0_rel_st"),
            describe=_describe("Pitch dropped below this speaker's median",
                               key="f0_rel_st", unit=" semitones"),
            min_duration=0.30,
            smooth=0.2,
        ),
        Detector(
            kind="prosody",
            label="pitch_rise",
            family="pitch",
            intention=(
                "a rising contour: a question, a list continuing, or suspense held "
                "open"
            ),
            score=_voiced_rel("pitch_slope_st_s", 2.0, 6.0),
            measure=pitch_measure,
            evidence=_evidence("pitch_slope_st_s", "f0_rel_st"),
            describe=_describe("Pitch rising through the phrase",
                               key="pitch_slope_st_s", unit=" semitones/s"),
            min_duration=0.25,
            smooth=0.15,
        ),
        Detector(
            kind="prosody",
            label="pitch_fall",
            family="pitch",
            intention="a falling contour: closing a statement, or landing a conclusion",
            score=_voiced_rel("pitch_slope_st_s", -2.0, -6.0),
            measure=pitch_measure,
            evidence=_evidence("pitch_slope_st_s", "f0_rel_st"),
            describe=_describe("Pitch falling through the phrase",
                               key="pitch_slope_st_s", unit=" semitones/s"),
            min_duration=0.25,
            smooth=0.15,
        ),
        Detector(
            kind="prosody",
            label="pitch_monotone",
            family="pitch",
            intention=(
                "a flat contour held over a long stretch; the single most common "
                "reason a delivery is described as dull"
            ),
            # Gated on speech, not on instantaneous voicing: pitch range is
            # measured over a 2 s window, so it stays meaningful through the
            # unvoiced consonants that make up much of any phrase.
            score=lambda f, b: (0.0 if not f.valid else ramp(f.pitch_range_st, 3.0, 1.2)),
            measure=pitch_measure,
            evidence=_evidence("pitch_range_st", "f0_rel_st"),
            describe=lambda ev, feats: join_clauses(
                [
                    "Pitch held nearly flat, spanning only "
                    f"{ev.range_of_movement.get('pitch_range_st_mean_st', float('nan')):.1f} "
                    "semitones",
                    f"{duration_word(ev.duration)}, {ev.duration:.1f}s",
                ]
            ),
            enter=0.65,
            exit=0.45,
            min_duration=2.50,
            smooth=0.5,
        ),
        Detector(
            kind="prosody",
            label="pitch_expressive",
            family="pitch",
            intention="wide pitch movement: an animated, varied delivery",
            score=lambda f, b: (0.0 if not f.valid else ramp(f.pitch_range_st, 6.0, 12.0)),
            measure=pitch_measure,
            evidence=_evidence("pitch_range_st"),
            describe=lambda ev, feats: join_clauses(
                [
                    "Pitch ranging widely, spanning "
                    f"{ev.range_of_movement.get('pitch_range_st_mean_st', float('nan')):.1f} "
                    "semitones",
                    f"{duration_word(ev.duration)}, {ev.duration:.1f}s",
                ]
            ),
            min_duration=1.50,
            smooth=0.5,
        ),
        # --- texture ---
        Detector(
            kind="prosody",
            label="texture_breathy",
            family="texture",
            intention=(
                "air in the tone: intimacy or fatigue, and it carries poorly to the "
                "back of a room"
            ),
            # Noise added to the tone at ordinary-or-lower effort. The loudness
            # term is what separates breathiness from strain: both raise the
            # noise floor, but strain does it while pushing volume.
            score=lambda f, b: (
                0.0
                if not f.valid
                else min(
                    ramp(f.flatness_ratio, 2.0, 8.0),
                    ramp(f.loudness_rel_db, 2.0, -2.0),
                )
            ),
            measure=texture_measure,
            evidence=_evidence("flatness", "hnr_db", "jitter"),
            describe=lambda ev, feats: join_clauses(
                [
                    "Breathier tone than this speaker's norm "
                    f"(spectral flatness {ev.range_of_movement.get('flatness_mean', float('nan')):.3f}, "
                    f"harmonic-to-noise {ev.range_of_movement.get('hnr_db_mean_db', float('nan')):.1f} dB)",
                    f"{duration_word(ev.duration)}, {ev.duration:.1f}s",
                ]
            ),
            enter=0.62,
            min_duration=0.60,
            smooth=0.3,
        ),
        Detector(
            kind="prosody",
            label="texture_creaky",
            family="texture",
            intention=(
                "creak or vocal fry, typically at the bottom of the range and at the "
                "end of phrases; reads as running out of breath support"
            ),
            # Creak needs the pitch well below the speaker's own floor *and*
            # unstable phonation. Either instability measure counts: irregular
            # pulses show up as jitter, loss of periodicity as an HNR drop.
            score=lambda f, b: (
                0.0
                if not (f.valid and f.voiced)
                else min(
                    ramp(b.f0_st - f.f0_st, 3.0, 8.0),
                    max(ramp(f.jitter_rel, 0.004, 0.020), ramp(f.hnr_rel_db, -4.0, -10.0)),
                )
            ),
            measure=texture_measure,
            evidence=_evidence("jitter", "hnr_db", "f0_rel_st"),
            describe=lambda ev, feats: join_clauses(
                [
                    "Creaky, unstable voicing low in the range "
                    f"(jitter {ev.range_of_movement.get('jitter_mean', float('nan')):.3f} "
                    f"vs a norm around {ev.evidence.get('jitter', float('nan')):.3f})",
                    f"{duration_word(ev.duration)}, {ev.duration:.1f}s",
                ]
            ),
            enter=0.62,
            min_duration=0.40,
            smooth=0.25,
        ),
        Detector(
            kind="prosody",
            label="texture_strained",
            family="texture",
            intention="pushed, effortful voice: tension the audience hears as strain",
            # Brightness pushed well above the speaker's norm while at or above
            # their normal volume - effort, not just a bright vowel.
            score=lambda f, b: (
                0.0
                if not (f.valid and f.voiced)
                else min(
                    ramp(f.centroid_ratio, 1.20, 1.70),
                    ramp(f.loudness_rel_db, -1.0, 3.0),
                )
            ),
            measure=texture_measure,
            evidence=_evidence("centroid_hz", "jitter", "loudness_rel_db"),
            describe=lambda ev, feats: join_clauses(
                [
                    "Strained, pressed tone: loud, bright and unstable at once "
                    f"(spectral centroid {ev.range_of_movement.get('centroid_hz_mean_hz', float('nan')):.0f} Hz)",
                    f"{duration_word(ev.duration)}, {ev.duration:.1f}s",
                ]
            ),
            enter=0.65,
            min_duration=0.40,
            smooth=0.25,
        ),
        Detector(
            kind="prosody",
            label="texture_resonant",
            family="texture",
            intention="clear, well-supported tone - the voice carrying at its best",
            # Cleaner than usual: less noise in the spectrum, steady phonation,
            # at a normal working volume.
            score=lambda f, b: (
                0.0
                if not (f.valid and f.voiced)
                else min(
                    ramp(1.0 / max(f.flatness_ratio, 1e-9), 1.5, 4.0),
                    band(f.loudness_rel_db, -4.0, 8.0),
                    ramp(f.jitter_rel, 0.006, -0.002),
                )
            ),
            measure=texture_measure,
            evidence=_evidence("hnr_db", "flatness"),
            describe=lambda ev, feats: join_clauses(
                [
                    "Clear, resonant tone "
                    f"(harmonic-to-noise {ev.range_of_movement.get('hnr_db_mean_db', float('nan')):.1f} dB, "
                    "above this speaker's norm)",
                    f"{duration_word(ev.duration)}, {ev.duration:.1f}s",
                ]
            ),
            enter=0.62,
            min_duration=0.80,
            smooth=0.3,
        ),
    ]


def speech_metrics(
    frames: list[ProsodyFrame], baseline: SpeechBaseline, events: list[Event]
) -> dict[str, float | str]:
    """Aggregate delivery statistics for the whole recording."""
    if not frames:
        return {}
    speech = [f for f in frames if f.valid]
    voiced = [f for f in frames if f.voiced and not math.isnan(f.f0_st)]
    pauses = [e for e in events if e.family == "pause"]
    dramatic = [e for e in pauses if e.label == "pause_dramatic"]
    minutes = max(baseline.duration / 60.0, 1e-6)

    st = [f.f0_st for f in voiced]
    loud = [f.loudness_db for f in speech]
    out: dict[str, float | str] = {
        **baseline.to_dict(),
        "speaking_time_s": round(len(speech) * (frames[1].t - frames[0].t if len(frames) > 1 else 0.01), 1),
        "pauses_per_min": round(len(pauses) / minutes, 2),
        "dramatic_pauses": len(dramatic),
        "mean_pause_s": round(mean_of([e.duration for e in pauses]), 2) if pauses else 0.0,
        "longest_pause_s": round(max((e.duration for e in pauses), default=0.0), 2),
        "pitch_range_st": round((max(st) - min(st)) if st else 0.0, 1),
        "loudness_range_db": round((max(loud) - min(loud)) if loud else 0.0, 1),
        "words_per_min_estimate": round(baseline.rate_syl_s * 60.0 / 1.5, 0),
    }
    monotone = sum(e.duration for e in events if e.label == "pitch_monotone")
    out["monotone_fraction"] = round(monotone / max(baseline.duration, 1e-6), 3)
    return out
