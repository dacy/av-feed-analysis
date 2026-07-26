"""Do the gestures, the voice and the words line up?

The measurement rests on one well-established regularity: the *stroke* of a
gesture — its moment of peak effort — normally lands on or just before the
stressed syllable of the word it belongs to. Gestures that consistently arrive
late read as afterthoughts; emphasis with no gesture behind it reads as flat; and
hands that keep moving through unstressed material read as busy.

So three things get located independently and then compared:

* **Gesture strokes** — peaks of wrist speed inside each gesture event, plus the
  apex of each head nod. A repeated beat gesture yields several strokes.
* **Prosodic accents** — peaks of vocal prominence, combining loudness and pitch
  relative to the speaker's own baseline.
* **Word onsets** — from the transcript, when word-level times are available.

Lag is signed: **positive means the gesture led the voice**, which is the normal
direction. The tolerance window defaults to 300 ms, the range within which
listeners perceive gesture and speech as simultaneous.
"""

from __future__ import annotations

import math
import re

import numpy as np

from avfeed.geometry import clamp
from avfeed.phrasing import join_clauses, timestamp
from avfeed.types import (
    Event,
    FaceFeatures,
    FrameFeatures,
    ProsodyFrame,
    SpeechBaseline,
    SyncSummary,
    Transcript,
)

#: Gesture families that carry emphasis and are therefore expected to align with
#: speech. Sustained postures and self-touch adaptors are excluded: they have no
#: stroke to align, and scoring them would swamp the statistics.
EMPHATIC_FAMILIES = ("beat", "deictic", "emphatic", "iconic", "metaphoric")

#: Perceptual simultaneity window, in seconds.
TOLERANCE = 0.30

#: Common English fillers, matched on the transcript.
FILLERS = {"um", "uh", "erm", "ah", "er", "hmm", "mhm", "like", "yeah"}
#: Fillers that are only fillers in context; flagged more cautiously.
SOFT_FILLERS = {"like", "yeah", "ah"}


def _local_maxima(values: np.ndarray, times: np.ndarray, min_gap: float, floor: float) -> list[int]:
    """Indices of peaks at least `min_gap` apart and above `floor`."""
    n = values.size
    if n == 0:
        return []
    out: list[int] = []
    last_t = -math.inf
    order = np.argsort(values)[::-1]
    for i in order:
        if values[i] < floor:
            break
        t = float(times[i])
        if any(abs(t - float(times[j])) < min_gap for j in out):
            continue
        out.append(int(i))
        last_t = t
    _ = last_t
    return sorted(out)


def prosodic_accents(
    frames: list[ProsodyFrame], baseline: SpeechBaseline, *, min_gap: float = 0.25
) -> list[tuple[float, float]]:
    """Locate moments of vocal emphasis: (time, prominence 0..1).

    Prominence combines loudness and pitch, both relative to the speaker's own
    norm, because emphasis in English is carried by either or both.
    """
    if not frames:
        return []
    times = np.array([f.t for f in frames], dtype=float)
    loud = np.array(
        [f.loudness_rel_db if f.valid else -60.0 for f in frames], dtype=float
    )
    pitch = np.array(
        [f.f0_rel_st if (f.valid and not math.isnan(f.f0_rel_st)) else 0.0 for f in frames],
        dtype=float,
    )
    prominence = np.array(
        [
            0.0 if not f.valid else 0.6 * clamp(l / 6.0) + 0.4 * clamp(p / 5.0)
            for f, l, p in zip(frames, loud, pitch, strict=False)
        ],
        dtype=float,
    )
    idx = _local_maxima(prominence, times, min_gap=min_gap, floor=0.35)
    return [(float(times[i]), float(prominence[i])) for i in idx]


def gesture_strokes(
    events: list[Event],
    feats: list[FrameFeatures],
    face_feats: list[FaceFeatures] | None = None,
) -> list[tuple[float, Event]]:
    """Locate gesture strokes: (time, originating event).

    A stroke is a peak of wrist speed within the gesture, so a repeated beat
    contributes one per stroke rather than one per event.
    """
    strokes: list[tuple[float, Event]] = []
    for ev in events:
        if ev.kind == "head" and ev.label == "nod":
            strokes.append((ev.peak_t, ev))
            continue
        if ev.kind != "gesture" or ev.family not in EMPHATIC_FAMILIES:
            continue
        i0, i1 = ev.start_index, ev.end_index
        if i0 < 0 or i1 < i0 or i1 >= len(feats):
            strokes.append((ev.peak_t, ev))
            continue
        window = feats[i0 : i1 + 1]
        sides = _sides_for(ev.label)
        speed = np.array(
            [max(f.arm(s).speed for s in sides) for f in window], dtype=float
        )
        times = np.array([f.t for f in window], dtype=float)
        if speed.size == 0 or float(speed.max()) <= 0:
            strokes.append((ev.peak_t, ev))
            continue
        floor = 0.40 * float(speed.max())
        for i in _local_maxima(speed, times, min_gap=0.25, floor=floor):
            strokes.append((float(times[i]), ev))
    strokes.sort(key=lambda s: s[0])
    return strokes


def _sides_for(label: str) -> tuple[str, ...]:
    if label.endswith("_left"):
        return ("left",)
    if label.endswith("_right"):
        return ("right",)
    return ("left", "right")


def _nearest(targets: list[float], t: float) -> tuple[float, float]:
    """Nearest target time and the signed lag `t - target`."""
    if not targets:
        return (math.nan, math.nan)
    arr = np.asarray(targets, dtype=float)
    i = int(np.argmin(np.abs(arr - t)))
    return (float(arr[i]), float(t - arr[i]))


def analyze_sync(
    events: list[Event],
    feats: list[FrameFeatures],
    prosody: list[ProsodyFrame],
    speech_baseline: SpeechBaseline,
    transcript: Transcript | None = None,
    *,
    person_id: int = 0,
    tolerance: float = TOLERANCE,
) -> tuple[list[Event], SyncSummary]:
    """Compare gesture strokes against vocal emphasis and word onsets."""
    summary = SyncSummary()
    findings: list[Event] = []
    if not prosody or not feats:
        summary.verdict = "not assessed: needs both video and audio analysis"
        return findings, summary

    accents = prosodic_accents(prosody, speech_baseline)
    accent_times = [t for t, _ in accents]
    strokes = gesture_strokes(events, feats)
    speech_spans = _speech_spans(prosody)
    word_onsets = (
        [w.start for w in transcript.words] if transcript and transcript.has_word_times else []
    )

    summary.n_strokes = len(strokes)
    summary.n_accents = len(accents)

    lags: list[float] = []
    for t, ev in strokes:
        _, lag = _nearest(accent_times, t)
        if not math.isnan(lag):
            lags.append(lag)
        in_speech = any(a <= t <= b for a, b in speech_spans)

        if not in_speech:
            findings.append(
                _finding(
                    "gesture_during_silence",
                    "orphaned",
                    t,
                    person_id,
                    confidence=0.7,
                    description=join_clauses(
                        [
                            f"Gesture stroke at {timestamp(t)} ({ev.label}) falls in a "
                            "silence, with no speech to attach to"
                        ]
                    ),
                    intention=(
                        "a gesture with nothing being said over it - sometimes a "
                        "deliberate silent beat, often a leftover from the previous "
                        "phrase"
                    ),
                    evidence={"stroke_t": t},
                )
            )
            continue

        if math.isnan(lag) or abs(lag) > tolerance:
            findings.append(
                _finding(
                    "gesture_without_emphasis",
                    "mismatch",
                    t,
                    person_id,
                    confidence=0.6,
                    description=join_clauses(
                        [
                            f"Gesture stroke at {timestamp(t)} ({ev.label}) has no vocal "
                            "emphasis within "
                            f"{tolerance * 1000:.0f} ms"
                            + (f"; nearest accent is {abs(lag):.2f}s away" if not math.isnan(lag) else ""),
                            _word_at(transcript, t),
                        ]
                    ),
                    intention=(
                        "the hands are moving on unstressed material, which dilutes "
                        "the gestures that do matter"
                    ),
                    evidence={"stroke_t": t, "nearest_accent_lag_s": lag},
                )
            )
        elif lag < -tolerance * 1.2:
            findings.append(
                _finding(
                    "gesture_lags_speech",
                    "mismatch",
                    t,
                    person_id,
                    confidence=0.65,
                    description=join_clauses(
                        [
                            f"Gesture stroke at {timestamp(t)} arrives {abs(lag) * 1000:.0f} ms "
                            "*after* the vocal emphasis it belongs to",
                            _word_at(transcript, t),
                        ]
                    ),
                    intention=(
                        "gesture trailing speech reads as an afterthought; strokes "
                        "normally lead or coincide"
                    ),
                    evidence={"stroke_t": t, "lag_s": lag},
                )
            )

    aligned = [x for x in lags if abs(x) <= tolerance]
    summary.n_aligned = len(aligned)
    if lags:
        summary.mean_lag_s = float(np.mean(lags))
        summary.median_abs_lag_s = float(np.median(np.abs(lags)))
        summary.alignment_rate = len(aligned) / len(lags)

    # Emphasis the body did not support.
    stroke_times = [t for t, _ in strokes]
    gestured = 0
    for t, prom in accents:
        _, lag = _nearest(stroke_times, t)
        if not math.isnan(lag) and abs(lag) <= tolerance:
            gestured += 1
        elif prom >= 0.55:
            findings.append(
                _finding(
                    "emphasis_without_gesture",
                    "mismatch",
                    t,
                    person_id,
                    confidence=min(1.0, prom),
                    description=join_clauses(
                        [
                            f"Strong vocal emphasis at {timestamp(t)} "
                            f"(prominence {prom:.2f}) with no gesture stroke to match",
                            _word_at(transcript, t),
                        ]
                    ),
                    intention=(
                        "the voice marks this as important but the body does not, so "
                        "the emphasis carries on sound alone"
                    ),
                    evidence={"accent_t": t, "prominence": prom},
                )
            )
    summary.n_accents_gestured = gestured
    if accents:
        summary.accent_coverage = gestured / len(accents)

    summary.verdict = _verdict(summary, bool(word_onsets))
    findings.sort(key=lambda e: e.start_t)
    return findings, summary


def _speech_spans(frames: list[ProsodyFrame]) -> list[tuple[float, float]]:
    spans: list[tuple[float, float]] = []
    start: float | None = None
    for f in frames:
        if f.valid and start is None:
            start = f.t
        elif not f.valid and start is not None:
            spans.append((start, f.t))
            start = None
    if start is not None:
        spans.append((start, frames[-1].t))
    return spans


def _word_at(transcript: Transcript | None, t: float) -> str:
    if transcript is None or not transcript.has_word_times:
        return ""
    hit = [w for w in transcript.words if w.start - 0.15 <= t <= w.end + 0.15]
    if not hit:
        return ""
    return 'spoken word: "' + " ".join(w.text for w in hit) + '"'


def _finding(
    label: str,
    family: str,
    t: float,
    person_id: int,
    *,
    confidence: float,
    description: str,
    intention: str,
    evidence: dict[str, float],
) -> Event:
    # Sync findings are point observations; give them a short visible span so the
    # review UI can seek to a window around the moment rather than a zero-length
    # instant.
    half = 0.25
    return Event(
        kind="sync",
        label=label,
        family=family,
        person_id=person_id,
        start_t=max(0.0, t - half),
        end_t=t + half,
        confidence=confidence,
        peak=confidence,
        peak_t=t,
        evidence=evidence,
        description=description,
        intention=intention,
    )


def _verdict(s: SyncSummary, had_words: bool) -> str:
    if not s.n_strokes:
        return "no gesture strokes found to align"
    if math.isnan(s.alignment_rate):
        return "no vocal emphasis found to align against"
    rate = s.alignment_rate
    cover = s.accent_coverage
    lead = s.mean_lag_s
    parts = []
    if rate >= 0.7:
        parts.append("gesture and voice are well synchronised")
    elif rate >= 0.45:
        parts.append("gesture and voice are loosely synchronised")
    else:
        parts.append("gesture and voice are poorly synchronised")
    if not math.isnan(lead):
        if lead > 0.08:
            parts.append(f"strokes lead the voice by {lead * 1000:.0f} ms on average, which is normal")
        elif lead < -0.08:
            parts.append(
                f"strokes trail the voice by {abs(lead) * 1000:.0f} ms on average, which reads as reactive"
            )
        else:
            parts.append("strokes land essentially on the beat")
    if not math.isnan(cover):
        parts.append(f"{cover * 100:.0f}% of vocal emphases had a matching gesture")
    if not had_words:
        parts.append("word-level timing was unavailable, so text alignment was not measured")
    return "; ".join(parts)


# --- transcript annotation ----------------------------------------------------


def annotate_events_with_speech(events: list[Event], transcript: Transcript | None) -> None:
    """Attach the words spoken during each event, in place.

    This is what lets a reviewer read "pointing while saying 'right here'" instead
    of having to cross-reference two lists by timestamp.
    """
    if transcript is None:
        return
    for ev in events:
        if transcript.has_word_times:
            text = transcript.text_between(ev.start_t, ev.end_t)
        else:
            overlapping = [
                u.text for u in transcript.utterances if u.end > ev.start_t and u.start < ev.end_t
            ]
            text = " ".join(overlapping).strip()
        if text:
            ev.transcript = text if len(text) <= 240 else text[:237] + "..."


def filler_events(
    transcript: Transcript | None, *, person_id: int = 0
) -> list[Event]:
    """Flag filler words, which need the transcript rather than the audio."""
    if transcript is None or not transcript.has_word_times:
        return []
    out: list[Event] = []
    for w in transcript.words:
        token = re.sub(r"[^a-z']", "", w.text.lower())
        if token not in FILLERS:
            continue
        soft = token in SOFT_FILLERS
        out.append(
            Event(
                kind="prosody",
                label="filler_word",
                family="filler",
                person_id=person_id,
                start_t=w.start,
                end_t=max(w.end, w.start + 0.15),
                confidence=0.55 if soft else 0.85,
                peak=1.0,
                peak_t=w.mid,
                evidence={"word_confidence": w.confidence},
                description=f'Filler word "{w.text}"',
                intention=(
                    "buying time while planning the next phrase; frequent fillers "
                    "make a delivery sound unrehearsed"
                ),
                note=(
                    "this word is only sometimes a filler, so treat it as a "
                    "candidate rather than a certainty"
                    if soft
                    else ""
                ),
                transcript=w.text,
            )
        )
    return out
