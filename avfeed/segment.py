"""Turn per-frame detector scores into discrete, describable events.

Every detector family (body gesture, face, head, movement, prosody) produces a
score in 0..1 per frame and hands it to `segment_scores`, which applies:

* **smoothing** — a short moving average, so one noisy frame cannot start or end
  an event;
* **hysteresis** — a gesture must cross `enter` to begin but only fall below
  `exit` to end, which stops rapid on/off flicker around a single threshold;
* **gap merging** — brief dropouts inside one continuous gesture are bridged;
* **a minimum duration** — a pose held for two frames is landmark noise, not a
  gesture a viewer would perceive.

Keeping this in one place means every event kind gets the same temporal
treatment, and tuning happens per detector rather than per family.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np

from avfeed.geometry import moving_average
from avfeed.types import Baseline, Event, FrameFeatures

#: A frame-level score function: (frame features, baseline) -> 0..1
ScoreFn = Callable[[FrameFeatures, Baseline], float]
#: A series-level score function, for gestures only visible over time (a beat, a
#: nod): (all frames, baseline) -> array of scores, one per frame.
SeriesScoreFn = Callable[[list[FrameFeatures], Baseline], np.ndarray]
#: Extra per-event measurements: (frames, i0, i1) -> {"key_unit": value}
MeasureFn = Callable[[Sequence[FrameFeatures], int, int], dict[str, float]]
#: Feature values at the event's peak frame: (frames, peak_index) -> {"key": value}
EvidenceFn = Callable[[Sequence[FrameFeatures], int], dict[str, float]]


@dataclass
class Detector:
    """One named observation the system can make.

    `score` and `score_series` are alternatives: use `score` for anything
    decidable from a single frame, `score_series` when the evidence *is* the
    motion over time.
    """

    label: str
    family: str
    kind: str = "gesture"
    #: What the gesture is usually doing communicatively. Reported as-is and
    #: deliberately hedged: this is an inference from form, not a mind-read.
    intention: str = ""
    score: ScoreFn | None = None
    score_series: SeriesScoreFn | None = None
    measure: MeasureFn | None = None
    #: Snapshot of the deciding features at the peak frame, for auditability.
    evidence: EvidenceFn | None = None
    #: Description builder; falls back to a generic sentence when absent.
    describe: Callable[[Event, Sequence[FrameFeatures]], str] | None = None
    note: str = ""
    enter: float = 0.6
    exit: float = 0.4
    min_duration: float = 0.30
    max_gap: float = 0.20
    smooth: float = 0.15  # smoothing window in seconds

    def run(self, feats: list[FrameFeatures], baseline: Baseline) -> np.ndarray:
        if self.score_series is not None:
            scores = np.asarray(self.score_series(feats, baseline), dtype=float)
            if scores.shape != (len(feats),):
                raise ValueError(
                    f"detector {self.label!r} returned {scores.shape}, expected {(len(feats),)}"
                )
        elif self.score is not None:
            scores = np.array([self.score(f, baseline) for f in feats], dtype=float)
        else:
            raise ValueError(f"detector {self.label!r} has neither score nor score_series")
        return np.nan_to_num(scores, nan=0.0, posinf=1.0, neginf=0.0)


@dataclass
class Span:
    """An index range produced by hysteresis, before it becomes an Event."""

    i0: int
    i1: int  # inclusive
    peak_index: int
    peak: float
    mean: float = 0.0
    fields: dict[str, float] = field(default_factory=dict)


def _frame_window(times: Sequence[float], seconds: float) -> int:
    """Convert a duration in seconds to an odd frame count."""
    if len(times) < 2 or seconds <= 0:
        return 1
    dt = float(np.median(np.diff(np.asarray(times, dtype=float))))
    if dt <= 0:
        return 1
    n = max(1, int(round(seconds / dt)))
    return n if n % 2 == 1 else n + 1


def hysteresis_spans(
    scores: np.ndarray,
    times: Sequence[float],
    *,
    enter: float,
    exit: float,
    min_duration: float,
    max_gap: float,
) -> list[Span]:
    """Find runs where `scores` stays active, with hysteresis and gap merging."""
    scores = np.asarray(scores, dtype=float)
    n = scores.size
    if n == 0:
        return []
    times = np.asarray(times, dtype=float)

    spans: list[Span] = []
    active = False
    start = 0
    for i in range(n):
        if not active:
            if scores[i] >= enter:
                active = True
                start = i
        elif scores[i] < exit:
            spans.append(Span(start, i - 1, start, 0.0))
            active = False
    if active:
        spans.append(Span(start, n - 1, start, 0.0))

    # Bridge short dropouts: a hand that flickers out of detection for 100 ms is
    # still the same gesture to a viewer.
    merged: list[Span] = []
    for sp in spans:
        if merged and times[sp.i0] - times[merged[-1].i1] <= max_gap:
            merged[-1].i1 = sp.i1
        else:
            merged.append(sp)

    out: list[Span] = []
    for sp in merged:
        # A single frame has no measurable duration; give it the nominal frame
        # interval so short-but-real events are not discarded by rounding.
        dur = float(times[sp.i1] - times[sp.i0])
        if sp.i1 == sp.i0 and n > 1:
            dur = float(np.median(np.diff(times)))
        if dur + 1e-9 < min_duration:
            continue
        window = scores[sp.i0 : sp.i1 + 1]
        sp.peak_index = int(sp.i0 + int(np.argmax(window)))
        sp.peak = float(np.max(window))
        sp.mean = float(np.mean(window))
        out.append(sp)
    return out


def _bridge_dropouts(scores: np.ndarray, times: Sequence[float], max_gap: float) -> np.ndarray:
    """Interpolate across brief runs of zero score.

    A detector returns 0 whenever its evidence is momentarily unavailable - a
    landmark dropped for two frames, or an unvoiced consonant in the middle of a
    phrase. Left alone those zeros chop one continuous observation into a string
    of sub-threshold fragments that `min_duration` then discards. Only runs
    shorter than `max_gap` are bridged, so a genuine end of the gesture still
    ends the event.
    """
    scores = np.asarray(scores, dtype=float).copy()
    n = scores.size
    if n < 3 or max_gap <= 0:
        return scores
    t = np.asarray(times, dtype=float)
    zero = scores <= 0.0
    i = 0
    while i < n:
        if not zero[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and zero[j + 1]:
            j += 1
        # Interior gaps only: a run at either end has nothing to interpolate from.
        if i > 0 and j < n - 1 and (t[j] - t[i]) <= max_gap:
            left, right = scores[i - 1], scores[j + 1]
            span = j - i + 2
            for k in range(i, j + 1):
                w = (k - i + 1) / span
                scores[k] = left + (right - left) * w
        i = j + 1
    return scores


def segment_scores(
    detector: Detector,
    scores: np.ndarray,
    feats: Sequence[FrameFeatures],
    *,
    person_id: int = 0,
) -> list[Event]:
    """Apply smoothing + hysteresis to one detector's scores and build Events."""
    if not len(feats):
        return []
    times = [f.t for f in feats]
    scores = _bridge_dropouts(np.asarray(scores, dtype=float), times, detector.max_gap)
    window = _frame_window(times, detector.smooth)
    smoothed = moving_average(scores, window)

    events: list[Event] = []
    for sp in hysteresis_spans(
        smoothed,
        times,
        enter=detector.enter,
        exit=detector.exit,
        min_duration=detector.min_duration,
        max_gap=detector.max_gap,
    ):
        rom: dict[str, float] = {}
        if detector.measure is not None:
            rom = {
                k: v
                for k, v in detector.measure(feats, sp.i0, sp.i1).items()
                if v is not None and not (isinstance(v, float) and math.isnan(v))
            }
        ev_fields: dict[str, float] = {}
        if detector.evidence is not None:
            ev_fields = {
                k: float(v)
                for k, v in detector.evidence(feats, sp.peak_index).items()
                if v is not None and not (isinstance(v, float) and math.isnan(v))
            }
        ev = Event(
            kind=detector.kind,
            label=detector.label,
            family=detector.family,
            person_id=person_id,
            start_t=float(times[sp.i0]),
            end_t=float(times[sp.i1]),
            start_index=sp.i0,
            end_index=sp.i1,
            confidence=sp.mean,
            peak=sp.peak,
            peak_t=float(times[sp.peak_index]),
            evidence=ev_fields,
            range_of_movement=rom,
            intention=detector.intention,
            note=detector.note,
        )
        if detector.describe is not None:
            ev.description = detector.describe(ev, feats)
        events.append(ev)
    return events


def run_detectors(
    detectors: Sequence[Detector],
    feats: list[FrameFeatures],
    baseline: Baseline,
    *,
    person_id: int = 0,
) -> list[Event]:
    """Run every detector over one performer's features and collect events.

    Detectors are independent and events may overlap — "pointing while leaning
    in" is two true observations about the same moment, not a conflict to
    resolve.
    """
    events: list[Event] = []
    for det in detectors:
        scores = det.run(feats, baseline)
        events.extend(segment_scores(det, scores, feats, person_id=person_id))
    events.sort(key=lambda e: (e.start_t, e.kind, e.label))
    return events


# --- helpers used by detector `measure` callbacks -----------------------------


def travel(values: Sequence[float]) -> float:
    """Peak-to-trough range of a value over an event, ignoring gaps."""
    arr = np.asarray([v for v in values if v is not None and not math.isnan(v)], dtype=float)
    if arr.size == 0:
        return math.nan
    return float(arr.max() - arr.min())


def peak_abs(values: Sequence[float]) -> float:
    arr = np.asarray([v for v in values if v is not None and not math.isnan(v)], dtype=float)
    if arr.size == 0:
        return math.nan
    return float(np.max(np.abs(arr)))


def mean_of(values: Sequence[float]) -> float:
    arr = np.asarray([v for v in values if v is not None and not math.isnan(v)], dtype=float)
    if arr.size == 0:
        return math.nan
    return float(arr.mean())


def zero_crossings(values: Sequence[float], min_amplitude: float = 0.0) -> int:
    """Count sign changes, ignoring wobble below `min_amplitude`.

    Used to recognise repetition: an oscillating wrist is a beat gesture, an
    oscillating yaw is a head shake.
    """
    arr = np.asarray([v for v in values if not math.isnan(v)], dtype=float)
    if arr.size < 2:
        return 0
    signs: list[int] = []
    for v in arr:
        if abs(v) < min_amplitude:
            continue
        s = 1 if v > 0 else -1
        if not signs or signs[-1] != s:
            signs.append(s)
    return max(0, len(signs) - 1)
