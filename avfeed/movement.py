"""Whole-body movement: does the performer travel, and how do they stand?

Three different things get confused under "moving around", and a judge needs
them separated:

* **Locomotion** — actually crossing the space. Measured as displacement of the
  hip centre in shoulder widths, which stays meaningful whatever the framing.
* **Weight shift** — staying put but transferring weight from one leg to the
  other. Visible as the hips sliding laterally over a stationary foot base, or
  in the shoulder/hip counter-tilt when the feet are out of frame.
* **Sway and rocking** — continuous low-amplitude motion that reads as restless
  rather than purposeful.

A camera that pans or zooms moves the performer in frame without the performer
moving at all. This module cannot tell the two apart from landmarks alone, so it
normalizes by body scale (which absorbs zoom) and flags apparent travel as
"apparent" in the description. That caveat is reported rather than hidden.
"""

from __future__ import annotations

import math

import numpy as np

from avfeed.geometry import moving_median, percentile, ramp
from avfeed.landmarks import POSE
from avfeed.phrasing import amplitude_word, duration_word, join_clauses
from avfeed.segment import Detector, mean_of, travel, zero_crossings
from avfeed.types import Baseline, Event, FrameFeatures, PoseFrame

#: Landmarks that place the foot base, when it is in frame at all.
_FOOT_VIS_MIN = 0.5


def attach_movement_features(feats: list[FrameFeatures], frames: list[PoseFrame]) -> None:
    """Add stance and sway features to an existing feature series, in place.

    These need the raw landmarks (ankles are not part of `ArmFeatures`), so they
    are a separate pass rather than part of `frame_features`.
    """
    if not feats:
        return
    centers_x = np.array([f.center[0] for f in feats], dtype=float)
    rest_x = float(np.median(centers_x))

    for f, frame in zip(feats, frames, strict=False):
        w, h = frame.image_size
        aspect = (w / h) if h else 1.0
        xy = np.stack([frame.points[:, 0] * aspect, frame.points[:, 1]], axis=1)
        vis = frame.points[:, 3]
        scale = f.scale if f.scale > 0 else math.nan

        la, ra = POSE["LEFT_ANKLE"], POSE["RIGHT_ANKLE"]
        feet_visible = bool(min(vis[la], vis[ra]) >= _FOOT_VIS_MIN)
        f.feet_visible = feet_visible
        if feet_visible and not math.isnan(scale):
            f.ankle_span = float(np.linalg.norm(xy[la] - xy[ra])) / scale
            # Where the hips sit between the two feet: +1 fully over the
            # performer's left foot, -1 fully over their right.
            mid_ankle_x = (xy[la][0] + xy[ra][0]) / 2.0
            span_x = (xy[la][0] - xy[ra][0]) / 2.0
            hip_x = f.center[0] * aspect
            if abs(span_x) > 1e-6:
                f.stance_balance = float(np.clip((hip_x - mid_ankle_x) / span_x, -2.0, 2.0))
            else:
                f.stance_balance = 0.0
        else:
            f.ankle_span = math.nan
            # No foot base in frame: fall back to lateral hip offset from the
            # performer's own habitual centre, which still catches a weight
            # shift, just without knowing which leg took it.
            f.stance_balance = 0.0

        if not math.isnan(scale):
            f.hip_sway = (f.center[0] - rest_x) * aspect / scale
        else:
            f.hip_sway = 0.0

    # Smooth the derived signals: hip centre jitters frame to frame and the
    # balance ratio amplifies it.
    for attr in ("hip_sway", "stance_balance"):
        vals = moving_median(np.array([getattr(f, attr) for f in feats], dtype=float), 7)
        for f, v in zip(feats, vals, strict=False):
            setattr(f, attr, float(v))


def attach_movement_baseline(baseline: Baseline, feats: list[FrameFeatures]) -> Baseline:
    good = [f for f in feats if f.valid]
    if not good:
        return baseline
    baseline.rest_center = (
        float(np.median([f.center[0] for f in good])),
        float(np.median([f.center[1] for f in good])),
    )
    baseline.rest_stance_balance = float(np.median([f.stance_balance for f in good]))
    return baseline


# --- detectors ----------------------------------------------------------------


def _center_speed(feats: list[FrameFeatures]) -> np.ndarray:
    """Lateral speed of the hip centre, in shoulder widths per second."""
    n = len(feats)
    if n < 2:
        return np.zeros(n)
    t = np.array([f.t for f in feats], dtype=float)
    dt = np.gradient(t)
    dt[dt <= 0] = float(np.median(dt[dt > 0])) if np.any(dt > 0) else 1.0
    sway = moving_median(np.array([f.hip_sway for f in feats], dtype=float), 7)
    return np.gradient(sway) / dt


def _score_traveling(feats: list[FrameFeatures], b: Baseline) -> np.ndarray:
    """Sustained displacement of the whole body across the frame."""
    n = len(feats)
    out = np.zeros(n)
    if n < 3:
        return out
    speed = np.abs(_center_speed(feats))
    for i, f in enumerate(feats):
        if not f.valid:
            continue
        out[i] = ramp(float(speed[i]), 0.25, 0.90)
    return out


def _score_weight_shift(feats: list[FrameFeatures], b: Baseline) -> np.ndarray:
    """A transfer of weight between the legs, without travelling."""
    n = len(feats)
    out = np.zeros(n)
    if n < 3:
        return out
    times = np.array([f.t for f in feats], dtype=float)
    balance = np.array([f.stance_balance - b.rest_stance_balance for f in feats], dtype=float)
    sway = np.array([f.hip_sway for f in feats], dtype=float)
    have_feet = np.array([f.feet_visible for f in feats], dtype=bool)
    speed = np.abs(_center_speed(feats))
    dt = float(np.median(np.diff(times))) or 1 / 30
    half = max(1, int(round(0.6 / dt)))  # 1.2 s window
    for i, f in enumerate(feats):
        if not f.valid:
            continue
        lo, hi = max(0, i - half), min(n, i + half + 1)
        if have_feet[lo:hi].all():
            # With a visible foot base this is unambiguous: the hips move across
            # the stance while the feet stay planted.
            moved = ramp(travel(balance[lo:hi]), 0.28, 0.75)
        else:
            # Otherwise infer it from the hips sliding sideways by a fraction of
            # a shoulder width, which a step would exceed.
            moved = ramp(travel(sway[lo:hi]), 0.10, 0.30) * 0.75
        settled = ramp(float(np.max(speed[lo:hi])), 0.85, 0.30)
        out[i] = min(moved, settled)
    return out


def _score_sway(feats: list[FrameFeatures], b: Baseline) -> np.ndarray:
    """Continuous rocking: repeated lateral reversals without going anywhere."""
    n = len(feats)
    out = np.zeros(n)
    if n < 5:
        return out
    times = np.array([f.t for f in feats], dtype=float)
    sway = np.array([f.hip_sway for f in feats], dtype=float)
    vel = _center_speed(feats)
    dt = float(np.median(np.diff(times))) or 1 / 30
    half = max(1, int(round(1.5 / dt)))  # 3 s window
    for i, f in enumerate(feats):
        if not f.valid:
            continue
        lo, hi = max(0, i - half), min(n, i + half + 1)
        reversals = zero_crossings(vel[lo:hi], min_amplitude=0.12)
        amplitude = travel(sway[lo:hi])
        out[i] = min(
            ramp(reversals, 2.0, 5.0),
            ramp(amplitude, 0.08, 0.25),
            # Large amplitude means pacing, which is a different observation.
            ramp(amplitude, 1.20, 0.70),
        )
    return out


def _score_planted(feats: list[FrameFeatures], b: Baseline) -> np.ndarray:
    """Held still: the counterpart of the movement detectors, and often a virtue."""
    n = len(feats)
    out = np.zeros(n)
    if n < 3:
        return out
    times = np.array([f.t for f in feats], dtype=float)
    sway = np.array([f.hip_sway for f in feats], dtype=float)
    speed = np.abs(_center_speed(feats))
    dt = float(np.median(np.diff(times))) or 1 / 30
    half = max(1, int(round(1.25 / dt)))
    for i, f in enumerate(feats):
        if not f.valid:
            continue
        lo, hi = max(0, i - half), min(n, i + half + 1)
        out[i] = min(
            ramp(float(np.max(speed[lo:hi])), 0.22, 0.06),
            ramp(travel(sway[lo:hi]), 0.14, 0.04),
        )
    return out


def _movement_measure(feats, i0: int, i1: int) -> dict[str, float]:
    sl = feats[i0 : i1 + 1]
    sway = [f.hip_sway for f in sl]
    balance = [f.stance_balance for f in sl]
    speeds = np.abs(_center_speed(list(sl))) if len(sl) > 1 else np.zeros(1)
    net = (sway[-1] - sway[0]) if sway else math.nan
    return {
        "lateral_travel_sw": travel(sway),
        "net_displacement_sw": net,
        "peak_speed_sw_s": float(np.max(speeds)) if speeds.size else math.nan,
        "stance_balance_range": travel(balance),
        "mean_ankle_span_sw": mean_of([f.ankle_span for f in sl]),
    }


def _movement_evidence(feats, peak: int) -> dict[str, float]:
    f = feats[peak]
    return {
        "hip_sway_sw": f.hip_sway,
        "stance_balance": f.stance_balance,
        "center_x": f.center[0],
        "feet_visible": 1.0 if f.feet_visible else 0.0,
    }


def _describe_traveling(ev: Event, feats) -> str:
    net = ev.range_of_movement.get("net_displacement_sw", math.nan)
    span = ev.range_of_movement.get("lateral_travel_sw", math.nan)
    direction = "toward their own left" if net > 0 else "toward their own right"
    return join_clauses(
        [
            f"Performer moved {direction} across the frame",
            f"{amplitude_word(span)} travel of {abs(net):.2f} shoulder-widths net "
            f"({span:.2f} covered)",
            f"peak {ev.range_of_movement.get('peak_speed_sw_s', float('nan')):.2f} "
            f"shoulder-widths/s",
            f"{ev.duration:.1f}s",
            "apparent motion in frame; a camera pan would look the same",
        ]
    )


def _describe_weight_shift(ev: Event, feats) -> str:
    had_feet = ev.evidence.get("feet_visible", 0.0) > 0.5
    rng = ev.range_of_movement.get("stance_balance_range", math.nan)
    sway = ev.range_of_movement.get("lateral_travel_sw", math.nan)
    if had_feet:
        detail = (
            f"hips crossed {rng:.2f} of the stance width between the feet, "
            "which stayed planted"
        )
    else:
        detail = (
            f"hips slid {sway:.2f} shoulder-widths sideways; feet were out of "
            "frame, so which leg took the weight is not determinable"
        )
    return join_clauses(
        [
            "Weight shifted from one leg to the other without travelling",
            detail,
            f"{duration_word(ev.duration)}, {ev.duration:.1f}s",
        ]
    )


def movement_detectors() -> list[Detector]:
    """Whole-body movement detectors (kind="movement")."""
    return [
        Detector(
            kind="movement",
            label="traveling",
            family="locomotion",
            intention=(
                "covering ground - used well it marks a transition between "
                "sections; used constantly it reads as pacing"
            ),
            score_series=_score_traveling,
            measure=_movement_measure,
            evidence=_movement_evidence,
            describe=_describe_traveling,
            enter=0.55,
            exit=0.35,
            min_duration=0.40,
            smooth=0.25,
        ),
        Detector(
            kind="movement",
            label="weight_shift",
            family="stance",
            intention=(
                "a postural reset; frequently punctuates a change of thought, but "
                "repeated endlessly it reads as discomfort"
            ),
            score_series=_score_weight_shift,
            measure=_movement_measure,
            evidence=_movement_evidence,
            describe=_describe_weight_shift,
            enter=0.60,
            exit=0.40,
            min_duration=0.50,
            smooth=0.3,
        ),
        Detector(
            kind="movement",
            label="swaying",
            family="restlessness",
            intention=(
                "rocking in place: rarely intentional, and it competes with "
                "whatever is being said for the audience's attention"
            ),
            score_series=_score_sway,
            measure=_movement_measure,
            evidence=_movement_evidence,
            describe=lambda ev, feats: join_clauses(
                [
                    "Rocking side to side in place",
                    f"{amplitude_word(ev.range_of_movement.get('lateral_travel_sw', float('nan')))} "
                    f"amplitude, {ev.range_of_movement.get('lateral_travel_sw', float('nan')):.2f} "
                    "shoulder-widths",
                    f"{duration_word(ev.duration)}, {ev.duration:.1f}s",
                ]
            ),
            enter=0.60,
            exit=0.40,
            min_duration=2.00,
            smooth=0.4,
        ),
        Detector(
            kind="movement",
            label="planted",
            family="stance",
            intention=(
                "holding still: gives the words the floor, and makes the next "
                "movement land harder"
            ),
            score_series=_score_planted,
            measure=_movement_measure,
            evidence=_movement_evidence,
            describe=lambda ev, feats: join_clauses(
                [
                    "Standing still, with no lateral travel of the body",
                    f"{duration_word(ev.duration)}, {ev.duration:.1f}s",
                ]
            ),
            enter=0.70,
            exit=0.50,
            min_duration=2.50,
            smooth=0.4,
        ),
    ]


def stage_metrics(feats: list[FrameFeatures], b: Baseline) -> dict[str, float]:
    """Summary movement statistics for the whole recording."""
    good = [f for f in feats if f.valid]
    if not good:
        return {}
    sway = [f.hip_sway for f in good]
    speeds = np.abs(_center_speed(good))
    return {
        "stage_span_sw": round(travel(sway), 3),
        "mean_lateral_speed_sw_s": round(float(np.mean(speeds)), 3),
        "p95_lateral_speed_sw_s": round(percentile(speeds, 95), 3),
        "fraction_feet_visible": round(sum(1 for f in good if f.feet_visible) / len(good), 3),
    }
