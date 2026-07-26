"""Facial expression and head movement.

Facial state comes from the FaceLandmarker's 52 ARKit-style blendshapes rather
than raw landmark geometry: the model already solves for "how much is this brow
raised", which is far more stable across faces, framings and head rotations than
measuring pixel distances between landmarks.

Everything is scored *relative to the performer's own neutral face*, estimated
over the recording. A speaker with naturally high brows is not continuously
brow-flashing, and someone with a resting smile is not continuously amused. The
same applies to head pose: what matters is deviation from how they normally hold
their head, not the absolute angle to the camera.
"""

from __future__ import annotations

import math

import numpy as np

from avfeed.geometry import band, moving_average, moving_median, percentile, ramp
from avfeed.phrasing import angle_word, duration_word, join_clauses
from avfeed.segment import Detector, mean_of, travel, zero_crossings
from avfeed.types import Baseline, Event, FaceFeatures, FaceFrame, HeadPose

# --- blendshape groups --------------------------------------------------------

BROW_UP = ("browInnerUp", "browOuterUpLeft", "browOuterUpRight")
BROW_DOWN = ("browDownLeft", "browDownRight")
SMILE = ("mouthSmileLeft", "mouthSmileRight")
FROWN = ("mouthFrownLeft", "mouthFrownRight")
SQUINT = ("eyeSquintLeft", "eyeSquintRight")
CHEEK_SQUINT = ("cheekSquintLeft", "cheekSquintRight")
EYES_WIDE = ("eyeWideLeft", "eyeWideRight")
BLINK = ("eyeBlinkLeft", "eyeBlinkRight")
LIP_PRESS = ("mouthPressLeft", "mouthPressRight")
LIP_STRETCH = ("mouthStretchLeft", "mouthStretchRight")
SNEER = ("noseSneerLeft", "noseSneerRight")
DIMPLE = ("mouthDimpleLeft", "mouthDimpleRight")

#: Blendshapes that carry expression, i.e. excluding gaze direction, blinks and
#: the jaw, which move constantly during speech and would swamp an
#: "expressiveness" measure with articulation rather than affect.
EXPRESSIVE = (
    *BROW_UP,
    *BROW_DOWN,
    *SMILE,
    *FROWN,
    *SQUINT,
    *EYES_WIDE,
    *LIP_PRESS,
    *LIP_STRETCH,
    *SNEER,
    *CHEEK_SQUINT,
    *DIMPLE,
    "mouthPucker",
    "mouthShrugUpper",
    "cheekPuff",
)


def head_pose_from_matrix(matrix: np.ndarray) -> HeadPose:
    """Euler angles from the FaceLandmarker's 4x4 facial transformation matrix.

    Signs follow the convention documented on `HeadPose`: +yaw toward the
    performer's own left, +pitch chin up, +roll tilting toward their own left
    shoulder. These assume the standard MediaPipe camera frame (x right, y down,
    z away from the camera) and an un-mirrored image; if a pipeline feeds in
    mirrored (selfie-view) frames, yaw and roll invert.
    """
    m = np.asarray(matrix, dtype=float)
    r = m[:3, :3]
    # Tait-Bryan XYZ decomposition, guarding the gimbal-lock case.
    sy = math.hypot(float(r[2, 1]), float(r[2, 2]))
    if sy < 1e-6:
        pitch = math.degrees(math.atan2(-float(r[1, 2]), float(r[1, 1])))
        yaw = math.degrees(math.atan2(-float(r[2, 0]), sy))
        roll = 0.0
    else:
        pitch = math.degrees(math.atan2(float(r[2, 1]), float(r[2, 2])))
        yaw = math.degrees(math.atan2(-float(r[2, 0]), sy))
        roll = math.degrees(math.atan2(float(r[1, 0]), float(r[0, 0])))
    tz = float(m[2, 3]) if m.shape == (4, 4) else 0.0
    # The model's y axis points down, so a chin-up rotation comes out negative.
    return HeadPose(yaw=yaw, pitch=-pitch, roll=roll, tz=tz)


# --- features -----------------------------------------------------------------


def face_feature_series(
    faces: list[FaceFrame], smooth_window: int = 5
) -> list[FaceFeatures]:
    """Build the per-frame facial feature series, with head angular velocities.

    `faces` must be one entry per sampled frame, in order; frames where no face
    was detected should carry an empty blendshape dict, which marks them invalid
    so no detector fires across the gap.
    """
    feats = [
        FaceFeatures(
            index=f.index,
            t=f.t,
            valid=bool(f.blendshapes),
            blendshapes=f.blendshapes,
            head=f.head,
        )
        for f in faces
    ]
    if len(feats) < 2:
        return feats

    times = np.array([f.t for f in feats], dtype=float)
    dt = np.gradient(times)
    dt[dt <= 0] = float(np.median(dt[dt > 0])) if np.any(dt > 0) else 1.0
    for axis in ("yaw", "pitch", "roll"):
        angles = np.array([getattr(f.head, axis) for f in feats], dtype=float)
        # Median-filter first: head-pose estimates jitter by a degree or two per
        # frame, and differencing that noise would manufacture nods and shakes.
        rate = moving_average(np.gradient(moving_median(angles, smooth_window)) / dt, smooth_window)
        for i, f in enumerate(feats):
            setattr(f, f"{axis}_rate", float(rate[i]))
    return feats


def attach_face_baseline(baseline: Baseline, feats: list[FaceFeatures]) -> Baseline:
    """Fill a `Baseline`'s facial fields from the performer's own face series."""
    good = [f for f in feats if f.valid]
    if not good:
        return baseline
    keys = set()
    for f in good:
        keys.update(f.blendshapes)
    rest: dict[str, float] = {}
    for k in keys:
        vals = [f.blendshapes.get(k, 0.0) for f in good]
        # The low end of the distribution is the neutral face: a speaker who
        # smiles half the time would otherwise have "neutral" include the smile,
        # hiding every smile from the detector.
        rest[k] = percentile(vals, 25, default=0.0)
    baseline.rest_blendshapes = rest
    baseline.rest_yaw = float(np.median([f.head.yaw for f in good]))
    baseline.rest_pitch = float(np.median([f.head.pitch for f in good]))
    baseline.rest_roll = float(np.median([f.head.roll for f in good]))
    return baseline


def _delta(f: FaceFeatures, b: Baseline, names: tuple[str, ...]) -> float:
    """Mean activation above this performer's neutral, across a group."""
    vals = [f.blendshapes.get(n, 0.0) - b.rest_bs(n) for n in names]
    return float(sum(vals) / len(vals)) if vals else 0.0


# --- facial expression detectors ----------------------------------------------


def _expr_score(names: tuple[str, ...], lo: float, hi: float, *, unless: tuple[str, ...] = ()):
    def fn(f: FaceFeatures, b: Baseline) -> float:
        if not f.valid:
            return 0.0
        score = ramp(_delta(f, b, names), lo, hi)
        if unless:
            # Suppress when a competing expression is stronger, so a broad smile
            # is not also reported as a lip stretch.
            score = min(score, ramp(_delta(f, b, unless), 0.45, 0.15))
        return score

    return fn


def _expr_measure(names: tuple[str, ...], label: str):
    def fn(feats, i0: int, i1: int) -> dict[str, float]:
        sl = feats[i0 : i1 + 1]
        vals = [mean_of([f.blendshapes.get(n, 0.0) for n in names]) for f in sl]
        return {
            f"{label}_peak_activation": max(vals) if vals else math.nan,
            f"{label}_mean_activation": mean_of(vals),
            f"{label}_activation_range": travel(vals),
        }

    return fn


def _expr_evidence(names: tuple[str, ...]):
    def fn(feats, peak: int) -> dict[str, float]:
        f = feats[peak]
        out = {n: f.blendshapes.get(n, 0.0) for n in names}
        out["head_yaw_deg"] = f.head.yaw
        out["head_pitch_deg"] = f.head.pitch
        return out

    return fn


def _expr_describe(text: str, label: str, extra: str = ""):
    def fn(ev: Event, feats) -> str:
        peak = ev.range_of_movement.get(f"{label}_peak_activation", math.nan)
        rng = ev.range_of_movement.get(f"{label}_activation_range", math.nan)
        strength = "full" if peak > 0.7 else "moderate" if peak > 0.4 else "slight"
        return join_clauses(
            [
                f"{text} ({strength}, peaking at {peak:.2f} of full activation "
                f"above this performer's neutral face)",
                f"varied by {rng:.2f} across the event" if rng > 0.15 else "",
                extra,
                f"{duration_word(ev.duration)}, {ev.duration:.1f}s",
            ]
        )

    return fn


def _score_duchenne(f: FaceFeatures, b: Baseline) -> float:
    """A smile with eye/cheek involvement, which reads as genuine."""
    if not f.valid:
        return 0.0
    mouth = ramp(_delta(f, b, SMILE), 0.18, 0.55)
    eyes = ramp(_delta(f, b, CHEEK_SQUINT + SQUINT), 0.10, 0.35)
    return min(mouth, eyes)


def _score_blink_flurry(feats: list[FaceFeatures], b: Baseline) -> np.ndarray:
    """Elevated blink rate over a moving window: a common stress tell."""
    n = len(feats)
    out = np.zeros(n)
    if n < 5:
        return out
    times = np.array([f.t for f in feats], dtype=float)
    blink = np.array([f.bs(*BLINK) for f in feats], dtype=float)
    closed = blink > 0.45
    # Count rising edges rather than frames, so one long blink is not a flurry.
    edges = np.zeros(n)
    edges[1:] = ((closed[1:]) & (~closed[:-1])).astype(float)
    dt = float(np.median(np.diff(times))) or 1 / 30
    half = max(1, int(round(1.5 / dt)))  # 3 s window
    for i in range(n):
        lo, hi = max(0, i - half), min(n, i + half + 1)
        window_s = max(times[hi - 1] - times[lo], 1e-6)
        per_min = float(edges[lo:hi].sum()) / window_s * 60.0
        # Relaxed speech runs ~15-25 blinks/min; 40+ is a marked elevation.
        out[i] = ramp(per_min, 32.0, 60.0)
    return out


def _score_deadpan(feats: list[FaceFeatures], b: Baseline) -> np.ndarray:
    """Sustained flat affect - a deliberate comic register, not an absence of data."""
    n = len(feats)
    out = np.zeros(n)
    if n < 5:
        return out
    times = np.array([f.t for f in feats], dtype=float)
    activity = np.array(
        [max((f.blendshapes.get(k, 0.0) - b.rest_bs(k)) for k in EXPRESSIVE) if f.valid else math.nan
         for f in feats],
        dtype=float,
    )
    valid = np.array([f.valid for f in feats], dtype=bool)
    dt = float(np.median(np.diff(times))) or 1 / 30
    half = max(1, int(round(1.0 / dt)))  # 2 s window
    for i in range(n):
        lo, hi = max(0, i - half), min(n, i + half + 1)
        if not valid[lo:hi].all():
            continue
        peak = float(np.nanmax(activity[lo:hi]))
        out[i] = ramp(peak, 0.16, 0.05)
    return out


# --- head movement detectors --------------------------------------------------


def _score_oscillation(axis: str, min_rate: float, min_range: float, window_s: float = 1.0):
    """Repeated reversals on one head axis: a nod (pitch) or a shake (yaw)."""

    def fn(feats: list[FaceFeatures], b: Baseline) -> np.ndarray:
        n = len(feats)
        out = np.zeros(n)
        if n < 3:
            return out
        times = np.array([f.t for f in feats], dtype=float)
        rate = np.array([getattr(f, f"{axis}_rate") for f in feats], dtype=float)
        angle = np.array([getattr(f.head, axis) for f in feats], dtype=float)
        valid = np.array([f.valid for f in feats], dtype=bool)
        dt = float(np.median(np.diff(times))) or 1 / 30
        half = max(1, int(round(window_s / 2 / dt)))
        for i in range(n):
            lo, hi = max(0, i - half), min(n, i + half + 1)
            if not valid[lo:hi].any():
                continue
            reversals = zero_crossings(rate[lo:hi], min_amplitude=min_rate)
            out[i] = min(
                ramp(reversals, 1.0, 3.0),
                ramp(travel(angle[lo:hi]), min_range, min_range * 2.2),
            )
        return out

    return fn


def _score_sustained(axis: str, direction: int, lo: float, hi: float):
    """A held head offset from this performer's neutral: a tilt, turn or chin-up."""

    def fn(f: FaceFeatures, b: Baseline) -> float:
        if not f.valid:
            return 0.0
        rest = {"yaw": b.rest_yaw, "pitch": b.rest_pitch, "roll": b.rest_roll}[axis]
        delta = (getattr(f.head, axis) - rest) * direction
        return ramp(delta, lo, hi)

    return fn


def _head_measure(axis: str):
    def fn(feats, i0: int, i1: int) -> dict[str, float]:
        sl = feats[i0 : i1 + 1]
        angles = [getattr(f.head, axis) for f in sl]
        rates = [getattr(f, f"{axis}_rate") for f in sl]
        return {
            f"{axis}_range_deg": travel(angles),
            f"{axis}_peak_deg": max(angles, key=abs) if angles else math.nan,
            f"{axis}_peak_rate_deg_s": max((abs(r) for r in rates), default=math.nan),
        }

    return fn


def _head_evidence(feats, peak: int) -> dict[str, float]:
    f = feats[peak]
    return {
        "yaw_deg": f.head.yaw,
        "pitch_deg": f.head.pitch,
        "roll_deg": f.head.roll,
        "yaw_rate_deg_s": f.yaw_rate,
        "pitch_rate_deg_s": f.pitch_rate,
    }


def _describe_oscillation(name: str, axis: str, unit: str, min_rate: float):
    def fn(ev: Event, feats) -> str:
        sl = feats[ev.start_index : ev.end_index + 1]
        rates = [getattr(f, f"{axis}_rate") for f in sl]
        # Count with the same threshold the detector scored on, so the prose
        # cannot contradict the detection. An event exists, so there is at least
        # one movement even when the recount rounds down.
        reversals = zero_crossings(rates, min_amplitude=min_rate)
        cycles = max(1.0, reversals / 2.0)
        rng = ev.range_of_movement.get(f"{axis}_range_deg", math.nan)
        return join_clauses(
            [
                f"{name}: about {cycles:.0f} {unit} over {ev.duration:.1f}s "
                f"(~{cycles / max(ev.duration, 1e-6):.1f} per second)",
                f"{angle_word(rng)} range of movement, {rng:.0f}deg of {axis} travel",
                f"peak angular rate {ev.range_of_movement.get(f'{axis}_peak_rate_deg_s', float('nan')):.0f}deg/s",
            ]
        )

    return fn


def _describe_sustained(name: str, axis: str, toward: str):
    def fn(ev: Event, feats) -> str:
        peak = ev.range_of_movement.get(f"{axis}_peak_deg", math.nan)
        rng = ev.range_of_movement.get(f"{axis}_range_deg", math.nan)
        return join_clauses(
            [
                f"{name} {toward}, reaching {abs(peak):.0f}deg from this performer's neutral",
                f"{angle_word(rng)} variation ({rng:.0f}deg) while held",
                f"{duration_word(ev.duration)}, {ev.duration:.1f}s",
            ]
        )

    return fn


def face_detectors() -> list[Detector]:
    """Facial expression detectors (kind="face")."""
    return [
        Detector(
            kind="face",
            label="brow_raise",
            family="emphasis",
            intention=(
                "a brow flash: marks emphasis, a question, or surprise, and is one "
                "of the strongest signals that a listener should pay attention here"
            ),
            score=_expr_score(BROW_UP, 0.14, 0.45),
            measure=_expr_measure(BROW_UP, "brow_up"),
            evidence=_expr_evidence(BROW_UP),
            describe=_expr_describe("Eyebrows raised", "brow_up"),
            min_duration=0.20,
            smooth=0.12,
        ),
        Detector(
            kind="face",
            label="brow_furrow",
            family="affect",
            intention=(
                "concentration, difficulty or scepticism; over a long stretch it "
                "reads to an audience as tension"
            ),
            score=_expr_score(BROW_DOWN, 0.14, 0.45),
            measure=_expr_measure(BROW_DOWN, "brow_down"),
            evidence=_expr_evidence(BROW_DOWN),
            describe=_expr_describe("Brows drawn down and together", "brow_down"),
            min_duration=0.30,
        ),
        Detector(
            kind="face",
            label="smile",
            family="affect",
            intention="warmth or amusement; invites the audience to share the moment",
            score=_expr_score(SMILE, 0.15, 0.50),
            measure=_expr_measure(SMILE, "smile"),
            evidence=_expr_evidence(SMILE + CHEEK_SQUINT),
            describe=_expr_describe("Smiling", "smile"),
            min_duration=0.30,
        ),
        Detector(
            kind="face",
            label="smile_genuine",
            family="affect",
            intention=(
                "a smile with eye and cheek involvement (Duchenne marking), which "
                "audiences read as felt rather than performed"
            ),
            score=_score_duchenne,
            measure=_expr_measure(SMILE, "smile"),
            evidence=_expr_evidence(SMILE + CHEEK_SQUINT + SQUINT),
            describe=_expr_describe(
                "Smiling with the eyes and cheeks engaged",
                "smile",
                extra="eye involvement distinguishes this from a mouth-only smile",
            ),
            enter=0.62,
            min_duration=0.35,
        ),
        Detector(
            kind="face",
            label="frown",
            family="affect",
            intention="displeasure, gravity or mock disapproval",
            score=_expr_score(FROWN, 0.14, 0.45, unless=SMILE),
            measure=_expr_measure(FROWN, "frown"),
            evidence=_expr_evidence(FROWN),
            describe=_expr_describe("Mouth corners pulled down in a frown", "frown"),
            min_duration=0.30,
        ),
        Detector(
            kind="face",
            label="eyes_wide",
            family="emphasis",
            intention="surprise or heightened stakes; often the setup or payoff of a joke",
            score=_expr_score(EYES_WIDE, 0.14, 0.42),
            measure=_expr_measure(EYES_WIDE, "eyes_wide"),
            evidence=_expr_evidence(EYES_WIDE),
            describe=_expr_describe("Eyes widened", "eyes_wide"),
            min_duration=0.20,
            smooth=0.12,
        ),
        Detector(
            kind="face",
            label="squint",
            family="affect",
            intention="scrutiny, doubt or intensity; narrows the audience's focus with it",
            score=_expr_score(SQUINT, 0.16, 0.45),
            measure=_expr_measure(SQUINT, "squint"),
            evidence=_expr_evidence(SQUINT),
            describe=_expr_describe("Eyes narrowed to a squint", "squint"),
            min_duration=0.30,
        ),
        Detector(
            kind="face",
            label="jaw_drop",
            family="emphasis",
            intention=(
                "an open-mouthed beat - astonishment or a held vowel; distinct from "
                "ordinary articulation by how far and how long the jaw stays open"
            ),
            score=_expr_score(("jawOpen",), 0.30, 0.65),
            measure=_expr_measure(("jawOpen",), "jaw_open"),
            evidence=_expr_evidence(("jawOpen", "mouthFunnel")),
            describe=_expr_describe("Jaw dropped open", "jaw_open"),
            enter=0.65,
            min_duration=0.25,
        ),
        Detector(
            kind="face",
            label="lip_press",
            family="adaptor",
            intention=(
                "lips pressed together: holding something back, or self-editing "
                "mid-thought"
            ),
            score=_expr_score(LIP_PRESS, 0.16, 0.45, unless=SMILE),
            measure=_expr_measure(LIP_PRESS, "lip_press"),
            evidence=_expr_evidence(LIP_PRESS),
            describe=_expr_describe("Lips pressed together", "lip_press"),
            min_duration=0.30,
        ),
        Detector(
            kind="face",
            label="sneer",
            family="affect",
            intention="distaste or derision, frequently played for comic effect",
            score=_expr_score(SNEER, 0.16, 0.45),
            measure=_expr_measure(SNEER, "sneer"),
            evidence=_expr_evidence(SNEER),
            describe=_expr_describe("Nose wrinkled in a sneer", "sneer"),
            min_duration=0.25,
        ),
        Detector(
            kind="face",
            label="blink_flurry",
            family="adaptor",
            intention=(
                "a burst of rapid blinking, commonly a stress or cognitive-load "
                "tell rather than anything intentional"
            ),
            score_series=_score_blink_flurry,
            measure=lambda feats, i0, i1: {
                "blink_peak_activation": max(
                    (f.bs(*BLINK) for f in feats[i0 : i1 + 1]), default=math.nan
                )
            },
            evidence=_expr_evidence(BLINK),
            describe=lambda ev, feats: join_clauses(
                [
                    "Rapid blinking well above a relaxed baseline",
                    f"{duration_word(ev.duration)}, {ev.duration:.1f}s",
                ]
            ),
            enter=0.62,
            min_duration=1.00,
            smooth=0.3,
        ),
        Detector(
            kind="face",
            label="deadpan",
            family="register",
            intention=(
                "a deliberately flat face held through a line - the straight "
                "delivery a lot of comedy depends on"
            ),
            score_series=_score_deadpan,
            measure=lambda feats, i0, i1: {},
            evidence=_expr_evidence(SMILE + BROW_UP),
            describe=lambda ev, feats: join_clauses(
                [
                    "Face held flat, with no expression rising above this "
                    "performer's neutral",
                    f"{duration_word(ev.duration)}, {ev.duration:.1f}s",
                ]
            ),
            enter=0.70,
            exit=0.50,
            min_duration=2.00,
            smooth=0.4,
        ),
    ]


def head_detectors() -> list[Detector]:
    """Head movement detectors (kind="head")."""
    return [
        Detector(
            kind="head",
            label="nod",
            family="affirmation",
            intention=(
                "affirmation or emphasis; nods also cue an audience that a point "
                "has landed and it is their turn to agree"
            ),
            score_series=_score_oscillation("pitch", min_rate=12.0, min_range=6.0, window_s=1.2),
            measure=_head_measure("pitch"),
            evidence=_head_evidence,
            describe=_describe_oscillation("Head nodding", "pitch", "nods", min_rate=12.0),
            enter=0.55,
            exit=0.35,
            min_duration=0.45,
        ),
        Detector(
            kind="head",
            label="head_shake",
            family="negation",
            intention="negation, disbelief or 'no' - often the physical half of a denial",
            score_series=_score_oscillation("yaw", min_rate=15.0, min_range=8.0, window_s=1.2),
            measure=_head_measure("yaw"),
            evidence=_head_evidence,
            describe=_describe_oscillation("Head shaking side to side", "yaw", "shakes", min_rate=15.0),
            enter=0.55,
            exit=0.35,
            min_duration=0.45,
        ),
        Detector(
            kind="head",
            label="head_tilt_left",
            family="engagement",
            intention="a tilt toward the performer's left: curiosity, empathy or playfulness",
            score=_score_sustained("roll", +1, 6.0, 16.0),
            measure=_head_measure("roll"),
            evidence=_head_evidence,
            describe=_describe_sustained("Head tilted", "roll", "toward the performer's left shoulder"),
            min_duration=0.50,
        ),
        Detector(
            kind="head",
            label="head_tilt_right",
            family="engagement",
            intention="a tilt toward the performer's right: curiosity, empathy or playfulness",
            score=_score_sustained("roll", -1, 6.0, 16.0),
            measure=_head_measure("roll"),
            evidence=_head_evidence,
            describe=_describe_sustained("Head tilted", "roll", "toward the performer's right shoulder"),
            min_duration=0.50,
        ),
        Detector(
            kind="head",
            label="head_turn_left",
            family="engagement",
            intention=(
                "turning to address another part of the room, or looking away from "
                "the audience"
            ),
            score=_score_sustained("yaw", +1, 12.0, 30.0),
            measure=_head_measure("yaw"),
            evidence=_head_evidence,
            describe=_describe_sustained("Head turned", "yaw", "toward the performer's left"),
            min_duration=0.50,
        ),
        Detector(
            kind="head",
            label="head_turn_right",
            family="engagement",
            intention=(
                "turning to address another part of the room, or looking away from "
                "the audience"
            ),
            score=_score_sustained("yaw", -1, 12.0, 30.0),
            measure=_head_measure("yaw"),
            evidence=_head_evidence,
            describe=_describe_sustained("Head turned", "yaw", "toward the performer's right"),
            min_duration=0.50,
        ),
        Detector(
            kind="head",
            label="chin_raise",
            family="stance",
            intention="chin lifted: confidence, appeal or defiance depending on context",
            score=_score_sustained("pitch", +1, 8.0, 20.0),
            measure=_head_measure("pitch"),
            evidence=_head_evidence,
            describe=_describe_sustained("Chin raised", "pitch", "above neutral"),
            min_duration=0.60,
        ),
        Detector(
            kind="head",
            label="head_down",
            family="stance",
            intention=(
                "head dropped: reading from notes, withdrawal, or the pause before "
                "a reveal"
            ),
            score=_score_sustained("pitch", -1, 8.0, 22.0),
            measure=_head_measure("pitch"),
            evidence=_head_evidence,
            describe=_describe_sustained("Head lowered", "pitch", "below neutral"),
            min_duration=0.60,
        ),
        Detector(
            kind="head",
            label="audience_scan",
            family="engagement",
            intention=(
                "sweeping the head across the room to take in the whole audience "
                "rather than fixing on one spot"
            ),
            score_series=_score_scan,
            measure=_head_measure("yaw"),
            evidence=_head_evidence,
            describe=lambda ev, feats: join_clauses(
                [
                    "Head sweeping across the audience, covering "
                    f"{ev.range_of_movement.get('yaw_range_deg', float('nan')):.0f}deg of yaw",
                    "slow and continuous rather than a repeated shake",
                    f"{ev.duration:.1f}s",
                ]
            ),
            enter=0.60,
            min_duration=1.20,
            smooth=0.4,
        ),
    ]


def _score_scan(feats: list[FaceFeatures], b: Baseline) -> np.ndarray:
    """A slow, wide yaw sweep - distinguished from a shake by being unhurried."""
    n = len(feats)
    out = np.zeros(n)
    if n < 5:
        return out
    times = np.array([f.t for f in feats], dtype=float)
    yaw = np.array([f.head.yaw for f in feats], dtype=float)
    rate = np.array([abs(f.yaw_rate) for f in feats], dtype=float)
    valid = np.array([f.valid for f in feats], dtype=bool)
    dt = float(np.median(np.diff(times))) or 1 / 30
    half = max(1, int(round(1.5 / dt)))  # 3 s window
    for i in range(n):
        lo, hi = max(0, i - half), min(n, i + half + 1)
        if not valid[lo:hi].all():
            continue
        out[i] = min(
            ramp(travel(yaw[lo:hi]), 14.0, 32.0),
            # Fast reversals mean a shake; a scan moves steadily.
            band(float(np.nanmean(rate[lo:hi])), 3.0, 26.0),
        )
    return out
