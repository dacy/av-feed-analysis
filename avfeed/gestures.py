"""Body gesture taxonomy: what the hands, arms and torso are doing.

Each entry is a `Detector` that scores every frame in 0..1 and knows how to
describe itself. The taxonomy follows the distinctions that matter when judging
a speech or a stand-up set, grouped by communicative function:

* **deictic** — pointing, directing attention to something.
* **beat** — rhythmic strokes that mark emphasis rather than meaning.
* **iconic/metaphoric** — hands depicting size, scope, contrast.
* **posture** — sustained stances that colour everything said over them.
* **adaptor** — self-touch and closed shapes, usually leaked nerves rather than
  intentional communication.

Scores are graded rather than binary: a half-raised hand scores ~0.5 and the
segmenter's hysteresis decides whether that becomes an event, so borderline
gestures degrade into low confidence instead of vanishing.
"""

from __future__ import annotations

import math

import numpy as np

from avfeed.geometry import band, clamp, ramp
from avfeed.landmarks import SIDES
from avfeed.phrasing import (
    amplitude_word,
    duration_word,
    height_phrase,
    join_clauses,
    speed_word,
)
from avfeed.segment import Detector, mean_of, travel, zero_crossings
from avfeed.types import ArmFeatures, Baseline, Event, FrameFeatures

# --- shared measure / evidence callbacks --------------------------------------


def _arm_measure(*sides: str):
    """Range-of-movement for one or both arms over the event."""

    def fn(feats, i0: int, i1: int) -> dict[str, float]:
        sl = feats[i0 : i1 + 1]
        out: dict[str, float] = {}
        for side in sides:
            p = side[0]  # "l" / "r" prefix keeps the JSON keys short
            arms = [f.arm(side) for f in sl]
            out[f"{p}_vertical_travel_sw"] = travel([a.wrist_height for a in arms])
            out[f"{p}_lateral_travel_sw"] = travel([a.wrist_outward for a in arms])
            out[f"{p}_peak_height_sw"] = max(
                (a.wrist_height for a in arms if not math.isnan(a.wrist_height)), default=math.nan
            )
            out[f"{p}_peak_speed_sw_s"] = max((a.speed for a in arms), default=math.nan)
            out[f"{p}_elbow_range_deg"] = travel([a.elbow_angle for a in arms])
            out[f"{p}_mean_extension"] = mean_of([a.arm_extension for a in arms])
        if len(sides) > 1:
            out["hands_distance_range_sw"] = travel([f.hands_distance for f in sl])
            out["max_hands_distance_sw"] = max(
                (f.hands_distance for f in sl if not math.isnan(f.hands_distance)),
                default=math.nan,
            )
        return out

    return fn


def _arm_evidence(*sides: str):
    def fn(feats, peak: int) -> dict[str, float]:
        f = feats[peak]
        out: dict[str, float] = {"scale_shoulder_width": f.scale}
        for side in sides:
            p = side[0]
            a = f.arm(side)
            out[f"{p}_wrist_height_sw"] = a.wrist_height
            out[f"{p}_wrist_outward_sw"] = a.wrist_outward
            out[f"{p}_arm_extension"] = a.arm_extension
            out[f"{p}_elbow_angle_deg"] = a.elbow_angle
            if a.hand is not None:
                out[f"{p}_hand_openness"] = a.hand.openness
                out[f"{p}_extended_fingers"] = float(a.hand.extended_fingers)
        if len(sides) > 1:
            out["hands_distance_sw"] = f.hands_distance
        return out

    return fn


def _rom(ev: Event, key: str) -> float:
    return ev.range_of_movement.get(key, math.nan)


def _hand_clause(arm: ArmFeatures) -> str:
    """Finger-level detail, when hand landmarks were available."""
    return f"hand shape: {arm.hand.label}" if arm.hand is not None else ""


def _travel_clause(ev: Event, prefix: str) -> str:
    vert = _rom(ev, f"{prefix}_vertical_travel_sw")
    lat = _rom(ev, f"{prefix}_lateral_travel_sw")
    speed = _rom(ev, f"{prefix}_peak_speed_sw_s")
    if math.isnan(vert) and math.isnan(lat):
        return ""
    reach = max(v for v in (vert, lat) if not math.isnan(v))
    return (
        f"{amplitude_word(reach)} range of movement "
        f"({vert:.2f} vertical / {lat:.2f} lateral shoulder-widths, "
        f"{speed_word(speed)} peak {speed:.1f} sw/s)"
    )


# --- single-arm detectors -----------------------------------------------------


def _score_hand_raised(side: str):
    def fn(f: FrameFeatures, b: Baseline) -> float:
        a = f.arm(side)
        if not a.visible:
            return 0.0
        # Raised means clearly above the shoulder line *and* the arm carrying it
        # there, so a hand resting on a high lectern does not qualify.
        above = ramp(a.wrist_height, 0.02, 0.35)
        lifted = ramp(a.wrist_height - b.rest_wrist_height[side], 0.35, 0.85)
        return min(above, max(lifted, 0.55), ramp(a.arm_extension, 0.42, 0.68))

    return fn


def _describe_hand_raised(side: str):
    def fn(ev: Event, feats) -> str:
        a = feats[ev.end_index if ev.end_index < len(feats) else -1].arm(side)
        peak_h = _rom(ev, f"{side[0]}_peak_height_sw")
        return join_clauses(
            [
                f"{side} hand raised {height_phrase(peak_h)} "
                f"(peak {peak_h:.2f} shoulder-widths above the shoulder line)",
                f"arm {100 * _rom(ev, f'{side[0]}_mean_extension'):.0f}% extended",
                _travel_clause(ev, side[0]),
                _hand_clause(a),
                f"{duration_word(ev.duration)}, {ev.duration:.1f}s",
            ]
        )

    return fn


def _score_pointing(side: str):
    def fn(f: FrameFeatures, b: Baseline) -> float:
        a = f.arm(side)
        if not a.visible:
            return 0.0
        # Necessary condition: the hand is out in gesture space, away from the
        # body and not above the head. Finger evidence only ever *modulates*
        # this - it can never substitute for it, or an idly pointing finger at
        # the performer's side would score as a point.
        placement = min(band(a.wrist_height, -0.70, 0.95), ramp(a.wrist_outward, 0.35, 0.80))
        extended = ramp(a.arm_extension, 0.55, 0.88)
        if a.hand is None:
            # No finger data: an extended arm out in space is all the evidence
            # there is, so cap below what a visible pointing finger reaches.
            return min(placement, extended) * 0.85
        if a.hand.is_point:
            # The finger is the defining cue; arm extension grades how emphatic.
            return placement * (0.65 + 0.35 * extended)
        return min(placement, extended) * 0.35

    return fn


def _describe_pointing(side: str):
    def fn(ev: Event, feats) -> str:
        a = feats[min(ev.end_index, len(feats) - 1)].arm(side)
        target = "outward and up" if _rom(ev, f"{side[0]}_peak_height_sw") > 0.1 else "outward"
        return join_clauses(
            [
                f"{side} arm extended to point {target}",
                f"{100 * _rom(ev, f'{side[0]}_mean_extension'):.0f}% extension, "
                f"elbow opening through {_rom(ev, f'{side[0]}_elbow_range_deg'):.0f}deg",
                _travel_clause(ev, side[0]),
                _hand_clause(a),
                f"{ev.duration:.1f}s",
            ]
        )

    return fn


def _score_hand_to_face(side: str):
    def fn(f: FrameFeatures, b: Baseline) -> float:
        a = f.arm(side)
        if not a.visible:
            return 0.0
        near = ramp(a.hand_to_head, 0.80, 0.35)
        folded = ramp(a.arm_extension, 0.95, 0.55)
        return min(near, folded)

    return fn


def _describe_hand_to_face(side: str):
    def fn(ev: Event, feats) -> str:
        f = feats[min(ev.start_index, len(feats) - 1)]
        dist = ev.evidence.get("hand_to_head_sw", f.arm(side).hand_to_head)
        return join_clauses(
            [
                f"{side} hand brought to the face or head "
                f"(closest approach {dist:.2f} shoulder-widths)",
                _travel_clause(ev, side[0]),
                f"{duration_word(ev.duration)}, {ev.duration:.1f}s",
            ]
        )

    return fn


def _score_beat(side: str):
    """Rhythmic emphasis strokes, recognisable only across frames."""

    def fn(feats: list[FrameFeatures], b: Baseline) -> np.ndarray:
        n = len(feats)
        out = np.zeros(n)
        if n < 3:
            return out
        times = np.array([f.t for f in feats], dtype=float)
        vy = np.array([f.arm(side).vertical_speed for f in feats], dtype=float)
        h = np.array([f.arm(side).wrist_height for f in feats], dtype=float)
        vis = np.array([f.arm(side).visible for f in feats], dtype=bool)
        dt = float(np.median(np.diff(times))) or 1 / 30
        half = max(1, int(round(0.45 / dt)))  # ~0.9 s window: 1-3 beats
        for i in range(n):
            lo, hi = max(0, i - half), min(n, i + half + 1)
            if not vis[lo:hi].any():
                continue
            reversals = zero_crossings(vy[lo:hi], min_amplitude=0.30)
            amplitude = travel(h[lo:hi])
            # A beat is repeated direction change with real amplitude, held in
            # gesture space rather than hanging at the side.
            out[i] = min(
                ramp(reversals, 1.0, 3.0),
                ramp(amplitude, 0.08, 0.30),
                band(float(np.nanmean(h[lo:hi])), -1.15, 0.65),
            )
        return out

    return fn


def _describe_beat(side: str):
    def fn(ev: Event, feats) -> str:
        sl = feats[ev.start_index : ev.end_index + 1]
        vy = [f.arm(side).vertical_speed for f in sl]
        reversals = zero_crossings(vy, min_amplitude=0.30)
        rate = reversals / max(ev.duration, 1e-6) / 2.0
        return join_clauses(
            [
                f"{side} hand beating time with {reversals} direction changes "
                f"(~{rate:.1f} strokes/s)",
                _travel_clause(ev, side[0]),
                f"{duration_word(ev.duration)}, {ev.duration:.1f}s",
            ]
        )

    return fn


def _score_fist(side: str):
    def fn(f: FrameFeatures, b: Baseline) -> float:
        a = f.arm(side)
        if not a.visible or a.hand is None:
            return 0.0
        # Every finger must be curled. Mean openness is low for a pointing hand
        # too, so using the mean would report every point as a fist.
        most_open = max(a.hand.extension[k] for k in ("index", "middle", "ring", "pinky"))
        closed = ramp(1.0 - most_open, 0.60, 0.80)
        return min(closed, band(a.wrist_height, -1.05, 0.85))

    return fn


def _score_enumerating(side: str):
    def fn(f: FrameFeatures, b: Baseline) -> float:
        a = f.arm(side)
        if not a.visible or a.hand is None:
            return 0.0
        n = a.hand.extended_fingers
        if a.hand.is_point or not (2 <= n <= 4):
            return 0.0
        return min(1.0, band(a.wrist_height, -0.80, 0.80), ramp(a.hand.openness, 0.30, 0.55))

    return fn


# --- two-arm and torso detectors ----------------------------------------------


def _score_both_raised(f: FrameFeatures, b: Baseline) -> float:
    scores = []
    for side in SIDES:
        a = f.arm(side)
        if not a.visible:
            return 0.0
        scores.append(min(ramp(a.wrist_height, 0.02, 0.30), ramp(a.arm_extension, 0.42, 0.68)))
    return min(scores)


def _score_open_palms(f: FrameFeatures, b: Baseline) -> float:
    scores = []
    for side in SIDES:
        a = f.arm(side)
        if not a.visible:
            return 0.0
        geometry = min(
            band(a.wrist_height, -0.95, 0.40),
            ramp(a.wrist_outward, 0.45, 0.75),
            # Presenting happens with the elbows bent, so this only rules out an
            # arm folded flat against the chest or locked straight out.
            band(a.arm_extension, 0.30, 0.95),
        )
        if a.hand is None:
            weight = 0.70  # posture is right but the palm cannot be confirmed
        elif a.hand.is_open_palm and a.hand.palm_facing in ("camera", "up"):
            weight = 1.00
        elif a.hand.is_open_palm:
            weight = 0.85
        else:
            weight = 0.35
        scores.append(geometry * weight)
    return min(scores)


def _score_expansive(f: FrameFeatures, b: Baseline) -> float:
    if not (f.left.visible and f.right.visible):
        return 0.0
    wide = ramp(f.hands_distance, 1.60, 2.60)
    spread = ramp(f.hands_distance - b.rest_hands_distance, 0.60, 1.30)
    lifted = ramp(f.hands_height_mean, -1.10, -0.55)
    # Both arms have to be doing it. One raised arm and one at rest is also a
    # wide hand separation, but it is not an expansive gesture.
    symmetric = ramp(abs(f.left.wrist_height - f.right.wrist_height), 0.90, 0.35)
    reaching = min(ramp(f.left.wrist_outward, 0.45, 0.85), ramp(f.right.wrist_outward, 0.45, 0.85))
    return min(max(wide, spread * 0.9), lifted, symmetric, reaching)


def _score_hands_clasped(f: FrameFeatures, b: Baseline) -> float:
    if not (f.left.visible and f.right.visible):
        return 0.0
    together = ramp(f.hands_distance, 0.60, 0.28)
    low = ramp(f.hands_height_mean, -0.40, -0.75)
    # Hands joined behind the back are also close together and low. Depth is the
    # only thing that separates the two, so require the hands to be in front.
    depths = [a.wrist_depth for a in f.arms() if not math.isnan(a.wrist_depth)]
    in_front = ramp(max(depths), 0.35, 0.15) if depths else 1.0
    return min(together, low, in_front)


def _score_arms_crossed(f: FrameFeatures, b: Baseline) -> float:
    if not (f.left.visible and f.right.visible):
        return 0.0
    # Each wrist has travelled past the midline onto the opposite side, which is
    # what `wrist_outward` going negative means.
    crossed = min(
        ramp(-f.left.wrist_outward, 0.02, 0.28),
        ramp(-f.right.wrist_outward, 0.02, 0.28),
    )
    chest = band(f.hands_height_mean, -1.00, -0.10)
    return min(crossed, chest, band(f.hands_distance, 0.20, 1.40))


def _score_hands_on_hips(f: FrameFeatures, b: Baseline) -> float:
    scores = []
    for side in SIDES:
        a = f.arm(side)
        if not a.visible:
            return 0.0
        near_hip = ramp(a.wrist_to_hip, 0.55, 0.25)
        # Elbow winging carries this detector. A relaxed hanging hand also sits
        # close to the hip landmark, so proximity alone would flag every neutral
        # stance; what makes it akimbo is the elbow swinging clear of the
        # shoulder line while the wrist stays tucked in at the hip.
        # A relaxed near-straight arm puts the elbow around 0.6 shoulder-widths
        # out; akimbo pushes it past 0.85. The margin is genuinely narrow from a
        # frontal view, which is why this detector needs a high `enter`.
        winged_out = ramp(a.elbow_outward, 0.68, 0.92)
        tucked = ramp(a.elbow_outward - a.wrist_outward, 0.20, 0.50)
        scores.append(min(near_hip, winged_out, tucked))
    return min(scores)


def _score_hands_behind_back(f: FrameFeatures, b: Baseline) -> float:
    scores = []
    for side in SIDES:
        a = f.arm(side)
        if not a.visible or math.isnan(a.wrist_depth):
            return 0.0
        behind = ramp(a.wrist_depth, 0.18, 0.45)
        low = ramp(a.wrist_height, -0.70, -1.00)
        scores.append(min(behind, low))
    return min(scores)


def _score_shrug(f: FrameFeatures, b: Baseline) -> float:
    scores = []
    for side in SIDES:
        a = f.arm(side)
        rest = b.rest_shoulder_ear.get(side, math.nan)
        if math.isnan(a.shoulder_ear) or math.isnan(rest) or rest <= 1e-6:
            return 0.0
        # The shoulder riding up toward the ear shortens this distance.
        scores.append(ramp(a.shoulder_ear / rest, 0.94, 0.78))
    return min(scores)


def _score_lean(direction: str):
    def fn(f: FrameFeatures, b: Baseline) -> float:
        if math.isnan(f.torso_lean):
            return 0.0
        delta = f.torso_lean - b.rest_torso_lean
        if direction == "back":
            delta = -delta
        return ramp(delta, 0.05, 0.18)

    return fn


def _torso_measure(feats, i0: int, i1: int) -> dict[str, float]:
    sl = feats[i0 : i1 + 1]
    return {
        "lean_range_rel": travel([f.torso_lean for f in sl]),
        "tilt_range_deg": travel([f.torso_tilt for f in sl]),
    }


def _torso_evidence(feats, peak: int) -> dict[str, float]:
    f = feats[peak]
    return {"torso_lean_rel": f.torso_lean, "torso_tilt_deg": f.torso_tilt}


def _shoulder_measure(feats, i0: int, i1: int) -> dict[str, float]:
    sl = feats[i0 : i1 + 1]
    return {
        "l_shoulder_ear_range_sw": travel([f.left.shoulder_ear for f in sl]),
        "r_shoulder_ear_range_sw": travel([f.right.shoulder_ear for f in sl]),
    }


# --- taxonomy -----------------------------------------------------------------


def _side_detectors(side: str) -> list[Detector]:
    p = side[0]
    return [
        Detector(
            label=f"hand_raised_{side}",
            family="emphatic",
            intention=(
                "lifting the hand into shared space to claim attention or mark a "
                "high point in the delivery"
            ),
            score=_score_hand_raised(side),
            measure=_arm_measure(side),
            evidence=_arm_evidence(side),
            describe=_describe_hand_raised(side),
            min_duration=0.30,
        ),
        Detector(
            label=f"pointing_{side}",
            family="deictic",
            intention=(
                "directing the audience's attention to a specific referent - a "
                "person, a slide, or an imagined position in the space"
            ),
            score=_score_pointing(side),
            measure=_arm_measure(side),
            evidence=_arm_evidence(side),
            describe=_describe_pointing(side),
            min_duration=0.25,
        ),
        Detector(
            label=f"beat_{side}",
            family="beat",
            intention=(
                "marking rhythm and stress rather than meaning; beats normally "
                "land on the words the speaker most wants heard"
            ),
            score_series=_score_beat(side),
            measure=_arm_measure(side),
            evidence=_arm_evidence(side),
            describe=_describe_beat(side),
            enter=0.55,
            exit=0.35,
            min_duration=0.45,
        ),
        Detector(
            label=f"hand_to_face_{side}",
            family="adaptor",
            intention=(
                "self-touch adaptor: usually self-soothing rather than "
                "communicative, and often read by an audience as hesitation"
            ),
            score=_score_hand_to_face(side),
            measure=_arm_measure(side),
            evidence=lambda feats, peak, side=side: {
                **_arm_evidence(side)(feats, peak),
                "hand_to_head_sw": feats[peak].arm(side).hand_to_head,
            },
            describe=_describe_hand_to_face(side),
            min_duration=0.35,
        ),
        Detector(
            label=f"fist_{side}",
            family="emphatic",
            intention="closing the hand to add force or resolve to the point being made",
            score=_score_fist(side),
            measure=_arm_measure(side),
            evidence=_arm_evidence(side),
            describe=lambda ev, feats, side=side: join_clauses(
                [
                    f"{side} hand closed into a fist "
                    f"{height_phrase(_rom(ev, f'{side[0]}_peak_height_sw'))}",
                    _travel_clause(ev, side[0]),
                    f"{ev.duration:.1f}s",
                ]
            ),
            enter=0.65,
            min_duration=0.35,
        ),
        Detector(
            label=f"enumerating_{side}",
            family="iconic",
            intention="counting off items on the fingers, signalling an explicit list",
            score=_score_enumerating(side),
            measure=_arm_measure(side),
            evidence=_arm_evidence(side),
            describe=lambda ev, feats, side=side: join_clauses(
                [
                    f"{side} hand held up showing "
                    f"{ev.evidence.get(f'{side[0]}_extended_fingers', float('nan')):.0f} "
                    f"extended fingers",
                    _travel_clause(ev, side[0]),
                    f"{ev.duration:.1f}s",
                ]
            ),
            enter=0.65,
            min_duration=0.40,
        ),
    ]


def _bilateral_detectors() -> list[Detector]:
    both = _arm_measure("left", "right")
    both_ev = _arm_evidence("left", "right")
    return [
        Detector(
            label="both_hands_raised",
            family="emphatic",
            intention="a two-handed lift, typically a peak moment, appeal or celebration",
            score=_score_both_raised,
            measure=both,
            evidence=both_ev,
            describe=lambda ev, feats: join_clauses(
                [
                    "both hands raised above the shoulder line "
                    f"(left peak {_rom(ev, 'l_peak_height_sw'):.2f}, "
                    f"right peak {_rom(ev, 'r_peak_height_sw'):.2f} shoulder-widths)",
                    _travel_clause(ev, "l"),
                    f"{duration_word(ev.duration)}, {ev.duration:.1f}s",
                ]
            ),
            min_duration=0.30,
        ),
        Detector(
            label="open_palms",
            family="metaphoric",
            intention=(
                "presenting or offering: open palms read as candour and invite the "
                "audience in"
            ),
            score=_score_open_palms,
            measure=both,
            evidence=both_ev,
            describe=lambda ev, feats: join_clauses(
                [
                    "both palms open and turned outward in front of the body",
                    f"hands {_rom(ev, 'max_hands_distance_sw'):.2f} shoulder-widths apart "
                    f"at the widest",
                    _travel_clause(ev, "l"),
                    f"{duration_word(ev.duration)}, {ev.duration:.1f}s",
                ]
            ),
            enter=0.60,
            min_duration=0.40,
        ),
        Detector(
            label="expansive_gesture",
            family="metaphoric",
            intention=(
                "using width to depict scale, scope or inclusion - the physical "
                "counterpart of 'all of this'"
            ),
            score=_score_expansive,
            measure=both,
            evidence=both_ev,
            describe=lambda ev, feats: join_clauses(
                [
                    "arms opened wide, hands reaching "
                    f"{_rom(ev, 'max_hands_distance_sw'):.2f} shoulder-widths apart",
                    f"{amplitude_word(_rom(ev, 'hands_distance_range_sw'))} opening "
                    f"({_rom(ev, 'hands_distance_range_sw'):.2f} shoulder-widths of spread)",
                    f"{duration_word(ev.duration)}, {ev.duration:.1f}s",
                ]
            ),
            min_duration=0.35,
        ),
        Detector(
            label="hands_clasped",
            family="posture",
            intention=(
                "hands locked together low in front; a holding pattern that keeps "
                "the hands out of the gesture space"
            ),
            score=_score_hands_clasped,
            measure=both,
            evidence=both_ev,
            describe=lambda ev, feats: join_clauses(
                [
                    "hands clasped together low in front of the body "
                    f"({_rom(ev, 'max_hands_distance_sw'):.2f} shoulder-widths apart at most)",
                    f"{duration_word(ev.duration)}, {ev.duration:.1f}s",
                ]
            ),
            min_duration=0.80,
        ),
        Detector(
            label="arms_crossed",
            family="posture",
            intention="a closed shape across the torso, commonly read as guarded or defensive",
            score=_score_arms_crossed,
            measure=both,
            evidence=both_ev,
            describe=lambda ev, feats: join_clauses(
                [
                    "arms folded across the chest, each wrist past the body midline",
                    f"{duration_word(ev.duration)}, {ev.duration:.1f}s",
                ]
            ),
            enter=0.65,
            min_duration=0.80,
        ),
        Detector(
            label="hands_on_hips",
            family="posture",
            intention="a wide, grounded stance that projects authority or challenge",
            score=_score_hands_on_hips,
            measure=both,
            evidence=both_ev,
            describe=lambda ev, feats: join_clauses(
                [
                    "both hands planted on the hips with the elbows winged outward",
                    f"{duration_word(ev.duration)}, {ev.duration:.1f}s",
                ]
            ),
            enter=0.65,
            min_duration=0.70,
        ),
        Detector(
            label="hands_behind_back",
            family="posture",
            intention=(
                "hands taken out of view behind the body, removing gesture from the "
                "delivery entirely"
            ),
            score=_score_hands_behind_back,
            measure=both,
            evidence=both_ev,
            describe=lambda ev, feats: join_clauses(
                [
                    "both hands taken behind the body and out of the audience's view",
                    f"{duration_word(ev.duration)}, {ev.duration:.1f}s",
                ]
            ),
            note="depth-based, so less reliable than the in-plane detectors",
            enter=0.70,
            exit=0.45,
            min_duration=0.90,
        ),
        Detector(
            label="shrug",
            family="metaphoric",
            intention="signalling uncertainty, concession or 'who knows' - often a comic beat",
            score=_score_shrug,
            measure=_shoulder_measure,
            evidence=lambda feats, peak: {
                "l_shoulder_ear_sw": feats[peak].left.shoulder_ear,
                "r_shoulder_ear_sw": feats[peak].right.shoulder_ear,
            },
            describe=lambda ev, feats: join_clauses(
                [
                    "both shoulders lifted toward the ears in a shrug",
                    "shoulder-to-ear distance shortened by "
                    f"{max(_rom(ev, 'l_shoulder_ear_range_sw'), _rom(ev, 'r_shoulder_ear_range_sw')):.2f} "
                    "shoulder-widths at the peak",
                    f"{ev.duration:.1f}s",
                ]
            ),
            enter=0.62,
            min_duration=0.30,
        ),
        Detector(
            label="lean_forward",
            family="posture",
            intention="closing distance with the audience, confiding or pressing a point",
            score=_score_lean("forward"),
            measure=_torso_measure,
            evidence=_torso_evidence,
            describe=lambda ev, feats: join_clauses(
                [
                    "torso leaning in toward the camera/audience",
                    f"lean shifted by {_rom(ev, 'lean_range_rel'):.2f} torso-lengths",
                    f"{duration_word(ev.duration)}, {ev.duration:.1f}s",
                ]
            ),
            note="derived from estimated depth; treat the magnitude as approximate",
            enter=0.62,
            min_duration=0.60,
        ),
        Detector(
            label="lean_back",
            family="posture",
            intention="opening distance - withdrawal, appraisal, or setting up a punchline",
            score=_score_lean("back"),
            measure=_torso_measure,
            evidence=_torso_evidence,
            describe=lambda ev, feats: join_clauses(
                [
                    "torso rocking back away from the audience",
                    f"lean shifted by {_rom(ev, 'lean_range_rel'):.2f} torso-lengths",
                    f"{duration_word(ev.duration)}, {ev.duration:.1f}s",
                ]
            ),
            note="derived from estimated depth; treat the magnitude as approximate",
            enter=0.62,
            min_duration=0.60,
        ),
    ]


def body_detectors() -> list[Detector]:
    """The full body-gesture taxonomy."""
    dets: list[Detector] = []
    for side in SIDES:
        dets.extend(_side_detectors(side))
    dets.extend(_bilateral_detectors())
    for d in dets:
        d.kind = "gesture"
    return dets


#: Labels grouped by family, for report summaries and UI filters.
def families() -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for d in body_detectors():
        out.setdefault(d.family, []).append(d.label)
    return out
