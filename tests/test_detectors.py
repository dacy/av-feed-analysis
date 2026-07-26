"""Every scripted gesture, expression and movement must be found - and nothing else.

The demo script is the ground truth: each beat is a named pose held for a known
span, so a detector either fires inside its own beat (a hit) or somewhere else
(a false positive). Both directions are checked, because a taxonomy that fires
everywhere is as useless as one that never fires.
"""

from __future__ import annotations

import pytest

from avfeed import face as face_mod
from avfeed import movement as move_mod
from avfeed.gestures import body_detectors, families
from avfeed.segment import run_detectors
from tests.conftest import label_active


@pytest.fixture(scope="module")
def gesture_events(analysed):
    feats, _faces, baseline = analysed
    return run_detectors(body_detectors(), feats, baseline)


@pytest.fixture(scope="module")
def face_events(analysed):
    _feats, faces, baseline = analysed
    return run_detectors(face_mod.face_detectors(), faces, baseline)


@pytest.fixture(scope="module")
def head_events(analysed):
    _feats, faces, baseline = analysed
    return run_detectors(face_mod.head_detectors(), faces, baseline)


@pytest.fixture(scope="module")
def movement_events(analysed):
    feats, _faces, baseline = analysed
    return run_detectors(move_mod.movement_detectors(), feats, baseline)


# --- body gestures ------------------------------------------------------------


@pytest.mark.parametrize(
    ("label", "beat"),
    [
        ("open_palms", "open palms"),
        ("pointing_left", "point left hand"),
        ("beat_left", "two-handed beats"),
        ("beat_right", "two-handed beats"),
        ("expansive_gesture", "expansive"),
        ("both_hands_raised", "both hands raised"),
        ("hand_raised_left", "both hands raised"),
        ("shrug", "shrug"),
        ("hand_to_face_left", "hand to face"),
        ("hands_on_hips", "hands on hips"),
        ("hands_clasped", "hands clasped"),
        ("lean_forward", "lean in"),
        ("arms_crossed", "arms crossed"),
        ("hands_behind_back", "hands behind back"),
    ],
)
def test_scripted_gesture_is_detected(gesture_events, demo_script_spans, label, beat):
    assert label_active(gesture_events, label, demo_script_spans, beat), (
        f"{label} was not detected during the '{beat}' beat"
    )


def test_no_gestures_during_the_neutral_opening(gesture_events, demo_script_spans):
    """The rest pose must not read as a gesture.

    Arms hanging at the sides sit close to the hip landmarks and bow the elbow
    slightly outward, which is exactly what hands-on-hips looks like if the
    thresholds are loose.
    """
    start, end, _ = next(s for s in demo_script_spans if "neutral opening" in s[2])
    firing = [
        e.label for e in gesture_events if e.start_t < end - 0.3 and e.end_t > start + 0.3
    ]
    assert firing == [], f"false positives during the neutral opening: {firing}"


def test_pointing_hand_is_not_reported_as_a_fist(gesture_events, demo_script_spans):
    """A pointing hand has a low *mean* finger extension, so a naive fist rule hits."""
    assert not label_active(gesture_events, "fist_left", demo_script_spans, "point left hand")


def test_expansive_needs_both_arms(gesture_events, demo_script_spans):
    """One raised arm also puts the hands far apart, but is not an expansive gesture."""
    assert not label_active(
        gesture_events, "expansive_gesture", demo_script_spans, "point left hand", slack=0.0
    )


def test_hands_clasped_not_confused_with_hands_behind_back(gesture_events, demo_script_spans):
    """Both are low with the hands close together; only depth separates them."""
    assert not label_active(
        gesture_events, "hands_clasped", demo_script_spans, "hands behind back", slack=0.0
    )


def test_events_carry_description_intention_and_measurements(gesture_events):
    assert gesture_events
    for e in gesture_events:
        assert e.description, f"{e.label} has no description"
        assert e.intention, f"{e.label} has no stated intention"
        assert e.evidence, f"{e.label} has no evidence snapshot"
        assert e.start_t <= e.peak_t <= e.end_t
        assert 0.0 <= e.confidence <= 1.0
        assert e.duration > 0


def test_range_of_movement_is_reported_for_arm_gestures(gesture_events):
    arm = [e for e in gesture_events if e.label.startswith(("hand_raised", "pointing", "beat"))]
    assert arm
    for e in arm:
        keys = set(e.range_of_movement)
        assert any(k.endswith("_vertical_travel_sw") for k in keys), e.label
        assert any(k.endswith("_peak_speed_sw_s") for k in keys), e.label


def test_taxonomy_families_are_populated():
    fams = families()
    for expected in ("deictic", "beat", "adaptor", "posture", "emphatic", "metaphoric"):
        assert expected in fams, f"missing gesture family {expected}"


def test_beat_rate_matches_the_scripted_oscillation(gesture_events, demo_script_spans):
    """The demo beats at 2.2 Hz; the reported stroke rate should recover that."""
    start, end, _ = next(s for s in demo_script_spans if "two-handed beats" in s[2])
    beats = [
        e
        for e in gesture_events
        if e.label == "beat_left" and e.end_t > start and e.start_t < end
    ]
    assert beats
    # ~2.2 direction changes per second in each direction over the event.
    text = beats[0].description
    assert "direction changes" in text
    reversals = int(text.split("with ")[1].split(" direction")[0])
    per_sec = reversals / beats[0].duration
    assert 3.0 < per_sec < 6.0, f"implied reversal rate {per_sec:.1f}/s from '{text}'"


# --- face and head ------------------------------------------------------------


@pytest.mark.parametrize(
    ("label", "beat"),
    [
        ("brow_raise", "open palms"),
        ("brow_furrow", "two-handed beats"),
        ("squint", "two-handed beats"),
        ("eyes_wide", "expansive"),
        ("jaw_drop", "expansive"),
        ("smile", "genuine smile"),
        ("smile_genuine", "genuine smile"),
        ("lip_press", "hand to face"),
        ("frown", "arms crossed"),
        ("deadpan", "neutral opening"),
    ],
)
def test_scripted_expression_is_detected(face_events, demo_script_spans, label, beat):
    assert label_active(face_events, label, demo_script_spans, beat), (
        f"{label} was not detected during the '{beat}' beat"
    )


def test_mouth_only_smile_is_not_reported_as_genuine(analysed):
    """A Duchenne marking needs eye and cheek involvement, not just the mouth."""
    from avfeed import synth

    track = synth.render_beats(
        [
            synth.Beat(1.5, synth.BodyPose(), {"smile": 0.0}),
            synth.Beat(2.5, synth.BodyPose(), {"smile": 0.9}),  # mouth only
        ],
        fps=30,
    )
    faces = face_mod.face_feature_series(track.faces)
    from avfeed.features import estimate_baseline, feature_series

    baseline = face_mod.attach_face_baseline(
        estimate_baseline(feature_series(track.frames)), faces
    )
    events = run_detectors(face_mod.face_detectors(), faces, baseline)
    labels = {e.label for e in events}
    assert "smile" in labels
    assert "smile_genuine" not in labels


def test_head_nod_and_shake_are_distinguished(head_events, demo_script_spans):
    assert label_active(head_events, "nod", demo_script_spans, "lean in")
    assert label_active(head_events, "head_shake", demo_script_spans, "step across stage")
    # A fast yaw oscillation is a shake, not a slow audience sweep.
    assert not label_active(
        head_events, "audience_scan", demo_script_spans, "step across stage", slack=0.0
    )


def test_slow_wide_yaw_reads_as_an_audience_scan(head_events, demo_script_spans):
    assert label_active(head_events, "audience_scan", demo_script_spans, "audience scan")


def test_head_events_report_degrees(head_events):
    assert head_events
    for e in head_events:
        assert any(k.endswith("_range_deg") for k in e.range_of_movement), e.label


def test_head_pose_from_identity_matrix_is_neutral():
    import numpy as np

    pose = face_mod.head_pose_from_matrix(np.eye(4))
    assert pose.yaw == pytest.approx(0.0, abs=1e-6)
    assert pose.pitch == pytest.approx(0.0, abs=1e-6)
    assert pose.roll == pytest.approx(0.0, abs=1e-6)


def test_head_pose_recovers_a_known_rotation():
    import math

    import numpy as np

    # A 20 degree rotation about the vertical axis is a yaw of 20 degrees.
    a = math.radians(20.0)
    m = np.eye(4)
    m[:3, :3] = np.array(
        [[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]]
    )
    pose = face_mod.head_pose_from_matrix(m)
    assert abs(pose.yaw) == pytest.approx(20.0, abs=0.5)
    assert abs(pose.pitch) == pytest.approx(0.0, abs=0.5)
    assert abs(pose.roll) == pytest.approx(0.0, abs=0.5)


def test_face_detectors_stay_silent_when_no_face_was_detected():
    from avfeed.types import Baseline, FaceFrame, HeadPose

    frames = [
        FaceFrame(index=i, t=i / 30, blendshapes={}, head=HeadPose(0, 0, 0)) for i in range(120)
    ]
    faces = face_mod.face_feature_series(frames)
    baseline = Baseline(0, 0.2, {}, {}, 0.0, 0.6, 0.5)
    events = run_detectors(face_mod.face_detectors() + face_mod.head_detectors(), faces, baseline)
    assert events == []


# --- whole-body movement ------------------------------------------------------


def test_travel_weight_shift_and_stillness_are_distinguished(
    movement_events, demo_script_spans
):
    assert label_active(movement_events, "traveling", demo_script_spans, "step across stage")
    assert label_active(movement_events, "weight_shift", demo_script_spans, "weight shift")
    assert label_active(movement_events, "planted", demo_script_spans, "neutral opening")


def test_stepping_across_the_stage_is_not_reported_as_a_weight_shift(
    movement_events, demo_script_spans
):
    """Travelling also moves the hips sideways; only the feet tell them apart."""
    start, end, _ = next(s for s in demo_script_spans if "step across stage" in s[2])
    shifts = [
        e
        for e in movement_events
        if e.label == "weight_shift" and e.start_t < end - 0.5 and e.end_t > start + 0.5
    ]
    assert shifts == []


def test_movement_events_report_distance_travelled(movement_events):
    travelling = [e for e in movement_events if e.label == "traveling"]
    assert travelling
    for e in travelling:
        assert "lateral_travel_sw" in e.range_of_movement
        assert "net_displacement_sw" in e.range_of_movement
        # The caveat that a camera pan is indistinguishable must be stated.
        assert "camera pan" in e.description


def test_weight_shift_states_whether_feet_were_visible(movement_events):
    shifts = [e for e in movement_events if e.label == "weight_shift"]
    assert shifts
    assert any("feet" in e.description or "planted" in e.description for e in shifts)
