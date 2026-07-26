"""Feature extraction: scale invariance, sign conventions, plausibility gates."""

from __future__ import annotations

import math

import pytest

from avfeed import features as feat_mod
from avfeed import synth
from avfeed.features import MAX_WRIST_HEIGHT
from avfeed.landmarks import POSE
from avfeed.synth import ArmPose, BodyPose, pose_frame


def _ff(pose: BodyPose, size=(1280, 720)):
    return feat_mod.frame_features(pose_frame(pose, 0, 0.0, size))


def test_features_are_invariant_to_camera_distance():
    """The same gesture must measure the same close up and far away.

    This is the property the whole detector layer rests on: thresholds are in
    shoulder widths precisely so they hold regardless of framing.
    """
    pose_near = BodyPose(left=ArmPose(0.4, 1.1), right=ArmPose(-1.38, 0.38), scale=1.6)
    pose_far = BodyPose(left=ArmPose(0.4, 1.1), right=ArmPose(-1.38, 0.38), scale=0.55)
    near, far = _ff(pose_near), _ff(pose_far)

    assert near.scale > far.scale * 2  # genuinely different apparent sizes
    assert near.left.wrist_height == pytest.approx(far.left.wrist_height, abs=0.02)
    assert near.left.wrist_outward == pytest.approx(far.left.wrist_outward, abs=0.02)
    assert near.left.arm_extension == pytest.approx(far.left.arm_extension, abs=0.02)
    assert near.hands_distance == pytest.approx(far.hands_distance, abs=0.03)


def test_features_are_invariant_to_frame_aspect_ratio():
    wide = _ff(BodyPose(left=ArmPose(0.0, 1.2)), size=(1920, 720))
    square = _ff(BodyPose(left=ArmPose(0.0, 1.2)), size=(720, 720))
    assert wide.left.wrist_outward == pytest.approx(square.left.wrist_outward, abs=0.02)
    assert wide.hands_distance == pytest.approx(square.hands_distance, abs=0.02)


def test_outward_is_measured_in_the_performers_own_frame():
    """`wrist_outward` is positive away from the midline on that hand's own side.

    Without this, every left/right rule would be mirrored for a performer facing
    away from the camera.
    """
    f = _ff(BodyPose(left=ArmPose(0.0, 1.3), right=ArmPose(0.0, 1.3)))
    assert f.left.wrist_outward > 1.0
    assert f.right.wrist_outward > 1.0  # same sign, opposite image directions

    crossed = _ff(BodyPose(left=ArmPose(-0.7, -0.4), right=ArmPose(-0.7, -0.4)))
    assert crossed.left.wrist_outward < 0  # past the midline
    assert crossed.right.wrist_outward < 0


def test_wrist_height_sign_and_magnitude():
    up = _ff(BodyPose(left=ArmPose(1.0, 0.6)))
    down = _ff(BodyPose(left=ArmPose(-1.38, 0.38)))
    assert up.left.wrist_height > 0.8
    assert down.left.wrist_height < -1.0


def test_arm_extension_spans_folded_to_straight():
    folded = _ff(BodyPose(left=ArmPose(-0.2, 0.55)))
    straight = _ff(BodyPose(left=ArmPose(0.0, 1.90)))
    assert folded.left.arm_extension < 0.6
    assert straight.left.arm_extension > 0.9
    assert straight.left.elbow_angle > folded.left.elbow_angle


def test_implausible_wrist_position_marks_arm_unmeasured():
    """A hallucinated limb must not become a confident finding.

    The pose model returns a full skeleton even when the arm is out of frame, and
    reports those inferred points with real-looking visibility.
    """
    frame = pose_frame(BodyPose(), 0, 0.0)
    # Teleport the wrist far above the head, as an inferred landmark can be.
    frame.points[POSE["LEFT_WRIST"], 1] -= 0.9
    f = feat_mod.frame_features(frame)
    assert abs(f.left.wrist_height) > MAX_WRIST_HEIGHT
    assert f.left.visible is False
    assert f.right.visible is True  # the other arm is unaffected


def test_degenerate_skeleton_marks_frame_invalid():
    frame = pose_frame(BodyPose(), 0, 0.0)
    # Collapse the hips onto the shoulders: no real body has this ratio.
    for name in ("LEFT_HIP", "RIGHT_HIP"):
        frame.points[POSE[name], 1] = frame.points[POSE["LEFT_SHOULDER"], 1] + 0.002
    assert feat_mod.frame_features(frame).valid is False


def test_low_visibility_landmarks_are_not_measured():
    frame = pose_frame(BodyPose(left=ArmPose(0.5, 1.0)), 0, 0.0)
    frame.points[POSE["LEFT_WRIST"], 3] = 0.1
    assert feat_mod.frame_features(frame).left.visible is False


def test_shoulder_width_falls_back_to_torso_when_foreshortened():
    """A turned performer's shoulders overlap, so the torso becomes the ruler."""
    frame = pose_frame(BodyPose(), 0, 0.0)
    ls, rs = POSE["LEFT_SHOULDER"], POSE["RIGHT_SHOULDER"]
    mid = (frame.points[ls, 0] + frame.points[rs, 0]) / 2
    frame.points[ls, 0] = mid + 0.004
    frame.points[rs, 0] = mid - 0.004
    f = feat_mod.frame_features(frame)
    assert f.valid
    # Scale comes from the torso now, so it is far larger than the collapsed
    # shoulder separation would give.
    assert f.scale > 0.05


def test_hand_shape_classification_from_synthetic_hands():
    point = _ff(BodyPose(left=ArmPose(0.2, 1.5, hand="point")))
    assert point.left.hand is not None
    assert point.left.hand.is_point
    assert not point.left.hand.is_fist, "a pointing hand has a low mean openness too"

    fist = _ff(BodyPose(left=ArmPose(-0.5, 0.8, hand="fist")))
    assert fist.left.hand.is_fist and not fist.left.hand.is_point

    palm = _ff(BodyPose(left=ArmPose(-0.5, 0.9, hand="open")))
    assert palm.left.hand.is_open_palm and palm.left.hand.extended_fingers >= 4

    thumb = _ff(BodyPose(left=ArmPose(-0.4, 0.8, hand="thumb_up")))
    assert thumb.left.hand.is_thumb_up


def test_velocity_is_zero_when_still_and_positive_when_moving():
    still = synth.render_beats(
        [synth.Beat(1.0, BodyPose(left=synth.REST, right=synth.REST))], fps=30, with_face=False
    )
    feats = feat_mod.feature_series(still.frames)
    assert max(abs(f.left.speed) for f in feats) < 0.05

    moving = synth.render_beats(
        [
            synth.Beat(0.6, BodyPose(left=ArmPose(-1.38, 0.38))),
            synth.Beat(0.6, BodyPose(left=ArmPose(1.0, 0.7)), transition=0.3),
        ],
        fps=30,
        with_face=False,
    )
    feats = feat_mod.feature_series(moving.frames)
    assert max(f.left.speed for f in feats) > 1.0
    assert max(f.left.vertical_speed for f in feats) > 0.5  # upward is positive


def test_baseline_rest_position_is_the_low_end_not_the_mean():
    """A speaker who gestures a lot must not have their neutral pulled upward."""
    track = synth.render_beats(
        [
            synth.Beat(1.0, BodyPose(left=synth.REST, right=synth.REST)),
            synth.Beat(3.0, BodyPose(left=ArmPose(0.8, 0.8), right=ArmPose(0.8, 0.8))),
        ],
        fps=30,
        with_face=False,
    )
    feats = feat_mod.feature_series(track.frames)
    baseline = feat_mod.estimate_baseline(feats)
    heights = [f.left.wrist_height for f in feats]
    mean_height = sum(heights) / len(heights)
    assert baseline.rest_wrist_height["left"] < mean_height
    assert baseline.rest_wrist_height["left"] < -0.5


def test_baseline_invalid_when_nothing_tracked():
    baseline = feat_mod.estimate_baseline([])
    assert baseline.valid is False and baseline.n_frames == 0
    assert not math.isnan(baseline.rest_torso_lean)
