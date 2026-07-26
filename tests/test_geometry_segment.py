"""The numeric primitives and the segmenter, which every detector depends on."""

from __future__ import annotations

import math

import numpy as np
import pytest

from avfeed.geometry import band, clamp, joint_angle, moving_median, ramp
from avfeed.segment import (
    Detector,
    _bridge_dropouts,
    hysteresis_spans,
    segment_scores,
    travel,
    zero_crossings,
)
from avfeed.types import Baseline, FrameFeatures


def test_ramp_rising_and_falling():
    assert ramp(0.0, 1.0, 2.0) == 0.0
    assert ramp(1.5, 1.0, 2.0) == pytest.approx(0.5)
    assert ramp(3.0, 1.0, 2.0) == 1.0
    # lo > hi is a falling ramp, which detectors use for "closer is better"
    assert ramp(0.0, 2.0, 1.0) == 1.0
    assert ramp(3.0, 2.0, 1.0) == 0.0
    assert ramp(math.nan, 1.0, 2.0) == 0.0


def test_band_is_one_inside_and_falls_off_outside():
    assert band(0.5, 0.0, 1.0) == 1.0
    assert band(-0.30, 0.0, 1.0, soft=0.15) == 0.0
    assert 0.0 < band(-0.07, 0.0, 1.0, soft=0.15) < 1.0
    assert band(1.30, 0.0, 1.0, soft=0.15) == 0.0


def test_clamp_and_joint_angle():
    assert clamp(-1.0) == 0.0 and clamp(2.0) == 1.0
    straight = joint_angle(np.array([0.0, 0.0]), np.array([1.0, 0.0]), np.array([2.0, 0.0]))
    assert straight == pytest.approx(180.0)
    right = joint_angle(np.array([0.0, 0.0]), np.array([1.0, 0.0]), np.array([1.0, 1.0]))
    assert right == pytest.approx(90.0)


def test_moving_median_removes_single_frame_spike():
    x = np.array([0.0, 0.0, 0.0, 9.0, 0.0, 0.0, 0.0])
    assert moving_median(x, 5).max() == pytest.approx(0.0)


def test_zero_crossings_ignores_wobble_below_amplitude():
    signal = [1.0, -1.0, 1.0, -1.0]
    assert zero_crossings(signal, min_amplitude=0.5) == 3
    # The same shape at a tenth the amplitude is noise, not oscillation.
    assert zero_crossings([v * 0.1 for v in signal], min_amplitude=0.5) == 0


def test_travel_ignores_nan():
    assert travel([1.0, math.nan, 3.0]) == pytest.approx(2.0)
    assert math.isnan(travel([math.nan]))


def test_hysteresis_needs_enter_but_holds_until_exit():
    scores = np.array([0.0, 0.7, 0.5, 0.5, 0.1, 0.0])
    times = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
    spans = hysteresis_spans(scores, times, enter=0.6, exit=0.4, min_duration=0.0, max_gap=0.0)
    assert len(spans) == 1
    # Started at the 0.7 frame and held through the 0.5s, which are below `enter`
    # but above `exit`.
    assert (spans[0].i0, spans[0].i1) == (1, 3)


def test_hysteresis_never_starts_below_enter():
    scores = np.array([0.5, 0.55, 0.5])
    spans = hysteresis_spans(
        scores, [0.0, 0.1, 0.2], enter=0.6, exit=0.4, min_duration=0.0, max_gap=0.0
    )
    assert spans == []


def test_min_duration_discards_flickers():
    scores = np.array([0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0])
    times = [i * 0.1 for i in range(9)]
    spans = hysteresis_spans(
        scores, times, enter=0.6, exit=0.4, min_duration=0.25, max_gap=0.0
    )
    assert len(spans) == 1
    assert spans[0].i0 == 4


def test_gap_merging_bridges_brief_dropouts():
    scores = np.array([1.0, 1.0, 0.0, 1.0, 1.0])
    times = [0.0, 0.1, 0.2, 0.3, 0.4]
    merged = hysteresis_spans(
        scores, times, enter=0.6, exit=0.4, min_duration=0.0, max_gap=0.25
    )
    assert len(merged) == 1
    split = hysteresis_spans(
        scores, times, enter=0.6, exit=0.4, min_duration=0.0, max_gap=0.0
    )
    assert len(split) == 2


def test_bridge_dropouts_interpolates_short_zero_runs_only():
    times = [i * 0.1 for i in range(9)]
    scores = np.array([1.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0])
    out = _bridge_dropouts(scores, times, max_gap=0.15)
    # The two-frame gap spans 0.1s and is bridged; the three-frame gap spans 0.2s
    # and is left alone.
    assert out[2] > 0 and out[3] > 0
    assert out[5] == 0.0 and out[6] == 0.0
    # A leading or trailing run has nothing to interpolate between.
    lead = _bridge_dropouts(np.array([0.0, 0.0, 1.0]), [0, 0.1, 0.2], max_gap=1.0)
    assert lead[0] == 0.0


def _frames(n: int, fps: float = 10.0) -> list[FrameFeatures]:
    from avfeed.synth import BodyPose, pose_frame
    from avfeed.features import frame_features

    return [frame_features(pose_frame(BodyPose(), i, i / fps)) for i in range(n)]


def test_segment_scores_builds_events_with_measurements():
    feats = _frames(20)
    scores = np.array([0.0] * 5 + [1.0] * 10 + [0.0] * 5)
    det = Detector(
        label="probe",
        family="test",
        score=lambda f, b: 0.0,
        measure=lambda fs, i0, i1: {"width_frames": float(i1 - i0)},
        evidence=lambda fs, peak: {"peak_index": float(peak)},
        describe=lambda ev, fs: f"probe over {ev.duration:.1f}s",
        min_duration=0.2,
        smooth=0.0,
    )
    events = segment_scores(det, scores, feats)
    assert len(events) == 1
    ev = events[0]
    assert ev.label == "probe" and ev.kind == "gesture"
    assert ev.start_t == pytest.approx(0.5) and ev.end_t == pytest.approx(1.4)
    assert ev.range_of_movement["width_frames"] == pytest.approx(9.0)
    assert "probe over" in ev.description
    assert ev.confidence == pytest.approx(1.0)


def test_detector_rejects_wrong_length_series():
    feats = _frames(5)
    det = Detector(label="bad", family="test", score_series=lambda fs, b: np.zeros(3))
    with pytest.raises(ValueError, match="expected"):
        det.run(feats, Baseline(0, 0.2, {}, {}, 0.0, 0.6, 0.5))


def test_detector_without_score_functions_raises():
    det = Detector(label="empty", family="test")
    with pytest.raises(ValueError, match="neither score"):
        det.run(_frames(3), Baseline(0, 0.2, {}, {}, 0.0, 0.6, 0.5))
