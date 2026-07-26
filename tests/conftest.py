"""Shared fixtures.

Everything here is synthetic. No test needs a video file, a model download or a
network connection, so the suite runs on a fresh clone.
"""

from __future__ import annotations

import pytest

from avfeed import face as face_mod
from avfeed import features as feat_mod
from avfeed import movement as move_mod
from avfeed import synth


@pytest.fixture(scope="session")
def demo_track():
    return synth.demo_track(fps=30.0)


@pytest.fixture(scope="session")
def demo_script_spans():
    """(start, end, label) for each scripted beat, as ground truth."""
    spans = []
    t = 0.0
    for beat in synth.demo_script():
        spans.append((t, t + beat.seconds, beat.label))
        t += beat.seconds
    return spans


@pytest.fixture(scope="session")
def analysed(demo_track):
    """Features + baseline for the demo track, with every attachment applied."""
    feats = feat_mod.feature_series(demo_track.frames)
    move_mod.attach_movement_features(feats, demo_track.frames)
    baseline = feat_mod.estimate_baseline(feats)
    baseline = move_mod.attach_movement_baseline(baseline, feats)
    face_feats = face_mod.face_feature_series(demo_track.faces)
    baseline = face_mod.attach_face_baseline(baseline, face_feats)
    return feats, face_feats, baseline


def label_active(events, label: str, spans, beat_label: str, *, slack: float = 0.45) -> bool:
    """Did `label` fire during the scripted beat whose name contains `beat_label`?

    `slack` absorbs the ease-in ramp between poses: a gesture cannot be detected
    until the body has actually moved into it.
    """
    target = [s for s in spans if beat_label in s[2]]
    assert target, f"no scripted beat matching {beat_label!r}"
    start, end, _ = target[0]
    return any(
        e.label == label and e.end_t > start and e.start_t < end + slack for e in events
    )
