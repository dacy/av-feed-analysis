"""Aggregate delivery statistics per performer.

These are deliberately *components*, not a single score. A judging model built on
top of this can weight them however its rubric requires; collapsing them here into
one "expressiveness" number would bake in a weighting nobody validated and throw
away the information that makes a note actionable ("your hands are in gesture
space 12% of the time" is coachable, "expressiveness 0.34" is not).
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Any

import numpy as np

from avfeed.face import EXPRESSIVE
from avfeed.movement import stage_metrics
from avfeed.types import Baseline, Event, FaceFeatures, FrameFeatures

#: Gestures whose presence generally helps a delivery.
OPEN_LABELS = ("open_palms", "expansive_gesture", "both_hands_raised")
#: Shapes that close the performer off from the audience.
CLOSED_LABELS = ("arms_crossed", "hands_clasped", "hands_behind_back")


def _fraction_of(events: list[Event], labels: tuple[str, ...], duration: float) -> float:
    """Fraction of the recording covered by any of `labels`, without double counting."""
    spans = [(e.start_t, e.end_t) for e in events if e.label in labels]
    return _union_duration(spans) / duration if duration > 0 else 0.0


def _union_duration(spans: list[tuple[float, float]]) -> float:
    """Total time covered by possibly overlapping spans."""
    if not spans:
        return 0.0
    merged: list[list[float]] = []
    for start, end in sorted(spans):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return float(sum(e - s for s, e in merged))


def performer_metrics(
    events: list[Event],
    feats: list[FrameFeatures],
    face_feats: list[FaceFeatures],
    baseline: Baseline,
    duration: float,
) -> dict[str, Any]:
    """Summarise one performer's physical delivery."""
    minutes = max(duration / 60.0, 1e-6)
    gestures = [e for e in events if e.kind == "gesture"]
    faces = [e for e in events if e.kind == "face"]
    heads = [e for e in events if e.kind == "head"]

    emphatic = [e for e in gestures if e.family in ("beat", "deictic", "emphatic", "iconic", "metaphoric")]
    adaptors = [e for e in gestures if e.family == "adaptor"] + [
        e for e in faces if e.family == "adaptor"
    ]

    valid = [f for f in feats if f.valid]
    in_space = 0
    amplitudes: list[float] = []
    for f in valid:
        # "Gesture space" is the region in front of the torso from the waist up,
        # where a gesture is visible to an audience at all.
        if max(f.left.wrist_height, f.right.wrist_height) > -1.05:
            in_space += 1
    for e in gestures:
        for key in ("l_vertical_travel_sw", "r_vertical_travel_sw"):
            v = e.range_of_movement.get(key)
            if v is not None and not math.isnan(v):
                amplitudes.append(v)

    out: dict[str, Any] = {
        "tracked_fraction": round(len(valid) / max(len(feats), 1), 3),
        "gesture_count": len(gestures),
        "gestures_per_min": round(len(emphatic) / minutes, 2),
        "gesture_time_fraction": round(
            _union_duration([(e.start_t, e.end_t) for e in emphatic]) / max(duration, 1e-6), 3
        ),
        "hands_in_gesture_space_fraction": round(in_space / max(len(valid), 1), 3),
        "mean_gesture_amplitude_sw": round(float(np.mean(amplitudes)), 3) if amplitudes else 0.0,
        "max_gesture_amplitude_sw": round(float(np.max(amplitudes)), 3) if amplitudes else 0.0,
        "open_posture_fraction": round(_fraction_of(gestures, OPEN_LABELS, duration), 3),
        "closed_posture_fraction": round(_fraction_of(gestures, CLOSED_LABELS, duration), 3),
        "adaptor_count": len(adaptors),
        "adaptors_per_min": round(len(adaptors) / minutes, 2),
        "gesture_labels": dict(Counter(e.label for e in gestures).most_common()),
    }

    good_faces = [f for f in face_feats if f.valid]
    if good_faces:
        activity = [
            max(f.blendshapes.get(k, 0.0) - baseline.rest_bs(k) for k in EXPRESSIVE)
            for f in good_faces
        ]
        out.update(
            {
                "face_tracked_fraction": round(len(good_faces) / max(len(face_feats), 1), 3),
                "mean_facial_activity": round(float(np.mean(activity)), 3),
                "facial_event_count": len(faces),
                "facial_events_per_min": round(len(faces) / minutes, 2),
                "smile_time_fraction": round(
                    _fraction_of(faces, ("smile", "smile_genuine"), duration), 3
                ),
                "deadpan_time_fraction": round(_fraction_of(faces, ("deadpan",), duration), 3),
                "face_labels": dict(Counter(e.label for e in faces).most_common()),
            }
        )
        yaw = [f.head.yaw - baseline.rest_yaw for f in good_faces]
        pitch = [f.head.pitch - baseline.rest_pitch for f in good_faces]
        out.update(
            {
                "nods_per_min": round(
                    sum(1 for e in heads if e.label == "nod") / minutes, 2
                ),
                "head_shakes_per_min": round(
                    sum(1 for e in heads if e.label == "head_shake") / minutes, 2
                ),
                "audience_scans": sum(1 for e in heads if e.label == "audience_scan"),
                "head_yaw_range_deg": round(float(np.max(yaw) - np.min(yaw)), 1),
                "head_pitch_range_deg": round(float(np.max(pitch) - np.min(pitch)), 1),
                "head_labels": dict(Counter(e.label for e in heads).most_common()),
            }
        )

    out.update(stage_metrics(feats, baseline))
    movement = [e for e in events if e.kind == "movement"]
    out["movement_labels"] = dict(Counter(e.label for e in movement).most_common())
    out["planted_time_fraction"] = round(_fraction_of(movement, ("planted",), duration), 3)
    out["traveling_time_fraction"] = round(_fraction_of(movement, ("traveling",), duration), 3)
    return out
