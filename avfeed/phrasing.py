"""Shared vocabulary for turning measurements into readable descriptions.

Descriptions quote the number *and* a qualitative word, because "0.62
shoulder-widths" is auditable while "a broad sweep" is what a coaching note
actually needs to say.
"""

from __future__ import annotations

import math

#: Bands for amplitudes measured in shoulder widths.
_AMPLITUDE_BANDS = (
    (0.12, "barely perceptible"),
    (0.30, "small"),
    (0.60, "moderate"),
    (1.00, "large"),
    (float("inf"), "sweeping"),
)

#: Bands for angular ranges in degrees (head movement).
_ANGLE_BANDS = (
    (4.0, "barely perceptible"),
    (10.0, "slight"),
    (20.0, "moderate"),
    (35.0, "pronounced"),
    (float("inf"), "extreme"),
)

_SPEED_BANDS = (
    (0.4, "slow"),
    (1.2, "unhurried"),
    (2.5, "brisk"),
    (5.0, "fast"),
    (float("inf"), "sharp"),
)


def _band(value: float, bands: tuple[tuple[float, str], ...], default: str = "unmeasured") -> str:
    if value is None or math.isnan(value):
        return default
    for upper, word in bands:
        if value < upper:
            return word
    return bands[-1][1]


def amplitude_word(travel_sw: float) -> str:
    """Qualitative size for a distance in shoulder widths."""
    return _band(travel_sw, _AMPLITUDE_BANDS)


def angle_word(range_deg: float) -> str:
    return _band(range_deg, _ANGLE_BANDS)


def speed_word(speed: float) -> str:
    return _band(speed, _SPEED_BANDS)


def duration_word(seconds: float) -> str:
    if seconds < 0.4:
        return "a flash"
    if seconds < 1.0:
        return "brief"
    if seconds < 3.0:
        return "sustained"
    if seconds < 8.0:
        return "held at length"
    return "held for a long stretch"


def confidence_word(score: float) -> str:
    if score >= 0.85:
        return "clear"
    if score >= 0.65:
        return "likely"
    return "tentative"


def height_phrase(height_sw: float) -> str:
    """Describe a wrist height relative to the shoulder line."""
    if math.isnan(height_sw):
        return "at an unmeasured height"
    if height_sw > 0.55:
        return "above head height"
    if height_sw > 0.15:
        return "above the shoulders"
    if height_sw > -0.25:
        return "at shoulder height"
    if height_sw > -0.75:
        return "at chest height"
    if height_sw > -1.15:
        return "at waist height"
    return "down by the hips"


def secs(value: float, places: int = 2) -> str:
    return f"{value:.{places}f}s"


def timestamp(t: float) -> str:
    """mm:ss.s, matching what the review UI shows."""
    if t is None or math.isnan(t):
        return "--:--"
    minutes = int(t // 60)
    return f"{minutes:d}:{t - minutes * 60:04.1f}"


def span(start: float, end: float) -> str:
    return f"{timestamp(start)}-{timestamp(end)}"


def other_side(side: str) -> str:
    return "right" if side == "left" else "left"


def sided(side: str) -> str:
    """How to name a side in prose: the performer's own side, made explicit."""
    return f"{side} (performer's own)" if side in ("left", "right") else side


def join_clauses(clauses: list[str]) -> str:
    """Join non-empty clauses into one sentence-ish string."""
    parts = [c.strip() for c in clauses if c and c.strip()]
    if not parts:
        return ""
    text = parts[0]
    for p in parts[1:]:
        text += "; " + p
    if not text.endswith("."):
        text += "."
    return text[0].upper() + text[1:]


def signed(value: float, places: int = 2) -> str:
    return f"{value:+.{places}f}"
