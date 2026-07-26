"""Landmark index tables for the MediaPipe pose and hand models.

`LEFT`/`RIGHT` always mean the *performer's* left and right, not the viewer's.
For a performer facing the camera, their left hand appears on the right of the
image; every lateral feature in `avfeed.features` is expressed in the
performer's own frame so detector rules never have to think about mirroring.
"""

from __future__ import annotations

# --- Pose: 33 landmarks (BlazePose topology) ---------------------------------

POSE = {
    "NOSE": 0,
    "LEFT_EYE_INNER": 1,
    "LEFT_EYE": 2,
    "LEFT_EYE_OUTER": 3,
    "RIGHT_EYE_INNER": 4,
    "RIGHT_EYE": 5,
    "RIGHT_EYE_OUTER": 6,
    "LEFT_EAR": 7,
    "RIGHT_EAR": 8,
    "MOUTH_LEFT": 9,
    "MOUTH_RIGHT": 10,
    "LEFT_SHOULDER": 11,
    "RIGHT_SHOULDER": 12,
    "LEFT_ELBOW": 13,
    "RIGHT_ELBOW": 14,
    "LEFT_WRIST": 15,
    "RIGHT_WRIST": 16,
    "LEFT_PINKY": 17,
    "RIGHT_PINKY": 18,
    "LEFT_INDEX": 19,
    "RIGHT_INDEX": 20,
    "LEFT_THUMB": 21,
    "RIGHT_THUMB": 22,
    "LEFT_HIP": 23,
    "RIGHT_HIP": 24,
    "LEFT_KNEE": 25,
    "RIGHT_KNEE": 26,
    "LEFT_ANKLE": 27,
    "RIGHT_ANKLE": 28,
    "LEFT_HEEL": 29,
    "RIGHT_HEEL": 30,
    "LEFT_FOOT_INDEX": 31,
    "RIGHT_FOOT_INDEX": 32,
}

N_POSE = 33

#: Landmarks that make up the head, used for "hand near face" adaptors.
HEAD_POINTS = (
    POSE["NOSE"],
    POSE["LEFT_EYE"],
    POSE["RIGHT_EYE"],
    POSE["LEFT_EAR"],
    POSE["RIGHT_EAR"],
    POSE["MOUTH_LEFT"],
    POSE["MOUTH_RIGHT"],
)

#: Upper-body landmarks; the only ones a lectern/waist-up framing reliably shows.
UPPER_BODY_POINTS = tuple(range(0, 25))

SIDES = ("left", "right")


def pose_index(side: str, part: str) -> int:
    """`pose_index("left", "WRIST") -> 15`."""
    return POSE[f"{side.upper()}_{part.upper()}"]


# --- Hands: 21 landmarks per hand --------------------------------------------

HAND = {
    "WRIST": 0,
    "THUMB_CMC": 1,
    "THUMB_MCP": 2,
    "THUMB_IP": 3,
    "THUMB_TIP": 4,
    "INDEX_MCP": 5,
    "INDEX_PIP": 6,
    "INDEX_DIP": 7,
    "INDEX_TIP": 8,
    "MIDDLE_MCP": 9,
    "MIDDLE_PIP": 10,
    "MIDDLE_DIP": 11,
    "MIDDLE_TIP": 12,
    "RING_MCP": 13,
    "RING_PIP": 14,
    "RING_DIP": 15,
    "RING_TIP": 16,
    "PINKY_MCP": 17,
    "PINKY_PIP": 18,
    "PINKY_DIP": 19,
    "PINKY_TIP": 20,
}

N_HAND = 21

FINGERS = ("thumb", "index", "middle", "ring", "pinky")

#: (mcp, pip, tip) per finger — enough to measure how curled it is.
FINGER_CHAIN = {
    "thumb": (HAND["THUMB_MCP"], HAND["THUMB_IP"], HAND["THUMB_TIP"]),
    "index": (HAND["INDEX_MCP"], HAND["INDEX_PIP"], HAND["INDEX_TIP"]),
    "middle": (HAND["MIDDLE_MCP"], HAND["MIDDLE_PIP"], HAND["MIDDLE_TIP"]),
    "ring": (HAND["RING_MCP"], HAND["RING_PIP"], HAND["RING_TIP"]),
    "pinky": (HAND["PINKY_MCP"], HAND["PINKY_PIP"], HAND["PINKY_TIP"]),
}
