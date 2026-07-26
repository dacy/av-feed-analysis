"""Turn raw landmarks into scale-invariant, performer-relative features.

Two things make the downstream gesture rules stable:

1. **Body-frame normalization.** Every length is divided by the performer's
   shoulder width and every position is measured along the performer's own up
   and lateral axes. A gesture reads the same whether the speaker is filmed
   waist-up or from the back of the room, and "outward" means away from their
   own midline regardless of which way they face.

2. **A per-performer baseline.** Shrugs, leans and "hands at rest" only mean
   something relative to how that person normally stands, so those are scored
   against a neutral posture estimated from the whole recording.
"""

from __future__ import annotations

import math

import numpy as np

from avfeed.geometry import (
    FAR,
    clamp,
    joint_angle,
    median,
    moving_average,
    moving_median,
    norm,
    percentile,
    ramp,
    unit,
)
from avfeed.landmarks import HAND, HEAD_POINTS, POSE, SIDES, pose_index
from avfeed.types import ArmFeatures, Baseline, FrameFeatures, HandObservation, HandShape, PoseFrame

#: A landmark below this visibility is treated as unmeasured.
VIS_MIN = 0.5
#: Head landmarks are often partly occluded; be more permissive with them.
VIS_HEAD_MIN = 0.3

# --- plausibility limits ------------------------------------------------------
# The pose model always returns a full 33-point skeleton, even when most of the
# body is outside the frame - it infers the missing parts, sometimes with high
# reported visibility. Those invented landmarks produce measurements no body can
# make (a wrist eleven shoulder-widths above the shoulders), which then become
# confident nonsense findings. Anything outside these anatomical bounds is
# treated as unmeasured rather than reported.

#: Shoulder to fingertip is about 1.6 shoulder widths; allow slack for the
#: measurement being taken from the shoulder *line* rather than the joint.
MAX_WRIST_HEIGHT = 2.2
MAX_WRIST_OUTWARD = 2.6
#: Shoulder to ear runs roughly 0.4-1.1 shoulder widths.
SHOULDER_EAR_RANGE = (0.10, 2.0)
#: Torso length as a multiple of shoulder width, across adult body types.
TORSO_RATIO_RANGE = (0.55, 2.70)
#: Beyond this the shoulders must be foreshortened rather than genuinely narrow,
#: so shoulder width stops being a usable ruler.
MAX_TORSO_RATIO = 1.85
#: Shoulder width as a fraction of torso length in an adult, used to recover a
#: scale from the torso when the shoulders cannot be trusted.
TORSO_TO_SHOULDER = 0.79
#: Wrist-to-wrist span with both arms fully outstretched. Biacromial breadth is
#: about 39 cm against an arm span roughly equal to standing height, which puts a
#: genuine full wingspan near 4.5 shoulder widths at the fingertips and ~3.9 at
#: the wrists. The limit sits above both so that only impossible values - an
#: inferred arm outside the frame - are discarded. Note this guard deliberately
#: does not try to correct *projection* error: a performer turned away from the
#: camera has foreshortened shoulders, which inflates everything normalized by
#: them, and that is a documented limitation rather than something to clamp away.
MAX_HANDS_DISTANCE = 5.2


# --- hand shape ---------------------------------------------------------------


def _finger_extension(pts: np.ndarray, hand_len: float) -> dict[str, float]:
    """Per-finger extension in 0..1.

    Two independent cues are combined, because either alone has a blind spot:

    * the angle at the middle joint — ~175 deg straight, ~70 deg fully curled;
    * how much farther the tip sits from the wrist than the middle joint does,
      which catches a finger folded down at the knuckle while still straight
      along its own length.

    Taking the minimum means a finger only counts as extended when it is both
    straight and reaching away from the palm.
    """
    wrist = pts[HAND["WRIST"]]
    hand_len = max(hand_len, 1e-6)
    # (proximal, middle joint, tip) — the thumb bends at MCP rather than PIP.
    chains = {
        "thumb": (HAND["THUMB_CMC"], HAND["THUMB_MCP"], HAND["THUMB_TIP"]),
        "index": (HAND["INDEX_MCP"], HAND["INDEX_PIP"], HAND["INDEX_TIP"]),
        "middle": (HAND["MIDDLE_MCP"], HAND["MIDDLE_PIP"], HAND["MIDDLE_TIP"]),
        "ring": (HAND["RING_MCP"], HAND["RING_PIP"], HAND["RING_TIP"]),
        "pinky": (HAND["PINKY_MCP"], HAND["PINKY_PIP"], HAND["PINKY_TIP"]),
    }
    out: dict[str, float] = {}
    for name, (base, joint, tip) in chains.items():
        angle = joint_angle(pts[base], pts[joint], pts[tip])
        straight = ramp(angle, 100.0, 165.0) if not math.isnan(angle) else 0.0
        reach = (norm(pts[tip] - wrist) - norm(pts[joint] - wrist)) / hand_len
        # A straight finger's tip clears its middle joint by roughly a third of
        # the palm length; a curled one folds back inside it.
        reaching = ramp(reach, -0.02, 0.18)
        out[name] = float(min(straight, reaching))
    return out


def _palm_facing(pts: np.ndarray, side: str) -> str:
    """Which way the palm points, in camera terms."""
    wrist = pts[HAND["WRIST"]]
    v_index = pts[HAND["INDEX_MCP"]] - wrist
    v_pinky = pts[HAND["PINKY_MCP"]] - wrist
    if pts.shape[1] < 3:
        return "side"
    n = np.cross(v_index, v_pinky)
    # The cross product's sign flips between hands; normalize to "out of palm".
    if side == "left":
        n = -n
    n = unit(n)
    if not np.any(n):
        return "side"
    ax = int(np.argmax(np.abs(n)))
    if ax == 2:  # z: negative points toward the camera in MediaPipe world coords
        return "camera" if n[2] < 0 else "away"
    if ax == 1:  # y grows downward
        return "up" if n[1] < 0 else "down"
    return "side"


def hand_shape(obs: HandObservation) -> HandShape:
    pts = obs.world if obs.world is not None else obs.points
    pts = np.asarray(pts, dtype=float)
    hand_len = norm(pts[HAND["MIDDLE_MCP"]] - pts[HAND["WRIST"]])
    ext = _finger_extension(pts, hand_len)
    four = [ext["index"], ext["middle"], ext["ring"], ext["pinky"]]
    openness = float(np.mean(four))
    n_ext = sum(1 for v in ext.values() if v > 0.6)
    others_curled = max(ext["middle"], ext["ring"], ext["pinky"]) < 0.45
    return HandShape(
        extension=ext,
        extended_fingers=n_ext,
        openness=openness,
        palm_facing=_palm_facing(pts, obs.side),
        is_point=ext["index"] > 0.7 and others_curled,
        # Every finger has to be curled: a pointing hand has a low *mean*
        # extension too, so the mean alone would call it a fist.
        is_fist=max(four) < 0.35 and ext["thumb"] < 0.55,
        is_open_palm=openness > 0.72 and sum(1 for v in four if v > 0.6) >= 4,
        is_thumb_up=ext["thumb"] > 0.65 and openness < 0.35,
    )


# --- body frame ---------------------------------------------------------------


class _BodyFrame:
    """The performer's own coordinate frame for one video frame."""

    def __init__(self, frame: PoseFrame):
        w, h = frame.image_size
        aspect = (w / h) if h else 1.0
        # Normalized coords squash x by the aspect ratio; undo that so a
        # distance means the same thing horizontally and vertically. Units are
        # fractions of the image height.
        self.xy = np.stack([frame.points[:, 0] * aspect, frame.points[:, 1]], axis=1)
        self.vis = frame.points[:, 3]
        self.world = None if frame.world is None else np.asarray(frame.world, dtype=float)

        ls, rs = self.xy[POSE["LEFT_SHOULDER"]], self.xy[POSE["RIGHT_SHOULDER"]]
        lh, rh = self.xy[POSE["LEFT_HIP"]], self.xy[POSE["RIGHT_HIP"]]
        self.mid_shoulder = (ls + rs) / 2.0
        self.mid_hip = (lh + rh) / 2.0

        shoulders_ok = min(
            self.vis[POSE["LEFT_SHOULDER"]], self.vis[POSE["RIGHT_SHOULDER"]]
        ) >= VIS_MIN
        hips_ok = min(self.vis[POSE["LEFT_HIP"]], self.vis[POSE["RIGHT_HIP"]]) >= VIS_MIN

        shoulder_width = norm(ls - rs)
        torso_len = norm(self.mid_shoulder - self.mid_hip)
        # Shoulder width is the primary scale. But it foreshortens as the
        # performer turns away from the camera, and since every length is divided
        # by it, a turned torso would inflate every measurement - reporting hands
        # "5 shoulder-widths apart" when a human wingspan is under 4. The torso
        # barely foreshortens by comparison, so when the two disagree beyond what
        # any body shape explains, the torso becomes the ruler.
        if shoulders_ok and shoulder_width > 0.02:
            self.scale = shoulder_width
            if hips_ok and torso_len > 0.02 and torso_len / shoulder_width > MAX_TORSO_RATIO:
                self.scale = TORSO_TO_SHOULDER * torso_len
        elif hips_ok and torso_len > 0.02:
            self.scale = TORSO_TO_SHOULDER * torso_len
        else:
            self.scale = 0.0

        if hips_ok and torso_len > 0.02:
            self.up = unit(self.mid_shoulder - self.mid_hip)
        else:
            self.up = np.array([0.0, -1.0])  # image up
        # Toward the performer's own left, along the shoulder line.
        self.left_dir = unit(ls - rs) if shoulder_width > 1e-6 else np.array([1.0, 0.0])

        self.torso_len = torso_len
        # A torso that is not a plausible multiple of the shoulder width means the
        # skeleton is largely inferred rather than observed, so nothing measured
        # from it should be trusted.
        ratio = (torso_len / self.scale) if self.scale > 0 else 0.0
        plausible = TORSO_RATIO_RANGE[0] <= ratio <= TORSO_RATIO_RANGE[1]
        self.valid = self.scale > 0.0 and (plausible or not hips_ok)
        self.torso_ratio = ratio

    def height(self, idx: int) -> float:
        """Signed height above the shoulder line, in shoulder widths."""
        if self.scale <= 0:
            return math.nan
        return float(np.dot(self.xy[idx] - self.mid_shoulder, self.up)) / self.scale

    def lateral(self, idx: int) -> float:
        """Signed offset toward the performer's left, in shoulder widths."""
        if self.scale <= 0:
            return math.nan
        return float(np.dot(self.xy[idx] - self.mid_shoulder, self.left_dir)) / self.scale

    def dist(self, a: int, b: int) -> float:
        if self.scale <= 0:
            return math.nan
        return norm(self.xy[a] - self.xy[b]) / self.scale

    def seen(self, idx: int, thresh: float = VIS_MIN) -> bool:
        return bool(self.vis[idx] >= thresh)


def _arm_features(
    bf: _BodyFrame, frame: PoseFrame, side: str
) -> ArmFeatures:
    sh = pose_index(side, "SHOULDER")
    el = pose_index(side, "ELBOW")
    wr = pose_index(side, "WRIST")
    hip = pose_index(side, "HIP")
    ear = pose_index(side, "EAR")
    sign = 1.0 if side == "left" else -1.0

    visible = bf.valid and all(bf.seen(i) for i in (sh, el, wr))

    wrist_height = bf.height(wr)
    wrist_outward = sign * bf.lateral(wr)
    # Reject anatomically impossible placements: the pose model reports inferred
    # landmarks with real-looking confidence when the arm is out of frame.
    if visible and (
        abs(wrist_height) > MAX_WRIST_HEIGHT or abs(wrist_outward) > MAX_WRIST_OUTWARD
    ):
        visible = False

    # 3D where we have it: joint angles from the world landmarks are far more
    # reliable than image-plane angles when an arm points toward the camera.
    if bf.world is not None:
        elbow_angle = joint_angle(bf.world[sh], bf.world[el], bf.world[wr])
        upper = norm(bf.world[el] - bf.world[sh])
        fore = norm(bf.world[wr] - bf.world[el])
        span = norm(bf.world[wr] - bf.world[sh])
    else:
        elbow_angle = joint_angle(bf.xy[sh], bf.xy[el], bf.xy[wr])
        upper = norm(bf.xy[el] - bf.xy[sh])
        fore = norm(bf.xy[wr] - bf.xy[el])
        span = norm(bf.xy[wr] - bf.xy[sh])
    arm_extension = clamp(span / max(upper + fore, 1e-6))

    if bf.world is not None and bf.torso_len > 1e-6:
        world_torso = max(norm(bf.world[POSE["LEFT_SHOULDER"]] - bf.world[POSE["LEFT_HIP"]]), 1e-6)
        mid_sh_z = (bf.world[POSE["LEFT_SHOULDER"]][2] + bf.world[POSE["RIGHT_SHOULDER"]][2]) / 2
        wrist_depth = float(bf.world[wr][2] - mid_sh_z) / world_torso
    else:
        wrist_depth = math.nan

    head_dists = [
        bf.dist(wr, hp) for hp in HEAD_POINTS if bf.seen(hp, VIS_HEAD_MIN)
    ]
    head_dists = [d for d in head_dists if not math.isnan(d)]
    hand_to_head = min(head_dists) if head_dists else FAR

    wrist_to_hip = bf.dist(wr, hip) if bf.seen(hip) else FAR
    shoulder_ear = bf.dist(sh, ear) if bf.seen(ear, VIS_HEAD_MIN) else math.nan
    if not math.isnan(shoulder_ear) and not (
        SHOULDER_EAR_RANGE[0] <= shoulder_ear <= SHOULDER_EAR_RANGE[1]
    ):
        shoulder_ear = math.nan  # implausible, so it cannot be read as a shrug

    obs = frame.hands.get(side)
    return ArmFeatures(
        side=side,
        visible=visible,
        wrist_height=wrist_height,
        wrist_outward=wrist_outward,
        wrist_depth=wrist_depth,
        elbow_height=bf.height(el),
        elbow_outward=sign * bf.lateral(el),
        elbow_angle=elbow_angle,
        arm_extension=arm_extension,
        hand_to_head=hand_to_head,
        wrist_to_hip=wrist_to_hip,
        shoulder_ear=shoulder_ear,
        speed=0.0,  # filled in by _add_kinematics
        vertical_speed=0.0,
        hand=hand_shape(obs) if obs is not None else None,
    )


def frame_features(frame: PoseFrame) -> FrameFeatures:
    """Static (single-frame) features. Velocities are added by `feature_series`."""
    bf = _BodyFrame(frame)
    left = _arm_features(bf, frame, "left")
    right = _arm_features(bf, frame, "right")

    lw, rw = POSE["LEFT_WRIST"], POSE["RIGHT_WRIST"]
    hands_distance = bf.dist(lw, rw)
    if not math.isnan(hands_distance) and hands_distance > MAX_HANDS_DISTANCE:
        hands_distance = math.nan  # wider than any wingspan: landmarks unreliable
    heights = [h for h in (left.wrist_height, right.wrist_height) if not math.isnan(h)]
    hands_height_mean = float(np.mean(heights)) if heights else math.nan

    if bf.world is not None and bf.torso_len > 1e-6:
        world_torso = max(norm(bf.world[POSE["LEFT_SHOULDER"]] - bf.world[POSE["LEFT_HIP"]]), 1e-6)
        mid_sh_z = (bf.world[POSE["LEFT_SHOULDER"]][2] + bf.world[POSE["RIGHT_SHOULDER"]][2]) / 2
        mid_hip_z = (bf.world[POSE["LEFT_HIP"]][2] + bf.world[POSE["RIGHT_HIP"]][2]) / 2
        # z is negative toward the camera, so negate to make "+ = leaning in".
        torso_lean = -float(mid_sh_z - mid_hip_z) / world_torso
    else:
        torso_lean = math.nan

    # Image-plane tilt, expressed in the performer's frame.
    tilt = math.degrees(math.atan2(float(bf.up[0]), float(-bf.up[1])))
    facing_sign = 1.0 if bf.left_dir[0] >= 0 else -1.0
    torso_tilt = tilt * facing_sign

    w, h = frame.image_size
    aspect = (w / h) if h else 1.0
    center = (float(bf.mid_hip[0] / aspect), float(bf.mid_hip[1]))

    return FrameFeatures(
        index=frame.index,
        t=frame.t,
        valid=bf.valid,
        scale=bf.scale,
        left=left,
        right=right,
        hands_distance=hands_distance,
        hands_height_mean=hands_height_mean,
        torso_lean=torso_lean,
        torso_tilt=torso_tilt,
        center=center,
        body_visibility=float(np.mean(bf.vis[: POSE["LEFT_HIP"] + 2])),
    )


# --- velocity -----------------------------------------------------------------


def _add_kinematics(feats: list[FrameFeatures], smooth_window: int = 5) -> None:
    """Fill in wrist speeds, using median-filtered positions.

    Landmark jitter looks exactly like a fast small gesture, so positions are
    median-filtered before differencing and the resulting speed is smoothed.
    """
    if len(feats) < 2:
        return
    t = np.array([f.t for f in feats], dtype=float)
    dt = np.gradient(t)
    dt[dt <= 0] = np.median(dt[dt > 0]) if np.any(dt > 0) else 1.0

    for side in SIDES:
        height = np.array([f.arm(side).wrist_height for f in feats], dtype=float)
        outward = np.array([f.arm(side).wrist_outward for f in feats], dtype=float)
        # Interpolate over gaps so a dropped frame does not read as a jump.
        height = _fill_nan(height)
        outward = _fill_nan(outward)
        height_s = moving_median(height, smooth_window)
        outward_s = moving_median(outward, smooth_window)

        vy = np.gradient(height_s) / dt
        vx = np.gradient(outward_s) / dt
        speed = moving_average(np.hypot(vx, vy), smooth_window)
        vy_s = moving_average(vy, smooth_window)
        for i, f in enumerate(feats):
            arm = f.arm(side)
            arm.speed = float(speed[i])
            arm.vertical_speed = float(vy_s[i])


def _fill_nan(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float).copy()
    bad = np.isnan(x)
    if bad.all():
        return np.zeros_like(x)
    if bad.any():
        idx = np.arange(x.size)
        x[bad] = np.interp(idx[bad], idx[~bad], x[~bad])
    return x


def feature_series(frames: list[PoseFrame], smooth_window: int = 5) -> list[FrameFeatures]:
    """Full feature extraction for one performer's track."""
    feats = [frame_features(f) for f in frames]
    _add_kinematics(feats, smooth_window=smooth_window)
    return feats


# --- baseline -----------------------------------------------------------------


def estimate_baseline(feats: list[FrameFeatures]) -> Baseline:
    """Estimate the performer's neutral posture from their whole track."""
    good = [f for f in feats if f.valid]
    if not good:
        return Baseline(
            n_frames=0,
            scale=0.0,
            rest_wrist_height={s: -1.0 for s in SIDES},
            rest_shoulder_ear={s: 0.6 for s in SIDES},
            rest_torso_lean=0.0,
            rest_hands_distance=0.6,
            center_x=0.5,
            valid=False,
        )

    rest_height = {}
    rest_ear = {}
    for side in SIDES:
        heights = [f.arm(side).wrist_height for f in good]
        # The resting hand position is the low end of the distribution, not the
        # middle: a speaker who gestures often would otherwise have their
        # "neutral" pulled upward by the gestures themselves.
        rest_height[side] = percentile(heights, 25, default=-1.0)
        ears = [f.arm(side).shoulder_ear for f in good]
        # Relaxed shoulders sit *far* from the ears, so take the high end;
        # a habitual shrugger's median would hide their shrugs.
        rest_ear[side] = percentile(ears, 75, default=0.6)

    return Baseline(
        n_frames=len(good),
        scale=median([f.scale for f in good], default=0.0),
        rest_wrist_height=rest_height,
        rest_shoulder_ear=rest_ear,
        rest_torso_lean=median([f.torso_lean for f in good], default=0.0),
        rest_hands_distance=percentile([f.hands_distance for f in good], 25, default=0.6),
        center_x=median([f.center[0] for f in good], default=0.5),
        valid=True,
    )
