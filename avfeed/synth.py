"""Synthetic performers: landmark sequences with known ground truth.

Two jobs:

* **Tests.** The analysis layers can be checked against poses whose correct
  answer is known by construction, with no video assets and no MediaPipe.
* **A runnable demo.** `avfeed demo` scripts a short performance so the whole
  pipeline, report and web UI can be exercised on a fresh clone.

The skeleton is built in "square units" (fractions of image height, so a
distance means the same thing horizontally and vertically) and converted to the
normalized image coordinates a real detector would emit. Arms are placed by
solving a two-link IK to a wrist target, which produces physically consistent
elbow angles rather than hand-tuned joint positions.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from avfeed.landmarks import HAND, N_HAND, N_POSE, POSE
from avfeed.types import FaceFrame, HandObservation, HeadPose, PoseFrame, PoseTrack

# Body proportions in square units, roughly a waist-up framing. The ratios
# follow adult anthropometry closely enough to matter: total arm reach has to
# exceed the shoulder-to-hip distance, or the synthetic performer physically
# cannot put a hand on their own hip and poses silently clamp out of reach.
SHOULDER_WIDTH = 0.22  # 1.00 shoulder width, the unit every feature is scaled by
TORSO_LEN = 0.28  # shoulder line to hip line: 1.27 shoulder widths
HIP_WIDTH = 0.15
UPPER_ARM = 0.155
FOREARM = 0.160  # reach = 1.43 shoulder widths, so the hips are reachable
HEAD_UP = 0.16
THIGH = 0.26
SHIN = 0.26

DEFAULT_SIZE = (1280, 720)


def _ik_elbow(
    shoulder: np.ndarray, wrist: np.ndarray, side: str, scale: float = 1.0
) -> np.ndarray:
    """Place the elbow for a two-link arm reaching from `shoulder` to `wrist`.

    Of the two circle-intersection solutions, the one that puts the elbow away
    from the body midline is chosen, which is how a human arm actually hangs.

    `scale` must match the body scale used to place the shoulder and wrist. If the
    limb lengths did not scale with the body, the same pose filmed closer would
    come out with different joint angles and the features would stop being
    scale-invariant.
    """
    upper, fore = UPPER_ARM * scale, FOREARM * scale
    d = wrist - shoulder
    dist = float(np.linalg.norm(d))
    reach = upper + fore
    if dist < 1e-6:
        return shoulder + np.array([0.0, upper])
    if dist > reach * 0.999:
        # Out of reach: straighten the arm and let the wrist sit short.
        return shoulder + d / dist * upper
    # Distance along the shoulder->wrist line to the elbow's projection.
    a = (upper**2 - fore**2 + dist**2) / (2 * dist)
    h = math.sqrt(max(0.0, upper**2 - a**2))
    along = d / dist
    perp = np.array([-along[1], along[0]])
    # +x is image-right; the performer's left arm bows out to image-right.
    outward = 1.0 if side == "left" else -1.0
    if perp[0] * outward < 0:
        perp = -perp
    return shoulder + along * a + perp * h


@dataclass
class ArmPose:
    """Where one wrist is, in the performer's own body frame.

    height: shoulder widths above the shoulder line (negative = below)
    outward: shoulder widths away from the midline on this hand's own side
    depth: metres toward (-) or behind (+) the torso, for the world landmarks
    """

    height: float = -1.05
    outward: float = 0.30
    depth: float = 0.0
    hand: str | None = None  # "point" | "fist" | "open" | "thumb_up" | "relaxed"
    visible: float = 1.0


@dataclass
class BodyPose:
    """A complete performer pose for one frame."""

    left: ArmPose = field(default_factory=ArmPose)
    right: ArmPose = field(default_factory=ArmPose)
    lean: float = 0.0  # + toward the camera, in torso lengths
    tilt_deg: float = 0.0  # + toward the performer's left
    shoulder_lift: float = 0.0  # 0..1, shrug amount
    center: tuple[float, float] = (0.5, 0.62)  # mid-hip, normalized image coords
    scale: float = 1.0  # overall size multiplier (camera distance)
    weight: float = 0.0  # -1 fully on right foot .. +1 fully on left foot
    feet_visible: bool = True
    visible: float = 1.0


def _hand_points(shape: str, direction: np.ndarray, side: str) -> np.ndarray:
    """A 21-landmark hand in world coords (metres, wrist at the origin).

    `direction` is the unit vector the fingers point along. Curl is applied by
    bending at the middle joint, which is what `features._finger_extension`
    measures.
    """
    palm = 0.095
    seg1, seg2 = 0.038, 0.032
    curls = {
        # per finger: 0 = straight, 1 = fully curled
        "open": dict(thumb=0.15, index=0.05, middle=0.05, ring=0.08, pinky=0.10),
        "relaxed": dict(thumb=0.45, index=0.45, middle=0.45, ring=0.50, pinky=0.55),
        "point": dict(thumb=0.60, index=0.03, middle=0.95, ring=0.95, pinky=0.95),
        "fist": dict(thumb=0.85, index=0.95, middle=0.95, ring=0.95, pinky=0.95),
        "thumb_up": dict(thumb=0.05, index=0.95, middle=0.95, ring=0.95, pinky=0.95),
    }[shape]

    d = direction / max(float(np.linalg.norm(direction)), 1e-9)
    # Spread axis across the knuckles, perpendicular to the finger direction.
    lat = np.cross(d, np.array([0.0, 0.0, 1.0]))
    if float(np.linalg.norm(lat)) < 1e-6:
        lat = np.array([1.0, 0.0, 0.0])
    lat = lat / float(np.linalg.norm(lat))
    if side == "right":
        lat = -lat
    # Bending direction: fingers curl toward the palm, i.e. toward the camera.
    into_palm = np.cross(lat, d)

    pts = np.zeros((N_HAND, 3), dtype=float)
    layout = {
        "index": (HAND["INDEX_MCP"], HAND["INDEX_PIP"], HAND["INDEX_DIP"], HAND["INDEX_TIP"], 0.98, 0.022),
        "middle": (HAND["MIDDLE_MCP"], HAND["MIDDLE_PIP"], HAND["MIDDLE_DIP"], HAND["MIDDLE_TIP"], 1.00, 0.0),
        "ring": (HAND["RING_MCP"], HAND["RING_PIP"], HAND["RING_DIP"], HAND["RING_TIP"], 0.96, -0.021),
        "pinky": (HAND["PINKY_MCP"], HAND["PINKY_PIP"], HAND["PINKY_DIP"], HAND["PINKY_TIP"], 0.86, -0.042),
    }
    for name, (mcp_i, pip_i, dip_i, tip_i, scale, offset) in layout.items():
        curl = curls[name]
        mcp = d * palm * scale + lat * offset
        # Curling rotates the distal segments toward the palm by up to ~110 deg.
        ang = math.radians(110.0 * curl)
        bent = d * math.cos(ang) + into_palm * math.sin(ang)
        pip = mcp + d * seg1
        tip = pip + bent * seg2 * 2.0
        pts[mcp_i] = mcp
        pts[pip_i] = pip
        pts[dip_i] = pip + bent * seg2
        pts[tip_i] = tip

    # Thumb: offset to the side of the palm, bending in its own plane.
    t_dir = d * 0.55 + lat * 0.83
    t_dir /= float(np.linalg.norm(t_dir))
    ang = math.radians(80.0 * curls["thumb"])
    t_bent = t_dir * math.cos(ang) + into_palm * math.sin(ang)
    pts[HAND["THUMB_CMC"]] = lat * 0.020 + d * 0.015
    pts[HAND["THUMB_MCP"]] = pts[HAND["THUMB_CMC"]] + t_dir * 0.032
    pts[HAND["THUMB_IP"]] = pts[HAND["THUMB_MCP"]] + t_bent * 0.028
    pts[HAND["THUMB_TIP"]] = pts[HAND["THUMB_IP"]] + t_bent * 0.026
    pts[HAND["WRIST"]] = np.zeros(3)
    return pts


def pose_frame(
    pose: BodyPose,
    index: int,
    t: float,
    image_size: tuple[int, int] = DEFAULT_SIZE,
) -> PoseFrame:
    """Render one `BodyPose` into a `PoseFrame` the feature layer can consume."""
    w, h = image_size
    aspect = (w / h) if h else 1.0
    s = pose.scale
    sw = SHOULDER_WIDTH * s
    torso = TORSO_LEN * s

    cx = pose.center[0] * aspect
    cy = pose.center[1]
    mid_hip = np.array([cx, cy])

    # The torso axis, tilted in the image plane.
    tilt = math.radians(pose.tilt_deg)
    up = np.array([math.sin(tilt), -math.cos(tilt)])
    mid_shoulder = mid_hip + up * torso
    left_dir = np.array([math.cos(tilt), math.sin(tilt)])  # toward performer's left

    pts = np.zeros((N_POSE, 4), dtype=float)
    world = np.zeros((N_POSE, 3), dtype=float)
    # Metres per square unit, so the world landmarks match a ~0.5 m torso.
    k = 0.5 / max(torso, 1e-9)

    def put(idx: int, xy: np.ndarray, z_m: float = 0.0, vis: float = 1.0) -> None:
        pts[idx] = [float(xy[0] / aspect), float(xy[1]), z_m, vis]
        world[idx] = [float((xy[0] - cx) * k), float((xy[1] - cy) * k), z_m]

    vis = pose.visible
    lean_z = -pose.lean * 0.5  # negative z is toward the camera

    # Shoulders, lifted toward the ears when shrugging.
    lift = pose.shoulder_lift * 0.35 * sw
    l_sh = mid_shoulder + left_dir * (sw / 2) + up * lift
    r_sh = mid_shoulder - left_dir * (sw / 2) + up * lift
    put(POSE["LEFT_SHOULDER"], l_sh, lean_z, vis)
    put(POSE["RIGHT_SHOULDER"], r_sh, lean_z, vis)

    # Hips, translated laterally by the weight shift. `weight = 1` puts the hip
    # centre essentially over the stance foot, which is what a full transfer
    # onto one leg looks like.
    shift = pose.weight * 0.30 * sw
    l_hip = mid_hip + left_dir * (HIP_WIDTH * s / 2) + left_dir * shift
    r_hip = mid_hip - left_dir * (HIP_WIDTH * s / 2) + left_dir * shift
    put(POSE["LEFT_HIP"], l_hip, 0.0, vis)
    put(POSE["RIGHT_HIP"], r_hip, 0.0, vis)

    # Head.
    nose = mid_shoulder + up * (HEAD_UP * s)
    put(POSE["NOSE"], nose, lean_z, vis)
    for name, dx, dy in (
        ("LEFT_EYE", 0.030, -0.018),
        ("RIGHT_EYE", -0.030, -0.018),
        ("LEFT_EYE_INNER", 0.016, -0.018),
        ("RIGHT_EYE_INNER", -0.016, -0.018),
        ("LEFT_EYE_OUTER", 0.044, -0.018),
        ("RIGHT_EYE_OUTER", -0.044, -0.018),
        ("LEFT_EAR", 0.070, 0.000),
        ("RIGHT_EAR", -0.070, 0.000),
        ("MOUTH_LEFT", 0.022, 0.045),
        ("MOUTH_RIGHT", -0.022, 0.045),
    ):
        put(POSE[name], nose + left_dir * dx * s + up * -dy * s, lean_z, vis)

    # Arms.
    for side, arm, shoulder in (("left", pose.left, l_sh), ("right", pose.right, r_sh)):
        sign = 1.0 if side == "left" else -1.0
        wrist = (
            mid_shoulder
            + up * (arm.height * sw)
            + left_dir * (sign * arm.outward * sw)
        )
        elbow = _ik_elbow(shoulder, wrist, side, s)
        # Keep the wrist reachable so the IK stays consistent with the landmarks.
        reach = np.linalg.norm(wrist - shoulder)
        if reach > (UPPER_ARM + FOREARM) * s * 0.999:
            wrist = shoulder + (wrist - shoulder) / reach * (UPPER_ARM + FOREARM) * s * 0.999
            elbow = _ik_elbow(shoulder, wrist, side, s)
        av = arm.visible * vis
        put(POSE[f"{side.upper()}_ELBOW"], elbow, lean_z + arm.depth * 0.5, av)
        put(POSE[f"{side.upper()}_WRIST"], wrist, lean_z + arm.depth, av)
        # Fingertip landmarks from the pose model, just past the wrist.
        finger_dir = (wrist - elbow)
        n = float(np.linalg.norm(finger_dir)) or 1.0
        finger_dir = finger_dir / n * 0.035 * s
        put(POSE[f"{side.upper()}_INDEX"], wrist + finger_dir, lean_z + arm.depth, av)
        put(POSE[f"{side.upper()}_PINKY"], wrist + finger_dir * 0.9, lean_z + arm.depth, av)
        put(POSE[f"{side.upper()}_THUMB"], wrist + finger_dir * 0.7, lean_z + arm.depth, av)

    # Legs. The feet form a *stance base* fixed under the body centre, not under
    # the hips: in a weight shift the hips translate over planted feet, so
    # hanging the ankles off the hip landmarks would cancel the very signal the
    # weight-shift detector looks for.
    leg_vis = vis if pose.feet_visible else 0.05
    stance_half = 0.34 * sw
    for side, sign in (("left", 1.0), ("right", -1.0)):
        foot_x = mid_hip + left_dir * (sign * stance_half)
        hip = l_hip if side == "left" else r_hip
        knee = (hip + foot_x) / 2.0 - up * (THIGH * s) / 2.0
        ankle = foot_x - up * (THIGH + SHIN) * s
        put(POSE[f"{side.upper()}_KNEE"], knee, 0.0, leg_vis)
        put(POSE[f"{side.upper()}_ANKLE"], ankle, 0.0, leg_vis)
        put(POSE[f"{side.upper()}_HEEL"], ankle - up * 0.01 * s, 0.0, leg_vis)
        put(POSE[f"{side.upper()}_FOOT_INDEX"], ankle + left_dir * 0.0 - up * 0.02 * s, 0.0, leg_vis)

    hands: dict[str, HandObservation] = {}
    for side, arm in (("left", pose.left), ("right", pose.right)):
        if arm.hand is None:
            continue
        wr = pts[POSE[f"{side.upper()}_WRIST"], :2]
        el = pts[POSE[f"{side.upper()}_ELBOW"], :2]
        d2 = np.array([wr[0] * aspect - el[0] * aspect, wr[1] - el[1]])
        n = float(np.linalg.norm(d2)) or 1.0
        direction = np.array([d2[0] / n, d2[1] / n, 0.0])
        hpts = _hand_points(arm.hand, direction, side)
        # Normalized image coords for the hand, so both representations exist.
        img = np.zeros((N_HAND, 3), dtype=float)
        img[:, 0] = wr[0] + hpts[:, 0] / k / aspect
        img[:, 1] = wr[1] + hpts[:, 1] / k
        img[:, 2] = hpts[:, 2]
        hands[side] = HandObservation(side=side, points=img, world=hpts, score=0.95)

    return PoseFrame(
        index=index,
        t=t,
        points=pts,
        world=world,
        image_size=image_size,
        hands=hands,
        source_frame=index,
    )


# --- face -------------------------------------------------------------------

#: The blendshape names used by the synthetic face; a subset of the model's 52.
FACE_KEYS = (
    "_neutral",
    "browInnerUp",
    "browOuterUpLeft",
    "browOuterUpRight",
    "browDownLeft",
    "browDownRight",
    "eyeSquintLeft",
    "eyeSquintRight",
    "eyeWideLeft",
    "eyeWideRight",
    "eyeBlinkLeft",
    "eyeBlinkRight",
    "jawOpen",
    "mouthSmileLeft",
    "mouthSmileRight",
    "mouthFrownLeft",
    "mouthFrownRight",
    "mouthPressLeft",
    "mouthPressRight",
    "mouthPucker",
    "mouthStretchLeft",
    "mouthStretchRight",
    "noseSneerLeft",
    "noseSneerRight",
    "cheekSquintLeft",
    "cheekSquintRight",
)


def face_frame(
    index: int,
    t: float,
    *,
    smile: float = 0.0,
    brow_up: float = 0.0,
    brow_down: float = 0.0,
    squint: float = 0.0,
    cheek_squint: float = 0.0,
    eyes_wide: float = 0.0,
    jaw_open: float = 0.0,
    lip_press: float = 0.0,
    frown: float = 0.0,
    blink: float = 0.0,
    yaw: float = 0.0,
    pitch: float = 0.0,
    roll: float = 0.0,
    person: int = 0,
) -> FaceFrame:
    """Build a `FaceFrame` from symmetric expression amounts in 0..1."""
    bs = {k: 0.0 for k in FACE_KEYS}
    bs["mouthSmileLeft"] = bs["mouthSmileRight"] = smile
    bs["browInnerUp"] = brow_up
    bs["browOuterUpLeft"] = bs["browOuterUpRight"] = brow_up
    bs["browDownLeft"] = bs["browDownRight"] = brow_down
    bs["eyeSquintLeft"] = bs["eyeSquintRight"] = squint
    bs["cheekSquintLeft"] = bs["cheekSquintRight"] = cheek_squint
    bs["eyeWideLeft"] = bs["eyeWideRight"] = eyes_wide
    bs["jawOpen"] = jaw_open
    bs["mouthPressLeft"] = bs["mouthPressRight"] = lip_press
    bs["mouthFrownLeft"] = bs["mouthFrownRight"] = frown
    bs["eyeBlinkLeft"] = bs["eyeBlinkRight"] = blink
    bs["_neutral"] = max(0.0, 1.0 - max(bs.values()))
    return FaceFrame(
        index=index,
        t=t,
        blendshapes=bs,
        head=HeadPose(yaw=yaw, pitch=pitch, roll=roll),
        matched_person=person,
    )


# --- scripted sequences -------------------------------------------------------

#: Arms hanging: nearly straight, wrist just below the hip line. Keeping this
#: close to full extension matters, because a bent rest arm makes the IK bow the
#: elbow outward and that looks like hands-on-hips to the detectors.
REST = ArmPose(height=-1.38, outward=0.38, hand="relaxed")


@dataclass
class Beat:
    """A scripted stretch of performance: hold a pose (or interpolate) for `seconds`."""

    seconds: float
    pose: BodyPose
    face: dict[str, float] = field(default_factory=dict)
    label: str = ""
    #: Optional oscillation applied to the wrists, for beat gestures and nods.
    wobble_hz: float = 0.0
    wobble_sw: float = 0.0
    #: Optional head oscillation: ("yaw"|"pitch", hz, degrees).
    head_wobble: tuple[str, float, float] | None = None
    #: Override the ease-in time into this pose. A step across the stage takes
    #: most of a second; easing it in over the default would imply a teleport and
    #: produce velocities no real body reaches.
    transition: float | None = None


def _lerp_pose(a: BodyPose, b: BodyPose, u: float) -> BodyPose:
    def li(x: float, y: float) -> float:
        return x + (y - x) * u

    def arm(p: ArmPose, q: ArmPose) -> ArmPose:
        return ArmPose(
            height=li(p.height, q.height),
            outward=li(p.outward, q.outward),
            depth=li(p.depth, q.depth),
            hand=q.hand if u > 0.5 else p.hand,
            visible=li(p.visible, q.visible),
        )

    return BodyPose(
        left=arm(a.left, b.left),
        right=arm(a.right, b.right),
        lean=li(a.lean, b.lean),
        tilt_deg=li(a.tilt_deg, b.tilt_deg),
        shoulder_lift=li(a.shoulder_lift, b.shoulder_lift),
        center=(li(a.center[0], b.center[0]), li(a.center[1], b.center[1])),
        scale=li(a.scale, b.scale),
        weight=li(a.weight, b.weight),
        feet_visible=b.feet_visible,
        visible=li(a.visible, b.visible),
    )


def render_beats(
    beats: list[Beat],
    *,
    fps: float = 30.0,
    image_size: tuple[int, int] = DEFAULT_SIZE,
    transition: float = 0.25,
    with_face: bool = True,
) -> PoseTrack:
    """Render a script into a `PoseTrack`, easing between consecutive poses.

    The `transition` ramp matters: instantaneous jumps would create impossible
    velocities and make every velocity-based detector fire.
    """
    track = PoseTrack(person_id=0, fps=fps)
    t = 0.0
    index = 0
    prev: BodyPose | None = None
    for beat in beats:
        n = max(1, int(round(beat.seconds * fps)))
        ease = transition if beat.transition is None else beat.transition
        for i in range(n):
            u = (i + 1) / n
            pose = beat.pose
            if prev is not None and ease > 0:
                elapsed = i / fps
                if elapsed < ease:
                    pose = _lerp_pose(prev, beat.pose, elapsed / ease)
            if beat.wobble_hz > 0 and beat.wobble_sw > 0:
                phase = 2 * math.pi * beat.wobble_hz * (i / fps)
                dz = math.sin(phase) * beat.wobble_sw
                pose = _lerp_pose(pose, pose, 0.0)  # copy
                pose.left = ArmPose(
                    pose.left.height + dz, pose.left.outward, pose.left.depth,
                    pose.left.hand, pose.left.visible,
                )
                pose.right = ArmPose(
                    pose.right.height + dz, pose.right.outward, pose.right.depth,
                    pose.right.hand, pose.right.visible,
                )
            frame = pose_frame(pose, index, t, image_size)
            track.frames.append(frame)
            if with_face:
                kw = dict(beat.face)
                if beat.head_wobble is not None:
                    axis, hz, deg = beat.head_wobble
                    kw[axis] = math.sin(2 * math.pi * hz * (i / fps)) * deg
                track.faces.append(face_frame(index, t, **kw))
            t += 1.0 / fps
            index += 1
        prev = beat.pose
        _ = u
    return track


def demo_script() -> list[Beat]:
    """A short scripted performance covering most of the taxonomy.

    Used by `avfeed demo` and by the tests, so the expected labels are stable.
    Wrist targets are given in shoulder widths from the shoulder line and must
    stay inside the 1.43 shoulder-width reach, or `pose_frame` clamps them and
    the intended gesture is not what gets rendered.
    """
    rest = BodyPose(left=REST, right=REST)
    return [
        Beat(5.0, rest, {"smile": 0.03}, label="neutral opening, deadpan"),
        Beat(
            1.8,
            BodyPose(
                left=ArmPose(-0.55, 0.85, hand="open"),
                right=ArmPose(-0.55, 0.85, hand="open"),
            ),
            {"brow_up": 0.55, "smile": 0.25},
            label="open palms, brow flash",
        ),
        Beat(
            1.8,
            BodyPose(left=ArmPose(0.20, 1.60, hand="point"), right=REST),
            {"smile": 0.1},
            label="point left hand",
        ),
        Beat(
            2.2,
            BodyPose(
                left=ArmPose(-0.80, 0.72, hand="relaxed"),
                right=ArmPose(-0.80, 0.72, hand="relaxed"),
            ),
            {"brow_down": 0.4, "squint": 0.35},
            label="two-handed beats",
            wobble_hz=2.2,
            wobble_sw=0.22,
        ),
        Beat(
            1.6,
            BodyPose(
                left=ArmPose(-0.30, 1.50, hand="open"),
                right=ArmPose(-0.30, 1.50, hand="open"),
            ),
            {"eyes_wide": 0.5, "jaw_open": 0.78},
            label="expansive, jaw drop",
        ),
        Beat(
            1.5,
            BodyPose(left=ArmPose(1.10, 0.80, hand="open"), right=ArmPose(1.10, 0.80, hand="open")),
            {"smile": 0.85, "squint": 0.5, "cheek_squint": 0.6},
            label="both hands raised, genuine smile",
        ),
        Beat(
            1.6,
            BodyPose(left=REST, right=REST, shoulder_lift=0.9),
            {"brow_up": 0.6},
            label="shrug",
        ),
        Beat(
            1.8,
            BodyPose(left=ArmPose(0.60, 0.32, hand="relaxed"), right=REST),
            {"squint": 0.3, "lip_press": 0.5},
            label="hand to face",
        ),
        Beat(
            1.6,
            BodyPose(
                left=ArmPose(-1.05, 0.30, hand="relaxed"),
                right=ArmPose(-1.05, 0.30, hand="relaxed"),
            ),
            {"brow_down": 0.2},
            label="hands on hips",
        ),
        Beat(
            1.6,
            BodyPose(
                left=ArmPose(-1.00, 0.06, hand="relaxed"),
                right=ArmPose(-1.00, 0.06, hand="relaxed"),
            ),
            {"lip_press": 0.35},
            label="hands clasped",
        ),
        Beat(
            2.0,
            BodyPose(left=REST, right=REST, lean=0.30),
            {"brow_down": 0.3},
            label="lean in",
            head_wobble=("pitch", 1.3, 11.0),
        ),
        Beat(
            2.2,
            BodyPose(left=REST, right=REST, center=(0.66, 0.62)),
            {"smile": 0.2},
            label="step across stage",
            head_wobble=("yaw", 0.9, 16.0),
            transition=0.9,  # a real step, not a teleport
        ),
        Beat(
            2.2,
            BodyPose(left=REST, right=REST, center=(0.66, 0.62), weight=0.8),
            {"smile": 0.15},
            label="weight shift onto left leg",
            transition=0.8,
        ),
        Beat(
            1.6,
            BodyPose(
                left=ArmPose(-0.70, -0.35, hand="relaxed"),
                right=ArmPose(-0.70, -0.35, hand="relaxed"),
                center=(0.66, 0.62),
            ),
            {"frown": 0.6},
            label="arms crossed",
        ),
        Beat(
            1.6,
            BodyPose(
                left=ArmPose(-1.30, 0.20, depth=0.35, hand="relaxed"),
                right=ArmPose(-1.30, 0.20, depth=0.35, hand="relaxed"),
                center=(0.66, 0.62),
            ),
            {"smile": 0.05},
            label="hands behind back",
        ),
        Beat(
            4.0,
            BodyPose(left=REST, right=REST, center=(0.66, 0.62)),
            {"smile": 0.15},
            label="slow audience scan",
            head_wobble=("yaw", 0.22, 20.0),
        ),
        Beat(1.5, BodyPose(left=REST, right=REST, center=(0.66, 0.62)), {"smile": 0.1}, "close"),
    ]


def demo_track(fps: float = 30.0) -> PoseTrack:
    return render_beats(demo_script(), fps=fps)


# --- synthetic speech ---------------------------------------------------------


@dataclass
class SpeechBeat:
    """A scripted stretch of voice with known acoustic properties.

    f0_hz: fundamental frequency (0 = silence)
    level_db: peak level relative to full scale
    rate_syl_s: amplitude-modulation rate, which is what the syllable detector
        picks up as speaking rate
    breath: 0..1 noise mixed in, raising spectral flatness (breathy texture)
    jitter: 0..1 cycle-to-cycle F0 instability (creak/roughness)
    brightness: extra high-frequency harmonic energy (strained texture)
    f0_slope_st: semitones of pitch drift across the beat
    """

    seconds: float
    f0_hz: float = 120.0
    level_db: float = -18.0
    rate_syl_s: float = 4.0
    breath: float = 0.02
    jitter: float = 0.0
    brightness: float = 0.0
    f0_slope_st: float = 0.0
    #: Semitones of pitch movement on the syllable accents. Real speech is never
    #: flat, so a nonzero default keeps the monotone detector from firing on
    #: every beat; set it to 0 for a deliberately flat stretch.
    pitch_var_st: float = 2.2
    label: str = ""


def render_speech(
    beats: list[SpeechBeat], sr: int = 16000, seed: int = 7
) -> tuple[np.ndarray, list[tuple[float, float, str]]]:
    """Render scripted speech beats to a waveform.

    Returns the signal plus (start, end, label) spans so tests can assert that
    detectors fire against the intended ground truth. This is not speech - it is
    a harmonic source with speech-like amplitude modulation - but it exercises
    every measurement the prosody stage makes: loudness, F0, syllable rate,
    spectral flatness, harmonic-to-noise ratio and jitter.
    """
    rng = np.random.default_rng(seed)
    chunks: list[np.ndarray] = []
    spans: list[tuple[float, float, str]] = []
    t0 = 0.0
    phase = 0.0

    for beat in beats:
        n = max(1, int(round(beat.seconds * sr)))
        t = np.arange(n) / sr
        spans.append((t0, t0 + beat.seconds, beat.label))

        if beat.f0_hz <= 0:
            # Silence still carries room noise; a truly zero signal would make
            # the voice-activity floor meaningless.
            chunks.append(rng.normal(0, 10 ** (-60 / 20), n))
            t0 += beat.seconds
            continue

        # Pitch contour, with optional drift and jitter.
        drift = beat.f0_slope_st * (t / max(beat.seconds, 1e-9))
        # Pitch accents ride on the syllable rhythm, but at stress-group rather
        # than syllable rate - roughly one accent every four syllables, as in real
        # speech. Modulating at half the syllable rate instead produces pitch
        # sweeping faster than any speaker manages, which real pitch trackers
        # (correctly) refuse to follow.
        accents = beat.pitch_var_st * 0.5 * np.sin(2 * np.pi * beat.rate_syl_s * t / 4.0)
        f0 = beat.f0_hz * 2 ** ((drift + accents) / 12.0)
        if beat.jitter > 0:
            wobble = rng.normal(0, beat.jitter * 0.05, n)
            # Smooth over ~25 ms: long enough to behave like cycle-to-cycle
            # instability rather than white noise, but short enough that the
            # perturbation still varies between 10 ms analysis frames. Smoothing
            # it below the hop length would average the jitter away entirely.
            kernel = np.ones(max(3, int(0.025 * sr))) / max(3, int(0.025 * sr))
            wobble = np.convolve(wobble, kernel, mode="same")
            f0 = f0 * (1.0 + wobble)

        # Integrate frequency to phase so the pitch contour is continuous.
        inst_phase = phase + 2 * np.pi * np.cumsum(f0) / sr
        phase = float(inst_phase[-1] % (2 * np.pi))

        n_harm = 18
        sig = np.zeros(n)
        for k in range(1, n_harm + 1):
            # Brightness tilts energy toward the upper harmonics.
            decay = k ** (-1.4 + 0.9 * beat.brightness)
            if f0.max() * k > sr / 2:
                break
            sig += decay * np.sin(k * inst_phase)
        sig /= np.max(np.abs(sig)) + 1e-9

        # Syllable-rate amplitude modulation: this is what creates the onsets
        # the speaking-rate estimator counts. The floor is deliberately high -
        # connected speech does not drop 10 dB between every syllable, and a
        # deeper modulation makes voice-activity detection flap at the syllable
        # rate, fragmenting events that should be continuous.
        env = 0.55 + 0.45 * np.clip(np.sin(2 * np.pi * beat.rate_syl_s * t), 0, None) ** 1.5
        sig *= env

        if beat.breath > 0:
            noise = rng.normal(0, 1, n)
            # Shape the noise upward in frequency, like real aspiration.
            noise = np.convolve(noise, np.array([1.0, -0.85]), mode="same")
            noise /= np.max(np.abs(noise)) + 1e-9
            sig = (1 - beat.breath) * sig + beat.breath * noise * env

        # Normalize by RMS, not peak: noise has a far lower RMS-to-peak ratio
        # than a harmonic tone, so peak-normalizing would make a breathy beat
        # ~15 dB quieter than a tonal one at the same nominal level - quiet
        # enough that voice-activity detection reads it as silence.
        rms = float(np.sqrt(np.mean(sig**2)))
        sig *= 10 ** (beat.level_db / 20.0) / (rms + 1e-9)
        chunks.append(sig)
        t0 += beat.seconds

    out = np.concatenate(chunks)
    # RMS normalization per beat can push the loud beats past full scale; scale
    # the whole signal back so writing it to a 16-bit WAV does not clip.
    peak = float(np.max(np.abs(out)))
    if peak > 0.98:
        out = out * (0.98 / peak)
    return out.astype(np.float32), spans


def speech_script() -> list[SpeechBeat]:
    """A scripted delivery exercising every prosody detector."""
    return [
        SpeechBeat(2.5, 120, -18, 4.0, label="baseline speech"),
        SpeechBeat(0.6, 0, label="pause"),
        SpeechBeat(2.2, 120, -8, 4.2, brightness=0.15, label="loud"),
        SpeechBeat(2.2, 120, -30, 3.8, label="soft"),
        SpeechBeat(1.8, 0, label="dramatic pause"),
        SpeechBeat(2.2, 170, -16, 4.0, label="high pitch"),
        SpeechBeat(2.2, 85, -18, 3.9, label="low pitch"),
        SpeechBeat(2.4, 120, -18, 7.0, label="fast tempo"),
        SpeechBeat(2.4, 120, -18, 2.0, label="slow tempo"),
        SpeechBeat(1.4, 120, -18, 4.0, f0_slope_st=8.0, label="pitch rise"),
        SpeechBeat(1.4, 150, -18, 4.0, f0_slope_st=-9.0, label="pitch fall"),
        SpeechBeat(3.5, 120, -20, 4.0, breath=0.55, label="breathy"),
        SpeechBeat(2.4, 78, -22, 3.5, jitter=0.9, label="creaky"),
        SpeechBeat(2.4, 130, -8, 4.2, brightness=0.85, jitter=0.35, label="strained"),
        SpeechBeat(3.0, 120, -18, 4.0, breath=0.0, label="resonant"),
        SpeechBeat(5.0, 120, -18, 4.0, pitch_var_st=0.0, label="monotone stretch"),
        SpeechBeat(3.0, 120, -18, 4.0, pitch_var_st=11.0, label="expressive pitch"),
    ]


def demo_speech(sr: int = 16000) -> tuple[np.ndarray, list[tuple[float, float, str]]]:
    return render_speech(speech_script(), sr=sr)
