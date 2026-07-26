"""Read a video and produce per-performer landmark tracks.

Runs three MediaPipe models over the sampled frames — pose, hands and face — and
stitches their output into one `PoseTrack` per performer:

* **Pose** gives the body. With more than one performer in shot, detections carry
  no identity across frames, so a nearest-centroid tracker assigns them to
  stable person ids.
* **Hands** are detected independently of the body, so each hand is attached to
  whichever performer's wrist it is closest to. Without that step, finger detail
  could not be attributed to the right person.
* **Face** is likewise matched to a performer by head position.

Frames are sampled at `--fps` rather than decoded at full rate: gestures last
hundreds of milliseconds, so 10-15 fps captures them while cutting inference cost
several-fold. Timestamps always refer to the *source* video, so every reported
event seeks correctly in the original file.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from avfeed import models
from avfeed.landmarks import HAND, N_POSE, POSE
from avfeed.types import FaceFrame, HandObservation, HeadPose, PoseFrame, PoseTrack

DEFAULT_SAMPLE_FPS = 12.0


class ExtractionError(RuntimeError):
    pass


@dataclass
class VideoInfo:
    path: str
    width: int
    height: int
    fps: float
    frame_count: int
    duration: float

    def to_dict(self) -> dict[str, object]:
        return {
            "path": self.path,
            "width": self.width,
            "height": self.height,
            "fps": round(self.fps, 3),
            "frames": self.frame_count,
            "duration_s": round(self.duration, 3),
        }


def probe_video(path: str | Path) -> VideoInfo:
    import cv2

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ExtractionError(f"cannot open video: {path}")
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    finally:
        cap.release()
    return VideoInfo(
        path=str(path),
        width=width,
        height=height,
        fps=fps,
        frame_count=count,
        duration=(count / fps) if fps > 0 and count > 0 else 0.0,
    )


class _Tracker:
    """Assign stable person ids to per-frame detections by centroid proximity.

    MediaPipe returns poses in an arbitrary order each frame, so without this two
    performers' gestures would be interleaved under one id. Matching is greedy on
    distance, gated by a maximum jump so a new entrant does not steal an existing
    id.
    """

    def __init__(self, max_jump: float = 0.25, max_missing: float = 1.0):
        self.max_jump = max_jump
        self.max_missing = max_missing
        self._last: dict[int, tuple[float, np.ndarray]] = {}
        self._next_id = 0

    def assign(self, centroids: list[np.ndarray], t: float) -> list[int]:
        # Drop tracks that have been gone long enough to be a different person.
        for pid in [p for p, (seen, _) in self._last.items() if t - seen > self.max_missing]:
            del self._last[pid]

        available = dict(self._last)
        out: list[int] = [-1] * len(centroids)
        pairs: list[tuple[float, int, int]] = []
        for i, c in enumerate(centroids):
            for pid, (_, prev) in available.items():
                pairs.append((float(np.linalg.norm(c - prev)), i, pid))
        pairs.sort()
        used_det: set[int] = set()
        used_pid: set[int] = set()
        for dist, i, pid in pairs:
            if i in used_det or pid in used_pid or dist > self.max_jump:
                continue
            out[i] = pid
            used_det.add(i)
            used_pid.add(pid)
        for i, c in enumerate(centroids):
            if out[i] == -1:
                out[i] = self._next_id
                self._next_id += 1
            self._last[out[i]] = (t, c)
        return out


def _landmarks_to_array(landmarks) -> np.ndarray:
    arr = np.zeros((len(landmarks), 4), dtype=float)
    for i, lm in enumerate(landmarks):
        arr[i] = [lm.x, lm.y, lm.z, getattr(lm, "visibility", 1.0) or 0.0]
    return arr


def _world_to_array(landmarks) -> np.ndarray:
    arr = np.zeros((len(landmarks), 3), dtype=float)
    for i, lm in enumerate(landmarks):
        arr[i] = [lm.x, lm.y, lm.z]
    return arr


def _hand_to_array(landmarks) -> np.ndarray:
    arr = np.zeros((len(landmarks), 3), dtype=float)
    for i, lm in enumerate(landmarks):
        arr[i] = [lm.x, lm.y, lm.z]
    return arr


def _pose_centroid(points: np.ndarray) -> np.ndarray:
    """Torso centre in normalized image coords, used for tracking."""
    idx = [POSE["LEFT_SHOULDER"], POSE["RIGHT_SHOULDER"], POSE["LEFT_HIP"], POSE["RIGHT_HIP"]]
    good = [points[i, :2] for i in idx if points[i, 3] > 0.3]
    if not good:
        return points[:, :2].mean(axis=0)
    return np.mean(good, axis=0)


def extract_tracks(
    video: str | Path,
    *,
    sample_fps: float = DEFAULT_SAMPLE_FPS,
    max_people: int = 1,
    pose_model: str = "lite",
    with_hands: bool = True,
    with_face: bool = True,
    max_seconds: float | None = None,
    progress: bool = False,
) -> tuple[list[PoseTrack], VideoInfo, list[str]]:
    """Extract pose/hand/face tracks from a video.

    Returns the tracks (one per tracked performer), the video metadata, and any
    warnings worth surfacing to the user.
    """
    import cv2
    import mediapipe as mp
    from mediapipe.tasks import python as mpp
    from mediapipe.tasks.python import vision

    info = probe_video(video)
    warnings: list[str] = []

    pose_bundle = models.require(models.POSE_MODELS[pose_model])
    pose_opts = vision.PoseLandmarkerOptions(
        base_options=mpp.BaseOptions(model_asset_path=str(pose_bundle)),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=max_people,
        min_pose_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    hand_opts = face_opts = None
    if with_hands:
        hand_opts = vision.HandLandmarkerOptions(
            base_options=mpp.BaseOptions(model_asset_path=str(models.require("hand_landmarker.task"))),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=2 * max_people,
            min_hand_detection_confidence=0.5,
        )
    if with_face:
        try:
            face_bundle = models.require("face_landmarker.task")
            face_opts = vision.FaceLandmarkerOptions(
                base_options=mpp.BaseOptions(model_asset_path=str(face_bundle)),
                running_mode=vision.RunningMode.VIDEO,
                num_faces=max_people,
                output_face_blendshapes=True,
                output_facial_transformation_matrixes=True,
            )
        except FileNotFoundError:
            warnings.append(
                "face_landmarker.task not present: facial expression and head "
                "movement analysis skipped (run `python -m avfeed.models --all`)"
            )
            face_opts = None

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise ExtractionError(f"cannot open video: {video}")

    step = max(1, int(round(info.fps / sample_fps))) if info.fps > 0 else 1
    tracker = _Tracker()
    tracks: dict[int, PoseTrack] = {}
    # Landmark frames are keyed by (person, sampled index) so the face series can
    # be aligned to the pose series afterwards, including gaps.
    faces_by_person: dict[int, dict[int, FaceFrame]] = {}
    sampled = 0
    n_pose_frames = 0
    n_face_misses = 0

    pose_lm = vision.PoseLandmarker.create_from_options(pose_opts)
    hand_lm = vision.HandLandmarker.create_from_options(hand_opts) if hand_opts else None
    face_lm = vision.FaceLandmarker.create_from_options(face_opts) if face_opts else None
    try:
        source_index = -1
        while True:
            ok, frame_bgr = cap.read()
            if not ok:
                break
            source_index += 1
            if source_index % step:
                continue
            t = source_index / info.fps if info.fps > 0 else sampled / sample_fps
            if max_seconds is not None and t > max_seconds:
                break
            # MediaPipe requires strictly increasing integer millisecond stamps.
            ts_ms = int(round(t * 1000))

            rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

            pose_res = pose_lm.detect_for_video(image, ts_ms)
            hand_res = hand_lm.detect_for_video(image, ts_ms) if hand_lm else None
            face_res = face_lm.detect_for_video(image, ts_ms) if face_lm else None

            people = list(pose_res.pose_landmarks or [])
            worlds = list(pose_res.pose_world_landmarks or [])
            arrays = [_landmarks_to_array(p) for p in people]
            centroids = [_pose_centroid(a) for a in arrays]
            ids = tracker.assign(centroids, t)

            for slot, (pid, points) in enumerate(zip(ids, arrays, strict=False)):
                world = _world_to_array(worlds[slot]) if slot < len(worlds) else None
                pf = PoseFrame(
                    index=sampled,
                    t=t,
                    points=points,
                    world=world,
                    image_size=(info.width, info.height),
                    source_frame=source_index,
                )
                if hand_res is not None:
                    _attach_hands(pf, hand_res, info)
                tracks.setdefault(pid, PoseTrack(person_id=pid, fps=sample_fps)).frames.append(pf)
                n_pose_frames += 1

            if face_res is not None and face_res.face_landmarks:
                _attach_faces(face_res, arrays, ids, sampled, t, faces_by_person)
            elif face_res is not None:
                n_face_misses += 1

            sampled += 1
            if progress and sampled % 100 == 0:
                print(f"  {t:7.1f}s  {sampled} frames sampled", flush=True)
    finally:
        pose_lm.close()
        if hand_lm:
            hand_lm.close()
        if face_lm:
            face_lm.close()
        cap.release()

    if not tracks:
        warnings.append("no person detected in any sampled frame")
        return [], info, warnings

    ordered = sorted(tracks.values(), key=lambda tr: (-len(tr.frames), tr.person_id))
    # Give each track a face series aligned 1:1 with its pose frames, inserting
    # empty entries where no face was found so detectors see the gap.
    for track in ordered:
        per_person = faces_by_person.get(track.person_id, {})
        track.faces = [
            per_person.get(
                pf.index,
                FaceFrame(index=pf.index, t=pf.t, blendshapes={}, head=HeadPose(0.0, 0.0, 0.0)),
            )
            for pf in track.frames
        ]
        found = sum(1 for f in track.faces if f.blendshapes)
        if face_lm is not None and found < 0.25 * max(len(track.faces), 1):
            warnings.append(
                f"person {track.person_id}: face detected in only "
                f"{found}/{len(track.faces)} sampled frames, so facial and head "
                "findings are sparse"
            )

    if sampled and n_pose_frames < 0.5 * sampled:
        warnings.append(
            f"a performer was detected in only {n_pose_frames}/{sampled} sampled "
            "frames; findings cover the tracked portion only"
        )
    return ordered, info, warnings


def _attach_hands(pf: PoseFrame, hand_res, info: VideoInfo) -> None:
    """Attach detected hands to this performer by wrist proximity.

    The hand model knows nothing about bodies, so with two performers in frame a
    hand could otherwise be credited to the wrong one. Matching on the wrist
    landmark keeps the attribution honest, and hands that are not near either of
    this performer's wrists are simply dropped.
    """
    aspect = (info.width / info.height) if info.height else 1.0
    hands = list(hand_res.hand_landmarks or [])
    handedness = list(hand_res.handedness or [])
    worlds = list(getattr(hand_res, "hand_world_landmarks", []) or [])

    for i, hand in enumerate(hands):
        pts = _hand_to_array(hand)
        wrist = pts[HAND["WRIST"], :2]
        best_side, best_dist = None, math.inf
        for side in ("left", "right"):
            idx = POSE[f"{side.upper()}_WRIST"]
            if pf.points[idx, 3] < 0.3:
                continue
            pose_wrist = pf.points[idx, :2]
            d = math.hypot((wrist[0] - pose_wrist[0]) * aspect, wrist[1] - pose_wrist[1])
            if d < best_dist:
                best_side, best_dist = side, d
        # A hand more than ~15% of the frame height from either wrist belongs to
        # somebody else (or is a false positive).
        if best_side is None or best_dist > 0.15:
            continue
        score = 1.0
        if i < len(handedness) and handedness[i]:
            score = float(handedness[i][0].score)
        world = _hand_to_array(worlds[i]) if i < len(worlds) else None
        prev = pf.hands.get(best_side)
        if prev is None or score > prev.score:
            pf.hands[best_side] = HandObservation(
                side=best_side, points=pts, world=world, score=score
            )


def _attach_faces(
    face_res,
    pose_arrays: list[np.ndarray],
    ids: list[int],
    sampled: int,
    t: float,
    out: dict[int, dict[int, FaceFrame]],
) -> None:
    """Match each detected face to a tracked performer by head position.

    With a single tracked performer the face is attached unconditionally: there is
    nobody else it could belong to, and gating on proximity to the pose model's
    NOSE landmark would throw the face away whenever the *pose* is unreliable
    (a head-and-shoulders framing, for instance, where the pose model invents a
    body). Proximity matching only earns its keep with more than one performer.
    """
    from avfeed.face import head_pose_from_matrix

    blendshape_sets = list(face_res.face_blendshapes or [])
    matrices = list(face_res.facial_transformation_matrixes or [])
    single = len(set(ids)) == 1

    for i, landmarks in enumerate(face_res.face_landmarks or []):
        pts = _hand_to_array(landmarks)  # (478, 3), same layout helper
        center = pts[:, :2].mean(axis=0)
        if single:
            best_pid, best_dist = ids[0], 0.0
        else:
            best_pid, best_dist = None, math.inf
            for slot, pid in enumerate(ids):
                if slot >= len(pose_arrays):
                    continue
                nose = pose_arrays[slot][POSE["NOSE"], :2]
                d = float(np.linalg.norm(center - nose))
                if d < best_dist:
                    best_pid, best_dist = pid, d
            if best_pid is None or best_dist > 0.35:
                continue
        if best_pid is None:
            continue
        blends = {}
        if i < len(blendshape_sets):
            blends = {c.category_name: float(c.score) for c in blendshape_sets[i]}
        head = (
            head_pose_from_matrix(np.asarray(matrices[i]))
            if i < len(matrices)
            else HeadPose(0.0, 0.0, 0.0)
        )
        out.setdefault(best_pid, {})[sampled] = FaceFrame(
            index=sampled, t=t, blendshapes=blends, head=head, matched_person=best_pid
        )


def export_keyframe(
    video: str | Path, source_frame: int, out_path: str | Path
) -> Path | None:
    """Write a single source frame to disk, for illustrating an event."""
    import cv2

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        return None
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, source_frame))
        ok, frame = cap.read()
        if not ok:
            return None
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_path), frame)
        return out_path
    finally:
        cap.release()


def nearest_source_frame(track: PoseTrack, t: float) -> int:
    """The source-video frame index closest to a timestamp."""
    if not track.frames:
        return 0
    best = min(track.frames, key=lambda f: abs(f.t - t))
    return best.source_frame if best.source_frame >= 0 else 0


assert N_POSE == 33  # guards against a model change that would break indexing
