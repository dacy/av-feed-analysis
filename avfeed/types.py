"""Data types passed between pipeline stages.

Everything here is plain data: no MediaPipe, librosa or I/O imports. That keeps
the feature, detector and description layers testable against synthetic input.

The unifying idea is `Event`: every stage — body gesture, facial expression,
head movement, locomotion, prosody change, gesture/speech sync — emits the same
shape, so the report and the web UI treat them all the same way and the timeline
is a single sorted list.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

# Units used in evidence/range keys, spelled out in the key name so the JSON is
# self-describing: `sw` = shoulder widths, `deg` = degrees, `s` = seconds,
# `db` = decibels, `st` = semitones, `hz` = hertz.

# --- Stage 1: landmarks -------------------------------------------------------


@dataclass(eq=False)
class HandObservation:
    """One detected hand, associated with a performer by wrist proximity."""

    side: str  # "left" | "right", the performer's own side
    points: np.ndarray  # (21, 3) normalized image coords, x/y in [0, 1]
    world: np.ndarray | None  # (21, 3) metric coords, wrist-centred
    score: float


@dataclass(eq=False)
class PoseFrame:
    """Landmarks for one performer in one sampled video frame."""

    index: int  # index into the sampled sequence, not the source video
    t: float  # seconds from the start of the video
    points: np.ndarray  # (33, 4): x, y (normalized image), z, visibility
    world: np.ndarray | None  # (33, 3) metric coords, hip-centred
    image_size: tuple[int, int]  # (width, height) in pixels
    hands: dict[str, HandObservation] = field(default_factory=dict)
    source_frame: int = -1  # index into the source video, for keyframe export

    @property
    def xy(self) -> np.ndarray:
        return self.points[:, :2]

    @property
    def visibility(self) -> np.ndarray:
        return self.points[:, 3]


@dataclass
class HeadPose:
    """Head orientation in degrees, from the face transformation matrix.

    yaw   + turning toward the performer's own left
    pitch + chin up / head back, - chin down / nodding forward
    roll  + tilting the head toward their own left shoulder
    """

    yaw: float
    pitch: float
    roll: float
    #: Translation of the head relative to the camera, in the model's units.
    #: Only the z component is used, as a coarse "leaning in" cue.
    tz: float = 0.0


@dataclass(eq=False)
class FaceFrame:
    """Facial state for one performer in one sampled frame."""

    index: int
    t: float
    #: 52 ARKit-style blendshape activations in 0..1, keyed by name.
    blendshapes: dict[str, float]
    head: HeadPose
    points: np.ndarray | None = None  # (478, 3) normalized, kept for keyframes
    matched_person: int = 0


@dataclass(eq=False)
class PoseTrack:
    """One performer's landmarks across the whole video."""

    person_id: int
    frames: list[PoseFrame] = field(default_factory=list)
    faces: list[FaceFrame] = field(default_factory=list)
    fps: float = 30.0

    @property
    def duration(self) -> float:
        if not self.frames:
            return 0.0
        return self.frames[-1].t - self.frames[0].t

    def __len__(self) -> int:
        return len(self.frames)


# --- Stage 2: features --------------------------------------------------------


@dataclass
class HandShape:
    """Finger configuration for one hand, derived from hand landmarks."""

    extension: dict[str, float]  # per finger, 0 = fully curled, 1 = straight
    extended_fingers: int
    openness: float  # mean extension of the four fingers (thumb excluded)
    palm_facing: str  # "camera" | "away" | "up" | "down" | "side"
    is_point: bool
    is_fist: bool
    is_open_palm: bool
    is_thumb_up: bool

    @property
    def label(self) -> str:
        if self.is_point:
            return "index finger extended"
        if self.is_fist:
            return "closed fist"
        if self.is_thumb_up:
            return "thumb up"
        if self.is_open_palm:
            return f"open palm facing {self.palm_facing}"
        return f"{self.extended_fingers} fingers extended"


@dataclass
class ArmFeatures:
    """One arm/hand, measured in the performer's own body frame.

    Lengths are in *shoulder widths*, so they are invariant to how far the
    performer stands from the camera. Heights are measured from the shoulder
    line: positive above it, negative below.
    """

    side: str
    visible: bool
    wrist_height: float
    wrist_outward: float  # + away from the body midline on this hand's own side
    wrist_depth: float  # + behind the torso, - reaching toward the camera
    elbow_height: float
    elbow_outward: float
    elbow_angle: float  # degrees; 180 = fully straight
    arm_extension: float  # 0 = folded, 1 = straight
    hand_to_head: float
    wrist_to_hip: float
    shoulder_ear: float  # shrinks when the shoulder rides up (shrug)
    speed: float  # shoulder widths / second
    vertical_speed: float  # signed, + upward
    hand: HandShape | None = None


@dataclass
class FrameFeatures:
    """Everything the body detectors read for a single frame."""

    index: int
    t: float
    valid: bool
    scale: float  # shoulder width in aspect-corrected image units
    left: ArmFeatures
    right: ArmFeatures
    hands_distance: float
    hands_height_mean: float
    torso_lean: float  # + leaning toward the camera, relative to torso length
    torso_tilt: float  # degrees in the image plane, + toward performer's left
    center: tuple[float, float]  # mid-hip in normalized image coords
    body_visibility: float
    #: Populated by `avfeed.movement`; kept here so movement detectors can be
    #: written like every other detector.
    hip_sway: float = 0.0  # lateral hip offset from baseline, shoulder widths
    stance_balance: float = 0.0  # + weight over the performer's left foot
    ankle_span: float = float("nan")  # feet separation, shoulder widths
    feet_visible: bool = False

    def arms(self) -> tuple[ArmFeatures, ArmFeatures]:
        return (self.left, self.right)

    def arm(self, side: str) -> ArmFeatures:
        return self.left if side == "left" else self.right


@dataclass
class FaceFeatures:
    """Per-frame facial and head-orientation features."""

    index: int
    t: float
    valid: bool
    blendshapes: dict[str, float]
    head: HeadPose
    #: Signed angular velocities in degrees/second, smoothed.
    yaw_rate: float = 0.0
    pitch_rate: float = 0.0
    roll_rate: float = 0.0

    def bs(self, *names: str) -> float:
        """Max activation across the named blendshapes (0 when absent)."""
        return max((self.blendshapes.get(n, 0.0) for n in names), default=0.0)

    def bs_mean(self, *names: str) -> float:
        """Mean activation across the named blendshapes, e.g. left+right pairs."""
        vals = [self.blendshapes.get(n, 0.0) for n in names]
        return float(sum(vals) / len(vals)) if vals else 0.0


@dataclass
class Baseline:
    """A performer's neutral posture, estimated from the whole recording.

    Gestures are deviations from this rather than from absolute thresholds: a
    speaker who habitually holds their hands at chest height should not read as
    permanently gesturing, and a habitually raised brow is not a brow flash.
    """

    n_frames: int
    scale: float
    rest_wrist_height: dict[str, float]
    rest_shoulder_ear: dict[str, float]
    rest_torso_lean: float
    rest_hands_distance: float
    center_x: float
    #: Facial/head neutral, empty when no face was tracked.
    rest_blendshapes: dict[str, float] = field(default_factory=dict)
    rest_yaw: float = 0.0
    rest_pitch: float = 0.0
    rest_roll: float = 0.0
    rest_center: tuple[float, float] = (0.5, 0.5)
    rest_stance_balance: float = 0.0
    valid: bool = True

    def rest_bs(self, name: str) -> float:
        return self.rest_blendshapes.get(name, 0.0)


# --- Stage 3/4: events --------------------------------------------------------

#: Event kinds, in the order the report and UI present them.
KINDS = ("gesture", "face", "head", "movement", "prosody", "sync")


@dataclass
class Event:
    """A contiguous stretch of the recording where one observation held.

    Every detector family emits these, so the timeline is one sorted list.
    """

    kind: str  # one of KINDS
    label: str  # taxonomy key, e.g. "hand_raised_left"
    family: str  # sub-group, e.g. "deictic", "adaptor", "pause"
    start_t: float
    end_t: float
    confidence: float  # mean detector score over the event
    peak: float  # max detector score
    peak_t: float  # timestamp of the peak, used as the keyframe
    person_id: int = 0
    start_index: int = -1
    end_index: int = -1
    evidence: dict[str, float] = field(default_factory=dict)
    #: How far the body part actually travelled, with units in the key names.
    range_of_movement: dict[str, float] = field(default_factory=dict)
    description: str = ""
    intention: str = ""  # inferred communicative function
    note: str = ""  # caveats, e.g. low visibility
    transcript: str = ""  # words spoken during the event, if a transcript exists
    vlm_description: str = ""

    @property
    def duration(self) -> float:
        return self.end_t - self.start_t

    @property
    def event_id(self) -> str:
        return f"{self.kind}-{self.label}-p{self.person_id}-{self.start_t:.2f}"

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "id": self.event_id,
            "kind": self.kind,
            "label": self.label,
            "family": self.family,
            "person_id": self.person_id,
            "start_t": round(self.start_t, 3),
            "end_t": round(self.end_t, 3),
            "duration": round(self.duration, 3),
            "peak_t": round(self.peak_t, 3),
            "confidence": round(self.confidence, 3),
            "peak": round(self.peak, 3),
            "description": self.description,
            "intention": self.intention,
            "range_of_movement": {k: round(v, 3) for k, v in self.range_of_movement.items()},
            "evidence": {k: round(v, 3) for k, v in self.evidence.items()},
        }
        for key in ("note", "transcript", "vlm_description"):
            val = getattr(self, key)
            if val:
                d[key] = val
        return d


# --- Speech -------------------------------------------------------------------


@dataclass
class Word:
    """One transcribed word with its time span."""

    text: str
    start: float
    end: float
    confidence: float = 1.0

    @property
    def mid(self) -> float:
        return (self.start + self.end) / 2.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "start": round(self.start, 3),
            "end": round(self.end, 3),
            "confidence": round(self.confidence, 3),
        }


@dataclass
class Utterance:
    """A transcript segment (sentence-ish), as ASR groups them."""

    text: str
    start: float
    end: float
    words: list[Word] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "start": round(self.start, 3),
            "end": round(self.end, 3),
            "words": [w.to_dict() for w in self.words],
        }


@dataclass
class Transcript:
    """Transcription result. `has_word_times` gates the sync analysis."""

    utterances: list[Utterance] = field(default_factory=list)
    language: str = ""
    source: str = ""  # backend name, or the imported file
    words: list[Word] = field(default_factory=list)

    @property
    def has_word_times(self) -> bool:
        return len(self.words) > 0

    @property
    def text(self) -> str:
        return " ".join(u.text.strip() for u in self.utterances).strip()

    def words_between(self, start: float, end: float) -> list[Word]:
        return [w for w in self.words if w.end > start and w.start < end]

    def text_between(self, start: float, end: float) -> str:
        return " ".join(w.text for w in self.words_between(start, end)).strip()

    def to_dict(self) -> dict[str, Any]:
        return {
            "language": self.language,
            "source": self.source,
            "has_word_times": self.has_word_times,
            "text": self.text,
            "utterances": [u.to_dict() for u in self.utterances],
        }


@dataclass(eq=False)
class ProsodyTrack:
    """Frame-wise acoustic measurements over the whole recording.

    All arrays share `times` (one value per analysis hop).
    """

    times: np.ndarray
    loudness_db: np.ndarray  # RMS in dBFS
    f0_hz: np.ndarray  # NaN where unvoiced
    voiced: np.ndarray  # bool
    centroid_hz: np.ndarray  # spectral centroid: brightness
    flatness: np.ndarray  # 0 tonal .. 1 noisy: breathiness proxy
    hnr_db: np.ndarray  # harmonics-to-noise ratio proxy: strain/creak
    jitter: np.ndarray  # local F0 instability: roughness proxy
    speech: np.ndarray  # bool, voice-activity per hop
    syllable_times: np.ndarray  # detected syllable nucleus timestamps
    sr: int = 16000
    hop_s: float = 0.01
    duration: float = 0.0

    @property
    def f0_semitones(self) -> np.ndarray:
        """F0 in semitones relative to 100 Hz; NaN where unvoiced."""
        with np.errstate(divide="ignore", invalid="ignore"):
            return 12.0 * np.log2(self.f0_hz / 100.0)


@dataclass
class ProsodyFrame:
    """One analysis hop, with everything the prosody detectors read.

    Values suffixed `_rel` are relative to this speaker's own baseline, which is
    what makes "louder" and "higher" mean anything: absolute dBFS depends on the
    recording gain and absolute F0 on the speaker's anatomy.
    """

    index: int
    t: float
    valid: bool  # speech present in this hop
    loudness_db: float
    loudness_rel_db: float
    f0_hz: float  # NaN when unvoiced
    f0_st: float  # semitones relative to 100 Hz; NaN when unvoiced
    f0_rel_st: float  # semitones above this speaker's median pitch
    voiced: bool
    pitch_slope_st_s: float  # local intonation slope
    pitch_range_st: float  # local pitch variability over ~2 s
    rate_syl_s: float  # local speaking rate
    rate_rel: float  # ratio to this speaker's habitual rate
    rate_accel_syl_s2: float  # tempo change
    centroid_hz: float
    flatness: float
    hnr_db: float
    jitter: float
    #: Voice-quality measures relative to the speaker's baseline. Flatness and
    #: spectral centroid are expressed as *ratios* because flatness spans orders
    #: of magnitude between a clean and a noisy voice, which makes an absolute
    #: difference meaningless; HNR and jitter are already log/relative measures.
    flatness_ratio: float = 1.0
    centroid_ratio: float = 1.0
    hnr_rel_db: float = 0.0
    jitter_rel: float = 0.0
    in_pause: bool = False


@dataclass
class SpeechBaseline:
    """The speaker's habitual voice, estimated over the whole recording."""

    duration: float = 0.0
    speech_fraction: float = 0.0
    loudness_db: float = -30.0
    loudness_p10_db: float = -40.0
    loudness_p90_db: float = -20.0
    f0_st: float = 0.0
    f0_hz: float = 100.0
    f0_iqr_st: float = 2.0
    rate_syl_s: float = 4.0
    centroid_hz: float = 1500.0
    flatness: float = 0.05
    hnr_db: float = 6.0
    jitter: float = 0.02
    valid: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "duration_s": round(self.duration, 2),
            "speech_fraction": round(self.speech_fraction, 3),
            "habitual_loudness_db": round(self.loudness_db, 1),
            "habitual_pitch_hz": round(self.f0_hz, 1),
            "pitch_spread_st": round(self.f0_iqr_st, 2),
            "habitual_rate_syl_s": round(self.rate_syl_s, 2),
            "habitual_centroid_hz": round(self.centroid_hz, 0),
            "habitual_flatness": round(self.flatness, 4),
            "habitual_hnr_db": round(self.hnr_db, 1),
            "habitual_jitter": round(self.jitter, 4),
        }


@dataclass
class SyncSummary:
    """How well gesture, voice and words line up."""

    n_strokes: int = 0
    n_aligned: int = 0
    mean_lag_s: float = float("nan")  # + gesture leads speech
    median_abs_lag_s: float = float("nan")
    alignment_rate: float = float("nan")
    n_accents: int = 0
    n_accents_gestured: int = 0
    accent_coverage: float = float("nan")
    verdict: str = ""

    def to_dict(self) -> dict[str, Any]:
        def r(x: float) -> Any:
            return None if x != x else round(x, 3)  # NaN -> null

        return {
            "n_strokes": self.n_strokes,
            "n_aligned": self.n_aligned,
            "mean_lag_s": r(self.mean_lag_s),
            "median_abs_lag_s": r(self.median_abs_lag_s),
            "alignment_rate": r(self.alignment_rate),
            "n_accents": self.n_accents,
            "n_accents_gestured": self.n_accents_gestured,
            "accent_coverage": r(self.accent_coverage),
            "verdict": self.verdict,
        }


# --- Results ------------------------------------------------------------------


@dataclass
class PerformerAnalysis:
    """Per-performer results."""

    person_id: int
    frames_tracked: int
    duration: float
    baseline: Baseline
    events: list[Event]
    metrics: dict[str, Any]

    def events_of(self, kind: str) -> list[Event]:
        return [e for e in self.events if e.kind == kind]

    def to_dict(self) -> dict[str, Any]:
        return {
            "person_id": self.person_id,
            "frames_tracked": self.frames_tracked,
            "duration": round(self.duration, 3),
            "metrics": self.metrics,
            "events": [e.to_dict() for e in self.events],
        }


@dataclass
class AnalysisResult:
    """Top-level analysis output."""

    source: str
    video: dict[str, Any]
    performers: list[PerformerAnalysis] = field(default_factory=list)
    prosody_events: list[Event] = field(default_factory=list)
    sync_events: list[Event] = field(default_factory=list)
    transcript: Transcript | None = None
    speech_metrics: dict[str, Any] = field(default_factory=dict)
    sync_summary: SyncSummary | None = None
    warnings: list[str] = field(default_factory=list)

    @property
    def events(self) -> list[Event]:
        """Every event from every stage, in time order."""
        out: list[Event] = list(self.prosody_events) + list(self.sync_events)
        for p in self.performers:
            out.extend(p.events)
        out.sort(key=lambda e: (e.start_t, e.kind, e.person_id, e.label))
        return out

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "video": self.video,
            "performers": [p.to_dict() for p in self.performers],
            "speech": {
                "metrics": self.speech_metrics,
                "events": [e.to_dict() for e in self.prosody_events],
                "transcript": self.transcript.to_dict() if self.transcript else None,
            },
            "sync": {
                "summary": self.sync_summary.to_dict() if self.sync_summary else None,
                "events": [e.to_dict() for e in self.sync_events],
            },
            "timeline": [e.to_dict() for e in self.events],
            "warnings": self.warnings,
        }
