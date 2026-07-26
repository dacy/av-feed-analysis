"""Performance analysis: gesture, face, head, movement, prosody and sync.

Pipeline stages, each usable on its own:

    video --extract--> PoseTrack        landmark + blendshape time series
          --features-> FrameFeatures    scale-invariant, performer-relative
                       Baseline         that performer's neutral posture
          --detect---> per-frame scores from each detector family
          --segment--> Event list       start, end, confidence, evidence
          --describe-> description, range of movement, inferred intention

    audio --prosody--> ProsodyTrack --> Event list (pauses, tempo, pitch, ...)
          --transcribe-> Transcript (word timestamps)
          --sync-----> gesture strokes vs prosodic accents vs word onsets

The landmark and audio stages are the only parts that need MediaPipe, ffmpeg or
a media file, so every analysis layer above them can be exercised on synthetic
input (see `avfeed.synth`).
"""

__version__ = "0.1.0"

from avfeed.types import (
    KINDS,
    AnalysisResult,
    ArmFeatures,
    Baseline,
    Event,
    FaceFeatures,
    FaceFrame,
    FrameFeatures,
    HandObservation,
    HandShape,
    HeadPose,
    PerformerAnalysis,
    PoseFrame,
    PoseTrack,
    ProsodyTrack,
    SyncSummary,
    Transcript,
    Utterance,
    Word,
)

__all__ = [
    "KINDS",
    "AnalysisResult",
    "ArmFeatures",
    "Baseline",
    "Event",
    "FaceFeatures",
    "FaceFrame",
    "FrameFeatures",
    "HandObservation",
    "HandShape",
    "HeadPose",
    "PerformerAnalysis",
    "PoseFrame",
    "PoseTrack",
    "ProsodyTrack",
    "SyncSummary",
    "Transcript",
    "Utterance",
    "Word",
    "__version__",
]
