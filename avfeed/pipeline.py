"""Wire the stages together into one analysis.

`analyze_video` is the whole product: landmarks, features, every detector family,
audio, transcript and sync, collected into an `AnalysisResult`. Each stage is
individually optional and failures are downgraded into warnings rather than
aborting the run — a clip with no audio track should still produce the full visual
analysis, and a missing ASR backend should not cost you the prosody findings.

`analyze_tracks` is the same analysis starting from landmark tracks that are
already in memory, which is how the synthetic demo and the tests exercise
everything above the extraction layer.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from avfeed import face as face_mod
from avfeed import features as feat_mod
from avfeed import movement as move_mod
from avfeed import prosody as pros_mod
from avfeed.gestures import body_detectors
from avfeed.metrics import performer_metrics
from avfeed.segment import run_detectors
from avfeed.sync import analyze_sync, annotate_events_with_speech, filler_events
from avfeed.types import (
    AnalysisResult,
    Event,
    PerformerAnalysis,
    PoseTrack,
    ProsodyTrack,
    SpeechBaseline,
    Transcript,
)

#: A track shorter than this cannot support a baseline, so its findings would be
#: measured against noise.
MIN_TRACK_FRAMES = 8


def analyze_tracks(
    tracks: list[PoseTrack],
    *,
    source: str = "",
    video_meta: dict | None = None,
    prosody_track: ProsodyTrack | None = None,
    transcript: Transcript | None = None,
    warnings: list[str] | None = None,
) -> AnalysisResult:
    """Run every analysis stage over already-extracted tracks."""
    warnings = list(warnings or [])
    result = AnalysisResult(source=source, video=video_meta or {}, warnings=warnings)

    speech_baseline: SpeechBaseline | None = None
    prosody_frames: list = []
    if prosody_track is not None:
        speech_baseline = pros_mod.estimate_speech_baseline(prosody_track)
        if speech_baseline.valid:
            prosody_frames = pros_mod.prosody_frames(prosody_track, speech_baseline)
            result.prosody_events = pros_mod.pause_events(prosody_frames, speech_baseline)
            result.prosody_events += run_detectors(
                pros_mod.prosody_detectors(), prosody_frames, speech_baseline
            )
            result.prosody_events += filler_events(transcript)
            result.prosody_events.sort(key=lambda e: (e.start_t, e.label))
            result.speech_metrics = pros_mod.speech_metrics(
                prosody_frames, speech_baseline, result.prosody_events
            )
        else:
            warnings.append(
                "audio contained too little speech to establish a baseline; "
                "prosody analysis skipped"
            )

    result.transcript = transcript

    for track in tracks:
        if len(track) < MIN_TRACK_FRAMES:
            warnings.append(
                f"person {track.person_id}: only {len(track)} tracked frames, skipped"
            )
            continue
        perf = _analyze_one(track)
        result.performers.append(perf)

    # Sync compares the primary performer against the recording's single audio
    # track. Attributing speech to one of several people on screen would need
    # speaker diarisation, which is out of scope here.
    if result.performers and prosody_frames and speech_baseline is not None:
        primary = result.performers[0]
        feats = _feats_cache.get(primary.person_id, [])
        sync_events, summary = analyze_sync(
            primary.events,
            feats,
            prosody_frames,
            speech_baseline,
            transcript,
            person_id=primary.person_id,
        )
        result.sync_events = sync_events
        result.sync_summary = summary
        if len(result.performers) > 1:
            warnings.append(
                "multiple performers detected; speech and sync findings are "
                "attributed to the most-tracked person only (no diarisation)"
            )

    annotate_events_with_speech(result.events, transcript)
    return result


#: Feature series kept per person so the sync stage can reuse them without
#: recomputing. Populated by `_analyze_one` within a single call.
_feats_cache: dict[int, list] = {}


def _analyze_one(track: PoseTrack) -> PerformerAnalysis:
    feats = feat_mod.feature_series(track.frames)
    move_mod.attach_movement_features(feats, track.frames)
    baseline = feat_mod.estimate_baseline(feats)
    baseline = move_mod.attach_movement_baseline(baseline, feats)

    face_feats = face_mod.face_feature_series(track.faces) if track.faces else []
    if face_feats:
        baseline = face_mod.attach_face_baseline(baseline, face_feats)

    events: list[Event] = run_detectors(
        body_detectors(), feats, baseline, person_id=track.person_id
    )
    events += run_detectors(
        move_mod.movement_detectors(), feats, baseline, person_id=track.person_id
    )
    if face_feats:
        events += run_detectors(
            face_mod.face_detectors() + face_mod.head_detectors(),
            face_feats,
            baseline,
            person_id=track.person_id,
        )
    events.sort(key=lambda e: (e.start_t, e.kind, e.label))

    duration = track.duration or (len(feats) / max(track.fps, 1e-6))
    _feats_cache[track.person_id] = feats
    return PerformerAnalysis(
        person_id=track.person_id,
        frames_tracked=len(feats),
        duration=duration,
        baseline=baseline,
        events=events,
        metrics=performer_metrics(events, feats, face_feats, baseline, duration),
    )


def analyze_video(
    path: str | Path,
    *,
    sample_fps: float = 12.0,
    max_people: int = 1,
    pose_model: str = "lite",
    with_hands: bool = True,
    with_face: bool = True,
    with_audio: bool = True,
    transcript_path: str | Path | None = None,
    transcribe_backend: str | None = None,
    transcribe_model: str = "base",
    do_transcribe: bool = False,
    pitch_method: str = "pyin",
    max_seconds: float | None = None,
    workdir: str | Path | None = None,
    progress: bool = False,
) -> AnalysisResult:
    """Full analysis of a video file."""
    from avfeed.extract import extract_tracks

    _feats_cache.clear()
    path = Path(path)
    if progress:
        print(f"==> extracting landmarks from {path.name}", flush=True)
    tracks, info, warnings = extract_tracks(
        path,
        sample_fps=sample_fps,
        max_people=max_people,
        pose_model=pose_model,
        with_hands=with_hands,
        with_face=with_face,
        max_seconds=max_seconds,
        progress=progress,
    )

    prosody_track: ProsodyTrack | None = None
    if with_audio:
        from avfeed.audio import AudioUnavailable, analyze_media

        try:
            if progress:
                print("==> analysing audio", flush=True)
            prosody_track = analyze_media(
                path, workdir=workdir or path.parent, pitch_method=pitch_method
            )
        except AudioUnavailable as exc:
            warnings.append(f"speech analysis skipped: {exc}")
        except Exception as exc:  # noqa: BLE001 - never lose the visual analysis
            warnings.append(f"speech analysis failed: {type(exc).__name__}: {exc}")

    transcript: Transcript | None = None
    if transcript_path:
        from avfeed.transcribe import load_transcript

        try:
            transcript = load_transcript(transcript_path)
            if not transcript.has_word_times:
                warnings.append(
                    f"{Path(transcript_path).name} has segment-level times only; "
                    "gesture-to-word lag needs word-level timings"
                )
        except Exception as exc:  # noqa: BLE001
            warnings.append(f"could not read transcript: {exc}")
    elif do_transcribe:
        from avfeed.audio import extract_audio
        from avfeed.transcribe import TranscriptionUnavailable, transcribe

        try:
            if progress:
                print("==> transcribing", flush=True)
            wav = extract_audio(path, Path(workdir or path.parent) / f"{path.stem}.audio.wav")
            transcript = transcribe(
                wav, backend=transcribe_backend, model_size=transcribe_model
            )
        except TranscriptionUnavailable as exc:
            warnings.append(f"transcription skipped: {exc}")
        except Exception as exc:  # noqa: BLE001
            warnings.append(f"transcription failed: {type(exc).__name__}: {exc}")

    if progress:
        print("==> detecting events", flush=True)
    return analyze_tracks(
        tracks,
        source=str(path),
        video_meta=info.to_dict(),
        prosody_track=prosody_track,
        transcript=transcript,
        warnings=warnings,
    )


def analyze_demo(
    *,
    fps: float = 30.0,
    with_audio: bool = True,
    transcript: Transcript | None = None,
) -> AnalysisResult:
    """Analyse the built-in synthetic performance, with no video or model files."""
    from avfeed import synth
    from avfeed.audio import analyze_audio

    _feats_cache.clear()
    track = synth.demo_track(fps=fps)
    prosody_track = None
    warnings = [
        "synthetic demo: landmarks are generated, not detected, so this exercises "
        "the analysis and reporting stages rather than model accuracy",
        "the demo's gestures and its audio are generated independently of each "
        "other, so the gesture/speech sync findings below are meaningless by "
        "construction - they demonstrate the mechanism, not a real performance",
    ]
    if with_audio:
        try:
            y, _spans = synth.demo_speech()
            prosody_track = analyze_audio(y, 16000, pitch_method="pyin")
        except Exception as exc:  # noqa: BLE001
            warnings.append(f"synthetic audio analysis unavailable: {exc}")

    duration = track.duration
    return analyze_tracks(
        [track],
        source="synthetic-demo",
        video_meta={
            "path": "synthetic-demo",
            "width": synth.DEFAULT_SIZE[0],
            "height": synth.DEFAULT_SIZE[1],
            "fps": fps,
            "frames": len(track),
            "duration_s": round(duration, 3),
            "synthetic": True,
        },
        prosody_track=prosody_track,
        transcript=transcript,
        warnings=warnings,
    )


def feature_series_for(person_id: int) -> list:
    """The cached feature series for a person from the most recent analysis."""
    return _feats_cache.get(person_id, [])


assert np is not None  # numpy is a hard dependency of every stage
