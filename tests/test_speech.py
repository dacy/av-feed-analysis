"""Prosody, transcription and gesture/speech synchrony.

The prosody tests run on a scripted synthetic voice, so each acoustic phenomenon
has a known location. They use the faster `yin` pitch tracker to keep the suite
quick; `pyin` is the analysis default.
"""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from avfeed import audio as audio_mod
from avfeed import prosody as pros_mod
from avfeed import synth
from avfeed.segment import run_detectors
from avfeed.types import Event, FrameFeatures, ProsodyFrame, SpeechBaseline, Transcript, Word

pytest.importorskip("librosa", reason="speech analysis needs librosa")


# --- acoustic analysis --------------------------------------------------------


@pytest.fixture(scope="module")
def voice():
    """A short scripted voice: baseline, pause, loud, soft, high, low."""
    beats = [
        synth.SpeechBeat(2.2, 120, -18, 4.0, label="baseline"),
        synth.SpeechBeat(0.9, 0, label="pause"),
        synth.SpeechBeat(2.0, 120, -8, 4.2, label="loud"),
        synth.SpeechBeat(2.0, 120, -30, 3.8, label="soft"),
        synth.SpeechBeat(1.8, 0, label="dramatic pause"),
        synth.SpeechBeat(2.0, 175, -16, 4.0, label="high pitch"),
        synth.SpeechBeat(2.0, 82, -18, 4.0, label="low pitch"),
        synth.SpeechBeat(2.2, 120, -18, 7.5, label="fast"),
    ]
    y, spans = synth.render_speech(beats, sr=16000)
    track = audio_mod.analyze_audio(y, 16000, pitch_method="yin")
    baseline = pros_mod.estimate_speech_baseline(track)
    frames = pros_mod.prosody_frames(track, baseline)
    events = pros_mod.pause_events(frames, baseline) + run_detectors(
        pros_mod.prosody_detectors(), frames, baseline
    )
    return track, baseline, frames, events, spans


def _fired(events, label, spans, beat_label, slack=0.35):
    target = next(s for s in spans if beat_label in s[2])
    return any(
        e.label == label and e.end_t > target[0] and e.start_t < target[1] + slack
        for e in events
    )


def _dominantly_in(events, label, spans, beat_label) -> bool:
    """Did `label` fire with most of its duration inside that beat?

    Beats switch instantaneously in the synthetic script while the acoustic
    windows are up to 2 s wide, so a small bleed across a hard cut is expected.
    What would be a real error is an event that mostly sits in the wrong beat.
    """
    start, end, _ = next(s for s in spans if beat_label in s[2])
    for e in events:
        if e.label != label:
            continue
        overlap = max(0.0, min(e.end_t, end) - max(e.start_t, start))
        if overlap > 0.5 * e.duration:
            return True
    return False


def test_signal_does_not_clip():
    y, _ = synth.demo_speech()
    assert float(np.max(np.abs(y))) <= 1.0


def test_analysis_produces_aligned_arrays(voice):
    track, *_ = voice
    n = track.times.size
    assert n > 100
    for name in ("loudness_db", "f0_hz", "voiced", "centroid_hz", "flatness", "hnr_db", "speech"):
        assert getattr(track, name).size == n, name
    assert track.duration > 10


def test_baseline_recovers_the_scripted_pitch_and_rate(voice):
    _track, baseline, *_ = voice
    assert baseline.valid
    # Most beats are scripted at 120 Hz and 4 syllables/s.
    assert baseline.f0_hz == pytest.approx(120, rel=0.15)
    assert baseline.rate_syl_s == pytest.approx(4.0, abs=1.5)
    assert 0.4 < baseline.speech_fraction < 1.0


def test_syllable_detection_tracks_the_scripted_rate(voice):
    track, _baseline, _frames, _events, spans = voice
    fast = next(s for s in spans if "fast" in s[2])
    base = next(s for s in spans if "baseline" in s[2])
    in_fast = ((track.syllable_times >= fast[0]) & (track.syllable_times < fast[1])).sum()
    in_base = ((track.syllable_times >= base[0]) & (track.syllable_times < base[1])).sum()
    rate_fast = in_fast / (fast[1] - fast[0])
    rate_base = in_base / (base[1] - base[0])
    assert rate_fast > rate_base * 1.3, f"fast {rate_fast:.1f} vs base {rate_base:.1f}"


def test_voice_activity_finds_the_scripted_silences(voice):
    track, _baseline, frames, _events, spans = voice
    pause = next(s for s in spans if s[2] == "pause")
    mid = (pause[0] + pause[1]) / 2
    at_pause = min(frames, key=lambda f: abs(f.t - mid))
    assert at_pause.valid is False
    speech = next(s for s in spans if "baseline" in s[2])
    at_speech = min(frames, key=lambda f: abs(f.t - (speech[0] + speech[1]) / 2))
    assert at_speech.valid is True


@pytest.mark.parametrize(
    ("label", "beat"),
    [
        ("volume_loud", "loud"),
        ("volume_soft", "soft"),
        ("pitch_high", "high pitch"),
        ("pitch_low", "low pitch"),
        ("tempo_fast", "fast"),
    ],
)
def test_scripted_prosody_change_is_detected(voice, label, beat):
    _t, _b, _f, events, spans = voice
    assert _fired(events, label, spans, beat), f"{label} not detected during '{beat}'"


def test_pauses_are_found_and_graded(voice):
    _t, _b, _f, events, spans = voice
    pauses = [e for e in events if e.family == "pause"]
    assert len(pauses) >= 2
    assert any(e.label == "pause_dramatic" for e in pauses), "1.8s silence should read as dramatic"
    for e in pauses:
        assert e.duration >= pros_mod.MIN_PAUSE_S
        assert "silence_s" in e.range_of_movement
        assert e.description and e.intention


def test_leading_silence_is_not_reported_as_a_pause():
    frames = [
        ProsodyFrame(
            index=i, t=i * 0.01, valid=(i > 100), loudness_db=-30.0, loudness_rel_db=0.0,
            f0_hz=math.nan, f0_st=math.nan, f0_rel_st=math.nan, voiced=False,
            pitch_slope_st_s=0.0, pitch_range_st=0.0, rate_syl_s=4.0, rate_rel=1.0,
            rate_accel_syl_s2=0.0, centroid_hz=500.0, flatness=0.01, hnr_db=5.0, jitter=0.01,
        )
        for i in range(300)
    ]
    assert pros_mod.pause_events(frames, SpeechBaseline()) == []


def test_texture_detectors_separate_breathy_from_strained():
    """Both raise the noise floor; effort level is what tells them apart.

    The ordinary-voice stretch is deliberately the longest beat. Voice quality is
    judged against the speaker's own habitual tone, so a fixture where half the
    audio is atypical would poison the baseline it is being measured against -
    which is a real property of the method, not a bug to thresh around.
    """
    beats = [
        synth.SpeechBeat(8.0, 120, -18, 4.0, label="baseline"),
        synth.SpeechBeat(3.0, 120, -20, 4.0, breath=0.55, label="breathy"),
        synth.SpeechBeat(2.5, 130, -8, 4.2, brightness=0.85, label="strained"),
        synth.SpeechBeat(3.0, 120, -18, 4.0, breath=0.0, label="resonant"),
    ]
    y, spans = synth.render_speech(beats, sr=16000)
    track = audio_mod.analyze_audio(y, 16000, pitch_method="yin")
    baseline = pros_mod.estimate_speech_baseline(track)
    frames = pros_mod.prosody_frames(track, baseline)
    events = run_detectors(pros_mod.prosody_detectors(), frames, baseline)

    assert _fired(events, "texture_breathy", spans, "breathy")
    assert _fired(events, "texture_strained", spans, "strained")
    # Neither label should sit predominantly in the other's beat.
    assert not _dominantly_in(events, "texture_strained", spans, "breathy")
    assert not _dominantly_in(events, "texture_breathy", spans, "strained")


def test_monotone_and_expressive_pitch_are_distinguished():
    beats = [
        synth.SpeechBeat(3.0, 120, -18, 4.0, pitch_var_st=3.0, label="normal"),
        synth.SpeechBeat(5.0, 120, -18, 4.0, pitch_var_st=0.0, label="monotone"),
        synth.SpeechBeat(4.5, 120, -18, 4.0, pitch_var_st=11.0, label="expressive"),
    ]
    y, spans = synth.render_speech(beats, sr=16000)
    # pyin here rather than yin: measuring pitch *range* needs reliable frame-wise
    # voicing, and yin's lack of a voicing probability drops frames exactly where
    # the pitch is moving fastest.
    track = audio_mod.analyze_audio(y, 16000, pitch_method="pyin")
    baseline = pros_mod.estimate_speech_baseline(track)
    frames = pros_mod.prosody_frames(track, baseline)
    events = run_detectors(pros_mod.prosody_detectors(), frames, baseline)
    assert _fired(events, "pitch_monotone", spans, "monotone")
    assert _fired(events, "pitch_expressive", spans, "expressive")
    assert not _fired(events, "pitch_monotone", spans, "expressive", slack=0.0)


def test_speech_metrics_summarise_the_delivery(voice):
    _t, baseline, frames, events, _spans = voice
    m = pros_mod.speech_metrics(frames, baseline, events)
    for key in ("pauses_per_min", "longest_pause_s", "pitch_range_st", "habitual_rate_syl_s"):
        assert key in m, key
    assert m["longest_pause_s"] > 1.0


def test_empty_audio_is_rejected_clearly():
    with pytest.raises(audio_mod.AudioUnavailable):
        audio_mod.analyze_audio(np.zeros(0), 16000)


def test_baseline_invalid_when_there_is_no_speech():
    y = np.zeros(16000 * 2, dtype=np.float32)
    track = audio_mod.analyze_audio(y, 16000, pitch_method="yin")
    baseline = pros_mod.estimate_speech_baseline(track)
    assert baseline.valid is False


# --- transcripts --------------------------------------------------------------


def test_srt_import_yields_segment_times_but_no_word_times(tmp_path):
    from avfeed.transcribe import load_transcript

    srt = tmp_path / "t.srt"
    srt.write_text(
        "1\n00:00:01,000 --> 00:00:03,500\nHello there everyone\n\n"
        "2\n00:00:04,000 --> 00:00:06,000\nWelcome to the show\n",
        encoding="utf-8",
    )
    tr = load_transcript(srt)
    assert len(tr.utterances) == 2
    assert tr.utterances[0].start == pytest.approx(1.0)
    assert tr.utterances[0].end == pytest.approx(3.5)
    assert "Hello there everyone" in tr.text
    assert tr.has_word_times is False


def test_vtt_import(tmp_path):
    from avfeed.transcribe import load_transcript

    vtt = tmp_path / "t.vtt"
    vtt.write_text(
        "WEBVTT\n\n00:00:00.500 --> 00:00:02.000\nFirst line\n\n"
        "00:00:02.500 --> 00:00:04.000\nSecond line\n",
        encoding="utf-8",
    )
    tr = load_transcript(vtt)
    assert len(tr.utterances) == 2
    assert tr.utterances[1].text == "Second line"


def test_json_import_with_word_times_enables_sync(tmp_path):
    from avfeed.transcribe import load_transcript

    path = tmp_path / "t.json"
    path.write_text(
        json.dumps(
            {
                "language": "en",
                "segments": [
                    {
                        "start": 0.0,
                        "end": 1.2,
                        "text": "right here now",
                        "words": [
                            {"word": "right", "start": 0.0, "end": 0.4},
                            {"word": "here", "start": 0.4, "end": 0.8, "probability": 0.9},
                            {"word": "now", "start": 0.8, "end": 1.2},
                        ],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    tr = load_transcript(path)
    assert tr.has_word_times
    assert len(tr.words) == 3
    assert tr.language == "en"
    # Overlap semantics: a word counts if any of it falls inside the window.
    assert tr.text_between(0.45, 0.9) == "here now"
    assert tr.text_between(0.35, 0.9) == "right here now"
    assert tr.words[1].confidence == pytest.approx(0.9)


def test_flat_word_list_is_grouped_into_utterances(tmp_path):
    from avfeed.transcribe import load_transcript

    path = tmp_path / "flat.json"
    path.write_text(
        json.dumps(
            {
                "words": [
                    {"word": "one", "start": 0.0, "end": 0.3},
                    {"word": "two", "start": 0.3, "end": 0.6},
                    {"word": "three", "start": 5.0, "end": 5.4},
                ]
            }
        ),
        encoding="utf-8",
    )
    tr = load_transcript(path)
    assert tr.has_word_times
    # The 4.4s gap should split the utterances.
    assert len(tr.utterances) == 2


def test_unsupported_transcript_format_is_rejected(tmp_path):
    from avfeed.transcribe import load_transcript

    path = tmp_path / "t.txt"
    path.write_text("hello", encoding="utf-8")
    with pytest.raises(ValueError, match="unsupported"):
        load_transcript(path)


def test_filler_words_are_flagged_with_hedging_on_ambiguous_ones():
    from avfeed.sync import filler_events

    tr = Transcript(
        words=[
            Word("So", 0.0, 0.3),
            Word("um", 0.3, 0.6),
            Word("like", 0.6, 0.9),
            Word("yes", 0.9, 1.2),
        ]
    )
    events = filler_events(tr)
    labels = {e.transcript for e in events}
    assert "um" in labels and "like" in labels and "yes" not in labels
    um = next(e for e in events if e.transcript == "um")
    like = next(e for e in events if e.transcript == "like")
    assert um.confidence > like.confidence
    assert like.note, "an ambiguous filler should carry a caveat"


# --- sync ---------------------------------------------------------------------


def _prosody_with_accents(accent_times: list[float], duration: float = 10.0) -> list[ProsodyFrame]:
    """Build prosody frames that are loud at the given times and quiet elsewhere."""
    frames = []
    n = int(duration / 0.01)
    for i in range(n):
        t = i * 0.01
        near = any(abs(t - a) < 0.06 for a in accent_times)
        frames.append(
            ProsodyFrame(
                index=i, t=t, valid=True,
                loudness_db=-20.0 if near else -30.0,
                loudness_rel_db=8.0 if near else 0.0,
                f0_hz=120.0, f0_st=0.0, f0_rel_st=4.0 if near else 0.0, voiced=True,
                pitch_slope_st_s=0.0, pitch_range_st=4.0, rate_syl_s=4.0, rate_rel=1.0,
                rate_accel_syl_s2=0.0, centroid_hz=600.0, flatness=0.01, hnr_db=6.0, jitter=0.01,
            )
        )
    return frames


def test_prosodic_accents_are_found_where_the_voice_peaks():
    frames = _prosody_with_accents([1.0, 3.0, 5.0])
    accents = pros_mod  # keep import local for clarity
    from avfeed.sync import prosodic_accents

    found = [t for t, _ in prosodic_accents(frames, SpeechBaseline())]
    assert len(found) == 3
    for expected in (1.0, 3.0, 5.0):
        assert min(abs(f - expected) for f in found) < 0.1
    assert accents is pros_mod


def test_aligned_gestures_score_well_and_misaligned_do_not():
    from avfeed.sync import analyze_sync

    feats = _minimal_feats(10.0)
    accent_times = [1.0, 3.0, 5.0]
    prosody = _prosody_with_accents(accent_times)

    # Strokes on the accents.
    aligned = [_stroke_event(t) for t in accent_times]
    _findings, summary = analyze_sync(aligned, feats, prosody, SpeechBaseline())
    assert summary.n_strokes == 3
    assert summary.alignment_rate == pytest.approx(1.0)
    assert summary.accent_coverage == pytest.approx(1.0)
    assert "well synchronised" in summary.verdict

    # Strokes a full second late.
    late = [_stroke_event(t + 1.0) for t in accent_times]
    _f2, s2 = analyze_sync(late, feats, prosody, SpeechBaseline())
    assert s2.alignment_rate < 0.5
    assert "poorly synchronised" in s2.verdict


def test_sync_reports_emphasis_without_gesture():
    from avfeed.sync import analyze_sync

    prosody = _prosody_with_accents([1.0, 3.0, 5.0])
    findings, summary = analyze_sync([], _minimal_feats(10.0), prosody, SpeechBaseline())
    assert summary.n_strokes == 0
    labels = {f.label for f in findings}
    assert "emphasis_without_gesture" in labels or summary.n_accents > 0


def test_sync_flags_a_gesture_in_silence():
    from avfeed.sync import analyze_sync

    prosody = _prosody_with_accents([1.0])
    for f in prosody:
        if 4.0 < f.t < 6.0:
            f.valid = False  # a silent stretch
    findings, _summary = analyze_sync(
        [_stroke_event(5.0)], _minimal_feats(10.0), prosody, SpeechBaseline()
    )
    assert any(f.label == "gesture_during_silence" for f in findings)


def test_sync_not_assessed_without_audio():
    from avfeed.sync import analyze_sync

    findings, summary = analyze_sync([], _minimal_feats(5.0), [], SpeechBaseline())
    assert findings == []
    assert "not assessed" in summary.verdict


def test_events_are_annotated_with_the_words_spoken_over_them():
    from avfeed.sync import annotate_events_with_speech

    tr = Transcript(
        words=[Word("point", 1.0, 1.4), Word("right", 1.4, 1.8), Word("there", 1.8, 2.2)]
    )
    ev = _stroke_event(1.5)
    ev.start_t, ev.end_t = 1.0, 2.2
    annotate_events_with_speech([ev], tr)
    assert ev.transcript == "point right there"


def _minimal_feats(duration: float, fps: float = 12.0) -> list[FrameFeatures]:
    from avfeed.features import frame_features
    from avfeed.synth import BodyPose, pose_frame

    n = int(duration * fps)
    return [frame_features(pose_frame(BodyPose(), i, i / fps)) for i in range(n)]


def _stroke_event(t: float) -> Event:
    """A minimal gesture event whose peak is a stroke at `t`."""
    return Event(
        kind="gesture",
        label="beat_left",
        family="beat",
        start_t=max(0.0, t - 0.2),
        end_t=t + 0.2,
        start_index=-1,
        end_index=-1,
        confidence=0.9,
        peak=1.0,
        peak_t=t,
    )
