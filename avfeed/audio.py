"""Audio extraction and acoustic measurement.

`analyze_audio` produces one `ProsodyTrack` for the recording: a frame-wise set
of measurements at a 10 ms hop covering the four things the prosody detectors
care about — how loud, how high, how fast, and what the voice sounds like.

Voice quality ("texture") is the least standard of these, so the proxies used are
spelled out:

* **spectral flatness** — how noise-like the spectrum is. Breath and whisper
  raise it; a clear sung-like tone lowers it.
* **harmonic-to-noise ratio** — computed from a harmonic/percussive separation
  of the spectrogram. High means a clean periodic voice, low means breathy,
  hoarse or creaky.
* **jitter** — cycle-to-cycle instability of F0, which is what makes a voice
  sound rough or shaky.

These are proxies, not clinical measurements; they are reported with their
numbers so a listener can check them against what they hear.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np

from avfeed.types import ProsodyTrack

DEFAULT_SR = 16000
DEFAULT_HOP_S = 0.010

#: Human speaking F0 range. Wide enough for low male and high female voices
#: without letting the tracker lock onto harmonics or rumble.
F0_MIN = 60.0
F0_MAX = 400.0

#: No recording gain makes a frame this quiet audible speech; real room tone sits
#: around -60 dBFS and digitally silent audio measures far below that.
ABSOLUTE_SILENCE_DB = -70.0


class AudioUnavailable(RuntimeError):
    """Raised when audio cannot be extracted or analysed."""


def have_ffmpeg() -> bool:
    return shutil.which("ffmpeg") is not None


def has_audio_stream(path: str | Path) -> bool:
    """True when the container has at least one audio stream."""
    probe = shutil.which("ffprobe")
    if probe is None:
        return True  # unknown; let extraction decide
    out = subprocess.run(
        [probe, "-v", "error", "-select_streams", "a", "-show_entries",
         "stream=index", "-of", "csv=p=0", str(path)],
        capture_output=True, text=True, check=False,
    )
    return bool(out.stdout.strip())


def extract_audio(video: str | Path, out_wav: str | Path, sr: int = DEFAULT_SR) -> Path:
    """Decode the audio track to mono PCM WAV at `sr`."""
    if not have_ffmpeg():
        raise AudioUnavailable(
            "ffmpeg is not installed; install it to analyse speech "
            "(e.g. `apt-get install ffmpeg` or `brew install ffmpeg`)"
        )
    out_wav = Path(out_wav)
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error", "-i", str(video),
        "-vn", "-ac", "1", "-ar", str(sr), "-c:a", "pcm_s16le", str(out_wav),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0 or not out_wav.is_file():
        raise AudioUnavailable(f"ffmpeg failed to extract audio: {proc.stderr.strip()[:400]}")
    return out_wav


def load_audio(path: str | Path, sr: int = DEFAULT_SR) -> tuple[np.ndarray, int]:
    try:
        import librosa
    except ImportError as exc:  # pragma: no cover - dependency guard
        raise AudioUnavailable(
            "librosa is required for speech analysis: pip install librosa soundfile"
        ) from exc
    y, native_sr = librosa.load(str(path), sr=sr, mono=True)
    return np.asarray(y, dtype=float), int(native_sr)


def _hnr_db(magnitude: np.ndarray) -> np.ndarray:
    """Harmonic-to-noise ratio per frame, from a harmonic/percussive split."""
    import librosa

    harmonic, percussive = librosa.decompose.hpss(magnitude)
    h = np.sum(harmonic**2, axis=0)
    p = np.sum(percussive**2, axis=0)
    return 10.0 * np.log10((h + 1e-12) / (p + 1e-12))


def _jitter(f0: np.ndarray, voiced: np.ndarray, window: int = 5) -> np.ndarray:
    """Relative frame-to-frame F0 perturbation, a roughness proxy."""
    n = f0.size
    out = np.zeros(n)
    if n < 3:
        return out
    diff = np.abs(np.diff(f0, prepend=f0[0]))
    with np.errstate(invalid="ignore", divide="ignore"):
        rel = np.where(voiced & (f0 > 0), diff / f0, np.nan)
    half = max(1, window // 2)
    for i in range(n):
        lo, hi = max(0, i - half), min(n, i + half + 1)
        seg = rel[lo:hi]
        seg = seg[~np.isnan(seg)]
        out[i] = float(np.mean(seg)) if seg.size else 0.0
    return out


def _voice_activity(loudness_db: np.ndarray, voiced: np.ndarray) -> np.ndarray:
    """Frame-wise speech/silence, thresholded relative to this recording's peak.

    An absolute dB threshold cannot work across recordings with different gain, so
    the reference has to come from the recording itself. The reference is the
    *peak*, not the quiet end: a clip where somebody talks continuously has no
    silence to learn a floor from, and a floor-plus-margin rule then plants its
    threshold in the middle of the speech distribution and throws away every
    inter-syllable trough - which skews the speaker's baseline toward their loudest
    moments and hides real pauses.

    So: anything within 25 dB of the speech peak counts as speech (the customary
    silence threshold in speech analysis). A floor guard is applied only when the
    dynamic range is wide enough to prove a distinct silence exists, which keeps
    background hiss out without cutting into continuous speech.
    """
    finite = loudness_db[np.isfinite(loudness_db)]
    if finite.size == 0:
        return np.zeros_like(loudness_db, dtype=bool)
    peak = float(np.percentile(finite, 95))
    floor = float(np.percentile(finite, 10))
    if peak - floor > 25.0:
        threshold = max(peak - 25.0, floor + 6.0)
    else:
        threshold = peak - 30.0  # continuous speech: keep essentially all of it
    # Relative thresholds alone would call digital silence "continuous speech",
    # since a signal of all zeros has no dynamic range to reason about.
    threshold = max(threshold, ABSOLUTE_SILENCE_DB)
    return (loudness_db > threshold) | voiced


def analyze_audio(
    y: np.ndarray,
    sr: int = DEFAULT_SR,
    *,
    hop_s: float = DEFAULT_HOP_S,
    pitch_method: str = "pyin",
) -> ProsodyTrack:
    """Measure loudness, pitch, texture and syllable timing over the whole signal.

    `pitch_method="yin"` is several times faster than the default `pyin` and
    trades away the per-frame voicing probability, which makes the voiced/unvoiced
    decision cruder. Use it for long recordings or quick iteration.
    """
    try:
        import librosa
    except ImportError as exc:  # pragma: no cover - dependency guard
        raise AudioUnavailable(
            "librosa is required for speech analysis: pip install librosa soundfile"
        ) from exc

    if y.size == 0:
        raise AudioUnavailable("audio track is empty")

    hop = max(1, int(round(hop_s * sr)))
    n_fft = 1024 if sr <= 16000 else 2048
    frame_length = 2048 if sr <= 16000 else 4096

    stft = np.abs(librosa.stft(y, n_fft=n_fft, hop_length=hop))
    times = librosa.frames_to_time(np.arange(stft.shape[1]), sr=sr, hop_length=hop)

    rms = librosa.feature.rms(S=stft, frame_length=n_fft, hop_length=hop)[0]
    loudness_db = 20.0 * np.log10(rms + 1e-10)

    if pitch_method == "yin":
        f0 = librosa.yin(y, fmin=F0_MIN, fmax=F0_MAX, sr=sr, hop_length=hop,
                         frame_length=frame_length)
        # yin always returns a value, so gate on periodicity via loudness.
        voiced = np.isfinite(f0) & (f0 > F0_MIN * 1.01) & (f0 < F0_MAX * 0.99)
        f0 = np.where(voiced, f0, np.nan)
    else:
        f0, voiced_flag, voiced_prob = librosa.pyin(
            y, fmin=F0_MIN, fmax=F0_MAX, sr=sr, hop_length=hop, frame_length=frame_length
        )
        voiced = np.asarray(voiced_flag, dtype=bool) & (np.asarray(voiced_prob) > 0.5)
        f0 = np.where(voiced, f0, np.nan)

    centroid = librosa.feature.spectral_centroid(S=stft, sr=sr)[0]
    flatness = librosa.feature.spectral_flatness(S=stft)[0]
    hnr = _hnr_db(stft)

    # Align every array to the shortest length: the pitch and STFT framings can
    # differ by a frame or two, and a silent off-by-one would misdate events.
    n = min(len(times), len(loudness_db), len(f0), len(centroid), len(flatness), len(hnr))
    times, loudness_db, f0 = times[:n], loudness_db[:n], f0[:n]
    voiced, centroid, flatness, hnr = voiced[:n], centroid[:n], flatness[:n], hnr[:n]

    # Gate voicing on energy before anything downstream uses it. Pitch trackers
    # happily report a fundamental in near-silence - `yin` especially, since it
    # has no voicing probability to fall back on - and because voice activity
    # treats "voiced" as evidence of speech, an ungated flag would turn every
    # silence into speech and erase the pauses entirely.
    finite_loud = loudness_db[np.isfinite(loudness_db)]
    if finite_loud.size:
        noise_floor = float(np.percentile(finite_loud, 10))
        voiced = voiced & (loudness_db > noise_floor + 3.0)
        f0 = np.where(voiced, f0, np.nan)

    jitter = _jitter(np.nan_to_num(f0), voiced)
    speech = _voice_activity(loudness_db, voiced)

    # Syllable nuclei from the onset envelope: a robust speech-rate proxy that
    # needs no transcript. Peaks are separated by at least 110 ms, since speech
    # tops out around 8-9 syllables per second.
    onset_env = librosa.onset.onset_strength(S=librosa.amplitude_to_db(stft, ref=np.max), sr=sr)
    min_gap = max(1, int(round(0.11 / hop_s)))
    peaks = librosa.util.peak_pick(
        onset_env, pre_max=min_gap, post_max=min_gap, pre_avg=min_gap * 2,
        post_avg=min_gap * 2, delta=0.25, wait=min_gap,
    )
    peaks = np.asarray([p for p in peaks if p < n and speech[p]], dtype=int)
    syllable_times = times[peaks] if peaks.size else np.zeros(0)

    return ProsodyTrack(
        times=times,
        loudness_db=loudness_db,
        f0_hz=f0,
        voiced=voiced,
        centroid_hz=centroid,
        flatness=flatness,
        hnr_db=hnr,
        jitter=jitter,
        speech=speech,
        syllable_times=syllable_times,
        sr=sr,
        hop_s=hop_s,
        duration=float(len(y) / sr),
    )


def analyze_media(
    media: str | Path,
    *,
    workdir: str | Path | None = None,
    sr: int = DEFAULT_SR,
    pitch_method: str = "pyin",
) -> ProsodyTrack:
    """Extract audio from a media file (if needed) and analyse it."""
    media = Path(media)
    if media.suffix.lower() in {".wav", ".flac", ".ogg"}:
        wav = media
    else:
        if not has_audio_stream(media):
            raise AudioUnavailable(f"{media.name} has no audio stream")
        base = Path(workdir) if workdir else media.parent
        wav = extract_audio(media, base / f"{media.stem}.audio.wav", sr=sr)
    y, actual_sr = load_audio(wav, sr=sr)
    return analyze_audio(y, actual_sr, pitch_method=pitch_method)
