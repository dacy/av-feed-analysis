"""Transcription with word-level timestamps.

Three sources, tried in this order unless one is named explicitly:

1. **faster-whisper** — the usual choice. CTranslate2 backend, runs on CPU, and
   returns word timestamps directly.
2. **openai-whisper** — the reference implementation. Heavier (pulls in torch)
   and needs `word_timestamps=True`.
3. **An existing transcript file** — JSON, SRT or WebVTT via `--transcript`.

The import path is not a fallback of last resort; it is the point of the design.
Both ASR backends download model weights on first use, which a sandboxed or
air-gapped environment may not permit, and many users already have a transcript
from another tool. Sync analysis needs word times, not an ASR engine, so
supporting import means the alignment stage runs anywhere.

Segment-level timings (as in most SRT files) are enough for coarse alignment but
not for measuring gesture-to-word lag; `Transcript.has_word_times` records which
kind was obtained and the sync stage degrades accordingly.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from avfeed.types import Transcript, Utterance, Word

#: Backends in preference order.
BACKENDS = ("faster-whisper", "whisper")


class TranscriptionUnavailable(RuntimeError):
    """Raised when no transcription backend can be used."""


def available_backends() -> list[str]:
    out = []
    try:
        import faster_whisper  # noqa: F401

        out.append("faster-whisper")
    except ImportError:
        pass
    try:
        import whisper  # noqa: F401

        out.append("whisper")
    except ImportError:
        pass
    return out


def _clean(text: str) -> str:
    return text.strip()


def transcribe_faster_whisper(
    audio_path: str | Path, *, model_size: str = "base", language: str | None = None
) -> Transcript:
    from faster_whisper import WhisperModel

    model = WhisperModel(model_size, device="cpu", compute_type="int8")
    segments, info = model.transcribe(
        str(audio_path), language=language, word_timestamps=True, vad_filter=False
    )
    utterances: list[Utterance] = []
    words: list[Word] = []
    for seg in segments:
        seg_words = [
            Word(
                text=_clean(w.word),
                start=float(w.start),
                end=float(w.end),
                confidence=float(getattr(w, "probability", 1.0) or 1.0),
            )
            for w in (seg.words or [])
            if w.start is not None and w.end is not None
        ]
        words.extend(seg_words)
        utterances.append(
            Utterance(
                text=_clean(seg.text), start=float(seg.start), end=float(seg.end), words=seg_words
            )
        )
    return Transcript(
        utterances=utterances,
        language=getattr(info, "language", "") or "",
        source=f"faster-whisper:{model_size}",
        words=words,
    )


def transcribe_whisper(
    audio_path: str | Path, *, model_size: str = "base", language: str | None = None
) -> Transcript:
    import whisper

    model = whisper.load_model(model_size)
    result = model.transcribe(str(audio_path), language=language, word_timestamps=True)
    utterances: list[Utterance] = []
    words: list[Word] = []
    for seg in result.get("segments", []):
        seg_words = [
            Word(
                text=_clean(w["word"]),
                start=float(w["start"]),
                end=float(w["end"]),
                confidence=float(w.get("probability", 1.0)),
            )
            for w in seg.get("words", [])
            if w.get("start") is not None
        ]
        words.extend(seg_words)
        utterances.append(
            Utterance(
                text=_clean(seg["text"]),
                start=float(seg["start"]),
                end=float(seg["end"]),
                words=seg_words,
            )
        )
    return Transcript(
        utterances=utterances,
        language=result.get("language", "") or "",
        source=f"whisper:{model_size}",
        words=words,
    )


def transcribe(
    audio_path: str | Path,
    *,
    backend: str | None = None,
    model_size: str = "base",
    language: str | None = None,
) -> Transcript:
    """Transcribe with the first available backend, or the one named."""
    have = available_backends()
    if backend:
        if backend not in have:
            raise TranscriptionUnavailable(
                f"backend {backend!r} is not installed (available: {have or 'none'})"
            )
        order = [backend]
    else:
        order = [b for b in BACKENDS if b in have]
    if not order:
        raise TranscriptionUnavailable(
            "no transcription backend installed. Either:\n"
            "  pip install faster-whisper       # downloads model weights on first run\n"
            "  pip install openai-whisper\n"
            "or supply an existing transcript with --transcript FILE (json/srt/vtt)."
        )
    last: Exception | None = None
    for name in order:
        try:
            if name == "faster-whisper":
                return transcribe_faster_whisper(
                    audio_path, model_size=model_size, language=language
                )
            return transcribe_whisper(audio_path, model_size=model_size, language=language)
        except Exception as exc:  # noqa: BLE001 - report and try the next backend
            last = exc
    raise TranscriptionUnavailable(f"all transcription backends failed: {last}")


# --- import existing transcripts ----------------------------------------------

_TS_SRT = re.compile(
    r"(?P<h>\d+):(?P<m>\d{2}):(?P<s>\d{2})[,.](?P<ms>\d{1,3})\s*-->\s*"
    r"(?P<h2>\d+):(?P<m2>\d{2}):(?P<s2>\d{2})[,.](?P<ms2>\d{1,3})"
)


def _hms(h: str, m: str, s: str, ms: str) -> float:
    return int(h) * 3600 + int(m) * 60 + int(s) + int(ms.ljust(3, "0")) / 1000.0


def load_srt(path: str | Path) -> Transcript:
    """Parse SRT or WebVTT. These carry segment times, not word times."""
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    utterances: list[Utterance] = []
    blocks = re.split(r"\n\s*\n", text)
    for block in blocks:
        m = _TS_SRT.search(block)
        if not m:
            continue
        start = _hms(m["h"], m["m"], m["s"], m["ms"])
        end = _hms(m["h2"], m["m2"], m["s2"], m["ms2"])
        lines = [
            ln.strip()
            for ln in block.splitlines()
            if ln.strip() and not _TS_SRT.search(ln) and not ln.strip().isdigit()
            and not ln.strip().upper().startswith("WEBVTT")
        ]
        body = " ".join(lines).strip()
        if body:
            utterances.append(Utterance(text=body, start=start, end=end))
    return Transcript(utterances=utterances, source=f"file:{Path(path).name}", words=[])


def load_json(path: str | Path) -> Transcript:
    """Parse a JSON transcript.

    Accepts the shapes produced by whisper and by this tool: a top-level list of
    words/segments, or a dict with a "segments"/"utterances"/"words" key. Word
    times are used when present, which is what makes fine-grained sync possible.
    """
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(raw, list):
        raw = {"segments": raw}
    language = raw.get("language", "") or ""

    def parse_words(items) -> list[Word]:
        out: list[Word] = []
        for w in items or []:
            text = w.get("word", w.get("text", ""))
            start, end = w.get("start"), w.get("end")
            if start is None or end is None or not str(text).strip():
                continue
            out.append(
                Word(
                    text=_clean(str(text)),
                    start=float(start),
                    end=float(end),
                    confidence=float(w.get("probability", w.get("confidence", 1.0))),
                )
            )
        return out

    utterances: list[Utterance] = []
    words: list[Word] = []
    segments = raw.get("segments") or raw.get("utterances") or []
    for seg in segments:
        seg_words = parse_words(seg.get("words"))
        words.extend(seg_words)
        start = seg.get("start")
        end = seg.get("end")
        if start is None and seg_words:
            start = seg_words[0].start
        if end is None and seg_words:
            end = seg_words[-1].end
        text = _clean(str(seg.get("text", " ".join(w.text for w in seg_words))))
        if start is None or end is None:
            continue
        utterances.append(
            Utterance(text=text, start=float(start), end=float(end), words=seg_words)
        )

    # A flat word list with no segments: group into utterances on long gaps so the
    # transcript is still readable.
    if not utterances and raw.get("words"):
        words = parse_words(raw["words"])
        utterances = _group_words(words)

    return Transcript(
        utterances=utterances, language=language, source=f"file:{Path(path).name}", words=words
    )


def _group_words(words: list[Word], gap: float = 0.7) -> list[Utterance]:
    out: list[Utterance] = []
    current: list[Word] = []
    for w in words:
        if current and w.start - current[-1].end > gap:
            out.append(
                Utterance(
                    text=" ".join(x.text for x in current),
                    start=current[0].start,
                    end=current[-1].end,
                    words=list(current),
                )
            )
            current = []
        current.append(w)
    if current:
        out.append(
            Utterance(
                text=" ".join(x.text for x in current),
                start=current[0].start,
                end=current[-1].end,
                words=list(current),
            )
        )
    return out


def load_transcript(path: str | Path) -> Transcript:
    """Load a transcript file, choosing the parser by extension."""
    suffix = Path(path).suffix.lower()
    if suffix in {".json"}:
        return load_json(path)
    if suffix in {".srt", ".vtt", ".webvtt"}:
        return load_srt(path)
    raise ValueError(f"unsupported transcript format {suffix!r}; use .json, .srt or .vtt")
