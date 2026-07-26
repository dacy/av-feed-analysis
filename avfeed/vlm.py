"""Optional: enrich detected events with a Claude vision description.

The detectors produce measurements — "right wrist 0.42 shoulder-widths above the
shoulder line, 82% arm extension". That is auditable and cheap, but it cannot say
what the gesture *depicts*. A vision model looking at the keyframe can.

The division of labour is deliberate: the geometric pipeline decides *when*
something happened and *how big* it was, and the model is asked only to describe
*what* it looks like at that moment. Timings and measurements are never taken from
the model, so a hallucinated description cannot corrupt the timeline.

This stage is off by default. It requires an API key and sends selected frames to
Anthropic's API, which is a meaningful decision on someone's performance footage,
so it only ever runs when explicitly asked for.
"""

from __future__ import annotations

import base64
import os
from pathlib import Path

from avfeed.types import AnalysisResult, Event

MODEL = "claude-sonnet-4-5"
MAX_FRAMES = 24

PROMPT = """You are helping analyse a recorded performance (a speech or comedy set).

This still is the peak moment of an automatically detected event. The geometric
analysis already measured it as:

  label: {label} ({kind}, family: {family})
  timestamp: {start:.2f}s - {end:.2f}s
  measured: {measurements}

Describe in 1-2 sentences what the performer is visibly doing at this instant, and
what it appears to communicate. Be concrete about the body: which hand, where it
is, what shape it makes, where they are looking.

Rules:
- Describe only what is visible in this frame. Do not restate the measurements.
- If the frame contradicts the label, say so plainly - that is useful signal.
- If the frame is too blurry, dark or cropped to tell, say exactly that.
- No preamble, no bullet points."""


class VLMUnavailable(RuntimeError):
    pass


def available() -> bool:
    if not os.environ.get("ANTHROPIC_API_KEY"):
        return False
    try:
        import anthropic  # noqa: F401
    except ImportError:
        return False
    return True


def _select_events(result: AnalysisResult, limit: int) -> list[Event]:
    """Pick the events most worth a look: highest confidence, spread across labels.

    Round-robin over labels rather than a flat top-N, so a talk with fifty beat
    gestures does not spend the whole budget on beats.
    """
    visual = [e for e in result.events if e.kind in ("gesture", "face", "head", "movement")]
    by_label: dict[str, list[Event]] = {}
    for e in sorted(visual, key=lambda e: -e.confidence):
        by_label.setdefault(e.label, []).append(e)
    picked: list[Event] = []
    while len(picked) < limit and any(by_label.values()):
        for label in list(by_label):
            if not by_label[label]:
                del by_label[label]
                continue
            picked.append(by_label[label].pop(0))
            if len(picked) >= limit:
                break
    return picked


def enrich(
    result: AnalysisResult,
    video: str | Path,
    *,
    limit: int = MAX_FRAMES,
    model: str = MODEL,
    keyframe_dir: str | Path | None = None,
) -> int:
    """Add `vlm_description` to a selection of events. Returns how many were done."""
    if not available():
        raise VLMUnavailable(
            "Claude enrichment needs the anthropic package and ANTHROPIC_API_KEY:\n"
            "  pip install anthropic && export ANTHROPIC_API_KEY=..."
        )
    import anthropic

    from avfeed.extract import export_keyframe

    client = anthropic.Anthropic()
    outdir = Path(keyframe_dir) if keyframe_dir else Path(video).parent / "keyframes"
    frames_by_person = {p.person_id: p for p in result.performers}
    done = 0

    for event in _select_events(result, limit):
        perf = frames_by_person.get(event.person_id)
        if perf is None:
            continue
        source_frame = _source_frame_for(result, event)
        if source_frame is None:
            continue
        img = export_keyframe(video, source_frame, outdir / f"{event.event_id}.jpg")
        if img is None:
            continue
        measurements = ", ".join(f"{k}={v}" for k, v in list(event.range_of_movement.items())[:6])
        prompt = PROMPT.format(
            label=event.label,
            kind=event.kind,
            family=event.family,
            start=event.start_t,
            end=event.end_t,
            measurements=measurements or "(none recorded)",
        )
        data = base64.standard_b64encode(img.read_bytes()).decode()
        try:
            msg = client.messages.create(
                model=model,
                max_tokens=300,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image",
                                "source": {
                                    "type": "base64",
                                    "media_type": "image/jpeg",
                                    "data": data,
                                },
                            },
                            {"type": "text", "text": prompt},
                        ],
                    }
                ],
            )
            event.vlm_description = "".join(
                block.text for block in msg.content if block.type == "text"
            ).strip()
            done += 1
        except Exception as exc:  # noqa: BLE001 - a failed frame must not sink the run
            result.warnings.append(f"Claude enrichment failed for {event.label}: {exc}")
            break
    return done


def _source_frame_for(result: AnalysisResult, event: Event) -> int | None:
    """Map an event's peak time back to a frame index in the source video."""
    fps = (result.video or {}).get("fps") or 0
    if not fps:
        return None
    return int(round(event.peak_t * fps))
