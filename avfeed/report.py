"""Write the analysis out: JSON, a Markdown summary, and the review web UI.

The HTML report is the primary artefact. Every observation is clickable and seeks
the video to that moment, because a claim like "self-touch adaptor at 4:12" is
only worth anything if it takes one click to check whether it is true.
"""

from __future__ import annotations

import json
import shutil
from dataclasses import asdict
from pathlib import Path

from avfeed.phrasing import timestamp
from avfeed.types import AnalysisResult

TEMPLATE = Path(__file__).parent / "webui" / "review.html"

#: Video containers browsers can play back natively.
BROWSER_PLAYABLE = {".mp4", ".m4v", ".webm", ".ogv", ".mov"}


def write_json(result: AnalysisResult, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = result.to_dict()
    payload["baselines"] = {
        str(p.person_id): asdict(p.baseline) for p in result.performers
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def write_html(
    result: AnalysisResult,
    path: str | Path,
    *,
    video_src: str | None = None,
    title: str | None = None,
) -> Path:
    """Render the self-contained review page."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    template = TEMPLATE.read_text(encoding="utf-8")

    payload = result.to_dict()
    payload["video_src"] = video_src
    data = json.dumps(payload)
    # The payload lives in a <script type="application/json"> block, so the only
    # sequence that could break out of it is a literal "</script>".
    data = data.replace("</", "<\\/")

    name = title or (Path(result.source).name if result.source else "Performance analysis")
    html = template.replace("__DATA__", data).replace("__TITLE__", _escape(name))
    path.write_text(html, encoding="utf-8")
    return path


def _escape(s: str) -> str:
    return (
        s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")
    )


def write_markdown(result: AnalysisResult, path: str | Path, *, max_events: int = 80) -> Path:
    """A readable summary, for skimming or pasting into notes."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    src = Path(result.source).name if result.source else "(unknown source)"
    lines.append(f"# Performance analysis: {src}")
    v = result.video
    if v:
        lines.append(
            f"\n{v.get('width')}x{v.get('height')} · {v.get('duration_s', 0):.1f}s · "
            f"{v.get('fps', 0):.1f} fps source"
        )

    if result.warnings:
        lines.append("\n## Caveats\n")
        lines.extend(f"- {w}" for w in result.warnings)

    for p in result.performers:
        lines.append(f"\n## Performer {p.person_id}\n")
        lines.append(f"- Tracked {p.frames_tracked} frames over {p.duration:.1f}s")
        for key in (
            "gestures_per_min",
            "gesture_time_fraction",
            "hands_in_gesture_space_fraction",
            "adaptors_per_min",
            "open_posture_fraction",
            "closed_posture_fraction",
            "mean_facial_activity",
            "nods_per_min",
            "stage_span_sw",
            "planted_time_fraction",
        ):
            if key in p.metrics:
                lines.append(f"- {key.replace('_', ' ')}: {p.metrics[key]}")

    if result.speech_metrics:
        lines.append("\n## Speech\n")
        for k, val in result.speech_metrics.items():
            if not isinstance(val, dict):
                lines.append(f"- {k.replace('_', ' ')}: {val}")

    if result.sync_summary:
        lines.append("\n## Gesture / speech synchrony\n")
        lines.append(result.sync_summary.verdict or "not assessed")

    events = result.events
    lines.append(f"\n## Timeline ({len(events)} observations)\n")
    for e in events[:max_events]:
        lines.append(
            f"- **{timestamp(e.start_t)}–{timestamp(e.end_t)}** "
            f"`{e.kind}/{e.label}` (conf {e.confidence:.2f}) — {e.description}"
        )
        if e.intention:
            lines.append(f"  - reads as: {e.intention}")
        if e.transcript:
            lines.append(f'  - said: "{e.transcript}"')
    if len(events) > max_events:
        lines.append(f"\n_{len(events) - max_events} further observations in the JSON report._")

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def save_report(
    result: AnalysisResult,
    outdir: str | Path,
    *,
    video: str | Path | None = None,
    copy_video: bool = False,
    stem: str = "report",
) -> dict[str, Path]:
    """Write all three artefacts into `outdir` and return their paths."""
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    video_src: str | None = None
    if video is not None:
        video = Path(video)
        if video.suffix.lower() not in BROWSER_PLAYABLE:
            result.warnings.append(
                f"{video.suffix} may not play in a browser; if the player stays blank, "
                "transcode to mp4 (H.264/AAC) and re-open the report"
            )
        if copy_video:
            dest = outdir / video.name
            if not dest.exists() or dest.stat().st_size != video.stat().st_size:
                shutil.copy2(video, dest)
            video_src = dest.name
        else:
            # Relative link keeps the report small; it breaks if either file moves,
            # which is why --copy-video exists.
            try:
                video_src = str(Path(video.resolve()).relative_to(outdir.resolve()))
            except ValueError:
                import os

                video_src = os.path.relpath(video.resolve(), outdir.resolve())

    return {
        "json": write_json(result, outdir / f"{stem}.json"),
        "html": write_html(result, outdir / f"{stem}.html", video_src=video_src),
        "markdown": write_markdown(result, outdir / f"{stem}.md"),
    }
