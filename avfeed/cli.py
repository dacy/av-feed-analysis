"""Command line interface.

    avfeed analyze talk.mp4 --out out/talk
    avfeed analyze talk.mp4 --transcript talk.json --out out/talk
    avfeed demo --out out/demo          # synthetic, needs no video or models
    avfeed models --download
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

from avfeed import __version__


def _add_analysis_flags(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--out", default="out", help="output directory (default: out)")
    ap.add_argument(
        "--fps",
        type=float,
        default=12.0,
        help="frames per second to sample for landmarks (default: 12). Gestures last "
        "hundreds of ms, so sampling below the source rate costs little accuracy "
        "and saves most of the inference time.",
    )
    ap.add_argument("--people", type=int, default=1, help="maximum performers to track")
    ap.add_argument(
        "--pose-model", choices=("lite", "full"), default="lite", help="pose model size"
    )
    ap.add_argument("--no-hands", action="store_true", help="skip hand landmarks (finger detail)")
    ap.add_argument("--no-face", action="store_true", help="skip facial expression and head pose")
    ap.add_argument("--no-audio", action="store_true", help="skip all speech analysis")
    ap.add_argument(
        "--pitch-method",
        choices=("pyin", "yin"),
        default="pyin",
        help="pitch tracker; yin is several times faster but has a cruder voiced/unvoiced decision",
    )
    ap.add_argument(
        "--transcript",
        help="existing transcript to use (.json with word times, or .srt/.vtt)",
    )
    ap.add_argument(
        "--transcribe",
        action="store_true",
        help="run speech-to-text (needs faster-whisper or openai-whisper installed; "
        "downloads model weights on first use)",
    )
    ap.add_argument("--transcribe-model", default="base", help="ASR model size (default: base)")
    ap.add_argument("--transcribe-backend", choices=("faster-whisper", "whisper"))
    ap.add_argument("--max-seconds", type=float, help="only analyse the first N seconds")
    ap.add_argument(
        "--copy-video",
        action="store_true",
        help="copy the video next to the report so the page is portable",
    )
    ap.add_argument(
        "--claude-frames",
        type=int,
        default=0,
        help="describe up to N keyframes with Claude vision (needs ANTHROPIC_API_KEY; "
        "sends those frames to the Anthropic API)",
    )
    ap.add_argument("--quiet", action="store_true", help="suppress progress output")


def _summarise(result, paths: dict[str, Path]) -> None:
    events = result.events
    print()
    print(f"  {len(events)} observations across {len(result.performers)} performer(s)")
    counts = Counter(e.kind for e in events)
    for kind in ("gesture", "face", "head", "movement", "prosody", "sync"):
        if counts.get(kind):
            print(f"    {kind:9s} {counts[kind]:4d}")
    if result.sync_summary and result.sync_summary.verdict:
        print(f"\n  sync: {result.sync_summary.verdict}")
    if result.warnings:
        print("\n  caveats:")
        for w in result.warnings:
            print(f"    - {w}")
    print("\n  written:")
    for kind, path in paths.items():
        print(f"    {kind:9s} {path}")
    print(f"\n  Open {paths['html']} in a browser to review with click-to-seek playback.")


def cmd_analyze(args: argparse.Namespace) -> int:
    from avfeed import pipeline, report

    video = Path(args.video)
    if not video.is_file():
        print(f"error: no such file: {video}", file=sys.stderr)
        return 2

    result = pipeline.analyze_video(
        video,
        sample_fps=args.fps,
        max_people=args.people,
        pose_model=args.pose_model,
        with_hands=not args.no_hands,
        with_face=not args.no_face,
        with_audio=not args.no_audio,
        transcript_path=args.transcript,
        do_transcribe=args.transcribe,
        transcribe_backend=args.transcribe_backend,
        transcribe_model=args.transcribe_model,
        pitch_method=args.pitch_method,
        max_seconds=args.max_seconds,
        workdir=args.out,
        progress=not args.quiet,
    )

    if args.claude_frames:
        from avfeed import vlm

        try:
            n = vlm.enrich(
                result, video, limit=args.claude_frames, keyframe_dir=Path(args.out) / "keyframes"
            )
            if not args.quiet:
                print(f"==> Claude described {n} keyframes")
        except vlm.VLMUnavailable as exc:
            result.warnings.append(f"Claude enrichment skipped: {exc}")

    paths = report.save_report(
        result, args.out, video=video, copy_video=args.copy_video, stem=video.stem
    )
    _summarise(result, paths)
    return 0


def cmd_demo(args: argparse.Namespace) -> int:
    """Analyse the built-in synthetic performance: no video, no model downloads."""
    from avfeed import pipeline, report

    if not args.quiet:
        print("==> analysing the synthetic demo performance")
    result = pipeline.analyze_demo(with_audio=not args.no_audio)
    paths = report.save_report(result, args.out, stem="demo")
    _summarise(result, paths)
    return 0


def cmd_models(args: argparse.Namespace) -> int:
    from avfeed import models

    argv = []
    if args.download:
        argv.append("--download")
    if args.all:
        argv.append("--all")
    if args.force:
        argv.append("--force")
    return models.main(argv)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="avfeed",
        description="Detect and describe gesture, facial expression, head movement, "
        "body movement and speech delivery in a performance video.",
    )
    ap.add_argument("--version", action="version", version=f"avfeed {__version__}")
    sub = ap.add_subparsers(dest="command", required=True)

    analyze = sub.add_parser("analyze", help="analyse a video file")
    analyze.add_argument("video", help="path to the video")
    _add_analysis_flags(analyze)
    analyze.set_defaults(func=cmd_analyze)

    demo = sub.add_parser(
        "demo", help="analyse a built-in synthetic performance (no video needed)"
    )
    demo.add_argument("--out", default="out/demo", help="output directory")
    demo.add_argument("--no-audio", action="store_true")
    demo.add_argument("--quiet", action="store_true")
    demo.set_defaults(func=cmd_demo)

    mdl = sub.add_parser("models", help="download or inspect the MediaPipe model bundles")
    mdl.add_argument("--download", action="store_true")
    mdl.add_argument("--all", action="store_true")
    mdl.add_argument("--force", action="store_true")
    mdl.set_defaults(func=cmd_models)

    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
