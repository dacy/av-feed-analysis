"""The pipeline, the report artefacts and the review page's data contract."""

from __future__ import annotations

import json
import re

import pytest

from avfeed import pipeline, report
from avfeed.types import Transcript, Word


@pytest.fixture(scope="module")
def result():
    """Full analysis of the synthetic demo, without the slow audio stage."""
    return pipeline.analyze_demo(with_audio=False)


def test_pipeline_produces_events_across_every_visual_family(result):
    assert len(result.performers) == 1
    kinds = {e.kind for e in result.performers[0].events}
    assert {"gesture", "face", "head", "movement"} <= kinds


def test_pipeline_states_that_the_demo_is_synthetic(result):
    joined = " ".join(result.warnings)
    assert "synthetic" in joined
    # The demo's audio and video are unrelated, so its sync numbers are
    # meaningless and the report has to say so rather than imply a finding.
    assert "meaningless" in joined


def test_metrics_are_reported_as_components(result):
    m = result.performers[0].metrics
    for key in (
        "gestures_per_min",
        "gesture_time_fraction",
        "hands_in_gesture_space_fraction",
        "adaptors_per_min",
        "open_posture_fraction",
        "closed_posture_fraction",
        "mean_facial_activity",
        "stage_span_sw",
    ):
        assert key in m, f"missing metric {key}"
    assert 0.0 <= m["gesture_time_fraction"] <= 1.0
    assert m["gesture_count"] > 0


def test_timeline_is_sorted_and_ids_are_unique(result):
    events = result.events
    times = [e.start_t for e in events]
    assert times == sorted(times)
    ids = [e.event_id for e in events]
    assert len(ids) == len(set(ids)), "event ids must be unique for the UI to key on"


def test_short_tracks_are_skipped_with_a_warning():
    from avfeed import synth
    from avfeed.types import PoseTrack

    track = synth.render_beats([synth.Beat(0.1, synth.BodyPose())], fps=30, with_face=False)
    assert len(track) < pipeline.MIN_TRACK_FRAMES
    res = pipeline.analyze_tracks([track])
    assert res.performers == []
    assert any("tracked frames" in w for w in res.warnings)


def test_empty_input_produces_an_empty_but_valid_result():
    res = pipeline.analyze_tracks([])
    payload = res.to_dict()
    assert payload["performers"] == []
    assert payload["timeline"] == []


def test_json_report_round_trips(result, tmp_path):
    path = report.write_json(result, tmp_path / "r.json")
    data = json.loads(path.read_text())
    assert data["timeline"]
    assert data["performers"][0]["metrics"]
    assert "baselines" in data, "the estimated neutral posture should be auditable"
    first = data["timeline"][0]
    for key in ("id", "kind", "label", "start_t", "end_t", "description", "intention"):
        assert key in first, key


def test_markdown_report_is_readable(result, tmp_path):
    text = report.write_markdown(result, tmp_path / "r.md").read_text()
    assert text.startswith("# Performance analysis")
    assert "## Timeline" in text
    assert "reads as:" in text
    assert "Caveats" in text


def test_html_report_is_self_contained_and_embeds_the_payload(result, tmp_path):
    html = report.write_html(result, tmp_path / "r.html", video_src="clip.mp4").read_text()
    # No external requests: the page must open from disk with no network.
    assert "<script src=" not in html
    assert "http://" not in html.replace("http://www.w3.org", "")
    assert "__DATA__" not in html and "__TITLE__" not in html

    payload = re.search(
        r'<script type="application/json" id="payload">(.*?)</script>', html, re.S
    )
    assert payload, "the page must carry its data as embedded JSON"
    data = json.loads(payload.group(1).replace("<\\/", "</"))
    assert data["video_src"] == "clip.mp4"
    assert len(data["timeline"]) == len(result.events)


def test_html_escapes_a_closing_script_tag_in_the_data(result, tmp_path):
    """A description containing "</script>" must not break out of the JSON block."""
    result.performers[0].events[0].description = 'oops </script><script>alert(1)</script>'
    html = report.write_html(result, tmp_path / "x.html").read_text()
    # Exactly the JSON block plus the page's own script; no injected third one.
    assert html.count("</script>") == 2
    payload = re.search(
        r'<script type="application/json" id="payload">(.*?)</script>', html, re.S
    ).group(1)
    data = json.loads(payload.replace("<\\/", "</"))
    assert "</script>" in data["timeline"][0]["description"]


def test_save_report_writes_all_three_artefacts(result, tmp_path):
    paths = report.save_report(result, tmp_path / "out", stem="demo")
    assert set(paths) == {"json", "html", "markdown"}
    for p in paths.values():
        assert p.is_file() and p.stat().st_size > 0


def test_relative_video_path_is_used_when_not_copying(result, tmp_path):
    video = tmp_path / "media" / "talk.mp4"
    video.parent.mkdir(parents=True)
    video.write_bytes(b"\x00" * 32)
    outdir = tmp_path / "out"
    report.save_report(result, outdir, video=video, copy_video=False)
    html = (outdir / "report.html").read_text()
    assert "talk.mp4" in html
    assert not (outdir / "talk.mp4").exists()


def test_copy_video_makes_the_report_portable(result, tmp_path):
    video = tmp_path / "media" / "talk.mp4"
    video.parent.mkdir(parents=True)
    video.write_bytes(b"\x00" * 32)
    outdir = tmp_path / "out2"
    report.save_report(result, outdir, video=video, copy_video=True)
    assert (outdir / "talk.mp4").is_file()
    assert '"video_src": "talk.mp4"' in (outdir / "report.html").read_text()


def test_unplayable_container_is_flagged(result, tmp_path):
    video = tmp_path / "talk.avi"
    video.write_bytes(b"\x00" * 32)
    before = len(result.warnings)
    report.save_report(result, tmp_path / "out3", video=video)
    assert len(result.warnings) > before
    assert any("browser" in w for w in result.warnings)


def test_events_are_annotated_with_transcript_text_when_available():
    tr = Transcript(
        words=[Word("look", 1.0, 1.3), Word("at", 1.3, 1.5), Word("this", 1.5, 1.9)]
    )
    res = pipeline.analyze_demo(with_audio=False, transcript=tr)
    tagged = [e for e in res.events if e.transcript]
    assert tagged, "events overlapping the transcript should quote the words spoken"


def test_cli_demo_writes_a_report(tmp_path):
    from avfeed.cli import main

    code = main(["demo", "--out", str(tmp_path / "demo"), "--no-audio", "--quiet"])
    assert code == 0
    assert (tmp_path / "demo" / "demo.html").is_file()
    assert (tmp_path / "demo" / "demo.json").is_file()


def test_cli_rejects_a_missing_video(tmp_path, capsys):
    from avfeed.cli import main

    assert main(["analyze", str(tmp_path / "nope.mp4")]) == 2
    assert "no such file" in capsys.readouterr().err


def test_vlm_is_unavailable_without_a_key(monkeypatch):
    from avfeed import vlm

    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    assert vlm.available() is False
    with pytest.raises(vlm.VLMUnavailable, match="ANTHROPIC_API_KEY"):
        vlm.enrich(pipeline.analyze_demo(with_audio=False), "nonexistent.mp4")


def test_vlm_event_selection_spreads_across_labels(result):
    from avfeed.vlm import _select_events

    picked = _select_events(result, limit=6)
    assert len(picked) == 6
    # Round-robin over labels, so one prolific gesture cannot take the whole budget.
    assert len({e.label for e in picked}) >= 4
