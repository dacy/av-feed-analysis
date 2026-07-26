# av-feed-analysis

A proof of concept that watches a recorded performance — a speech, a talk, a
stand-up set — and produces a **timestamped, measured, reviewable** account of
what the performer's body and voice actually did.

It is deliberately *not* a judge. It is the observation layer a judging model
needs underneath it: every finding carries a timestamp, a measured range of
movement, the evidence behind it, and a one-click way to check it against the
video.

```
avfeed analyze talk.mp4 --out out/talk        # then open out/talk/talk.html
avfeed demo --out out/demo                    # synthetic demo, no video needed
```

## What it detects

| Goal | Covered by | Output |
|---|---|---|
| 1. Gestures, facial expressions, head movement, described in detail with range of movement and intention | `gestures.py`, `face.py` | 20 body-gesture labels, 12 facial labels, 9 head-movement labels |
| 2. Changes in speech — tempo, pause, volume, pitch, voice texture | `audio.py`, `prosody.py` | 16 prosody labels, each timestamped and measured |
| 3. Transcription plus gesture/voice/text synchrony | `transcribe.py`, `sync.py` | word-level transcript, stroke-to-accent lag, alignment rate |
| 4. Web UI where clicking a finding jumps the video there | `webui/review.html` | self-contained HTML review page |
| 5. Whole-body movement — position change, weight shift | `movement.py` | travel distance, weight transfer, sway, stillness |

Every finding is the same `Event` shape regardless of which stage produced it, so
the timeline is one sorted list:

```json
{
  "kind": "gesture", "label": "pointing_left", "family": "deictic",
  "start_t": 4.0, "end_t": 5.7, "peak_t": 4.6, "confidence": 0.87,
  "description": "Left arm extended to point outward and up; 77% extension, elbow
                  opening through 40deg; moderate range of movement (0.18 vertical /
                  0.35 lateral shoulder-widths, sharp peak 5.1 sw/s); hand shape:
                  index finger extended; 1.7s.",
  "intention": "directing the audience's attention to a specific referent - a
                person, a slide, or an imagined position in the space",
  "range_of_movement": { "l_vertical_travel_sw": 0.18, "l_peak_speed_sw_s": 5.15 },
  "evidence": { "l_wrist_height_sw": 0.2, "l_arm_extension": 0.78 },
  "transcript": "right over here"
}
```

## Install

```bash
git clone <this repo> && cd av-feed-analysis
./scripts/setup.sh          # system libs (if root) + python deps + model bundles
```

`setup.sh` does three things you would otherwise hit as errors:

1. installs `libgles2` / `libegl1` — MediaPipe links against GLES even for
   CPU-only inference, and fails with `libGLESv2.so.2: cannot open shared object
   file` on slim images;
2. installs the Python dependencies and this package;
3. downloads the MediaPipe model bundles into `models/` (~14 MB, not committed).

`ffmpeg` is required for audio (`apt-get install ffmpeg` / `brew install ffmpeg`).

## Usage

```bash
# Full analysis
avfeed analyze talk.mp4 --out out/talk

# Faster: sample fewer frames, use the quicker pitch tracker
avfeed analyze talk.mp4 --out out/talk --fps 8 --pitch-method yin

# With a transcript you already have (enables word-level sync analysis)
avfeed analyze talk.mp4 --transcript talk.json --out out/talk

# Transcribe here (needs faster-whisper or openai-whisper installed)
avfeed analyze talk.mp4 --transcribe --transcribe-model base --out out/talk

# Two people on stage
avfeed analyze duo.mp4 --people 2 --out out/duo

# Make the report portable (copies the video next to the HTML)
avfeed analyze talk.mp4 --out out/talk --copy-video

# Add Claude vision descriptions of the strongest keyframes (opt-in; uploads frames)
export ANTHROPIC_API_KEY=...
avfeed analyze talk.mp4 --out out/talk --claude-frames 20
```

Three files land in `--out`: `report.html` (the review UI), `report.json` (the
full machine-readable analysis) and `report.md` (a skimmable summary).

### The review page

Open the HTML in a browser. Clicking any observation — in the list or on the
timeline — seeks the video to just before it and plays exactly that span, then
stops. That is the whole point: an assertion like "self-touch adaptor at 4:12,
reads as hesitation" is worthless if checking it takes more than one click.

Also there: lane-per-kind timeline with a live playhead, filter chips and text
search, `loop event` for repeat viewing, playback speed, `j`/`k` to walk the
findings, a clickable transcript, and the measured evidence behind the selected
finding.

## How it works

```
video ─┬─ pose landmarks ──┐
       ├─ hand landmarks ──┼─→ features ──→ baseline ──→ detectors ──→ events
       └─ face blendshapes ┘   (scale-       (this          (0..1        (hysteresis
                                invariant)    performer's    per frame)   + duration)
                                              neutral)
audio ─── loudness / F0 / texture / syllables ─→ prosody events
      └── transcription (word times) ──┐
                                       └─→ sync: strokes vs accents vs words
```

Four decisions carry most of the weight:

**Everything is measured in shoulder widths, in the performer's own frame.** A
gesture reads the same filmed waist-up or from the back of the room, and
"outward" means away from their own midline whichever way they face. Without
this, every threshold would be framing-specific. (`test_features.py` asserts the
property directly.)

**Findings are deviations from that performer's own neutral, not absolutes.** A
speaker who habitually holds their hands at chest height is not permanently
gesturing; someone with naturally high brows is not permanently brow-flashing;
"louder" means louder *than they normally speak*, since absolute dBFS is a
property of the recording gain. Each baseline is estimated from the whole
recording, using the quiet end of the distribution rather than the mean, so a
speaker who gestures constantly doesn't have their "rest" pose defined by their
gestures.

**Detectors score continuously, and one segmenter turns scores into events.**
Smoothing, hysteresis (enter high, leave low), gap bridging and a minimum
duration are applied identically to gestures, expressions, prosody and movement.
A borderline gesture degrades into low confidence instead of vanishing, and a
dropped landmark or an unvoiced consonant doesn't chop one observation into
fragments.

**Evidence over verdicts.** Every event reports the numbers it was decided on.
Where two things are genuinely hard to distinguish, the ambiguity is stated
rather than hidden — a weight shift with the feet out of frame says so, and
apparent travel says a camera pan would look identical.

### Anti-confusions the detectors handle explicitly

These are the cases where a plausible-looking rule gets it wrong; each has a
regression test:

- a **pointing hand** has a low *mean* finger extension, so a naive fist rule
  calls it a fist;
- **hands on hips** and **arms hanging** both put the wrist at the hip — only
  elbow winging separates them;
- **hands clasped in front** and **hands behind the back** are both low and
  close together — only depth separates them;
- **one raised arm** also puts the hands far apart, but is not an expansive
  gesture;
- a **mouth-only smile** is not a felt (Duchenne) smile;
- a **fast yaw oscillation** is a head shake, not an audience scan;
- **stepping across the stage** also slides the hips sideways, but is not a
  weight shift;
- **breathiness** and **strain** both raise the noise floor; vocal effort is what
  tells them apart.

## Verification

118 tests, all on synthetic input — no video assets, model downloads or network:

```bash
python3 -m pytest -q      # ~16s
```

The synthetic performer (`avfeed/synth.py`) is a scripted sequence of named poses
built from real anthropometric ratios, with arms placed by two-link IK so joint
angles are physically consistent. Each scripted beat is ground truth: the tests
assert both that the intended label fires *and* that it doesn't fire elsewhere.
The synthetic voice similarly scripts loudness, pitch, rate and texture.

Beyond the suite, the real-inference path was exercised end to end on generated
clips containing an actual person: pose/hand/face extraction, tracking, audio,
report and web UI. The review page was driven in a real browser to confirm that
clicking a finding seeks and plays the right span, that playback auto-stops at
the event end, that loop and keyboard navigation work, and that no JS errors
occur.

Two bugs that testing on real footage surfaced, both fixed:

- the pose model returns a full 33-point skeleton even when most of the body is
  out of frame, reporting *inferred* landmarks with convincing visibility. On a
  head-and-shoulders shot that produced confident nonsense — a wrist "11.74
  shoulder-widths above the shoulder line". Anatomical plausibility gates now
  mark such landmarks unmeasured.
- face-to-performer matching was gated on proximity to the pose model's nose
  landmark, which discarded every face whenever the *pose* was unreliable. With a
  single performer there is nothing to disambiguate, so the gate is skipped.

## Limitations

Read these before trusting a number.

- **Thresholds need calibration on real footage.** They are derived from anatomy
  and validated against synthetic fixtures plus a handful of real clips. They are
  not tuned on a labelled corpus of real performances, which is the obvious next
  step and the main thing standing between this and production use.
- **`texture_creaky` is the weakest detector.** Creak needs jitter measurements
  that the synthetic voice reproduces poorly, so it is defined correctly but
  effectively uncalibrated. Verify it against real audio before relying on it.
- **A turned performer inflates measurements.** Shoulder width foreshortens as
  someone turns from the camera, and everything is normalized by it. The torso is
  used as the ruler when the disagreement is extreme, but moderate turns still
  inflate distances by 10-30%. Deliberately *not* clamped away, since that would
  hide the error rather than report it.
- **Camera motion is indistinguishable from performer motion** from landmarks
  alone. Travel findings say so in their description.
- **Faces need to be reasonably large in frame.** MediaPipe found no face at all
  when the head was ~19 px wide in a 1280 px frame; the report warns when face
  detection is sparse rather than silently reporting nothing.
- **No speaker diarisation.** There is one audio track, so speech and sync
  findings are attributed to the most-tracked performer. With several people
  speaking, that attribution is a guess and the report warns you.
- **Head pose signs assume un-mirrored video.** Selfie-view (mirrored) footage
  inverts yaw and roll.
- **`intention` is an inference from form, not a mind-read.** It says what a
  gesture of that shape usually does communicatively. Treat it as a hypothesis to
  check against the clip — which is what the click-to-seek UI is for.
- **Transcription downloads model weights** on first use, from Hugging Face for
  faster-whisper. Where that host is unreachable, use `--transcript` with a
  transcript from elsewhere; `.json` with word times enables the full sync
  analysis, `.srt`/`.vtt` gives segment-level alignment only.
- **Prosody is single-speaker and assumes the performer is the dominant voice.**
  Audience laughter and applause are not separated out, and will pull on the
  loudness baseline.

## Toward the judging app

What exists here is the measurement layer. A judge on top of it would need:

1. **Calibration** against human-rated performances, to convert measured
   components into rubric scores.
2. **Rubric definition** — the metrics are reported as components on purpose. A
   single "expressiveness" score would bake in an unvalidated weighting and throw
   away exactly the detail that makes a note actionable: "your hands are in
   gesture space 12% of the time" is coachable, "expressiveness 0.34" is not.
3. **Content understanding.** The transcript is captured but not analysed for
   argument, structure or joke construction. Timing judgements for comedy in
   particular need to know where the punchline *is*.
4. **Audience response** — laughter and applause detection, which the audio stage
   is positioned to add.

The pieces a judging model would consume are already in `report.json`: the event
timeline with measurements, per-performer metric components, speech metrics, and
the sync summary.

## Layout

```
avfeed/
  types.py       data passed between stages: Event, features, baselines
  geometry.py    vector and signal helpers (ramp/band scoring primitives)
  landmarks.py   MediaPipe index tables
  models.py      model bundle download and cache
  extract.py     video -> pose/hand/face tracks, multi-person tracking
  features.py    scale-invariant body features, hand shape, baselines
  face.py        blendshape expressions, head pose, nod/shake/scan
  gestures.py    body gesture taxonomy
  movement.py    travel, weight shift, sway, stillness
  audio.py       ffmpeg extraction, loudness/F0/texture/syllables
  prosody.py     pauses, tempo, volume, pitch, texture events
  transcribe.py  ASR backends + SRT/VTT/JSON import
  sync.py        gesture strokes vs vocal accents vs word onsets
  segment.py     the shared scores -> events segmenter
  metrics.py     aggregate delivery components
  phrasing.py    measurement -> readable prose
  vlm.py         optional Claude vision enrichment
  report.py      JSON / Markdown / HTML output
  pipeline.py    stage orchestration
  cli.py         command line interface
  synth.py       synthetic performer and voice (tests + demo)
  webui/         the review page template
tests/           118 tests, all synthetic
```
