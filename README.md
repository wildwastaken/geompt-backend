# *GeomPT* Backend

GeomPT is an AI-powered web platform for physical therapy providers to track and analyze patients' range of motion (ROM) over time. A patient does an exercise in front of a webcam; the server follows a joint with MediaPipe Pose, decides on its own when the repetition has peaked, and saves the peak angle with a snapshot and a short clip, so the clinician sees objective progress between visits.

<div align="center">
  <img src="https://github.com/user-attachments/assets/74b3948c-56f6-4f82-8bec-0bba67086dc6" alt="GeomPT GIF video">
</div>

Built over a weekend at HackMIT 2024 (2nd place) by Hector Astrom, Allen Liu, Sandro Gopal and Steven Zhang.

> **This fork is a hardening pass over the hackathon code** (December 2026): the same product, made measurable, testable, runnable without the team's cloud keys, and safer with patient data. The original is at [GeomPT/backend](https://github.com/GeomPT/backend). The companion frontend changes are in [geompt-frontend](https://github.com/wildwastaken/geompt-frontend).

## What changed and why

| At the hackathon | Now | Evidence |
|---|---|---|
| The auto-capture logic lived inside a 150-line Socket.IO handler, mixed with JPEG encoding and Firebase uploads. Nothing could be tested, so nobody knew how often the saved number was right. | `rom/` is a pure-Python measurement core. The original logic is preserved line-for-line in `rom/legacy.py` so old and new can be compared on identical input. | 300-case differential test proves the port is exact; [evaluation/REPORT.md](evaluation/REPORT.md) |
| Capture fired after a fixed 20° drop from the maximum seen since "go". A patient with less than 20° of motion could never finish a measurement; anyone still moving into position when the countdown ended had their starting pose saved as their maximum. | A repetition is a *rise* of at least 15° from the lowest point, then a fall of half that rise (6–20°). | Stiff joints measured: 60% → 100%. "Still moving at go": 38% → 100% |
| A 5-frame moving average, so a single mis-tracked frame (real ones jump 25° at the median, up to 151°) moved the saved peak. | A 0.4 s rolling median, in seconds rather than frames. | Wrong numbers saved under rough tracking: 7.3% → 1.6%; in the worst decile: 29.7% → 8.4% |
| A failed (low-confidence) attempt still wrote a record with `value: null` and uploaded a clip. No timeout: the page could sit on "Measuring…" forever. | Failures return a reason and store nothing. Every attempt ends within 30 s. | `tests/test_server.py`, `tests/test_capture.py` |
| Every measurement was filed under one hard-coded patient id, whatever the browser sent. | The socket's `userId` and `workoutName` are validated and used. | `test_two_patients_do_not_see_each_others_measurements` |
| Only the right side of the body could be measured. | `side: "left" \| "right"`. | `tests/test_opencv_logic.py` |
| Clips: 60 raw 720p frames buffered per client (~166 MB), written as `mp4v` (which no browser plays, hence "click to download") at an assumed 30 fps. | The buffer holds the JPEGs already produced for the live preview (a few MB), bounded by time; clips are H.264 at the measured frame rate. | `tests/test_clip.py` |
| The snapshot upload ran inside the frame handler, freezing the video during the upload; the clip thread read `request.sid` outside a request. | All persistence happens in a background task that is handed its inputs by value. | `test_browser_leaving_right_after_capture_still_saves` |
| Firebase was initialised at import time from a key file named in the source. Without the team's private key the server could not start. | Storage is pluggable (`storage/`): `local` (files on disk, the default) or `firebase`. Configuration comes from the environment. | `test_importing_the_server_does_not_touch_firebase` |
| Every patient image and clip was made world-readable forever (`blob.make_public()`). | Media is private; the API mints signed URLs that expire in 15 minutes. | `test_firebase_media_is_private_with_expiring_links` (fake client; see limits) |
| `/api/ask-gemini` accepted the system prompt from the browser: an unauthenticated proxy to the team's LLM key. The patient's name was sent to the model. | `/api/guidance` builds the prompt on the server from the exercise name and the numbers only. | `test_guidance_prompt_is_built_on_the_server` |
| `requirements.txt` was a 77-line freeze with three conflicting OpenCV builds, `dotenv` instead of `python-dotenv`, and `eventlet`, which silently put the server on a single-threaded event loop. | 11 top-level dependencies; threads, one in-order handler per client. | `requirements.txt` |
| 0 tests. | 392 tests that run in about 10 seconds with no camera, MediaPipe, or cloud account; CI on every push. | `.github/workflows/ci.yml` |

## Does the number come out right?

The product is one number per repetition, so that is what the evaluation measures. A capture is **correct** if it lands within 5° of the true peak, **wrong** if a number was saved that is further off, and **none** if the attempt failed or never finished. For a clinician a wrong number is worse than none.

![Repetitions measured correctly](evaluation/results/correct_rate.png)

1,000 simulated repetitions per scenario with exact ground truth. The noise is not assumed: jitter, glitch and dropout rates were measured on 59,514 frames of real MediaPipe output from the 12 exercise videos in the frontend repo, and the three noise levels are the median, 75th and 90th percentile stream. Full method, tables and caveats: [evaluation/REPORT.md](evaluation/REPORT.md) and [evaluation/README.md](evaluation/README.md).

Two things this chart is honest about:

- **On a clean webcam feed the two are identical.** The hackathon demo was not lying; every difference is in the situations a demo never meets.
- **The last row is a regression, on purpose.** Lowering the sensitivity floor from 20° to 15° is what lets a stiff joint be measured at all, and it means a 15–19° fidget right after "go" can be mistaken for the repetition. No setting wins both:

![The sensitivity dial](evaluation/results/dial.png)

The floor is one field (`CaptureConfig.min_excursion_deg`). I chose 15° because the two failures are not symmetric: a false capture is visible (every measurement keeps its clip) and costs one retake, while a patient who can never complete a measurement has no way forward. The right long-term answer is to set it per patient from their own history.

The same early-capture failure shows up on real footage. These are the three real repetitions where the hackathon logic was furthest off, chosen by that rule rather than by eye:

![Real footage](evaluation/results/real_examples.png)

## Run it

No cloud account is needed. Python 3.12 (MediaPipe 0.10 does not support newer versions yet).

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python main.py                      # http://127.0.0.1:5001, data in ./data
```

Then start the [frontend](https://github.com/wildwastaken/geompt-frontend) and sign in as `demo`.

The default port is 5001 because macOS runs AirPlay Receiver on 5000. Settings are environment variables; see [.env.example](.env.example). To use Firebase as the original did:

```bash
export GEOMPT_STORAGE=firebase
export FIREBASE_CREDENTIALS=/path/to/service-account.json
export FIREBASE_STORAGE_BUCKET=your-project.appspot.com
```

For browser-playable clips install `ffmpeg`; without it clips fall back to `mp4v` and the frontend offers a download instead.

No webcam handy? Drive the running server with a video file:

```bash
pip install -r requirements-dev.txt
python tools/stream_video.py path/to/exercise.mp4 --joint shoulder --side left --measure
```

## Test and evaluate

```bash
pip install -r requirements-dev.txt
python -m pytest                    # 392 tests, ~10 s
python -m evaluation.run_eval       # rewrites evaluation/REPORT.md and results/summary.json
python -m evaluation.figures        # redraws the charts above
```

## How it fits together

```
main.py            Flask + Socket.IO wiring only; create_app() takes its collaborators as arguments
opencv_logic.py    frame -> MediaPipe landmarks -> joint angle + overlay
rom/
  geometry.py      the angle maths
  filters.py       time-windowed rolling median
  capture.py       RomCapture: the auto-capture state machine (start here)
  legacy.py        the HackMIT state machine, ported verbatim, for comparison only
clip.py            rolling JPEG buffer -> H.264 clip
storage/           local (files) and firebase backends behind one interface
config.py          environment-driven settings
evaluation/        noise profile, synthetic benchmark, real-footage replay, figures
tests/             unit tests per rule + the whole socket flow end to end
tools/             stream_video.py: a webcam-free client, also used for latency runs
angleAPI/          the very first prototype (server-side webcam); kept for history, not used
```

Socket.IO events (the browser connects with `auth: {userId, workoutName}`):

| Direction | Event | Payload |
|---|---|---|
| → | `start_processing` | `{processingType: knee \| elbow \| shoulder \| elbow-horizontal, side: left \| right}` |
| → | `send_frame` | JPEG bytes |
| ← | `processed_frame` | JPEG bytes with the overlay; exactly one per frame processed, which the browser uses to pace itself |
| → | `begin_measurement` | – |
| ← | `measurement_complete` | `{value, confidence, message}` at the moment of capture |
| ← | `measurement_failed` | `{reason, message}`; nothing is stored |
| ← | `measurement_saved` | `{measurement}` once the snapshot and clip are stored |

## Known limits

- **No clinical validation.** Accuracy here means "captures the peak of the angle MediaPipe reports", not "agrees with a goniometer". The angle is a 2-D projection from one camera, so it also depends on the patient being side-on to the lens. Validating against a clinician's goniometer is the first thing a real deployment needs.
- **The benchmark's ground truth is synthetic.** The real-footage replay has only a hindsight reference and uses edited instructional videos, not patient sessions.
- **Identity is asserted by the browser, not authenticated.** Any client can claim any `userId`. This needs real sign-in before it touches a patient.
- **The Firebase backend was not exercised against a live project in this fork** (no credentials on the development machine). It is covered with a fake client.
- **One process, Werkzeug's development server.** Fine for a clinic pilot on one machine, not for production.
- **Under worst-decile tracking 8% of saved numbers are still wrong.** Long glitches (up to 0.47 s in the data) outlast any filter short enough to follow a real movement. That is why every measurement keeps its clip.

## Credit

Original project (HackMIT 2024): Hector Astrom, Allen Liu, Sandro Gopal, Steven Zhang.
Hardening pass in this fork: Allen Liu, pair-programming with Claude Code.
