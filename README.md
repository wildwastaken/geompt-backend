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
| Capture fired after a fixed 20° drop from the maximum seen since "go". A patient with less than 20° of motion could never finish a measurement; anyone still moving into position when the countdown ended had their starting pose saved as their maximum. | A repetition is a *rise* of at least 16° from the lowest point, then a fall of half that rise (6–20°). | Stiff joints (16–24° of motion) measured: 60% → 100%. "Still moving at go": 38% → 100% (simulated) |
| A 5-frame moving average, so a single mis-tracked frame (real ones jump 25° at the median, up to 151°) moved the saved peak. | A 0.4 s rolling median, in seconds rather than frames. | Wrong numbers saved under rough tracking: 7.3% → 1.6%; in the worst decile: 29.7% → 8.0% |
| A failed (low-confidence) attempt still wrote a record with `value: null` and uploaded a clip. No timeout: the page could sit on "Measuring…" forever. | Failures return a reason and store nothing. Every attempt ends within 30 s. | `tests/test_server.py`, `tests/test_capture.py` |
| Every measurement was filed under one hard-coded patient id, whatever the browser sent. | The socket's `userId` and `workoutName` are validated and used. | `test_two_patients_do_not_see_each_others_measurements` |
| Only the right side of the body could be measured. | `side: "left" \| "right"`. | `tests/test_opencv_logic.py` |
| A limb pointing at the camera still produced an angle. On the repo's own supine external rotation video the projected elbow angle swings between 2° and 180° at 0.98 visibility, and 169° would have been saved with full confidence. | A view guard compares the two projected limb segments and refuses to measure ("Turn side-on to the camera") when one is more than about 60° out of the image plane. | `tests/test_view_guard.py` (real landmark fixtures) |
| Clips: 60 raw 720p frames buffered per connected browser (~166 MB), written as `mp4v` (MPEG-4 Part 2, which Chrome, Edge and Safari do not play, hence "click to download") at an assumed 30 fps. | The buffer holds the JPEGs already produced for the live preview (about 6 MB: 67 kB per frame measured on the repo's videos), bounded by time; clips are H.264 at the measured frame rate. | `tests/test_clip.py` |
| The snapshot upload ran inside the frame handler, freezing the video during the upload; the clip thread reported its result to the patient id instead of the socket, so the browser never heard whether the save worked; pressing Begin again within a second of the flash discarded the capture just confirmed. | All persistence happens in a background task that is handed its inputs by value and reports back to the right socket; a pending capture is saved before a new attempt starts. | `test_browser_leaving_right_after_capture_still_saves`, `test_pressing_begin_again_right_after_the_flash_keeps_the_first_measurement` |
| Frames for one client were processed concurrently on a shared MediaPipe object (threads), or everything ran on one event loop where one upload froze every client (eventlet, as pinned). An audit reproduced the threaded mode breaking the tracker for good after about 185 frames in 3 of 6 runs. | Threads, with one in-order handler per client. If the tracker does raise, the client gets a fresh one and the video keeps going. | `test_a_tracker_crash_restarts_the_tracker_and_keeps_the_video_going` |
| Any bytes on the socket were decoded: an image well under 1 MB can declare 7000x7000 pixels (147 MB decoded). The only documented way to run the server was debug mode, which serves an interactive debugger. | The declared size is read from the JPEG header before decoding; non-JPEG payloads are dropped. No debug mode. | `test_oversized_images_are_rejected_from_the_header_without_decoding` |
| Firebase was initialised at import time from a key file named in the source. Without the team's private key the server could not start. | Storage is pluggable (`storage/`): `local` (files on disk, the default) or `firebase`. Configuration comes from the environment. | `test_importing_the_server_does_not_touch_firebase` |
| Every patient image and clip was made world-readable forever (`blob.make_public()`). | Media is private; the API mints signed URLs that expire in 15 minutes. | `test_firebase_media_is_private_with_expiring_links` (fake client; see limits) |
| `/api/ask-gemini` accepted the system prompt from the browser: an unauthenticated proxy to the team's LLM key. The patient's name and links to their media were sent to the model. | `/api/guidance` builds the prompt on the server from the exercise name and the numbers only, and reports upstream failures instead of an empty reply. | `test_guidance_prompt_is_built_on_the_server` |
| `requirements.txt` was a 77-line freeze with three conflicting OpenCV builds, `dotenv` instead of `python-dotenv`, and `eventlet`, which silently put the server on a single-threaded event loop. | 11 top-level dependencies; threads, one in-order handler per client. | `requirements.txt` |
| 0 tests. | 411 tests that run in about 10 seconds with no camera, MediaPipe, or cloud account; CI on every push. | `.github/workflows/ci.yml` |

## Does the number come out right?

The product is one number per repetition, so that is what the evaluation measures. A capture is **correct** if it lands within 5° of the true peak, **wrong** if a number was saved that is further off, and **none** if the attempt failed or never finished. For a clinician a wrong number is worse than none.

![Repetitions measured correctly](evaluation/results/correct_rate.png)

1,000 simulated repetitions per scenario with exact ground truth. The noise is not assumed: jitter, glitch and dropout rates were measured on 59,514 frames of real MediaPipe output from the 12 exercise videos in the frontend repo, and the three noise levels are the median, 75th and 90th percentile stream. Full method, tables and caveats: [evaluation/REPORT.md](evaluation/REPORT.md) and [evaluation/README.md](evaluation/README.md).

Two things this chart is honest about:

- **On a clean webcam feed the two are identical.** The hackathon demo was not lying; every difference is in the situations a demo never meets.
- **The last row is a regression, on purpose.** Lowering the sensitivity floor from the original's 20° is what lets a stiff joint be measured at all, and it means a 15–19° fidget right after "go" can be mistaken for the repetition: one time in three with the simulator's quick 0.8 s fidget, more often with slower ones, where the hackathon logic never was. No setting wins both:

![The sensitivity dial](evaluation/results/dial.png)

The floor is one field (`CaptureConfig.min_excursion_deg`), set to 16°: the highest setting that still measures every repetition in the stiff-joint scenario. One degree more starts locking those patients out (3% at 17°, 15% at 18°, 39% at the original's 20°). Lockouts are weighted as the worse failure because the two are not symmetric: a false capture can be checked, since every measurement keeps its clip, and costs one retake; a patient below the floor gets no number however often they retry.

The first setting was 15°. Filling in the sweep at one-degree steps showed 16° was at least as good on every column (the same stiff-joint coverage; large fidgets mistaken 34% of the time instead of 59%), so the default moved.

What this rests on ([REPORT.md](evaluation/REPORT.md), section 4):

- **Where the stiff-joint band starts.** Its lower edge, 16°, is a judgement: the promise is that anyone with at least about 16° of motion gets a number, where it used to take about 20°. Drawn at 12–24° the hardened logic measures 75% (the original 40%), and a patient with 12–16° of motion mostly gets no number; the attempt does end within 30 s with a reason.
- **How quick the fidget is.** The simulated fidget goes up and down in 0.8 s, and the 0.4 s median flattens it. A 1.2 s fidget is mistaken for the repetition 61% of the time at 16°, a 1.6 s one 70%; even 18° is fooled 12–20% of the time by those.
- **How real patients move.** Nobody has measured how often patients fidget, how slowly, or how little they can move. The benchmark shows the shape of the trade-off, not its price for a clinic. The right long-term answer is a floor set per patient, with their therapist, from the patient's own history.

The same early-capture failure shows up on real footage. These are the three real repetitions where the hackathon logic was furthest off, chosen by that rule rather than by eye:

![Real footage](evaluation/results/real_examples.png)

## Run it

No cloud account is needed. Use Python 3.12: the pinned MediaPipe has no wheels for newer interpreters (see Known limits).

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
python -m pytest                    # 411 tests, ~10 s
python -m evaluation.run_eval       # rewrites evaluation/REPORT.md and results/summary.json
python -m evaluation.figures        # redraws the charts above
```

The tests drive the server with a scripted camera. To check the whole app in a real browser, with a video file as the webcam (needs the frontend running, `ffmpeg`, and `pip install playwright && playwright install chromium`):

```bash
python tools/e2e_browser.py "../frontend/public/videos/Wand Shoulder Abduction _ Pursuit Physical Therapy.mp4" --expect 152
```

It signs in, takes a left-arm measurement (the repetition in the default stretch of video peaks at about 152°, and the capture must land within 5° of it), checks the chart and that the clip plays in the page, then restarts the server under the open page and measures again. 14 checks; all pass on the development machine (Chrome for Testing, macOS).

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
                   e2e_browser.py: the whole app in a real browser with a video file as the webcam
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

- **No clinical validation.** Accuracy here means "captures the peak of the angle MediaPipe reports", not "agrees with a goniometer". Published comparisons put single-camera MediaPipe at roughly 7-11° from motion capture for in-plane movements and 14-45° for rotations and off-axis views ([Lafayette et al. 2022](https://doi.org/10.3390/s23010003), [Wade et al. 2022](https://doi.org/10.7717/peerj.12995)), so in a real deployment the pose model and the camera placement, not the capture logic, dominate the error. Validating against a clinician's goniometer is the first thing a pilot needs.
- **The view guard only catches the gross case.** A limb 30° out of plane still passes and still reads a few degrees wrong. The real fix is a required camera view per exercise. The "elbow-horizontal" mode measures against a fixed image direction and depends on which way the patient faces.
- **The benchmark's ground truth is synthetic.** The real-footage replay has only a hindsight reference (which favours a median-based rule), places "Begin" 3.5 s before each rise because nobody pressed it in those videos, and uses edited instructional videos, not patient sessions.
- **Identity is asserted by the browser, not authenticated.** Any client can claim any `userId`. This needs real sign-in before it touches a patient.
- **The Firebase backend was not exercised against a live project in this fork** (no credentials on the development machine). It is covered with a fake client.
- **One process, Werkzeug's development server.** Fine for a pilot on one machine, not for production. Sending every frame to a server is itself a hackathon shortcut: MediaPipe runs in the browser, which would keep video on the patient's device and remove the round trip.
- **Legacy MediaPipe API.** `mp.solutions` was removed from newer MediaPipe releases, so the version is pinned; the migration path is the Tasks API `PoseLandmarker`.
- **The simulated noise is independent of pose.** Jitter is drawn afresh on every frame and glitches start at random. Real mis-tracks may cluster at particular poses, such as the top of an overhead raise where the arm crosses the head, which is exactly where the peak is read. A median removes independent noise best, so the simulated gains may be optimistic. Not measured.
- **Under worst-decile tracking 8% of saved numbers are still wrong.** Long glitches (up to 0.47 s in the data) outlast any filter short enough to follow a real movement. That is why every measurement keeps its clip.

## Credit

Original project (HackMIT 2024): Hector Astrom, Allen Liu, Sandro Gopal, Steven Zhang.
Hardening pass in this fork (December 2026): Allen Liu, working with an AI coding agent (Claude Code), which wrote most of the code and ran the experiments; the commits carry its co-author trailer. The findings about the original code were cross-checked by a second set of AI agents asked to refute each one, not by people.
