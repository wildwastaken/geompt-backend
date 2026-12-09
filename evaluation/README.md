# Evaluating the auto-capture

The question this folder answers: **when GeomPT saves a range-of-motion number, how often is it the right number?** The hackathon version could not be asked that question, because its measurement logic could only run inside a live webcam session.

Results: [REPORT.md](REPORT.md) (generated). This file is the method.

## The two algorithms

- **hackathon** is `rom/legacy.py`, the logic that ran at HackMIT ported line-for-line out of the Socket.IO handler (taken from upstream `55a48e9`; its capture logic is identical to the Sep 15 2024 code, commit `275b3d0`). `tests/test_legacy_port.py` feeds 300 random streams to the port and to a verbatim copy of the original code (`tests/reference_legacy.py`) and requires identical behaviour on every frame, so "the old algorithm" in every table really is the old algorithm.
- **hardened** is `rom/capture.py`.

Both consume the same thing: a stream of `(time, angle, confidence)` samples.

## Four kinds of evidence

| | Ground truth | Realism | Used for |
|---|---|---|---|
| Synthetic benchmark (`synth.py`, `scenarios.py`) | exact | noise measured from real pose output; motion shape assumed | the headline numbers |
| Parameter sweeps (same generator, separate seeds) | exact | same | choosing the median window and the sensitivity floor |
| Sensitivity checks (same generator, held-out seeds) | exact | same | showing how much two results depend on choices made in the simulator |
| Real-footage replay (`replay.py`) | none, only a hindsight reference | real MediaPipe output | sanity check; finding failure modes |

### 1. Where the noise comes from

`extract_landmarks.py` runs MediaPipe Pose (same settings as the server) over the 12 exercise videos in the frontend repo and stores the limb landmarks per frame in `fixtures/` (1.7 MB; about 15,500 video frames). `noise_profile.py` turns every joint/side stream with enough data (52 of them, from 11 of the videos; 59,514 angle samples, one per frame per stream) into three numbers:

- **jitter**: standard deviation around a 0.5 s centred median, glitch frames excluded
- **glitches**: frames more than 15° from that median, with their size and duration
- **dropouts**: stretches where the joint is not detected (up to 2 s; longer is a scene cut)

The benchmark's "typical", "rough" and "worst decile" noise levels take the median, 75th and 90th percentile of each noise measure (jitter, glitch rate, dropout rate) across the 52 streams. Glitch sizes and glitch / dropout durations are drawn from distributions matched to the pooled data, including the long tail that no filter can remove.

### 2. The synthetic benchmark

A repetition is rest → rise → hold → fall → rest with a smooth (minimum-jerk) profile, so the true peak is known exactly. Scenarios vary what a demo never does: a stiff joint, a patient still moving when the countdown ends, a slow connection, a fidget before the rep.

Tuning and reporting use different random seeds (`scenarios.TEST_SEED_OFFSET`): the window and floor were chosen on "dev" seeds, and the reported table is on separate seeds. One exception to state plainly: when the default floor moved from 15° to 16° (commit `78b19dc`), the held-out results for 15°, 16° and 17° were looked at as well. The dev-seed sweep alone picks 16° by the same rule (the highest floor that measures every stiff-joint repetition), so the reported number is what a clean process would have produced, but those seeds are no longer untouched for that one choice.

Two scenarios are there to keep the comparison honest rather than to flatter the new logic: "small fidget" (both should ignore it) and "large fidget" (the new logic is expected to do worse, and does).

Two numbers depend on choices made here rather than measured, so REPORT.md section 4 shows how they move: the large-fidget cost depends on how long the simulated fidget takes (0.8 s in the scenario), and the stiff-joint result depends on where that scenario's band starts (16°, the default floor).

### 3. Real-footage replay

For every angle stream, a 0.7 s centred median stands in for "what a person would read off the plot", every peak of it with at least 20° of prominence counts as a repetition, and each algorithm is started 3.5 s before the rise as if the patient had pressed Begin. 92 repetitions come out of this mechanically; none were removed by hand.

## What these numbers are not

- **Not clinical accuracy.** "Correct" means within 5° of the peak of the angle MediaPipe reports. Whether that angle matches a goniometer on a real patient is a separate question that needs a clinician and was not tested.
- **Not patient data.** The footage is instructional video: edited, with cuts and on-screen text, and with therapists rather than patients. It is real pose-estimator output, which is what the noise profile needs, but it is not a webcam session.
- **The replay reference is biased** towards any median-based method, because it is one. That is why it is a sanity check and not the headline.
- **The motion model is an assumption.** Real patients hesitate, shake and compensate in ways a minimum-jerk curve does not.
- **The noise model ignores pose.** Jitter is independent from frame to frame and glitches start at random; real mis-tracks may cluster at certain poses (for example the arm crossing the head at the top of an overhead raise), which is where the peak is read.

## Reproduce

```bash
pip install -r requirements-dev.txt
python -m evaluation.extract_landmarks ../frontend/public/videos   # only to rebuild fixtures; needs MediaPipe
python -m evaluation.noise_profile
python -m evaluation.run_eval
python -m evaluation.figures
```
