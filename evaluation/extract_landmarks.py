"""Turn exercise videos into landmark fixtures.

    python -m evaluation.extract_landmarks ../frontend/public/videos

Runs MediaPipe Pose with the same settings as the live server over every
frame and saves the twelve limb landmarks per frame to
``evaluation/fixtures/<video>.npz``. Frames are scaled to 720 px high (the
height of the webcam frames the browser sends) keeping the aspect ratio.

Needs OpenCV and MediaPipe; nothing else in ``evaluation/`` does.
"""

from __future__ import annotations

import glob
import os
import re
import sys

import numpy as np

from evaluation.landmarks import FIXTURE_DIR, MEDIAPIPE_INDEX

LIVE_HEIGHT = 720


def extract(video_path: str) -> dict:
    import cv2
    import mediapipe as mp

    capture = cv2.VideoCapture(video_path)
    fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
    pose = mp.solutions.pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5)
    indices = list(MEDIAPIPE_INDEX.values())
    rows, width, height = [], 0, 0
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        scale = LIVE_HEIGHT / frame.shape[0]
        frame = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        height, width = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        result = pose.process(rgb)
        if result.pose_landmarks:
            lm = result.pose_landmarks.landmark
            rows.append([[lm[i].x, lm[i].y, lm[i].visibility] for i in indices])
        else:
            rows.append([[np.nan] * 3] * len(indices))
    capture.release()
    pose.close()
    return dict(
        fps=fps,
        width=width,
        height=height,
        times=np.arange(len(rows)) / fps,
        xyv=np.array(rows, dtype=np.float32),
    )


def main(video_dir: str) -> None:
    os.makedirs(FIXTURE_DIR, exist_ok=True)
    for path in sorted(glob.glob(os.path.join(video_dir, "*.mp4"))):
        name = re.sub(r"[^a-z0-9]+", "_", os.path.splitext(os.path.basename(path))[0].lower()).strip("_")
        data = extract(path)
        np.savez_compressed(os.path.join(FIXTURE_DIR, name + ".npz"), **data)
        detected = 100 * float(np.mean(~np.isnan(data["xyv"][:, 0, 0])))
        print(f"{name}: {len(data['times'])} frames @ {data['fps']:.1f} fps, pose found in {detected:.0f}%", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
