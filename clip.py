"""The measurement clip: a short video around the moment of peak range of motion.

The problem this solves: the interesting moment is only recognised *after* it
has happened (the peak is confirmed when the patient is already on the way
back down), so the server must always be holding the last couple of seconds
of video, just in case.

Three things changed from the hackathon version, all in code I wrote then:

* The ring buffer holds the JPEG bytes that are already produced to send each
  frame back to the browser, instead of raw 1280x720 frames. Sixty raw frames
  are ~166 MB per connected client; sixty JPEGs are a few MB.
* The buffer is bounded by time, not by a frame count that assumed 30 fps, and
  the clip is written at the frame rate that was actually received, so it
  plays back at real speed.
* Clips are encoded as H.264 when ffmpeg is available. The original used
  OpenCV's "mp4v" (MPEG-4 Part 2), which no browser will play in a <video>
  tag; that is why the progress page could only offer a download.
"""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
import tempfile
from collections import deque
from dataclasses import dataclass
from typing import Deque, List, Optional, Tuple

log = logging.getLogger("geompt.clip")

Frame = Tuple[float, bytes]  # (time in seconds, JPEG bytes)


class ClipBuffer:
    """The most recent ``seconds`` of encoded frames."""

    def __init__(self, seconds: float, max_frames: int = 240) -> None:
        self.seconds = seconds
        self._frames: Deque[Frame] = deque(maxlen=max_frames)

    def append(self, t: float, jpeg: bytes) -> None:
        self._frames.append((t, jpeg))
        while self._frames and self._frames[0][0] < t - self.seconds:
            self._frames.popleft()

    def snapshot(self) -> List[Frame]:
        return list(self._frames)

    def __len__(self) -> int:
        return len(self._frames)


def measured_fps(frames: List[Frame], default: float = 30.0) -> float:
    """Frames per second as actually received, so playback is real-time."""
    if len(frames) < 2 or frames[-1][0] <= frames[0][0]:
        return default
    fps = (len(frames) - 1) / (frames[-1][0] - frames[0][0])
    return max(1.0, min(60.0, fps))


@dataclass
class EncodedClip:
    data: bytes
    playable_in_browser: bool  # True for H.264
    fps: float


def encode_clip(frames: List[Frame], ffmpeg: Optional[str] = "auto") -> EncodedClip:
    """Turn buffered JPEG frames into an MP4.

    ``ffmpeg`` is the path to the ffmpeg binary, "auto" to look it up on PATH,
    or None to force the OpenCV fallback.
    """
    if not frames:
        raise ValueError("no frames to encode")
    fps = measured_fps(frames)
    if ffmpeg == "auto":
        ffmpeg = shutil.which("ffmpeg")
    handle, path = tempfile.mkstemp(suffix=".mp4")
    os.close(handle)
    try:
        playable = bool(ffmpeg) and _encode_h264(frames, fps, ffmpeg, path)
        if not playable:
            _encode_mp4v(frames, fps, path)
        with open(path, "rb") as clip:
            return EncodedClip(clip.read(), playable, fps)
    finally:
        if os.path.exists(path):
            os.remove(path)


def _encode_h264(frames: List[Frame], fps: float, ffmpeg: str, path: str) -> bool:
    """Pipe the JPEGs straight into ffmpeg; no decode/re-encode in Python."""
    command = [
        ffmpeg, "-loglevel", "error", "-y",
        "-f", "image2pipe", "-framerate", f"{fps:.3f}", "-c:v", "mjpeg", "-i", "-",
        "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p",
        # H.264 with yuv420p needs even dimensions.
        "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",
        # Put the index at the front so the browser can start playing at once.
        "-movflags", "+faststart",
        path,
    ]  # fmt: skip
    try:
        result = subprocess.run(
            command, input=b"".join(jpeg for _, jpeg in frames), capture_output=True, timeout=60
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        log.warning("ffmpeg could not run (%s); falling back to mp4v", error)
        return False
    if result.returncode != 0 or os.path.getsize(path) == 0:
        log.warning("ffmpeg failed (%s); falling back to mp4v", result.stderr.decode(errors="replace")[:200])
        return False
    return True


def _encode_mp4v(frames: List[Frame], fps: float, path: str) -> None:
    """The original codec: always available with OpenCV, but download-only."""
    import cv2
    import numpy as np

    writer = None
    try:
        for _, jpeg in frames:
            image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                continue
            if writer is None:
                height, width = image.shape[:2]
                writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
            writer.write(image)
    finally:
        if writer is not None:
            writer.release()
