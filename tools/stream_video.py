"""Drive a running GeomPT server with a video file instead of a webcam.

    python tools/stream_video.py ../frontend/public/videos/Part1.mp4 --joint shoulder --side left --measure

Two uses:

* Try the whole pipeline (real MediaPipe, real capture, real storage) without
  standing in front of a camera.
* Measure latency. ``--mode fixed`` sends a frame every 1/fps seconds no
  matter what, which is what the hackathon frontend did; ``--mode ack`` waits
  for the reply to the previous frame first, which is what it does now.
  ``--clients N`` runs N browsers at once.

Needs ``pip install "python-socketio[client]"`` (see requirements-dev.txt).
"""

from __future__ import annotations

import argparse
import json
import statistics
import threading
import time
from collections import deque

import cv2
import socketio


def load_frames(path: str, seconds: float, fps: float):
    video = cv2.VideoCapture(path)
    source_fps = video.get(cv2.CAP_PROP_FPS) or 30.0
    step, frames, index = source_fps / fps, [], 0.0
    while len(frames) < int(seconds * fps):
        video.set(cv2.CAP_PROP_POS_FRAMES, int(index))
        ok, frame = video.read()
        if not ok:
            break
        scale = 720 / frame.shape[0]  # what the browser sends: 720p JPEG, quality 0.8
        frame = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        frames.append(cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])[1].tobytes())
        index += step
    if not frames:
        raise SystemExit(f"could not read any frames from {path}")
    return frames


class Browser:
    """One simulated browser tab."""

    def __init__(self, args, frames, name):
        self.args, self.frames, self.name = args, frames, name
        self.sent_at = deque()  # send times of frames still awaiting a reply
        self.latencies = []  # (seconds since start, round-trip seconds)
        self.events = []
        self.sent, self.backlog_at_end, self.error = 0, 0, None
        self.reply = threading.Event()
        # A browser tab on the frontend's origin; servers reject other origins.
        self.client = socketio.Client(websocket_extra_options={"origin": args.origin})
        self.client.on("processed_frame", self._on_frame)
        for event in ("measurement_complete", "measurement_failed", "measurement_saved"):
            self.client.on(event, lambda data, event=event: self.events.append((event, data)))

    def _on_frame(self, _jpeg):
        if self.sent_at:
            self.latencies.append((time.perf_counter() - self.start, time.perf_counter() - self.sent_at.popleft()))
        self.reply.set()

    def run(self):
        try:
            self._run()
        except Exception as error:  # report it in the summary instead of dying silently
            self.error = repr(error)

    def _run(self):
        args = self.args
        # The first connection after a server start loads the pose model, which
        # can take longer than python-socketio's default one-second wait.
        self.client.connect(
            args.url,
            auth={"userId": args.user, "workoutName": args.workout},
            transports=["websocket"],
            wait_timeout=20,
        )
        self.client.emit("start_processing", {"processingType": args.joint, "side": args.side})
        self.start = time.perf_counter()
        interval, measuring = 1.0 / args.fps, False
        for i, frame in enumerate(self.frames):
            due = self.start + i * interval
            if args.measure and not measuring and time.perf_counter() - self.start >= args.measure_at:
                self.client.emit("begin_measurement")
                measuring = True
            if args.mode == "ack" and self.sent_at:
                self.reply.wait(timeout=1.0)  # watchdog: never stall for more than a second
            time.sleep(max(0.0, due - time.perf_counter()))
            self.reply.clear()
            self.sent_at.append(time.perf_counter())
            self.client.emit("send_frame", frame)
        self.sent = len(self.frames)
        self.backlog_at_end = len(self.sent_at)
        time.sleep(args.drain)
        self.client.disconnect()

    def summary(self):
        seconds = [s for _, s in self.latencies]
        last_quarter = [s for t, s in self.latencies if t >= 0.75 * (self.latencies[-1][0] if self.latencies else 0)]
        ms = lambda xs, q: round(1000 * statistics.quantiles(xs, n=100)[q - 1], 1) if len(xs) >= 2 else None
        return dict(
            client=self.name,
            error=self.error,
            frames_sent=self.sent,
            frames_answered=len(seconds),
            unanswered_when_sending_stopped=self.backlog_at_end,
            latency_ms_p50=ms(seconds, 50),
            latency_ms_p95=ms(seconds, 95),
            latency_ms_p50_last_quarter=ms(last_quarter, 50),
            latency_ms_max=round(1000 * max(seconds), 1) if seconds else None,
            events=[(name, data if name != "measurement_saved" else data["measurement"]) for name, data in self.events],
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("video")
    parser.add_argument("--url", default="http://127.0.0.1:5001")
    parser.add_argument("--origin", default="http://localhost:3000")
    parser.add_argument("--user", default="demo")
    parser.add_argument("--workout", default="shoulder-elevation")
    parser.add_argument("--joint", default="shoulder", choices=["knee", "elbow", "shoulder", "elbow-horizontal"])
    parser.add_argument("--side", default="right", choices=["left", "right"])
    parser.add_argument("--mode", default="ack", choices=["ack", "fixed"])
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--seconds", type=float, default=20.0)
    parser.add_argument("--clients", type=int, default=1)
    parser.add_argument("--measure", action="store_true", help="press 'Begin ROM Measurement'")
    parser.add_argument("--measure-at", type=float, default=0.0)
    parser.add_argument("--drain", type=float, default=3.0, help="seconds to wait for late replies")
    args = parser.parse_args()

    frames = load_frames(args.video, args.seconds, args.fps)
    browsers = [Browser(args, frames, f"client-{i + 1}") for i in range(args.clients)]
    threads = [threading.Thread(target=b.run) for b in browsers]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    print(json.dumps(dict(mode=args.mode, fps=args.fps, clients=args.clients, results=[b.summary() for b in browsers]), indent=1))


if __name__ == "__main__":
    main()
