"""Drive the whole app in a real browser, with a video file as the webcam.

The unit tests cover the server with a scripted camera. This covers what they
cannot: the Next.js pages, the browser's frame loop, next/image, H.264 playback
and what happens to an open page when the server restarts.

    # terminal 1, in the frontend repo
    npm run build && npx next start -p 3000        # or: npm run dev

    # terminal 2, here (port 5001 must be free: this script starts the backend
    # itself, on a throwaway data folder, so that it can restart it mid-session)
    pip install playwright && playwright install chromium
    python tools/e2e_browser.py "../frontend/public/videos/Wand Shoulder Abduction _ Pursuit Physical Therapy.mp4" --expect 152

The defaults loop seconds 16.0-30.6 of that video: one left-arm abduction that
starts and ends at rest, peaking at about 152 degrees as MediaPipe itself
reports it (a 0.5 s median of the recorded landmarks). So --expect checks the
whole chain end to end, not accuracy against a goniometer. A loop that cut mid-movement would jump back to rest at the
seam, which looks like a real fall and gives a lower, legitimately captured peak.

Needs ffmpeg (to cut the stretch of video the fake webcam loops). Exits 0 only
if every check passes; screenshots go to --out.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.request

from playwright.sync_api import sync_playwright

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BACKEND = "http://127.0.0.1:5001"
CLIPS = 'img[alt^="Clip with angle"]'
PREVIEW = 'img[alt="Processed Video Stream"]'


def backend_up() -> bool:
    try:
        return urllib.request.urlopen(BACKEND + "/healthz", timeout=1).status == 200
    except Exception:
        return False


def start_backend(python: str, data_dir: str, log_path: str) -> subprocess.Popen:
    env = dict(os.environ, GEOMPT_PORT="5001", GEOMPT_DATA_DIR=data_dir, GEOMPT_STORAGE="local")
    env.pop("GEMINI_API_KEY", None)  # the guidance check expects "not configured"
    log = open(log_path, "a")
    proc = subprocess.Popen([python, "main.py"], cwd=REPO, env=env, stdout=log, stderr=log)
    deadline = time.time() + 60
    while not backend_up():
        if proc.poll() is not None or time.time() > deadline:
            raise SystemExit(f"the backend did not start; see {log_path}")
        time.sleep(0.2)
    return proc


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("video", help="exercise video to use as the webcam")
    parser.add_argument("--start", type=float, default=16.0, help="where the looped stretch starts, in seconds")
    parser.add_argument("--length", type=float, default=14.6, help="length of the looped stretch, in seconds")
    parser.add_argument("--expect", type=float, help="the repetition's peak in degrees; captures must land within --tolerance of it")
    parser.add_argument("--tolerance", type=float, default=5.0)
    parser.add_argument("--workout", default="shoulder-abduction")
    parser.add_argument("--side", default="left", choices=["left", "right"])
    parser.add_argument("--frontend", default="http://localhost:3000")
    parser.add_argument("--chrome", help="browser binary to use instead of Playwright's own Chromium")
    parser.add_argument("--backend-python", default=sys.executable, help="interpreter that can run main.py")
    parser.add_argument("--out", default=os.path.join(tempfile.gettempdir(), "geompt-e2e"))
    args = parser.parse_args()

    if backend_up():
        raise SystemExit("something is already listening on port 5001; stop it first (this script restarts the backend)")
    os.makedirs(args.out, exist_ok=True)
    work = tempfile.mkdtemp(prefix="geompt-e2e-")
    camera = os.path.join(work, "camera.mjpeg")
    subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-y", "-ss", str(args.start), "-t", str(args.length), "-i", args.video,
         "-vf", "scale=1280:720:force_original_aspect_ratio=decrease,pad=1280:720:(ow-iw)/2:(oh-ih)/2,fps=30",
         "-q:v", "4", "-an", camera],
        check=True,
    )  # fmt: skip
    data_dir, log_path = os.path.join(work, "data"), os.path.join(args.out, "backend.log")
    backend = start_backend(args.backend_python, data_dir, log_path)

    checks = []

    def check(name: str, ok: bool, **detail) -> None:
        checks.append({"check": name, "ok": bool(ok), **detail})
        print(("PASS  " if ok else "FAIL  ") + name, json.dumps(detail, default=str)[:300] if detail else "", flush=True)

    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(
                executable_path=args.chrome,
                headless=True,
                args=[
                    "--use-fake-ui-for-media-stream",  # grant the camera without a prompt
                    "--use-fake-device-for-media-stream",
                    f"--use-file-for-fake-video-capture={camera}",
                    "--autoplay-policy=no-user-gesture-required",
                ],
            )
            page = browser.new_context(viewport={"width": 1440, "height": 1500}).new_page()

            def shot(name: str, full: bool = False) -> None:
                page.screenshot(path=os.path.join(args.out, name + ".png"), full_page=full)

            def preview_fps(seconds: float = 3.0) -> float:
                """How often the processed preview image changes, per second."""
                return page.evaluate(
                    """async ([sel, ms]) => { const img = document.querySelector(sel); if (!img) return 0;
                         let n = 0, last = img.src; const t0 = performance.now();
                         while (performance.now() - t0 < ms) { await new Promise(r => setTimeout(r, 5));
                           if (img.src !== last) { n++; last = img.src } }
                         return n / (ms / 1000) }""",
                    [PREVIEW, seconds * 1000],
                )

            def measure(label: str):
                """Press Begin and wait for the page to show a result or a reason."""
                page.get_by_role("button", name="Begin ROM Measurement").click()
                started = time.time()
                while time.time() - started < 50:
                    captured = [line for line in page.inner_text("body").splitlines() if line.startswith("Captured")]
                    if captured:
                        shot(label)
                        return "captured", captured[0], round(time.time() - started, 1)
                    failed = page.locator("p.text-red-600").all_inner_texts()
                    if failed:
                        shot(label)
                        return "failed", failed[0], round(time.time() - started, 1)
                    time.sleep(0.1)
                shot(label)
                return None, "", 50.0

            # Sign in through the app's own prompt.
            page.goto(args.frontend + "/")
            page.once("dialog", lambda dialog: dialog.accept("demo"))
            page.get_by_role("button", name="Sign In").click()
            page.get_by_role("button", name="Sign Out").wait_for(timeout=10000)
            check("sign in as the local demo user", True)

            # The index pages no longer show invented progress.
            page.goto(args.frontend + "/progress")
            page.get_by_text("Shoulder Abduction").first.wait_for(timeout=10000)
            check("Assess page shows no made-up progress", "% complete" not in page.inner_text("body"))
            page.goto(args.frontend + "/exercises")
            page.get_by_text("Shoulder Forward Elevation").first.wait_for(timeout=10000)
            check("Exercises page shows no made-up progress", "% complete" not in page.inner_text("body"))

            # Live preview.
            page.goto(f"{args.frontend}/progress/{args.workout}")
            page.get_by_role("button", name=args.side).click()
            started = time.time()
            page.get_by_text("Connecting to camera...").wait_for(state="detached", timeout=40000)
            check("live preview connects", True, seconds=round(time.time() - started, 1))
            time.sleep(1.0)
            width = page.evaluate("sel => document.querySelector(sel).naturalWidth", PREVIEW)
            fps = preview_fps()
            check("preview shows processed frames", width > 0 and fps > 5, width=width, fps=round(fps, 1))
            shot("live")

            # A measurement, start to finish.
            before = page.locator(CLIPS).count()
            def value_ok(text: str) -> bool:
                if args.expect is None:
                    return True
                found = re.search(r"(\d+)°", text)
                return bool(found) and abs(int(found.group(1)) - args.expect) <= args.tolerance

            outcome, text, took = measure("capture-1")
            check("a measurement ends with a number", outcome == "captured" and value_ok(text), outcome=outcome, text=text, seconds=took)
            page.wait_for_function("([sel, n]) => document.querySelectorAll(sel).length > n", arg=[CLIPS, before], timeout=30000)
            check("the saved measurement appears without a reload", True,
                  clips=page.locator(CLIPS).evaluate_all("els => els.map(e => e.alt)"))  # fmt: skip
            time.sleep(1.5)
            widths = page.locator(CLIPS).evaluate_all("els => els.map(e => e.naturalWidth)")
            check("snapshots load through next/image", bool(widths) and all(w > 0 for w in widths), widths=widths)
            shot("chart", full=True)

            # The clip plays in the page (the hackathon clips could only be downloaded).
            page.locator(CLIPS).last.locator("xpath=..").click()  # the play overlay sits on top of the image
            page.locator("video[controls]").wait_for(timeout=5000)
            video = page.evaluate(
                """async () => { const v = document.querySelector('video[controls]'); const t0 = performance.now();
                     while (v.readyState < 2 && !v.error && performance.now() - t0 < 8000) await new Promise(r => setTimeout(r, 50));
                     await new Promise(r => setTimeout(r, 1200));
                     return {readyState: v.readyState, error: v.error && v.error.code, width: v.videoWidth,
                             duration: v.duration, currentTime: v.currentTime} }"""
            )
            check("the clip plays in the page", video["readyState"] >= 2 and not video["error"] and video["currentTime"] > 0, **video)
            shot("clip")
            page.get_by_role("button", name="×").click()

            # Guidance without an LLM key says so instead of showing an empty box.
            page.get_by_role("button", name="Get PT Guidance").click()
            time.sleep(3)
            guidance = page.locator("div.mt-6.p-4 p").all_inner_texts()
            check("guidance reports that it is not configured", bool(guidance) and "not configured" in guidance[0],
                  text=guidance[0][:160] if guidance else None)  # fmt: skip

            # Measurements are filed by side, and survive a reload.
            other = "right" if args.side == "left" else "left"
            page.get_by_role("button", name=other).click()
            time.sleep(0.5)
            other_count = page.locator(CLIPS).count()
            page.get_by_role("button", name=args.side).click()
            time.sleep(0.5)
            check("measurements are filed by side", other_count == 0 and page.locator(CLIPS).count() >= 1,
                  **{other: other_count, args.side: page.locator(CLIPS).count()})  # fmt: skip
            page.reload()
            page.locator(CLIPS).first.wait_for(timeout=15000)
            check("a reload keeps the side and the history",
                  page.get_by_role("button", name=args.side).get_attribute("aria-pressed") == "true")  # fmt: skip

            # Restart the server under an open page: it must reconnect, say again
            # which joint to follow, and be able to measure.
            page.get_by_text("Connecting to camera...").wait_for(state="detached", timeout=40000)
            backend.terminate()
            backend.wait(timeout=15)
            time.sleep(2.0)
            backend = start_backend(args.backend_python, data_dir, log_path)
            started, resumed = time.time(), False
            while time.time() - started < 40 and not resumed:
                resumed = preview_fps(1.5) > 3
            check("preview resumes after a server restart", resumed, seconds=round(time.time() - started, 1))
            outcome, text, took = measure("capture-2-after-restart")
            check("a measurement works after the reconnect", outcome == "captured" and value_ok(text), outcome=outcome, text=text, seconds=took)
            time.sleep(3)
            shot("after-restart", full=True)
            browser.close()
    finally:
        backend.terminate()

    failed = [c for c in checks if not c["ok"]]
    with open(os.path.join(args.out, "report.json"), "w") as f:
        json.dump(checks, f, indent=1, default=str)
    print(f"\n{len(checks) - len(failed)} of {len(checks)} checks passed; screenshots and report in {args.out}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
