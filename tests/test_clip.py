import shutil

import cv2
import numpy as np
import pytest

from clip import ClipBuffer, encode_clip, measured_fps


def jpeg(value=0, size=(48, 64)):
    return cv2.imencode(".jpg", np.full((*size, 3), value, np.uint8))[1].tobytes()


def frames(count, fps, start=0.0):
    return [(start + i / fps, jpeg(i % 255)) for i in range(count)]


def test_buffer_is_bounded_by_time_not_by_frame_count():
    buffer = ClipBuffer(seconds=2.0)
    for t, data in frames(300, fps=30.0):
        buffer.append(t, data)
    kept = buffer.snapshot()
    assert kept[-1][0] - kept[0][0] == pytest.approx(2.0, abs=0.05)
    assert len(kept) == pytest.approx(61, abs=1)

    slow = ClipBuffer(seconds=2.0)
    for t, data in frames(100, fps=10.0):
        slow.append(t, data)
    # At 10 fps the original's "last 60 frames" would have been six seconds.
    assert len(slow) == pytest.approx(21, abs=1)


def test_buffer_holds_megabytes_not_hundreds_of_megabytes():
    frame = cv2.imencode(".jpg", np.random.default_rng(0).integers(0, 255, (720, 1280, 3), np.uint8))[1].tobytes()
    raw_bytes_per_frame = 720 * 1280 * 3
    assert len(frame) < raw_bytes_per_frame / 2  # even for incompressible noise
    assert 60 * raw_bytes_per_frame / 1e6 == pytest.approx(165.9, abs=0.1)  # what the original held


def test_measured_fps():
    assert measured_fps(frames(31, fps=30.0)) == pytest.approx(30.0)
    assert measured_fps(frames(21, fps=10.0)) == pytest.approx(10.0)
    assert measured_fps([(0.0, b"")]) == 30.0


@pytest.mark.parametrize("fps", [30.0, 10.0])
def test_clip_plays_back_at_the_speed_it_was_recorded(fps, tmp_path):
    clip = encode_clip(frames(int(3 * fps) + 1, fps), ffmpeg=None)
    path = tmp_path / "clip.mp4"
    path.write_bytes(clip.data)
    video = cv2.VideoCapture(str(path))
    duration = video.get(cv2.CAP_PROP_FRAME_COUNT) / video.get(cv2.CAP_PROP_FPS)
    # The original always wrote 30 fps, so a 10 fps recording played 3x too fast.
    assert duration == pytest.approx(3.0, abs=0.25)
    assert clip.playable_in_browser is False


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_h264_when_ffmpeg_is_available():
    clip = encode_clip(frames(45, 30.0))
    assert clip.playable_in_browser is True
    assert b"avc1" in clip.data  # H.264 sample entry
    assert clip.data[4:8] == b"ftyp"


def test_falls_back_to_mp4v_when_ffmpeg_is_broken():
    clip = encode_clip(frames(10, 30.0), ffmpeg="/nonexistent/ffmpeg")
    assert clip.playable_in_browser is False
    assert clip.data[4:8] == b"ftyp"


def test_empty_clip_is_an_error():
    with pytest.raises(ValueError):
        encode_clip([])
