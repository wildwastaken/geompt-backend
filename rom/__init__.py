"""Range-of-motion measurement core.

Pure Python + NumPy. Nothing in this package imports Flask, Socket.IO,
OpenCV or MediaPipe, so it can be unit-tested and replayed offline.
"""

from .capture import CaptureConfig, Phase, RomCapture
from .events import CaptureEvent, EventType
from .filters import RollingMedian
from .geometry import MIN_SEGMENT_RATIO, angle_from_horizontal, is_foreshortened, joint_angle
from .legacy import LegacyCapture

__all__ = [
    "MIN_SEGMENT_RATIO",
    "CaptureConfig",
    "CaptureEvent",
    "EventType",
    "LegacyCapture",
    "Phase",
    "RollingMedian",
    "RomCapture",
    "angle_from_horizontal",
    "is_foreshortened",
    "joint_angle",
]
