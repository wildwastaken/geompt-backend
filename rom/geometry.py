"""Joint-angle geometry.

Pure functions with no OpenCV / MediaPipe imports, so the maths that produces
the number a clinician reads can be unit-tested in milliseconds.
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

# Two landmarks closer than this (in whatever unit the caller uses) do not
# define a limb direction, so no angle is reported.
_MIN_SEGMENT_LENGTH = 1e-9

# Smallest acceptable ratio between the two projected segments around a joint
# (shorter / longer), per joint. Each is roughly half of what a clean side-on
# view shows in the repo's footage: ~0.9 for thigh/shank and upper arm/forearm,
# ~0.5 for upper arm/trunk (MediaPipe places the hip low, so the trunk is long).
# Below it, one segment is more than about 60 degrees out of the image plane.
MIN_SEGMENT_RATIO = {"knee": 0.4, "elbow": 0.4, "shoulder": 0.25}


def joint_angle(
    a: Sequence[float], b: Sequence[float], c: Sequence[float]
) -> Optional[float]:
    """Interior angle at vertex ``b`` between the segments b->a and b->c.

    Returns degrees in [0, 180], or ``None`` when either segment has zero
    length. Works for 2-D (image) or 3-D (world) points.

    The angle is unsigned: 170 degrees of elbow flexion and 170 degrees of
    hyperextension are indistinguishable here. That is fine for the exercises
    GeomPT ships with and is called out in the README as a known limit.
    """
    ba = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    bc = np.asarray(c, dtype=float) - np.asarray(b, dtype=float)
    norm_ba = float(np.linalg.norm(ba))
    norm_bc = float(np.linalg.norm(bc))
    if norm_ba < _MIN_SEGMENT_LENGTH or norm_bc < _MIN_SEGMENT_LENGTH:
        return None
    cosine = float(np.dot(ba, bc)) / (norm_ba * norm_bc)
    # Floating-point error can push the cosine a hair outside [-1, 1].
    cosine = max(-1.0, min(1.0, cosine))
    return float(np.degrees(np.arccos(cosine)))


def is_foreshortened(
    a: Sequence[float], b: Sequence[float], c: Sequence[float], min_ratio: float = 0.4
) -> bool:
    """True when one limb segment is pointing towards (or away from) the camera.

    A 2-D angle is only meaningful while both segments lie roughly in the
    image plane. When the upper arm points at the lens its projection shrinks
    to a few pixels, the "angle" at the elbow becomes noise anywhere between
    0 and 180 degrees, and MediaPipe still reports 0.98 visibility because
    it can see every landmark perfectly well.

    The tell-tale is the ratio of the two projected segment lengths: the real
    ratio around a joint is fixed by anatomy, so a projected ratio far below
    it means one segment has lost most of its length to perspective. Pass the
    joint's threshold from ``MIN_SEGMENT_RATIO``.

    This only catches the gross case. A limb 30 degrees out of plane still
    passes and still reads a few degrees wrong; the real fix for that is a
    required camera view per exercise.
    """
    ba = float(np.linalg.norm(np.asarray(a, dtype=float) - np.asarray(b, dtype=float)))
    bc = float(np.linalg.norm(np.asarray(c, dtype=float) - np.asarray(b, dtype=float)))
    longest = max(ba, bc)
    if longest < _MIN_SEGMENT_LENGTH:
        return True
    return min(ba, bc) / longest < min_ratio


def angle_from_horizontal(
    vertex: Sequence[float], end: Sequence[float], toward_positive_x: bool = True
) -> Optional[float]:
    """Angle between the segment vertex->end and a horizontal ray from ``vertex``.

    Used for the "elbow-horizontal" (rotator-cuff external rotation) exercise,
    where the forearm is measured against the horizon instead of a third joint.
    ``toward_positive_x`` picks which way the reference ray points, so the
    measurement can be mirrored for the other arm.
    """
    reference = [vertex[0] + (1.0 if toward_positive_x else -1.0), vertex[1]]
    return joint_angle(end, vertex, reference)
