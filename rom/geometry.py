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
