"""Camera paths over time: a fixed seat for a whole play, or a bullet-time move between seats.

A seat view of a moving play is one camera that stays put while the scene
changes underneath it. A bullet-time shot freezes (or slows) the play while
the camera swings from one seat to another, which makes the 3D obvious.
"""

from __future__ import annotations

import numpy as np

from .align import Similarity
from .seats import CourtPose

UP = np.array([0.0, 0.0, 1.0])


def smoothstep(s: np.ndarray) -> np.ndarray:
    """Ease in and out: slow at both ends, fastest in the middle.

    Args:
        s: Values from 0 to 1.

    Returns:
        Eased values from 0 to 1.
    """
    s = np.clip(s, 0.0, 1.0)
    return s * s * (3 - 2 * s)


def fixed_seat_path(pose: CourtPose, sim: Similarity, name: str, n_frames: int) -> list[dict]:
    """The same seat camera, repeated for every frame of a play.

    Args:
        pose: The seat, in court coordinates.
        sim: Court-to-scan transform.
        name: Camera name prefix.
        n_frames: Frames in the play.

    Returns:
        One camera dictionary per frame ({"name", "eye", "target", "up"}, scan coordinates).
    """
    eye = sim.apply_point(pose.eye).tolist()
    target = sim.apply_point(pose.target).tolist()
    up = sim.apply_direction(UP).tolist()
    return [{"name": f"{name}_{i:06d}", "eye": eye, "target": target, "up": up} for i in range(n_frames)]


def bullet_time_path(a: CourtPose, b: CourtPose, sim: Similarity, n_frames: int,
                     lift_m: float = 0.5, name: str = "bullet") -> list[dict]:
    """Swing the camera around the action from seat `a` to seat `b`.

    The camera circles the point both seats look at, rather than cutting
    straight across the court, so the subject stays centred. Distance and
    height blend between the two seats, with a small rise mid-move.

    Args:
        a: Starting seat.
        b: Ending seat.
        sim: Court-to-scan transform.
        n_frames: Frames in the move; 60-90 at 30 fps is a 2-3 second swing.
        lift_m: Extra height at the middle of the move, in meters.
        name: Camera name prefix.

    Returns:
        One camera dictionary per frame, in scan coordinates.

    Raises:
        ValueError: If n_frames is less than 2.
    """
    if n_frames < 2:
        raise ValueError("A move needs at least 2 frames")
    ea, eb = np.asarray(a.eye, float), np.asarray(b.eye, float)
    ta, tb = np.asarray(a.target, float), np.asarray(b.target, float)
    pivot = (ta + tb) / 2
    ra, rb = ea[:2] - pivot[:2], eb[:2] - pivot[:2]
    ang_a, ang_b = np.arctan2(ra[1], ra[0]), np.arctan2(rb[1], rb[0])
    d_ang = (ang_b - ang_a + np.pi) % (2 * np.pi) - np.pi  # shortest way round
    up = sim.apply_direction(UP).tolist()
    cams = []
    for i, s in enumerate(smoothstep(np.linspace(0, 1, n_frames))):
        ang = ang_a + s * d_ang
        radius = (1 - s) * np.linalg.norm(ra) + s * np.linalg.norm(rb)
        z = (1 - s) * ea[2] + s * eb[2] + lift_m * np.sin(np.pi * s)
        eye = np.array([pivot[0] + radius * np.cos(ang), pivot[1] + radius * np.sin(ang), z])
        target = (1 - s) * ta + s * tb
        cams.append({"name": f"{name}_{i:06d}", "eye": sim.apply_point(eye).tolist(),
                     "target": sim.apply_point(target).tolist(), "up": up})
    return cams
