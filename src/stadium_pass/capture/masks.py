"""Separate the player from the court by comparing each frame with the empty-court plate.

The tripods never move, so anything that differs from a camera's empty-court
image is the player (or the ball). Training uses these masks to freeze the
court and let only the player's splats change from frame to frame.

Shadows are the main trap: the player's shadow darkens the court without
changing its colour, so darkening counts for less than a change of colour.
If shadows still leak in on a sunny day, swap this step for SAM 2.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image


def _box_blur(x: np.ndarray, r: int) -> np.ndarray:
    """Average each pixel with its neighbours in a (2r+1)-wide square.

    Args:
        x: 2-D float array.
        r: Radius in pixels; 0 returns the input.

    Returns:
        Blurred array, same shape.
    """
    if r <= 0:
        return x
    k = 2 * r + 1
    p = np.pad(x, r, mode="edge")
    c = np.cumsum(np.cumsum(p, axis=0), axis=1)
    c = np.pad(c, ((1, 0), (1, 0)))
    return (c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]) / (k * k)


def _max_filter(m: np.ndarray, r: int) -> np.ndarray:
    """Grow a boolean mask by r pixels in every direction (dilation).

    Args:
        m: 2-D boolean array.
        r: Radius in pixels.

    Returns:
        Grown mask.
    """
    if r <= 0:
        return m
    out = m.copy()
    p = np.pad(m, r)
    h, w = m.shape
    for d in range(2 * r + 1):  # separable: rows, then columns
        out |= p[r: r + h, d: d + w]
    p = np.pad(out, r)
    res = out.copy()
    for d in range(2 * r + 1):
        res |= p[d: d + h, r: r + w]
    return res


def _min_filter(m: np.ndarray, r: int) -> np.ndarray:
    """Shrink a boolean mask by r pixels (erosion).

    Args:
        m: 2-D boolean array.
        r: Radius in pixels.

    Returns:
        Shrunk mask.
    """
    return ~_max_filter(~m, r)


def change_score(frame: np.ndarray, plate: np.ndarray, shadow_weight: float = 0.35) -> np.ndarray:
    """How different each pixel is from the empty court, with shadows played down.

    Args:
        frame: uint8 RGB frame (h, w, 3).
        plate: uint8 RGB empty-court image, same size.
        shadow_weight: How much pure darkening counts (1 = as much as brightening).

    Returns:
        Float array (h, w); roughly 0-255, higher means more change.
    """
    f = frame.astype(np.float32)
    p = plate.astype(np.float32)
    lf, lp = f.mean(axis=2), p.mean(axis=2)
    dl = lf - lp
    lum = np.where(dl < 0, -dl * shadow_weight, dl)
    cf = f / (lf[..., None] + 8.0)
    cp = p / (lp[..., None] + 8.0)
    chroma = np.abs(cf - cp).max(axis=2) * 255.0
    return np.maximum(lum, chroma)


def foreground_mask(frame: np.ndarray, plate: np.ndarray, threshold: float = 30.0,
                    blur: int = 2, clean: int = 2, grow: int = 6) -> np.ndarray:
    """Mask of the player in one frame.

    Args:
        frame: uint8 RGB frame.
        plate: uint8 RGB empty-court image from the same camera, same size.
        threshold: Change score above which a pixel counts as player.
        blur: Smoothing radius before thresholding; suppresses sensor noise.
        clean: Radius for removing specks and filling small holes.
        grow: Extra margin around the player, in pixels. Generous is safer:
            a sliver of court in the mask costs little; a cut-off hand costs a lot.

    Returns:
        Boolean array (h, w), True on the player.

    Raises:
        ValueError: If the frame and plate sizes differ.
    """
    if frame.shape != plate.shape:
        raise ValueError(f"frame {frame.shape} and plate {plate.shape} differ; extract both at the same width")
    m = _box_blur(change_score(frame, plate), blur) > threshold
    m = _max_filter(_min_filter(m, clean), clean)  # opening: drop specks
    m = _min_filter(_max_filter(m, clean), clean)  # closing: fill pinholes
    return _max_filter(m, grow)


def write_masks(take_dir: str | Path, threshold: float = 30.0, grow: int = 6,
                image_format: str = "jpg") -> dict[str, int]:
    """Make masks for every frame of a take, plus a preview per camera.

    Reads <take>/frames/camXX/*.jpg and <take>/plates/camXX.png; writes
    <take>/masks/camXX/000000.png (white = player) and <take>/masks/preview_camXX.jpg.

    Args:
        take_dir: Folder written by `frames.extract_take` and `frames.extract_plates`.
        threshold: See `foreground_mask`.
        grow: See `foreground_mask`.
        image_format: Extension of the extracted frames.

    Returns:
        Camera name -> number of masks written.

    Raises:
        FileNotFoundError: If a camera has frames but no plate.
    """
    take = Path(take_dir)
    counts = {}
    for cam_dir in sorted((take / "frames").iterdir()):
        plate_path = take / "plates" / f"{cam_dir.name}.png"
        if not plate_path.exists():
            raise FileNotFoundError(f"No empty-court plate for {cam_dir.name}; run the plates step first")
        plate = np.asarray(Image.open(plate_path).convert("RGB"))
        out = take / "masks" / cam_dir.name
        out.mkdir(parents=True, exist_ok=True)
        frames = sorted(cam_dir.glob(f"*.{image_format}"))
        for i, fp in enumerate(frames):
            frame = np.asarray(Image.open(fp).convert("RGB"))
            m = foreground_mask(frame, plate, threshold=threshold, grow=grow)
            Image.fromarray((m * 255).astype(np.uint8)).save(out / f"{fp.stem}.png")
            if i == len(frames) // 2:
                tint = frame.copy()
                tint[m] = (0.5 * tint[m] + 0.5 * np.array([255, 0, 160])).astype(np.uint8)
                Image.fromarray(tint).save(take / "masks" / f"preview_{cam_dir.name}.jpg", quality=88)
        counts[cam_dir.name] = len(frames)
    return counts
