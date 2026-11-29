"""Thin wrappers around ffmpeg and ffprobe that return numpy arrays.

Keeping every call to the ffmpeg command line in one file means the rest of
the pipeline is plain array code that is easy to test.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np


def _require(tool: str) -> str:
    """Find an executable on the PATH.

    Args:
        tool: Executable name, e.g. "ffmpeg".

    Returns:
        The full path to the executable.

    Raises:
        RuntimeError: If it isn't installed, with a hint on how to install it.
    """
    path = shutil.which(tool)
    if not path:
        raise RuntimeError(f"{tool} not found. Install ffmpeg (winget install ffmpeg) and reopen the terminal.")
    return path


def _run(cmd: list[str]) -> bytes:
    """Run a command and return its standard output.

    Args:
        cmd: The command and its arguments.

    Returns:
        Raw bytes written to standard output.

    Raises:
        RuntimeError: If the command fails; includes the end of its error output.
    """
    r = subprocess.run(cmd, capture_output=True)
    if r.returncode != 0:
        raise RuntimeError(f"{Path(cmd[0]).name} failed: {r.stderr.decode(errors='replace')[-800:]}")
    return r.stdout


@dataclass
class ClipInfo:
    """What we need to know about one camera's clip.

    Attributes:
        path: The video file.
        duration: Length in seconds.
        fps: Frames per second, e.g. 29.97.
        width: Frame width in pixels, after any rotation the camera recorded.
        height: Frame height in pixels.
        timecode: Start timecode stamped by the camera ("HH:MM:SS:FF"), or None.
        has_audio: Whether the clip has a sound track (needed for clap sync).
    """

    path: Path
    duration: float
    fps: float
    width: int
    height: int
    timecode: str | None
    has_audio: bool


def probe(path: str | Path) -> ClipInfo:
    """Read a clip's length, frame rate, size and timecode with ffprobe.

    Args:
        path: Video file.

    Returns:
        A ClipInfo for the clip.

    Raises:
        RuntimeError: If ffprobe is missing or the file has no video stream.
    """
    out = _run([
        _require("ffprobe"), "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path),
    ])
    meta = json.loads(out)
    video = next((s for s in meta["streams"] if s["codec_type"] == "video"), None)
    if video is None:
        raise RuntimeError(f"{path} has no video stream")
    num, den = (int(x) for x in video["r_frame_rate"].split("/"))
    w, h = int(video["width"]), int(video["height"])
    rotation = 0
    for sd in video.get("side_data_list", []):
        rotation = int(sd.get("rotation", rotation))
    if abs(rotation) in (90, 270):
        w, h = h, w
    tags = {**meta.get("format", {}).get("tags", {}), **video.get("tags", {})}
    return ClipInfo(
        path=Path(path),
        duration=float(meta["format"]["duration"]),
        fps=num / den,
        width=w,
        height=h,
        timecode=tags.get("timecode"),
        has_audio=any(s["codec_type"] == "audio" for s in meta["streams"]),
    )


def timecode_seconds(tc: str, fps: float) -> float:
    """Convert a camera timecode such as "10:32:05:12" to seconds since midnight.

    Args:
        tc: Timecode "HH:MM:SS:FF"; a ";" before the frames (drop-frame) is accepted.
        fps: The clip's frame rate, used for the frames field.

    Returns:
        Seconds as a float.
    """
    hh, mm, ss, ff = (int(x) for x in tc.replace(";", ":").split(":"))
    return hh * 3600 + mm * 60 + ss + ff / round(fps)


def read_audio(path: str | Path, rate: int = 16000, start: float = 0.0,
               duration: float | None = None) -> np.ndarray:
    """Decode a clip's sound to a mono float array.

    Args:
        path: Video file.
        rate: Samples per second to resample to. 16 kHz is plenty for finding claps.
        start: Where to start, in seconds.
        duration: How much to read, in seconds; None reads to the end.

    Returns:
        1-D float32 array of samples in the range -1 to 1.
    """
    cmd = [_require("ffmpeg"), "-v", "error", "-ss", f"{start:.3f}"]
    if duration is not None:
        cmd += ["-t", f"{duration:.3f}"]
    cmd += ["-i", str(path), "-vn", "-ac", "1", "-ar", str(rate), "-f", "f32le", "-"]
    return np.frombuffer(_run(cmd), dtype=np.float32).copy()


def read_brightness(path: str | Path, start: float = 0.0, duration: float | None = None,
                    size: tuple[int, int] = (64, 36)) -> np.ndarray:
    """Average brightness of every frame, from tiny grayscale thumbnails.

    Used to find the phone-flash frame in each camera. Shrinking every frame to
    64x36 makes this fast even for long clips.

    Args:
        path: Video file.
        start: Where to start, in seconds.
        duration: How much to read, in seconds; None reads to the end.
        size: Thumbnail size (width, height).

    Returns:
        1-D float array, one mean brightness (0-255) per frame.
    """
    w, h = size
    cmd = [_require("ffmpeg"), "-v", "error", "-ss", f"{start:.3f}"]
    if duration is not None:
        cmd += ["-t", f"{duration:.3f}"]
    cmd += ["-i", str(path), "-an", "-vf", f"scale={w}:{h},format=gray", "-f", "rawvideo", "-"]
    raw = np.frombuffer(_run(cmd), dtype=np.uint8)
    return raw.reshape(-1, w * h).mean(axis=1)


def read_frames(path: str | Path, start: float, count: int, size: tuple[int, int]) -> np.ndarray:
    """Decode a run of frames as RGB arrays.

    Args:
        path: Video file.
        start: Time of the first frame, in seconds.
        count: Number of frames to read.
        size: Output size (width, height).

    Returns:
        uint8 array of shape (count, height, width, 3). May hold fewer frames
        if the clip ends first.
    """
    w, h = size
    raw = _run([
        _require("ffmpeg"), "-v", "error", "-i", str(path), "-ss", f"{start:.4f}",
        "-frames:v", str(count), "-an", "-vf", f"scale={w}:{h}:flags=area",
        "-pix_fmt", "rgb24", "-f", "rawvideo", "-",
    ])
    return np.frombuffer(raw, dtype=np.uint8).reshape(-1, h, w, 3)


def camera_clips(paths: list[str | Path]) -> dict[str, str]:
    """Name each clip by the camera it came from.

    Uses a "cam01"-style name in the file name if there is one (rename the
    files that way after the shoot); otherwise numbers them in sorted order.

    Args:
        paths: Clip files.

    Returns:
        Camera name -> clip path, sorted by name.
    """
    named = {}
    for i, p in enumerate(map(Path, paths), start=1):
        m = re.search(r"cam\s*0*(\d+)", p.stem, re.IGNORECASE)
        named[f"cam{int(m.group(1)) if m else i:02d}"] = str(p)
    return dict(sorted(named.items()))
