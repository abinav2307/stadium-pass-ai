"""Cut a synced take into per-camera frames, and pull still frames for calibration.

Output layout for one take:

    <out>/frames/cam01/000000.jpg ...   the play, one folder per camera, frame k = same instant
    <out>/plates/cam01.png ...          each camera's empty court (median of many frames)
    <out>/manifest.json                 offsets, timing error per camera, frame list
"""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from .media import _require, _run, probe, read_frames
from .sync import SyncReport


def output_size(width: int, src_w: int, src_h: int) -> tuple[int, int]:
    """Scale a frame size to a target width, keeping the aspect ratio and even numbers.

    Args:
        width: Target width in pixels.
        src_w: Source width.
        src_h: Source height.

    Returns:
        (width, height), both even (video encoders and some trainers require it).
    """
    h = int(round(src_h * width / src_w / 2)) * 2
    return width - width % 2, h


def nearest_frame_start(t: float, fps: float) -> tuple[float, float]:
    """Choose the frame closest to a moment and report how far off it is.

    Args:
        t: Desired time in the clip, seconds.
        fps: Clip frame rate.

    Returns:
        (seek time that lands on the nearest frame, timing error in seconds).
        The error is under half a frame, so at most 17 ms at 30 fps.
    """
    idx = round(t * fps)
    return idx / fps, idx / fps - t


def extract_take(report: SyncReport, start_s: float, duration_s: float, out_dir: str | Path,
                 width: int = 1440, image_format: str = "jpg", cameras: list[str] | None = None) -> dict:
    """Write the same stretch of time from every camera as numbered frames.

    Args:
        report: Offsets from `sync.sync_clips`.
        start_s: Start of the play, in the reference camera's time.
        duration_s: Length of the play in seconds; 8-12 s is a good first target.
        out_dir: Folder for this take.
        width: Output width. 1440 keeps 4:3 footage at 1440x1080, fast to train.
        image_format: "jpg" (smaller, default) or "png" (lossless, ~5x larger).
        cameras: Subset of camera names; default all.

    Returns:
        The manifest written to manifest.json.

    Raises:
        ValueError: If a camera's clip doesn't cover the requested stretch.
    """
    out = Path(out_dir)
    chosen = [c for c in report.cameras if cameras is None or c.name in cameras]
    manifest = {"start_s": start_s, "duration_s": duration_s, "reference": report.reference,
                "width": width, "cameras": {}}
    counts = []
    for cam in chosen:
        info = probe(cam.path)
        t = start_s + cam.offset_s
        if t < 0 or t + duration_s > info.duration:
            raise ValueError(f"{cam.name}: the take runs outside its clip ({t:.2f}s to {t + duration_s:.2f}s "
                             f"of {info.duration:.1f}s). Pick a later start or a shorter take.")
        seek, error = nearest_frame_start(t, info.fps)
        size = output_size(width, info.width, info.height)
        n = int(round(duration_s * info.fps))
        folder = out / "frames" / cam.name
        folder.mkdir(parents=True, exist_ok=True)
        quality = ["-q:v", "2"] if image_format == "jpg" else []
        # Seeking after -i decodes from the start: slower but frame-exact. Nudge back
        # half a frame so rounding lands on `seek`, not the frame after it.
        _run([_require("ffmpeg"), "-v", "error", "-y", "-i", cam.path, "-ss", f"{max(0.0, seek - 0.5 / info.fps):.5f}",
              "-frames:v", str(n), "-an", "-vf", f"scale={size[0]}:{size[1]}:flags=lanczos",
              *quality, "-start_number", "0", str(folder / f"%06d.{image_format}")])
        written = len(list(folder.glob(f"*.{image_format}")))
        counts.append(written)
        manifest["cameras"][cam.name] = {
            "clip": cam.path, "clip_start_s": round(seek, 5), "timing_error_ms": round(error * 1000, 2),
            "fps": info.fps, "size": list(size), "frames": written,
        }
    manifest["frames"] = min(counts) if counts else 0
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def median_plate(frames: np.ndarray) -> np.ndarray:
    """Combine frames of the empty court into one clean image.

    The per-pixel median removes sensor noise and anything that passes
    through briefly (a bird, a leaf), leaving only what stays put.

    Args:
        frames: uint8 array (n, height, width, 3).

    Returns:
        uint8 array (height, width, 3).
    """
    return np.median(frames, axis=0).astype(np.uint8)


def extract_plates(report: SyncReport, start_s: float, duration_s: float, out_dir: str | Path,
                   width: int = 1440, max_frames: int = 45) -> dict[str, str]:
    """Save each camera's empty-court image from a stretch with nobody in view.

    Use the same width as the take so the plate and the frames line up pixel for pixel.

    Args:
        report: Offsets from `sync.sync_clips`.
        start_s: Start of the empty stretch, in reference time.
        duration_s: Its length; 2-5 s is plenty.
        out_dir: Folder for this take; plates go in <out_dir>/plates.
        width: Output width.
        max_frames: Cap on frames combined per camera.

    Returns:
        Camera name -> plate path.
    """
    folder = Path(out_dir) / "plates"
    folder.mkdir(parents=True, exist_ok=True)
    paths = {}
    for cam in report.cameras:
        info = probe(cam.path)
        size = output_size(width, info.width, info.height)
        n = min(max_frames, max(1, int(duration_s * info.fps)))
        frames = read_frames(cam.path, start_s + cam.offset_s, n, size)
        if len(frames) == 0:
            raise ValueError(f"{cam.name}: no frames at {start_s + cam.offset_s:.2f}s")
        p = folder / f"{cam.name}.png"
        Image.fromarray(median_plate(frames)).save(p)
        paths[cam.name] = str(p)
    return paths


def sharpness(gray: np.ndarray) -> float:
    """Score how sharp an image is: blurry frames score low.

    The variance of the Laplacian (a second-derivative filter) is high when an
    image has crisp edges and low when motion blur smears them.

    Args:
        gray: 2-D float or uint8 grayscale image.

    Returns:
        Sharpness score; only meaningful compared with frames from the same clip.
    """
    g = gray.astype(np.float32)
    lap = -4 * g[1:-1, 1:-1] + g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:]
    return float(lap.var())


def select_sharp(scores: list[float], group: int = 2, keep_fraction: float = 0.85) -> list[int]:
    """Choose which walk-around frames to keep.

    First keeps the sharpest frame of each consecutive group (so coverage stays
    even along the walk), then drops the blurriest of those overall.

    Args:
        scores: Sharpness per candidate frame, in time order.
        group: Candidates per kept frame.
        keep_fraction: Share of the group winners to keep.

    Returns:
        Indices into `scores` of the frames to keep, in time order.
    """
    winners = []
    for i in range(0, len(scores), group):
        block = scores[i: i + group]
        winners.append(i + int(np.argmax(block)))
    if not winners:
        return []
    cutoff = np.quantile([scores[i] for i in winners], 1 - keep_fraction)
    return [i for i in winners if scores[i] >= cutoff]


def extract_walkaround(clips: list[str | Path], out_dir: str | Path, every_s: float = 0.4,
                       width: int = 1920, keep_fraction: float = 0.85) -> list[str]:
    """Pull sharp still frames from the handheld walk-around clip(s) for calibration.

    Takes two candidates per `every_s` seconds, keeps the sharper one, then
    drops the blurriest 15%. A 3-minute walk gives about 380 images.

    Args:
        clips: The walk-around video(s), in the order recorded.
        out_dir: Folder for the stills (e.g. <calib>/images/walk).
        every_s: Time between kept frames, seconds.
        width: Output width; calibration benefits from more pixels than training.
        keep_fraction: Share of frames kept after dropping the blurriest.

    Returns:
        Paths of the frames kept.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    kept = []
    for ci, clip in enumerate(clips):
        info = probe(clip)
        size = output_size(width, info.width, info.height)
        with tempfile.TemporaryDirectory() as tmp:
            _run([_require("ffmpeg"), "-v", "error", "-i", str(clip), "-an",
                  "-vf", f"fps={2 / every_s:.4f},scale={size[0]}:{size[1]}:flags=lanczos",
                  "-q:v", "2", str(Path(tmp) / "%06d.jpg")])
            cands = sorted(Path(tmp).glob("*.jpg"))
            scores = [sharpness(np.asarray(Image.open(p).convert("L").reduce(4))) for p in cands]
            for i in select_sharp(scores, group=2, keep_fraction=keep_fraction):
                dst = out / f"walk{ci:02d}_{i:06d}.jpg"
                shutil.copy(cands[i], dst)
                kept.append(str(dst))
    return kept


def encode_video(frames_dir: str | Path, out_path: str | Path, fps: float = 30.0,
                 pattern: str = "%06d.png", crf: int = 18) -> Path:
    """Turn a folder of numbered frames into an MP4.

    Args:
        frames_dir: Folder of frames named by `pattern`.
        out_path: MP4 to write.
        fps: Playback frame rate.
        pattern: ffmpeg filename pattern of the frames.
        crf: x264 quality; 18 looks visually lossless.

    Returns:
        The MP4 path.
    """
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([_require("ffmpeg"), "-v", "error", "-y", "-framerate", f"{fps}",
                    "-i", str(Path(frames_dir) / pattern), "-c:v", "libx264", "-crf", str(crf),
                    "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)], check=True)
    return out
