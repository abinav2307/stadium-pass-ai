"""Join GoPro's split recordings back into one clip per camera.

GoPro cameras cut long recordings into "chapters" of about 4 GB (roughly every
8 minutes at 4K 60 fps) and name them so the chapter number comes first:

    GX010012.MP4   chapter 01 of recording 0012
    GX020012.MP4   chapter 02 of recording 0012
    GX010013.MP4   chapter 01 of recording 0013   (a different recording)

GH = H.264, GX = H.265; both work. Sorting the names alphabetically mixes
recordings together, so this module groups by recording number and orders by
chapter. Joining is lossless (no re-encode), so it takes seconds, not minutes.
"""

from __future__ import annotations

import re
import tempfile
from pathlib import Path

from .media import _require, _run

CHAPTER_NAME = re.compile(r"^G[HXL](\d{2})(\d{4})\.MP4$", re.IGNORECASE)


def find_recordings(folder: str | Path) -> dict[str, list[Path]]:
    """Group a card's GoPro files into recordings, each with its chapters in order.

    Skips the camera's low-res previews (.LRV) and thumbnails (.THM).

    Args:
        folder: The card's video folder, e.g. E:/DCIM/100GOPRO, or a copy of it.

    Returns:
        Recording number -> its chapter files, chapter 01 first.
    """
    recordings: dict[str, list[tuple[int, Path]]] = {}
    for p in Path(folder).iterdir():
        m = CHAPTER_NAME.match(p.name)
        if m:
            recordings.setdefault(m.group(2), []).append((int(m.group(1)), p))
    return {num: [p for _, p in sorted(chapters)] for num, chapters in sorted(recordings.items())}


def pick_recording(recordings: dict[str, list[Path]], number: str | None = None) -> str:
    """Choose which recording on a card is the shoot.

    Args:
        recordings: Output of `find_recordings`.
        number: Recording number to use, e.g. "0012". None picks the largest,
            which is the shoot if the card also holds short test clips.

    Returns:
        The chosen recording number.

    Raises:
        ValueError: If the card has no GoPro recordings, or not the one asked for.
    """
    if not recordings:
        raise ValueError("No GoPro recordings (GH/GX....MP4) found in that folder")
    if number is not None:
        number = number.zfill(4)
        if number not in recordings:
            raise ValueError(f"No recording {number}; found {sorted(recordings)}")
        return number
    return max(recordings, key=lambda n: sum(p.stat().st_size for p in recordings[n]))


def join_chapters(chapters: list[str | Path], out_path: str | Path) -> Path:
    """Join chapter files into one continuous clip without re-encoding.

    Keeps the video and sound; drops GoPro's sensor-data and timecode tracks,
    which can't be joined this way and aren't needed (sync uses sound and the flash).

    Args:
        chapters: Chapter files in order.
        out_path: Joined .mp4 to write.

    Returns:
        The joined file.
    """
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        listing = Path(tmp) / "chapters.txt"
        lines = []
        for c in chapters:
            path = str(Path(c).resolve()).replace("\\", "/").replace("'", r"'\''")
            lines.append(f"file '{path}'")
        listing.write_text("\n".join(lines) + "\n", encoding="utf-8")
        _run([_require("ffmpeg"), "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(listing),
              "-map", "0:v:0", "-map", "0:a:0?", "-c", "copy", "-movflags", "+faststart", str(out)])
    return out
