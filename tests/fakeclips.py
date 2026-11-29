"""Generate small fake camera clips with known claps, dribbles and a flash.

Used by the capture tests so they run anywhere ffmpeg is installed, with no
real footage. Each clip is the same "session" as seen by a camera that
started recording at a different moment.
"""

from __future__ import annotations

import subprocess
import wave
from pathlib import Path

import numpy as np

RATE = 48000
FPS = 30


def _write_wav(path: Path, samples: np.ndarray) -> None:
    """Save mono float samples as a 16-bit WAV file.

    Args:
        path: Output file.
        samples: Mono samples in -1..1.
    """
    pcm = (np.clip(samples, -1, 1) * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(pcm.tobytes())


def make_clip(path: Path, start_s: float, length_s: float, events_s: list[float],
              flash_s: float, delay_s: float = 0.0, seed: int = 0, size=(160, 90),
              timecode: str | None = None) -> Path:
    """Write one fake camera clip.

    Args:
        path: Output .mp4 file.
        start_s: Session time at which this camera started recording.
        length_s: Clip length in seconds.
        events_s: Session times of claps/dribbles (sharp clicks in the audio).
        flash_s: Session time of the phone flash (two bright frames).
        delay_s: Extra sound travel time to this camera.
        seed: Random seed for the background noise.
        size: Frame size (width, height).
        timecode: Optional timecode tag, e.g. "10:00:00:00".

    Returns:
        The path written.
    """
    rng = np.random.default_rng(seed)
    n = int(length_s * RATE)
    audio = 0.01 * rng.standard_normal(n)
    for t in events_s:
        i = int(round((t - start_s + delay_s) * RATE))
        if 0 <= i < n - 800:
            audio[i: i + 800] += 0.8 * np.exp(-np.arange(800) / 120.0) * rng.choice([-1, 1], 800)
    wav = path.with_suffix(".wav")
    _write_wav(wav, audio)

    f0 = flash_s - start_s
    w, h = size
    cmd = [
        "ffmpeg", "-v", "error", "-y",
        "-f", "lavfi", "-i", f"color=c=0x404040:s={w}x{h}:r={FPS}:d={length_s}",
        "-i", str(wav),
        "-vf", f"drawbox=x=0:y=0:w={w}:h={h}:color=white:t=fill:enable='between(t,{f0:.4f},{f0 + 1.9 / FPS:.4f})'",
        "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest",
    ]
    if timecode:
        cmd += ["-timecode", timecode]
    cmd.append(str(path))
    subprocess.run(cmd, check=True)
    wav.unlink()
    return path
