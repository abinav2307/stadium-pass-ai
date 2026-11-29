"""Line up the eight tripod clips in time, to a fraction of a frame.

Three independent signals, from most to least precise:

1. Sound. A clap or three dribbles makes sharp spikes in every camera's audio.
   Cross-correlating the clips finds each camera's offset to about 1 ms.
2. Light. A phone flash brightens every camera's picture in the same instant,
   with no travel delay. It pins each offset to the nearest frame and is the
   check on the sound result.
3. Timecode. Each camera stamps a start time. Useful as a sanity check only:
   unsynced clocks drift by seconds.

Sound travels about 343 m/s, so a camera 10 m further from the clap hears it
29 ms late, nearly a frame at 30 fps. Once calibration knows where each camera
stands, `sound_delay_s` removes that error.

Convention: an event at time t in the reference clip appears at time
t + offset in another camera's clip.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from .media import probe, read_audio, read_brightness, timecode_seconds

SPEED_OF_SOUND = 343.0  # m/s at about 20 C; 331 m/s near freezing, close enough for sub-frame sync
AUDIO_RATE = 16000
ENV_RATE = 1000  # onset envelope samples per second: 1 ms resolution


# ---------- signal helpers ----------

def onset_envelope(audio: np.ndarray, rate: int = AUDIO_RATE, env_rate: int = ENV_RATE) -> np.ndarray:
    """Turn raw audio into a curve that spikes at sudden sounds and stays near zero otherwise.

    Steady noise (wind, traffic) is removed by subtracting a 200 ms moving
    average, so only sharp onsets such as a clap or a ball bounce remain.

    Args:
        audio: Mono samples.
        rate: Sample rate of `audio`.
        env_rate: Output samples per second.

    Returns:
        1-D float array at `env_rate`, zero or positive.
    """
    hop = rate // env_rate
    x = np.abs(np.diff(audio, prepend=audio[:1]))  # differencing boosts sharp clicks over low rumble
    n = len(x) // hop
    if n == 0:
        return np.zeros(0)
    env = np.log1p(200.0 * x[: n * hop].reshape(n, hop).max(axis=1))
    k = max(1, int(0.2 * env_rate))
    background = np.convolve(env, np.ones(k) / k, mode="same")
    return np.clip(env - background, 0.0, None)


def cross_correlate(ref: np.ndarray, other: np.ndarray, max_lag: int | None = None) -> tuple[float, float]:
    """Find the shift that best lines `other` up with `ref`.

    Uses the FFT, so whole clips correlate in well under a second.

    Args:
        ref: Reference signal.
        other: Signal to align.
        max_lag: Largest shift to consider, in samples, either direction. None = any.

    Returns:
        (lag, confidence). `lag` is in samples, refined below one sample by a
        parabola through the peak: an event at index i in `ref` is at i + lag in
        `other`. `confidence` is the peak divided by the best peak more than
        50 samples away; above about 2 means one clear match.
    """
    a = (ref - ref.mean()) / (ref.std() + 1e-9)
    b = (other - other.mean()) / (other.std() + 1e-9)
    n = len(a) + len(b) - 1
    size = 1 << (n - 1).bit_length()
    c = np.fft.irfft(np.conj(np.fft.rfft(a, size)) * np.fft.rfft(b, size), size)
    lags = np.arange(size)
    lags[lags >= size // 2] -= size  # wrap negative lags
    if max_lag is not None:
        keep = np.abs(lags) <= max_lag
        c, lags = c[keep], lags[keep]
    order = np.argsort(lags)
    c, lags = c[order], lags[order]
    i = int(np.argmax(c))
    frac = 0.0
    if 0 < i < len(c) - 1:
        y0, y1, y2 = c[i - 1], c[i], c[i + 1]
        denom = y0 - 2 * y1 + y2
        if abs(denom) > 1e-12:
            frac = 0.5 * (y0 - y2) / denom
    others = c[np.abs(lags - lags[i]) > 50]
    second = others.max() if len(others) else 0.0
    confidence = float(c[i] / second) if second > 0 else float("inf")
    return float(lags[i] + frac), confidence


def find_events(onset: np.ndarray, env_rate: int = ENV_RATE, count: int = 3,
                min_gap_s: float = 0.15) -> list[float]:
    """Pick the strongest separate spikes, e.g. a clap or three dribbles.

    Args:
        onset: Output of `onset_envelope`.
        env_rate: Samples per second of `onset`.
        count: How many events to return.
        min_gap_s: Spikes closer than this count as the same event (echoes, ringing).

    Returns:
        Event times in seconds, sorted earliest first.
    """
    gap = int(min_gap_s * env_rate)
    work = onset.copy()
    picks = []
    for _ in range(count):
        i = int(np.argmax(work))
        if work[i] <= 0:
            break
        picks.append(i / env_rate)
        work[max(0, i - gap): i + gap + 1] = 0
    return sorted(picks)


def flash_frame(brightness: np.ndarray) -> tuple[int, float]:
    """Find the frame where the picture brightens most suddenly.

    Args:
        brightness: Mean brightness per frame, from `media.read_brightness`.

    Returns:
        (frame index of the jump, jump size divided by typical frame-to-frame
        change). A real flash usually scores above 6; daylight flashes are weaker.
    """
    jumps = np.diff(brightness, prepend=brightness[:1])
    i = int(np.argmax(jumps))
    typical = np.median(np.abs(jumps)) + 0.25
    return i, float(jumps[i] / typical)


def sound_delay_s(camera_pos, source_pos) -> float:
    """How long a sound takes to reach a camera.

    Args:
        camera_pos: Camera position [x, y, z] in meters (court coordinates).
        source_pos: Where the clap or dribble happened, same coordinates.

    Returns:
        Travel time in seconds.
    """
    d = np.linalg.norm(np.asarray(camera_pos, float) - np.asarray(source_pos, float))
    return float(d / SPEED_OF_SOUND)


# ---------- the sync step ----------

@dataclass
class CameraSync:
    """One camera's result.

    Attributes:
        name: Camera name, e.g. "cam03".
        path: Its clip.
        fps: Its frame rate.
        offset_s: Final offset to use (sound, corrected for travel time when known).
        audio_offset_s: Raw offset from sound.
        audio_confidence: Peak sharpness of the sound match; above 2 is good.
        event_spread_ms: How much the separate claps/dribbles disagree; under 2 ms is good.
        sound_delay_correction_s: Travel-time correction applied, 0 if positions unknown.
        flash_offset_s: Offset from the flash, or None if no clear flash.
        flash_strength: How clear the flash was.
        timecode_offset_s: Offset from timecodes, or None.
        status: "ok", or "check" with the reason in `notes`.
        notes: Human-readable warnings.
    """

    name: str
    path: str
    fps: float
    offset_s: float
    audio_offset_s: float
    audio_confidence: float
    event_spread_ms: float
    sound_delay_correction_s: float = 0.0
    flash_offset_s: float | None = None
    flash_strength: float | None = None
    timecode_offset_s: float | None = None
    status: str = "ok"
    notes: list[str] = field(default_factory=list)


@dataclass
class SyncReport:
    """Offsets for every camera, relative to the reference camera.

    Attributes:
        reference: Name of the reference camera (offset 0).
        events_s: Sync event times found in the reference clip (claps/dribbles).
        flash_s: Flash time in the reference clip, or None.
        cameras: One CameraSync per camera, reference included.
    """

    reference: str
    events_s: list[float]
    flash_s: float | None
    cameras: list[CameraSync]

    def to_dict(self) -> dict:
        """Return the report as plain data for JSON."""
        return asdict(self)

    def save(self, path: str | Path) -> Path:
        """Write the report as JSON.

        Args:
            path: Output file.

        Returns:
            The path written.
        """
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return p

    @classmethod
    def load(cls, path: str | Path) -> "SyncReport":
        """Read a report written by `save`.

        Args:
            path: JSON file.

        Returns:
            The report.
        """
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        d["cameras"] = [CameraSync(**c) for c in d["cameras"]]
        return cls(**d)

    def offset(self, name: str) -> float:
        """Offset for one camera by name.

        Args:
            name: Camera name.

        Returns:
            Offset in seconds.

        Raises:
            KeyError: If no camera has that name.
        """
        for c in self.cameras:
            if c.name == name:
                return c.offset_s
        raise KeyError(name)


def _refine_event(onset: np.ndarray, guess_s: float, window_s: float = 0.06) -> float | None:
    """Find the exact time of a spike near where we expect it.

    Args:
        onset: Onset envelope at ENV_RATE.
        guess_s: Expected time in seconds.
        window_s: How far either side to look.

    Returns:
        The spike's time in seconds, or None if the window is outside the clip.
    """
    lo = max(0, int((guess_s - window_s) * ENV_RATE))
    hi = min(len(onset), int((guess_s + window_s) * ENV_RATE) + 1)
    if hi - lo < 3:
        return None
    i = lo + int(np.argmax(onset[lo:hi]))
    frac = 0.0
    if 0 < i < len(onset) - 1:
        y0, y1, y2 = onset[i - 1], onset[i], onset[i + 1]
        d = y0 - 2 * y1 + y2
        if abs(d) > 1e-12:
            frac = 0.5 * (y0 - y2) / d
    return (i + frac) / ENV_RATE


def sync_clips(clips: dict[str, str | Path], reference: str | None = None,
               search: tuple[float, float] = (0.0, 90.0), events: int = 3,
               camera_positions: dict[str, list[float]] | None = None,
               source_pos: list[float] | None = None,
               flash_window_s: float = 4.0, max_offset_s: float = 600.0) -> SyncReport:
    """Work out every camera's time offset from its sound, flash and timecode.

    Args:
        clips: Camera name -> clip path, e.g. {"cam01": "C:/shoot/cam01.MP4", ...}.
        reference: Camera everything is measured against; defaults to the first.
        search: Part of the reference clip (start, end seconds) holding the clap,
            flash and dribbles. Keeps loud moments later in the session from
            being mistaken for the sync.
        events: How many claps/dribbles to look for (3 for "three dribbles").
        camera_positions: Camera name -> [x, y, z] in court meters, from
            calibration. With `source_pos`, removes the sound travel time.
        source_pos: Where the clap/dribbles happened, court meters, e.g. the
            free-throw line [8.93 - 4.6, 0, 1.0].
        flash_window_s: How far either side of the clap to look for the flash.
        max_offset_s: Largest start-time difference between cameras to consider.

    Returns:
        A SyncReport. Check any camera whose status is "check".

    Raises:
        ValueError: If a clip has no audio, or the reference has no clear events.
    """
    names = list(clips)
    reference = reference or names[0]
    infos = {n: probe(p) for n, p in clips.items()}
    for n, info in infos.items():
        if not info.has_audio:
            raise ValueError(f"{n} has no sound track; clap sync needs audio (check the camera's mic settings)")

    onsets = {n: onset_envelope(read_audio(p)) for n, p in clips.items()}
    ref_on = onsets[reference]
    s0, s1 = (int(t * ENV_RATE) for t in search)
    window = np.zeros_like(ref_on)
    window[s0:s1] = ref_on[s0:s1]
    ref_events = find_events(window, count=events)
    if not ref_events:
        raise ValueError(f"No clap or dribble found in {reference} between {search[0]} and {search[1]} s")

    # Flash in the reference, searched around the first sync event.
    ref_info = infos[reference]
    f_start = max(0.0, ref_events[0] - flash_window_s)
    ref_bright = read_brightness(clips[reference], f_start, 2 * flash_window_s)
    rf_idx, rf_strength = flash_frame(ref_bright)
    ref_flash = f_start + rf_idx / ref_info.fps if rf_strength >= 4 else None

    ref_tc = timecode_seconds(ref_info.timecode, ref_info.fps) if ref_info.timecode else None
    ref_delay = (sound_delay_s(camera_positions[reference], source_pos)
                 if camera_positions and source_pos else 0.0)

    results = []
    for n in names:
        info = infos[n]
        notes: list[str] = []
        if n == reference:
            lag, conf, spread, audio_off = 0.0, float("inf"), 0.0, 0.0
        else:
            # Only correlate the sync part of the reference, so the match is driven by the clap.
            lag, conf = cross_correlate(window, onsets[n], max_lag=int(max_offset_s * ENV_RATE))
            coarse = lag / ENV_RATE
            precise = []
            for t in ref_events:
                hit = _refine_event(onsets[n], t + coarse)
                if hit is not None:
                    precise.append(hit - t)
            audio_off = float(np.median(precise)) if precise else coarse
            spread = float((max(precise) - min(precise)) * 1000) if len(precise) > 1 else 0.0
            if conf < 1.5:
                notes.append(f"weak sound match (confidence {conf:.1f}); was the clap loud enough?")
            if spread > 3.0:
                notes.append(f"claps/dribbles disagree by {spread:.1f} ms")

        correction = 0.0
        if camera_positions and source_pos and n in camera_positions:
            correction = sound_delay_s(camera_positions[n], source_pos) - ref_delay
        offset = audio_off - correction

        flash_off = flash_str = None
        if ref_flash is not None:
            guess = ref_flash + offset
            start = max(0.0, guess - 1.0)
            bright = read_brightness(clips[n], start, 2.0)
            idx, strength = flash_frame(bright)
            if strength >= 4:
                flash_off = start + idx / info.fps - ref_flash
                flash_str = strength
                tolerance = 1.5 / info.fps
                if abs(flash_off - offset) > tolerance:
                    notes.append(f"flash says {flash_off:+.3f} s but sound says {offset:+.3f} s")
            else:
                notes.append("no clear flash seen by this camera")

        tc_off = None
        if ref_tc is not None and info.timecode:
            tc_off = ref_tc - timecode_seconds(info.timecode, info.fps)
            if abs(tc_off - offset) > 1.0:
                notes.append(f"timecode is {tc_off - offset:+.2f} s off (clocks not synced; sound is used)")

        status = "check" if any(not s.startswith("timecode") and not s.startswith("no clear flash")
                                for s in notes) else "ok"
        results.append(CameraSync(
            name=n, path=str(clips[n]), fps=info.fps, offset_s=round(offset, 5),
            audio_offset_s=round(audio_off, 5), audio_confidence=round(min(conf, 999.0), 2),
            event_spread_ms=round(spread, 2), sound_delay_correction_s=round(correction, 5),
            flash_offset_s=None if flash_off is None else round(flash_off, 4),
            flash_strength=None if flash_str is None else round(flash_str, 1),
            timecode_offset_s=None if tc_off is None else round(tc_off, 3),
            status=status, notes=notes,
        ))
    return SyncReport(reference=reference, events_s=[round(t, 4) for t in ref_events],
                      flash_s=None if ref_flash is None else round(ref_flash, 4), cameras=results)
