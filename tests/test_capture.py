"""Tests for the capture pipeline: sync, frames, plates, masks, calibration parsing.

They generate small fake camera clips with known start times, claps and a
flash, so they need ffmpeg on the PATH but no real footage.
"""

import shutil
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageFilter

from fakeclips import FPS, make_clip
from stadium_pass.align import Similarity
from stadium_pass.capture import calibrate, frames, gopro, masks
from stadium_pass.capture.media import camera_clips, probe, timecode_seconds
from stadium_pass.capture.sync import SyncReport, sound_delay_s, sync_clips
from stadium_pass.colmap import write_colmap

RIG = Path(__file__).resolve().parents[1] / "data" / "capture_rig.json"

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")

EVENTS = [10.0, 10.55, 11.2]  # three dribbles, session time
LATER_NOISE = [17.0]          # a loud bounce after the sync, which must not confuse it
FLASH = 9.0
STARTS = {"cam01": 0.0, "cam02": 1.2345, "cam03": 2.7}
DELAY = {"cam01": 0.0, "cam02": 0.0, "cam03": 0.02}  # cam03 is 6.9 m further from the clap


@pytest.fixture(scope="module")
def clips(tmp_path_factory):
    """Three fake cameras that started recording at different moments."""
    d = tmp_path_factory.mktemp("clips")
    return {name: str(make_clip(d / f"{name}.mp4", start, 20.0, EVENTS + LATER_NOISE, FLASH,
                                delay_s=DELAY[name], seed=i))
            for i, (name, start) in enumerate(STARTS.items())}


@pytest.fixture(scope="module")
def report(clips):
    """Sync result for the fake cameras, with cam03's extra sound delay corrected."""
    positions = {"cam01": [0, 0, 0], "cam02": [0, 0, 0], "cam03": [0, 0, DELAY["cam03"] * 343.0]}
    return sync_clips(clips, search=(0, 15), camera_positions=positions, source_pos=[0, 0, 0])


# ---------- sync ----------

def test_sync_finds_offsets_within_a_millisecond(report):
    """Each camera's offset matches the start time it was given, minus the reference's."""
    for cam in report.cameras:
        assert cam.offset_s == pytest.approx(-STARTS[cam.name], abs=0.0015), cam.name
        assert cam.status == "ok", cam.notes


def test_sync_finds_all_three_dribbles_and_the_flash(report):
    """The three dribbles and the flash are found; the later bounce is ignored."""
    assert report.events_s == pytest.approx(EVENTS, abs=0.003)
    assert report.flash_s == pytest.approx(FLASH, abs=1.0 / FPS)


def test_flash_agrees_with_sound_to_a_frame(report):
    """The flash check lands within a frame of the sound result."""
    for cam in report.cameras:
        assert cam.flash_offset_s == pytest.approx(cam.offset_s, abs=1.0 / FPS)


def test_sound_delay_correction(clips, report):
    """Without positions, cam03 looks 20 ms late; with them, the delay is removed."""
    raw = sync_clips(clips, search=(0, 15))
    assert raw.offset("cam03") == pytest.approx(-STARTS["cam03"] + DELAY["cam03"], abs=0.0015)
    assert report.offset("cam03") == pytest.approx(-STARTS["cam03"], abs=0.0015)
    assert sound_delay_s([3.43, 0, 0], [0, 0, 0]) == pytest.approx(0.01)


def test_report_round_trips_through_json(report, tmp_path):
    """A saved report loads back identical."""
    loaded = SyncReport.load(report.save(tmp_path / "sync.json"))
    assert loaded.to_dict() == report.to_dict()


def test_timecode_and_clip_naming():
    """Timecodes convert to seconds, and clips are named by their camN in the file name."""
    assert timecode_seconds("01:00:02:15", 30) == pytest.approx(3602.5)
    named = camera_clips(["D:/shoot/Cam3_DJI_0012.MP4", "D:/shoot/cam01.MP4", "D:/shoot/CAM 2.mp4"])
    assert list(named) == ["cam01", "cam02", "cam03"]


# ---------- frames and plates ----------

def test_take_frames_line_up_across_cameras(report, tmp_path):
    """In the extracted take, every camera's flash lands on the same frame number."""
    manifest = frames.extract_take(report, start_s=8.5, duration_s=1.0, out_dir=tmp_path, width=160)
    flash_index = {}
    for name in STARTS:
        imgs = sorted((tmp_path / "frames" / name).glob("*.jpg"))
        assert len(imgs) == manifest["cameras"][name]["frames"] == 30
        brightness = [np.asarray(Image.open(p).convert("L")).mean() for p in imgs]
        flash_index[name] = int(np.argmax(brightness))
        assert abs(manifest["cameras"][name]["timing_error_ms"]) <= 1000 / FPS / 2 + 0.01
    assert max(flash_index.values()) - min(flash_index.values()) <= 1
    assert flash_index["cam01"] == pytest.approx((FLASH - 8.5) * FPS, abs=1)


def test_take_outside_a_clip_is_refused(report, tmp_path):
    """Asking for time a camera didn't record gives a clear error."""
    with pytest.raises(ValueError, match="outside its clip"):
        frames.extract_take(report, start_s=18.0, duration_s=3.0, out_dir=tmp_path, width=160)


def test_plates_are_the_empty_court(report, tmp_path):
    """Plates come out at the take's size, from frames without the flash."""
    paths = frames.extract_plates(report, start_s=3.0, duration_s=1.0, out_dir=tmp_path, width=160)
    img = np.asarray(Image.open(paths["cam02"]))
    assert img.shape == (90, 160, 3)
    assert abs(img.mean() - 0x40) < 4


# ---------- masks ----------

def _court(seed=0, size=(120, 160)):
    """A textured fake court image."""
    rng = np.random.default_rng(seed)
    base = rng.integers(60, 120, size=(*size, 3)).astype(np.uint8)
    return np.asarray(Image.fromarray(base).filter(ImageFilter.GaussianBlur(1.5)))


def test_mask_finds_the_player_and_ignores_the_shadow():
    """A coloured block counts as player; a darker patch (shadow) mostly doesn't."""
    plate = _court()
    frame = plate.copy()
    frame[30:80, 60:90] = [200, 60, 40]                            # the player
    frame[85:110, 20:120] = (frame[85:110, 20:120] * 0.6).astype(np.uint8)  # their shadow
    m = masks.foreground_mask(frame, plate, grow=0)
    assert m[35:75, 65:85].mean() > 0.98
    assert m[88:107, 25:115].mean() < 0.1
    assert m[:20].mean() < 0.01  # untouched court stays clear


def test_mask_rejects_mismatched_sizes():
    """A plate from a different extraction width is caught."""
    with pytest.raises(ValueError, match="same width"):
        masks.foreground_mask(_court(size=(120, 160)), _court(size=(90, 160)))


def test_sharpness_prefers_crisp_frames():
    """Blurred frames score lower, and the walk-around picker keeps the sharper of each pair."""
    crisp = _court(size=(200, 200))[..., 0]
    blurry = np.asarray(Image.fromarray(crisp).filter(ImageFilter.GaussianBlur(3)))
    assert frames.sharpness(crisp) > 3 * frames.sharpness(blurry)
    assert frames.select_sharp([1.0, 5.0, 4.0, 2.0], group=2, keep_fraction=1.0) == [1, 2]


# ---------- calibration ----------

def test_colmap_poses_round_trip(tmp_path):
    """Camera centres read back from images.txt match the positions written."""
    cams = [{"name": "tripod/cam01.png", "eye": [1.0, 2.0, 1.5], "target": [0, 0, 1], "up": [0, 0, 1]},
            {"name": "tripod/cam02.png", "eye": [-3.0, 1.0, 2.0], "target": [0, 0, 1], "up": [0, 0, 1]}]
    write_colmap(tmp_path, cams)
    poses = calibrate.read_images_txt(tmp_path / "images.txt")
    assert poses["tripod/cam02.png"]["center"] == pytest.approx([-3.0, 1.0, 2.0], abs=1e-5)
    fwd = poses["tripod/cam01.png"]["forward"]
    expected = np.array([-1.0, -2.0, -0.5]) / np.linalg.norm([-1.0, -2.0, -0.5])
    assert fwd == pytest.approx(expected, abs=1e-5)


def test_tripod_report_places_cameras_in_court_meters(tmp_path):
    """With a scaled, rotated scan, tripods come back in court meters, with their own lens
    per camera model, and a missing camera is flagged."""
    angle = np.radians(30)
    R = np.array([[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0], [0, 0, 1]])
    sim = Similarity(0.1, R, np.array([0.5, -0.2, 0.3]), 0.0)
    court = {"cam01": ("tripod_hero12", [9.0, 6.0, 1.1]), "cam07": ("tripod_hero10", [0.0, -7.5, 2.07])}
    cams = [{"name": f"{folder}/{n}.png", "eye": sim.apply_point(p).tolist(),
             "target": sim.apply_point([5, 0, 1]).tolist(), "up": sim.apply_direction([0, 0, 1]).tolist()}
            for n, (folder, p) in court.items()]
    cams.append({"name": "walk/walk00_000010.jpg", "eye": [0, 0, 0.5], "target": [0, 1, 0.5], "up": [0, 0, 1]})
    write_colmap(tmp_path, cams)
    report = calibrate.tripod_report(tmp_path, sim, ["cam01", "cam02", "cam07"])
    assert report["cameras"]["cam07"]["court_position"] == pytest.approx(court["cam07"][1], abs=1e-3)
    assert report["cameras"]["cam01"]["height_m"] == pytest.approx(1.1, abs=0.01)
    assert report["cameras"]["cam07"]["lens_folder"] == "tripod_hero10"
    assert set(report["lenses"]) == {"tripod_hero12", "tripod_hero10"}
    assert report["missing"] == ["cam02"]


def test_rig_file_puts_each_camera_model_in_its_own_lens_group(tmp_path):
    """The shipped rig file splits HERO12s (cam01-05) from HERO10s (cam06-08), and the
    workspace gets one plate folder per model."""
    groups = calibrate.lens_groups(calibrate.load_rig(RIG))
    assert [n for n in sorted(groups) if groups[n] == "hero12"] == ["cam01", "cam02", "cam03", "cam04", "cam05"]
    assert [n for n in sorted(groups) if groups[n] == "hero10"] == ["cam06", "cam07", "cam08"]
    plates = {}
    for name in ("cam02", "cam07"):
        plates[name] = tmp_path / f"{name}.png"
        Image.new("RGB", (8, 6)).save(plates[name])
    images = calibrate.prepare_workspace(tmp_path / "calib", [], plates, groups)
    assert (images / "tripod_hero12" / "cam02.png").exists()
    assert (images / "tripod_hero10" / "cam07.png").exists()
    with pytest.raises(ValueError, match="No lens group"):
        calibrate.prepare_workspace(tmp_path / "calib2", [], {"cam09": plates["cam02"]}, groups)


# ---------- GoPro chapters ----------

def test_gopro_recordings_group_and_order_chapters(tmp_path):
    """Chapters are grouped by recording and ordered by chapter, ignoring previews."""
    for name in ("GX020012.MP4", "GX010012.MP4", "GX100012.MP4", "GX010013.MP4", "GL010012.LRV", "GX010012.THM"):
        (tmp_path / name).write_bytes(b"x" * (10 if "0013" in name else 100))
    recs = gopro.find_recordings(tmp_path)
    assert list(recs) == ["0012", "0013"]
    assert [p.name for p in recs["0012"]] == ["GX010012.MP4", "GX020012.MP4", "GX100012.MP4"]
    assert gopro.pick_recording(recs) == "0012"          # the largest
    assert gopro.pick_recording(recs, "13") == "0013"    # asked for by number
    with pytest.raises(ValueError, match="No recording 0099"):
        gopro.pick_recording(recs, "0099")


def test_gopro_chapters_join_into_one_clip(tmp_path):
    """Three chapters join losslessly into one clip as long as all three together."""
    for ch in (1, 2, 3):
        make_clip(tmp_path / f"GX{ch:02d}0021.MP4", 0.0, 2.0, [], 99.0, seed=ch)
    out = gopro.join_chapters(gopro.find_recordings(tmp_path)["0021"], tmp_path / "joined" / "cam01.mp4")
    assert probe(out).duration == pytest.approx(6.0, abs=0.15)
    assert probe(out).has_audio


def test_colmap_commands_use_one_lens_per_folder(tmp_path, monkeypatch):
    """The tripod plates share a lens model separate from the phone's."""
    monkeypatch.setattr(shutil, "which", lambda tool: f"/usr/bin/{tool}")
    cmds = calibrate.colmap_commands(tmp_path, camera_model="OPENCV_FISHEYE")
    assert cmds[0][1] == "feature_extractor"
    assert "--ImageReader.single_camera_per_folder" in cmds[0]
    assert "OPENCV_FISHEYE" in cmds[0]
    assert [c[1] for c in cmds] == ["feature_extractor", "exhaustive_matcher", "mapper", "model_converter"]
