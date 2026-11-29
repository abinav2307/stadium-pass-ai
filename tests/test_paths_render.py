"""Tests for camera paths over time, the splat reader, and the new agent tools. No GPU or API key needed."""

import json

import numpy as np
import pytest

from stadium_pass.agent import Session
from stadium_pass.align import Similarity
from stadium_pass.colmap import look_at_rotation
from stadium_pass.paths import bullet_time_path, fixed_seat_path, smoothstep
from stadium_pass.render import intrinsics, load_ply, merge_splats, view_matrix
from stadium_pass.seats import load_chart, seat_to_court_pose

CHART = load_chart()
SIM = Similarity(0.2, np.eye(3), np.array([1.0, 0.0, 0.0]), 0.0)


# ---------- paths ----------

def test_fixed_seat_path_holds_still():
    """Every frame of a seat's play path is the same camera."""
    pose = seat_to_court_pose("111", "A", chart=CHART)
    cams = fixed_seat_path(pose, SIM, "sec111", 90)
    assert len(cams) == 90
    assert cams[0]["eye"] == cams[-1]["eye"] == pytest.approx(SIM.apply_point(pose.eye).tolist())


def test_bullet_time_starts_and_ends_at_the_seats():
    """The move begins exactly at seat A, ends exactly at seat B, and rises in between."""
    a = seat_to_court_pose("111", "A", look_at="east_free_throw", chart=CHART)
    b = seat_to_court_pose("114", "A", look_at="east_free_throw", chart=CHART)
    cams = bullet_time_path(a, b, Similarity.identity(), 60, lift_m=0.5)
    assert cams[0]["eye"] == pytest.approx(a.eye, abs=1e-6)
    assert cams[-1]["eye"] == pytest.approx(b.eye, abs=1e-6)
    mid_z = cams[30]["eye"][2]
    assert mid_z > max(a.eye[2], b.eye[2]) + 0.3


def test_bullet_time_circles_instead_of_cutting_across():
    """Mid-move, the camera stays about as far from the action as the seats are."""
    a = seat_to_court_pose("111", "A", look_at="east_free_throw", chart=CHART)
    b = seat_to_court_pose("114", "A", look_at="east_free_throw", chart=CHART)
    cams = bullet_time_path(a, b, Similarity.identity(), 61)
    pivot = np.array(a.target[:2])
    d_start = np.linalg.norm(np.array(a.eye[:2]) - pivot)
    d_mid = np.linalg.norm(np.array(cams[30]["eye"][:2]) - pivot)
    assert d_mid > 0.8 * d_start


def test_smoothstep_eases():
    """The ease curve starts and ends flat."""
    s = smoothstep(np.array([0.0, 0.05, 0.5, 0.95, 1.0]))
    assert s[0] == 0 and s[-1] == 1 and s[2] == pytest.approx(0.5)
    assert s[1] < 0.05


# ---------- render helpers ----------

def _write_ply(path, n=4, rest=True):
    """Write a tiny standard Gaussian-splat .ply."""
    names = ["x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2"]
    if rest:
        names += [f"f_rest_{i}" for i in range(9)]  # SH degree 1: 3 extra bands x 3 colours
    names += ["opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
    data = np.zeros((n, len(names)), np.float32)
    col = {k: i for i, k in enumerate(names)}
    data[:, col["x"]] = np.arange(n)
    data[:, col["opacity"]] = 0.0          # sigmoid(0) = 0.5
    data[:, col["scale_0"]] = np.log(0.1)  # exp -> 0.1
    data[:, col["rot_0"]] = 2.0            # unnormalised quaternion
    if rest:
        data[:, col["f_rest_2"]] = 7.0     # f_rest is stored colour by colour: red bands 1-3 first
        data[:, col["f_rest_3"]] = 5.0     # then green band 1
    header = "ply\nformat binary_little_endian 1.0\nelement vertex %d\n" % n
    header += "".join(f"property float {k}\n" for k in names) + "end_header\n"
    path.write_bytes(header.encode() + data.tobytes())
    return path


def test_load_ply_applies_activations(tmp_path):
    """Scales, opacities and rotations come out ready to render, and colour bands are ordered right."""
    s = load_ply(_write_ply(tmp_path / "a.ply"))
    assert s["means"][:, 0] == pytest.approx([0, 1, 2, 3])
    assert s["opacities"] == pytest.approx([0.5] * 4)
    assert s["scales"][0, 0] == pytest.approx(0.1)
    assert s["quats"][0] == pytest.approx([1, 0, 0, 0])
    assert s["sh"].shape == (4, 4, 3) and s["sh_degree"] == 1
    assert s["sh"][0, 3, 0] == pytest.approx(7.0)  # band 3, red
    assert s["sh"][0, 1, 1] == pytest.approx(5.0)  # band 1, green


def test_merge_pads_colour_bands(tmp_path):
    """A court with view-dependent colour merges with a plain-colour player."""
    court = load_ply(_write_ply(tmp_path / "court.ply", 4, rest=True))
    player = load_ply(_write_ply(tmp_path / "player.ply", 2, rest=False))
    m = merge_splats(court, player)
    assert m["means"].shape == (6, 3) and m["sh"].shape == (6, 4, 3) and m["sh_degree"] == 1


def test_view_matrix_puts_target_in_front():
    """The look-at point lands straight ahead of the camera, at the image centre."""
    eye, target = [5.0, 3.0, 1.2], [0.0, 0.0, 1.0]
    m = view_matrix(eye, target, [0, 0, 1])
    p = m @ np.array([*target, 1.0])
    assert p[0] == pytest.approx(0, abs=1e-5) and p[1] == pytest.approx(0, abs=1e-5) and p[2] > 0
    K = intrinsics(1920, 1080, 60)
    assert K[0, 0] == pytest.approx(960 / np.tan(np.radians(30)))
    assert np.allclose(m[:3, :3], look_at_rotation(eye, target))


# ---------- agent tools ----------

def _session(tmp_path):
    """A session with no scan alignment, writing into tmp_path."""
    return Session(CHART, Similarity.identity(), tmp_path / "cameras", 0.15, tmp_path / "log.jsonl")


def test_bullet_time_tool_needs_planned_seats(tmp_path):
    """Asking for a move between unplanned seats returns an error Claude can act on."""
    s = _session(tmp_path)
    s.run_tool("plan_seat", {"name": "a", "section": "111", "row": "A"})
    with pytest.raises(ValueError, match="No planned seat named b"):
        s.run_tool("plan_bullet_time", {"from_seat": "a", "to_seat": "b"})


def test_write_camera_files_with_play_and_bullet_time(tmp_path):
    """One call writes still views, per-frame play paths and the bullet-time move."""
    s = _session(tmp_path)
    s.run_tool("plan_seat", {"name": "sec111_rowA", "section": "111", "row": "A", "look_at": "east_free_throw"})
    s.run_tool("plan_seat", {"name": "sec114_rowA", "section": "114", "row": "A", "look_at": "east_free_throw"})
    s.run_tool("plan_bullet_time", {"from_seat": "sec111_rowA", "to_seat": "sec114_rowA", "frames": 50})
    out = s.run_tool("write_camera_files", {"play_frames": 240})
    play = json.loads(open(out["sec111_rowA_play"]).read())
    move = json.loads(open(out["bullet_sec111_rowA_to_sec114_rowA"]).read())
    assert len(play) == 240 and len(move) == 50
    assert (tmp_path / "cameras" / "bullet_sec111_rowA_to_sec114_rowA" / "images.txt").exists()
