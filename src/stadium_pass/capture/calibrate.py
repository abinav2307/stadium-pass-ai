"""Find where the eight tripod cameras are, then express that in court meters.

Steps:
1. `prepare_workspace` puts the walk-around stills in images/walk and each
   tripod camera's empty-court plate in images/tripod_<lens group>, e.g.
   images/tripod_hero12 and images/tripod_hero10.
2. `run_colmap` runs COLMAP with one lens model per folder: the phone gets
   one, and each tripod camera model gets one, shared by every camera of that
   model (same model + same settings = same lens). Sharing matters because
   each tripod contributes only one image; mixing two models in one group
   would force them onto a lens that fits neither.
3. You train a splat of the empty court from this model and click the same
   court landmarks as before (rim, free-throw line ends, lane corners) into a
   landmarks JSON. `tripod_report` uses the existing court fit to place every
   tripod in court meters and checks that all eight were found.

Important: make the tripod plates at the same width as the training frames,
so the lens values COLMAP finds apply to the frames unchanged.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np

from ..align import Similarity
from .media import _require


def load_rig(path: str | Path) -> dict[str, dict]:
    """Read the tripod camera list (model, lens group, spot, height) from a rig JSON.

    Args:
        path: Rig file, e.g. data/capture_rig.json.

    Returns:
        Camera name -> its entry.
    """
    return json.loads(Path(path).read_text(encoding="utf-8"))["cameras"]


def lens_groups(rig: dict[str, dict]) -> dict[str, str]:
    """Which lens group each camera belongs to.

    Args:
        rig: Output of `load_rig`.

    Returns:
        Camera name -> lens group, e.g. {"cam01": "hero12", "cam06": "hero10"}.
    """
    return {name: cam.get("lens_group", "default") for name, cam in rig.items()}


def tripod_folder(group: str | None) -> str:
    """Folder name for one lens group's plates.

    Args:
        group: Lens group, or None when every tripod camera is the same model.

    Returns:
        "tripod_<group>", or "tripod" with no group.
    """
    return f"tripod_{group}" if group else "tripod"


def prepare_workspace(work_dir: str | Path, walk_frames: list[str | Path],
                      plates: dict[str, str | Path], groups: dict[str, str] | None = None) -> Path:
    """Lay out the images the way COLMAP expects: one sub-folder per lens model.

    Args:
        work_dir: Calibration folder to create.
        walk_frames: Stills from `frames.extract_walkaround`.
        plates: Camera name -> empty-court plate, from `frames.extract_plates`.
        groups: Camera name -> lens group, from `lens_groups`. None puts every
            tripod camera in one group (only right if they're all the same model).

    Returns:
        The images folder.

    Raises:
        ValueError: If `groups` is given but leaves a camera out.
    """
    images = Path(work_dir) / "images"
    (images / "walk").mkdir(parents=True, exist_ok=True)
    if groups is not None:
        missing = sorted(set(plates) - set(groups))
        if missing:
            raise ValueError(f"No lens group for {missing}; add them to the rig file")
    for p in walk_frames:
        shutil.copy(p, images / "walk" / Path(p).name)
    for name, p in plates.items():
        folder = images / tripod_folder(groups[name] if groups else None)
        folder.mkdir(parents=True, exist_ok=True)
        shutil.copy(p, folder / f"{name}{Path(p).suffix}")
    return images


def colmap_commands(work_dir: str | Path, camera_model: str = "OPENCV",
                    matcher: str = "exhaustive") -> list[list[str]]:
    """Build the COLMAP commands for this workspace, without running them.

    Args:
        work_dir: Folder made by `prepare_workspace`.
        camera_model: "OPENCV" (focal, centre and mild lens distortion) suits
            dewarped DJI footage and phones. Use "OPENCV_FISHEYE" for the
            155-degree ultra-wide mode.
        matcher: "exhaustive" compares every image pair (best for ~400 images);
            "sequential" is faster for very long walks but can miss the tripod plates.

    Returns:
        The commands, in order.
    """
    w = Path(work_dir)
    colmap = _require("colmap")
    db, images, sparse = str(w / "database.db"), str(w / "images"), w / "sparse"
    return [
        [colmap, "feature_extractor", "--database_path", db, "--image_path", images,
         "--ImageReader.camera_model", camera_model, "--ImageReader.single_camera_per_folder", "1"],
        [colmap, f"{matcher}_matcher", "--database_path", db],
        [colmap, "mapper", "--database_path", db, "--image_path", images, "--output_path", str(sparse)],
        [colmap, "model_converter", "--input_path", str(sparse / "0"),
         "--output_path", str(sparse / "0"), "--output_type", "TXT"],
    ]


def run_colmap(work_dir: str | Path, camera_model: str = "OPENCV", matcher: str = "exhaustive") -> Path:
    """Run COLMAP end to end and return the folder holding cameras.txt and images.txt.

    Args:
        work_dir: Folder made by `prepare_workspace`.
        camera_model: See `colmap_commands`.
        matcher: See `colmap_commands`.

    Returns:
        Path to sparse/0.

    Raises:
        subprocess.CalledProcessError: If a COLMAP step fails.
    """
    (Path(work_dir) / "sparse").mkdir(parents=True, exist_ok=True)
    for cmd in colmap_commands(work_dir, camera_model, matcher):
        print("$", " ".join(Path(cmd[0]).name if i == 0 else c for i, c in enumerate(cmd)))
        subprocess.run(cmd, check=True)
    return Path(work_dir) / "sparse" / "0"


def quaternion_to_rotation(q) -> np.ndarray:
    """Convert a COLMAP quaternion [w, x, y, z] to a 3x3 rotation matrix.

    Args:
        q: Quaternion, any length (normalised here).

    Returns:
        The rotation matrix.
    """
    w, x, y, z = np.asarray(q, dtype=float) / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def read_images_txt(path: str | Path) -> dict[str, dict]:
    """Read camera poses from a COLMAP images.txt.

    Args:
        path: images.txt file.

    Returns:
        Image name -> {"R": world-to-camera rotation, "t": translation,
        "center": camera position in scan coordinates, "forward": viewing
        direction, "camera_id": lens id}.
    """
    poses = {}
    lines = [l for l in Path(path).read_text(encoding="utf-8").splitlines() if not l.startswith("#")]
    for line in lines[::2]:  # each image is a pose line followed by a 2D-points line
        parts = line.split()
        if len(parts) < 10:
            continue
        q = [float(v) for v in parts[1:5]]
        t = np.array([float(v) for v in parts[5:8]])
        R = quaternion_to_rotation(q)
        poses[parts[9]] = {
            "R": R, "t": t, "center": -R.T @ t, "forward": R.T @ np.array([0.0, 0.0, 1.0]),
            "camera_id": int(parts[8]),
        }
    return poses


def read_cameras_txt(path: str | Path) -> dict[int, dict]:
    """Read lens models from a COLMAP cameras.txt.

    Args:
        path: cameras.txt file.

    Returns:
        Camera id -> {"model", "width", "height", "params"}.
    """
    cams = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.startswith("#") or not line.strip():
            continue
        p = line.split()
        cams[int(p[0])] = {"model": p[1], "width": int(p[2]), "height": int(p[3]),
                           "params": [float(v) for v in p[4:]]}
    return cams


def tripod_report(model_dir: str | Path, sim: Similarity, expected: list[str]) -> dict:
    """Place every tripod camera in court meters and flag any COLMAP couldn't find.

    Args:
        model_dir: COLMAP sparse/0 folder (text format).
        sim: Court-to-scan transform fitted from landmarks clicked in this scan.
        expected: Camera names you set up, e.g. ["cam01", ..., "cam08"].

    Returns:
        {"cameras": {name: {"court_position", "court_forward", "height_m", "scan_center", "lens_folder"}},
         "missing": [names not registered], "lenses": {folder: lens parameters}}.
        Pass "court_position" values to `sync.sync_clips` to correct sound delay.
    """
    poses = read_images_txt(Path(model_dir) / "images.txt")
    lenses = read_cameras_txt(Path(model_dir) / "cameras.txt")
    found, lens = {}, {}
    for image_name, pose in poses.items():
        folder, stem = image_name.split("/", 1) if "/" in image_name else ("", image_name)
        name = Path(stem).stem
        if not folder.startswith("tripod") or name not in expected:
            continue
        court = sim.invert_point(pose["center"])
        fwd = sim.R.T @ pose["forward"]
        found[name] = {
            "court_position": [round(v, 3) for v in court.tolist()],
            "court_forward": [round(v, 3) for v in (fwd / np.linalg.norm(fwd)).tolist()],
            "height_m": round(float(court[2]), 2),
            "scan_center": [round(v, 5) for v in pose["center"].tolist()],
            "lens_folder": folder,
        }
        lens[folder] = lenses.get(pose["camera_id"])
    return {"cameras": found, "missing": [n for n in expected if n not in found], "lenses": lens}


def save_report(report: dict, path: str | Path) -> Path:
    """Write a tripod report as JSON.

    Args:
        report: Output of `tripod_report`.
        path: File to write.

    Returns:
        The path written.
    """
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return p
