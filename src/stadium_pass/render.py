"""Render seat cameras from trained splats into video frames (runs on the GPU machine).

Reads standard 3D Gaussian Splatting .ply files: one for the static court,
and optionally one per frame for the player (frame_000000.ply, ...). Each
output frame draws the court plus that frame's player from the seat camera.

Needs PyTorch with CUDA and gsplat (`pip install gsplat`), which this module
imports only when rendering, so the rest of the project runs without them.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .colmap import look_at_rotation

_PLY_TYPES = {"float": "f4", "float32": "f4", "double": "f8", "uchar": "u1", "uint8": "u1",
              "int": "i4", "int32": "i4", "uint": "u4", "uint32": "u4", "short": "i2", "ushort": "u2"}


def load_ply(path: str | Path) -> dict[str, np.ndarray]:
    """Read a binary little-endian Gaussian-splat .ply into arrays, with activations applied.

    Args:
        path: The .ply file (the standard 3DGS layout: x y z, f_dc_*, f_rest_*,
            opacity, scale_*, rot_*).

    Returns:
        {"means" (N,3), "quats" (N,4, w first, unit length), "scales" (N,3, meters
        of scan), "opacities" (N,), "sh" (N,K,3) spherical-harmonic colour, "sh_degree"}.

    Raises:
        ValueError: For ASCII or big-endian files, or missing splat fields.
    """
    data = Path(path).read_bytes()
    end = data.index(b"end_header\n") + len(b"end_header\n")
    header = data[:end].decode("ascii").splitlines()
    if "format binary_little_endian 1.0" not in header:
        raise ValueError(f"{path}: only binary little-endian .ply is supported (re-export from your trainer)")
    count, fields = 0, []
    in_vertex = False
    for line in header:
        parts = line.split()
        if parts[:2] == ["element", "vertex"]:
            count, in_vertex = int(parts[2]), True
        elif parts[:1] == ["element"]:
            in_vertex = False
        elif parts[:1] == ["property"] and in_vertex:
            fields.append((parts[2], "<" + _PLY_TYPES[parts[1]]))
    v = np.frombuffer(data, dtype=np.dtype(fields), count=count, offset=end)
    names = set(v.dtype.names)
    needed = {"x", "y", "z", "f_dc_0", "opacity", "scale_0", "rot_0"}
    if not needed <= names:
        raise ValueError(f"{path}: not a Gaussian-splat .ply (missing {sorted(needed - names)})")

    means = np.stack([v["x"], v["y"], v["z"]], axis=1).astype(np.float32)
    quats = np.stack([v[f"rot_{i}"] for i in range(4)], axis=1).astype(np.float32)
    quats /= np.linalg.norm(quats, axis=1, keepdims=True) + 1e-12
    scales = np.exp(np.stack([v[f"scale_{i}"] for i in range(3)], axis=1)).astype(np.float32)
    opacities = (1 / (1 + np.exp(-v["opacity"].astype(np.float32))))
    dc = np.stack([v[f"f_dc_{i}"] for i in range(3)], axis=1)[:, None, :]
    rest_names = sorted((n for n in names if n.startswith("f_rest_")), key=lambda n: int(n[7:]))
    if rest_names:
        rest = np.stack([v[n] for n in rest_names], axis=1).reshape(count, 3, -1).transpose(0, 2, 1)
        sh = np.concatenate([dc, rest], axis=1)
    else:
        sh = dc
    degree = int(round(np.sqrt(sh.shape[1]))) - 1
    return {"means": means, "quats": quats, "scales": scales, "opacities": opacities,
            "sh": sh.astype(np.float32), "sh_degree": degree}


def merge_splats(a: dict, b: dict) -> dict:
    """Combine two splat sets (court + player) into one scene.

    The set with fewer colour bands is padded with zeros so both match.

    Args:
        a: Output of `load_ply`.
        b: Output of `load_ply`.

    Returns:
        A combined splat dictionary.
    """
    k = max(a["sh"].shape[1], b["sh"].shape[1])

    def pad(sh):
        return np.concatenate([sh, np.zeros((sh.shape[0], k - sh.shape[1], 3), np.float32)], axis=1)

    out = {key: np.concatenate([a[key], b[key]]) for key in ("means", "quats", "scales", "opacities")}
    out["sh"] = np.concatenate([pad(a["sh"]), pad(b["sh"])])
    out["sh_degree"] = int(round(np.sqrt(k))) - 1
    return out


def view_matrix(eye, target, up) -> np.ndarray:
    """World-to-camera 4x4 matrix in the OpenCV/COLMAP convention gsplat expects.

    Args:
        eye: Camera position (scan coordinates).
        target: Point it looks at.
        up: World up direction.

    Returns:
        4x4 float32 matrix.
    """
    R = look_at_rotation(eye, target, up)
    m = np.eye(4, dtype=np.float32)
    m[:3, :3] = R
    m[:3, 3] = -R @ np.asarray(eye, float)
    return m


def intrinsics(width: int, height: int, fov_deg: float) -> np.ndarray:
    """Pinhole lens matrix for a given horizontal field of view.

    Args:
        width: Image width in pixels.
        height: Image height in pixels.
        fov_deg: Horizontal field of view. About 60 matches a fan's natural view.

    Returns:
        3x3 float32 matrix.
    """
    f = (width / 2) / np.tan(np.radians(fov_deg) / 2)
    return np.array([[f, 0, width / 2], [0, f, height / 2], [0, 0, 1]], dtype=np.float32)


def render_path(cameras: list[dict], out_dir: str | Path, static_ply: str | Path,
                frames_dir: str | Path | None = None, width: int = 1920, height: int = 1080,
                fov_deg: float = 60.0, background=(0.0, 0.0, 0.0), freeze_frame: int | None = None) -> int:
    """Render one image per camera in `cameras`, drawing court + that frame's player.

    Camera i is drawn with player frame i, so a fixed seat path shows the play
    and a bullet-time path swings around it. Set `freeze_frame` to hold the
    player still (classic bullet time).

    Args:
        cameras: From `paths.fixed_seat_path` or `paths.bullet_time_path`.
        out_dir: Folder for 000000.png, 000001.png, ...
        static_ply: Court splat.
        frames_dir: Folder of per-frame player splats (frame_000000.ply ...), or
            None to render the static scene only (handy for a first test with the park scan).
        width: Output width.
        height: Output height.
        fov_deg: Horizontal field of view.
        background: RGB 0-1 for empty sky/space.
        freeze_frame: Player frame to hold for every camera, or None to advance.

    Returns:
        Number of frames written.

    Raises:
        ImportError: If torch or gsplat isn't installed (GPU machine only).
    """
    import torch
    from gsplat import rasterization
    from PIL import Image

    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    court = load_ply(static_ply)
    player_files = sorted(Path(frames_dir).glob("frame_*.ply")) if frames_dir else []
    K = torch.tensor(intrinsics(width, height, fov_deg), device=device)[None]
    bg = torch.tensor(background, dtype=torch.float32, device=device)[None]
    cache: dict[int, dict] = {}

    def scene_for(i: int) -> dict:
        """Court plus player frame i (cached, since bullet time reuses one frame)."""
        if not player_files:
            return court
        j = freeze_frame if freeze_frame is not None else min(i, len(player_files) - 1)
        if j not in cache:
            cache.clear()
            cache[j] = merge_splats(court, load_ply(player_files[j]))
        return cache[j]

    for i, cam in enumerate(cameras):
        s = scene_for(i)
        t = {k: torch.from_numpy(s[k]).to(device) for k in ("means", "quats", "scales", "opacities", "sh")}
        view = torch.from_numpy(view_matrix(cam["eye"], cam["target"], cam["up"])).to(device)[None]
        colors, _, _ = rasterization(t["means"], t["quats"], t["scales"], t["opacities"], t["sh"],
                                     view, K, width, height, sh_degree=s["sh_degree"], backgrounds=bg)
        img = (colors[0].clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
        Image.fromarray(img).save(out / f"{i:06d}.png")
    return len(cameras)
