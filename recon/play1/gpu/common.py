"""Shared helpers for the Play 1 court / player trainers and renderer (gsplat, Apache-2.0)."""
import json
import os
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
DEV = os.environ.get("SP_DEVICE", "cuda")
C0 = 0.28209479177387814  # SH band-0 constant


def load_cameras(kind=None):
    cams = json.load(open(ROOT / "cameras.json"))["cameras"]
    return {k: v for k, v in cams.items() if kind is None or v["kind"] == kind}


def viewmat(cam_from_court):
    M = torch.eye(4)
    M[:3, :4] = torch.tensor(cam_from_court, dtype=torch.float32)
    return M


def rgb_to_sh0(rgb):
    return (rgb - 0.5) / C0


def look_at(eye, target, up=(0.0, 0.0, 1.0)):
    """4x4 cam_from_world (OpenCV convention: x right, y down, z forward) in court meters."""
    eye, target, up = (np.asarray(v, float) for v in (eye, target, up))
    z = target - eye; z /= np.linalg.norm(z)
    x = np.cross(z, up); x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.stack([x, y, z])
    M = np.eye(4); M[:3, :3] = R; M[:3, 3] = -R @ eye
    return torch.tensor(M, dtype=torch.float32)


def intrinsics(width, height, hfov_deg):
    f = 0.5 * width / math.tan(math.radians(hfov_deg) / 2)
    return torch.tensor([[f, 0, width / 2], [0, f, height / 2], [0, 0, 1]], dtype=torch.float32)


def ssim(a, b, window=11):
    """a, b: [B,3,H,W] in 0..1."""
    g = torch.exp(-((torch.arange(window, device=a.device) - window // 2) ** 2) / (2 * 1.5 ** 2))
    g = (g / g.sum()).float()
    w = (g[:, None] * g[None, :])[None, None].repeat(3, 1, 1, 1)
    mu_a = F.conv2d(a, w, padding=window // 2, groups=3); mu_b = F.conv2d(b, w, padding=window // 2, groups=3)
    sa = F.conv2d(a * a, w, padding=window // 2, groups=3) - mu_a ** 2
    sb = F.conv2d(b * b, w, padding=window // 2, groups=3) - mu_b ** 2
    sab = F.conv2d(a * b, w, padding=window // 2, groups=3) - mu_a * mu_b
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    return (((2 * mu_a * mu_b + c1) * (2 * sab + c2)) / ((mu_a ** 2 + mu_b ** 2 + c1) * (sa + sb + c2))).mean()


def apply_affine(img, A):
    """img [...,3], A [3,4] (3x3 colour matrix + bias)."""
    return img @ A[:, :3].T + A[:, 3]


def load_image(path, device=DEV):
    import cv2
    im = cv2.imread(str(path), cv2.IMREAD_COLOR)[:, :, ::-1].copy()
    return torch.from_numpy(im).to(device)


def load_mask(path, device=DEV):
    import cv2
    return torch.from_numpy(cv2.imread(str(path), cv2.IMREAD_GRAYSCALE) > 127).to(device)


def save_gaussians(path, params, extra=None):
    d = {k: v.detach().cpu() for k, v in params.items()}
    if extra: d.update(extra)
    torch.save(d, path)


def activated(p, sh_degree=None):
    """Raw params -> tensors ready for gsplat.rasterization."""
    colors = torch.cat([p["sh0"], p["shN"]], 1) if "shN" in p else p["sh0"]
    return dict(means=p["means"], quats=p["quats"], scales=torch.exp(p["scales"]),
                opacities=torch.sigmoid(p["opacities"]), colors=colors)


def merge(court, player, court_sh_degree):
    """Concatenate court (SH degree n) and player (SH0) gaussians into one render set."""
    a, b = activated(court), activated(player)
    k = (court_sh_degree + 1) ** 2
    pc = b["colors"]
    if pc.shape[1] < k:
        pc = torch.cat([pc, torch.zeros(pc.shape[0], k - pc.shape[1], 3, device=pc.device)], 1)
    return {key: torch.cat([a[key], (pc if key == "colors" else b[key])], 0) for key in a}
