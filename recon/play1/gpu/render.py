"""Render Play 1 from a seat, optionally with a bullet-time orbit, as an mp4.

  python render.py --seat courtside                         # whole play from one seat
  python render.py --seat courtside --bullet 140            # play, freeze at frame 140 and orbit, then carry on
  python render.py --seat cam04                             # a real tripod's view (sanity check against the footage)
Seats live in seats.json (court meters: origin centre court, +x toward the hoop, z up).
"""
import argparse
import json
import math
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import torch
from gsplat import rasterization

from common import DEV, ROOT, intrinsics, load_cameras, look_at, merge, viewmat

ap = argparse.ArgumentParser()
ap.add_argument("--seat", default="courtside")
ap.add_argument("--bullet", type=int, default=None, help="frame to freeze and orbit")
ap.add_argument("--orbit-seconds", type=float, default=5.0)
ap.add_argument("--orbit-radius", type=float, default=4.5)
ap.add_argument("--orbit-height", type=float, default=1.7)
ap.add_argument("--width", type=int, default=1920)
ap.add_argument("--height", type=int, default=1080)
ap.add_argument("--first", type=int, default=0)
ap.add_argument("--last", type=int, default=284)
ap.add_argument("--out", default=str(ROOT / "out"))
ap.add_argument("--player", default="player")
args = ap.parse_args()
OUT = Path(args.out); (OUT / "renders").mkdir(parents=True, exist_ok=True)
FPS = 30000 / 1001

court = torch.load(OUT / "court.pt"); sh = int(court["sh_degree"])
cp = {k: court[k].to(DEV) for k in ("means", "scales", "quats", "opacities", "sh0", "shN")}
seats = json.load(open(ROOT / "seats.json"))
tripods = load_cameras("tripod")
W, H = args.width, args.height

if args.seat in tripods:                      # reproduce a real camera (its own lens, its own colours)
    c = tripods[args.seat]; W, H = c["width"], c["height"]
    K = torch.tensor(c["K"], dtype=torch.float32); Vm = viewmat(c["cam_from_court"])
    A = court["affine"][args.seat].to(DEV)
else:
    s = seats[args.seat]
    K = intrinsics(W, H, s["hfov_deg"]); Vm = look_at(s["eye"], s["target"]); A = None


def clear_near(eye, r=1.5):
    """Hide court gaussians within r metres of a virtual camera."""
    d = (cp_all["means"] - torch.tensor(eye, dtype=torch.float32, device=DEV)).norm(dim=1)
    return {k: v[d > r] for k, v in cp_all.items()}


cp_all = cp


def player(f):
    p = torch.load(OUT / args.player / f"{f:06d}.pt")
    return {k: v.to(DEV) for k, v in p.items()}


@torch.no_grad()
def draw(p, V, K):
    eye = torch.linalg.inv(V)[:3, 3].tolist()
    g = merge(clear_near(eye) if A is None else cp, p, sh)
    out, _, _ = rasterization(**g, viewmats=V[None].to(DEV), Ks=K[None].to(DEV), width=W, height=H, sh_degree=sh,
                              packed=False, near_plane=0.3)
    img = out[0, ..., :3]
    if A is not None:
        img = img @ A[:, :3].T + A[:, 3]
    return (img.clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)


name = args.seat + (f"_bullet{args.bullet}" if args.bullet is not None else "") + ("" if args.player == "player" else "_" + args.player)
path = OUT / "renders" / f"{name}.mp4"
wr = imageio.get_writer(path, fps=FPS, codec="libx264", quality=8, macro_block_size=2)
for f in range(args.first, args.last + 1):
    p = player(f)
    wr.append_data(draw(p, Vm, K))
    if args.bullet is not None and f == args.bullet:
        # orbit around the player, starting from the seat's side, at a fixed distance and height
        w = torch.sigmoid(p["opacities"])[:, None]
        centre = ((p["means"] * w).sum(0) / w.sum()).cpu().numpy()
        eye0 = np.linalg.inv(Vm.numpy())[:3, 3]
        a0 = math.atan2(eye0[1] - centre[1], eye0[0] - centre[0])
        n = int(args.orbit_seconds * FPS)
        Ko = intrinsics(W, H, 55.0)
        for k in range(n):
            t = 0.5 - 0.5 * math.cos(math.pi * k / (n - 1))          # ease in / out
            a = a0 + 2 * math.pi * t
            eye = [centre[0] + args.orbit_radius * math.cos(a), centre[1] + args.orbit_radius * math.sin(a), args.orbit_height]
            wr.append_data(draw(p, look_at(eye, [centre[0], centre[1], 1.2]), Ko))
    if f % 30 == 0:
        print("frame", f, flush=True)
wr.close()
print("wrote", path)
