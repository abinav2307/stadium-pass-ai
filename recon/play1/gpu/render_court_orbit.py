"""Empty-court 360-degree orbit from the trained court splat (no player), for the CMU video."""
import argparse, math
from pathlib import Path
import cv2, imageio.v2 as imageio, numpy as np, torch
from gsplat import rasterization
from common import DEV, ROOT, activated, intrinsics, look_at

ap = argparse.ArgumentParser()
ap.add_argument("--target", type=float, nargs=3, default=[5.5, 0.0, 1.2])
ap.add_argument("--radius", type=float, default=5.5)
ap.add_argument("--height", type=float, default=2.0)
ap.add_argument("--seconds", type=float, default=5.0)
ap.add_argument("--start-deg", type=float, default=-90.0, help="start angle (deg, 0 = +x toward the hoop)")
ap.add_argument("--hfov", type=float, default=60.0)
args = ap.parse_args()
OUT = ROOT / "out"; (OUT / "renders").mkdir(parents=True, exist_ok=True)
court = torch.load(OUT / "court.pt"); sh = int(court["sh_degree"])
g = activated({k: court[k].to(DEV) for k in ("means", "scales", "quats", "opacities", "sh0", "shN")})
W, H, SS = 1920, 1080, 2
K = intrinsics(W * SS, H * SS, args.hfov).to(DEV)
fps = 30000 / 1001; n = int(args.seconds * fps); tx, ty, tz = args.target
wr = imageio.get_writer(OUT / "renders" / "court_orbit.mp4", fps=fps, codec="libx264", quality=9, macro_block_size=2)
with torch.no_grad():
    for k in range(n):
        t = 0.5 - 0.5 * math.cos(math.pi * k / (n - 1)); a = math.radians(args.start_deg) + 2 * math.pi * t
        eye = [tx + args.radius * math.cos(a), ty + args.radius * math.sin(a), args.height]
        V = look_at(eye, [tx, ty, tz]).to(DEV)
        out, _, _ = rasterization(**g, viewmats=V[None], Ks=K[None], width=W * SS, height=H * SS, sh_degree=sh,
                                  packed=False, near_plane=0.3)
        img = cv2.resize(out[0].clamp(0, 1).cpu().numpy(), (W, H), interpolation=cv2.INTER_AREA)
        wr.append_data((img * 255).astype(np.uint8))
wr.close(); print("wrote", OUT / "renders" / "court_orbit.mp4")
