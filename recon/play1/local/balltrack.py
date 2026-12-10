"""Ball track from the cleaned masks, independent of the body model: carve 10 cm voxels from all 8 masks,
take the largest blob as the player and any compact blob that nearly every camera agrees on as the ball."""
import sys
import numpy as np
from PIL import Image
sys.path.insert(0, "play1"); from vox import components
L = np.load("play1/hull_lut.npz"); cams = [f"cam{i:02d}" for i in range(1, 9)]
sh = tuple(L["shape"]); o = L["origin"]; V = float(L["voxel"])
vis = sum((L[c] >= 0).astype(np.int8) for c in cams)
a, b = int(sys.argv[1]), int(sys.argv[2])
out = np.full((b - a, 4), np.nan, np.float32)
for k, i in enumerate(range(a, b)):
    hit = np.zeros(len(vis), np.int8)
    for c in cams:
        W, H = L[c + "_wh"]
        m = np.asarray(Image.open(f"play1/masks720/{c}/{i:06d}.png")) > 0
        l = L[c]; ok = l >= 0; h = np.zeros(len(l), bool); h[ok] = m.ravel()[l[ok]]; hit += h
    cs = components(np.flatnonzero((vis >= 3) & (hit >= vis - 1)), sh)
    best = None
    for cc in cs[1:]:
        x = cc // (sh[1] * sh[2]); y = (cc // sh[2]) % sh[1]; z = cc % sh[2]
        P = o + np.stack([x, y, z], 1) * V
        if 3 <= len(cc) <= 80 and np.median(vis[cc]) >= 6 and np.ptp(P, 0).max() <= 0.6:
            if best is None or len(cc) > best[1]:
                best = (P.mean(0), len(cc))
    if best is not None:
        out[k, :3] = best[0]; out[k, 3] = best[1]
np.save(f"play1/ball_{a:03d}.npy", out)
