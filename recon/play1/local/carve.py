"""Pass 2: multi-view carving. A 10 cm voxel over the court (z 0.1-4.6 m) is kept when nearly every camera that sees it
marks it as changed; each camera's final mask is its raw mask restricted to where kept voxels project.
Removes moving trees, people outside the fence and most of the player's shadow."""
import sys
from pathlib import Path
import numpy as np
from PIL import Image
sys.path.insert(0, "play1"); from vox import components

def box_blur(x, r):
    k = 2 * r + 1; p = np.pad(x, r, mode="edge")
    c = np.pad(np.cumsum(np.cumsum(p, 0), 1), ((1, 0), (1, 0)))
    return (c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]) / (k * k)

L = np.load("play1/hull_lut.npz")
cams = [f"cam{i:02d}" for i in range(1, 9)]
lut = {c: L[c] for c in cams}; wh = {c: tuple(L[c + "_wh"]) for c in cams}
raw = {c: np.load(f"play1/raw_{c}.npy") for c in cams}
vis = sum((lut[c] >= 0).astype(np.int8) for c in cams)
a, b = int(sys.argv[1]), int(sys.argv[2])
prev = {int(x) for x in sys.argv[3].split(",")} if len(sys.argv) > 3 else set()
for c in cams: Path(f"play1/masks720/{c}").mkdir(parents=True, exist_ok=True)
for i in range(a, min(b, raw["cam01"].shape[0])):
    hit = np.zeros(len(vis), np.int8); M = {}
    for c in cams:
        W, H = wh[c]
        M[c] = np.unpackbits(raw[c][i], axis=-1)[:, :W].astype(bool)
        l = lut[c]; ok = l >= 0
        h = np.zeros(len(l), bool); h[ok] = M[c].ravel()[l[ok]]
        hit += h
    occ0 = np.flatnonzero((vis >= 3) & (hit >= vis - 1))
    comps = components(occ0, tuple(L["shape"]))
    # keep the player (largest blob) and anything else seen by at least 7 cameras (the ball); drop blobs only a
    # few side cameras agree on (trees and fence along the +y side)
    keep = [c_ for k, c_ in enumerate(comps) if (k == 0 and len(c_) >= 100) or (len(c_) >= 4 and np.median(vis[c_]) >= 7)]
    occ = np.zeros(len(vis), bool)
    if keep: occ[np.concatenate(keep)] = True
    for c in cams:
        W, H = wh[c]; l = lut[c][occ]; l = l[l >= 0]
        sc = np.zeros(W * H, np.float32); sc[l] = 1
        fin = M[c] & (box_blur(sc.reshape(H, W), 5) > 1e-4)
        Image.fromarray((fin * 255).astype(np.uint8)).save(f"play1/masks720/{c}/{i:06d}.png")
        if i in prev:
            im = Image.open(f"play1/frames/{c}/{i:06d}.jpg").convert("RGB").resize((W, H))
            t = np.asarray(im).copy(); t[fin] = (0.45 * t[fin] + 0.55 * np.array([255, 0, 160])).astype(np.uint8)
            t[M[c] & ~fin] = (0.6 * t[M[c] & ~fin] + 0.4 * np.array([0, 200, 255])).astype(np.uint8)
            Image.fromarray(t).save(f"play1/masks720/prev_{i:03d}_{c}.jpg", quality=85)
    if i % 20 == 0: print(i, "kept voxels", int(occ.sum()), "blobs", len(keep), [len(k_) for k_ in keep][:4])
