"""Pass 1: per-camera change masks at half resolution (720 wide), saved packed in one .npy per camera."""
import sys
from pathlib import Path
import numpy as np
from PIL import Image

def box_blur(x, r):
    k = 2 * r + 1; p = np.pad(x, r, mode="edge")
    c = np.pad(np.cumsum(np.cumsum(p, 0), 1), ((1, 0), (1, 0)))
    return (c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]) / (k * k)

def grow(m, r):
    if r <= 0: return m
    return box_blur(m.astype(np.float32), r) > 1e-4

def shrink(m, r): return ~grow(~m, r)

def change_score(f, p, shadow_weight=0.35):
    f = f.astype(np.float32); p = p.astype(np.float32)
    lf, lp = f.mean(2), p.mean(2); dl = lf - lp
    lum = np.where(dl < 0, -dl * shadow_weight, dl)
    chroma = np.abs(f / (lf[..., None] + 8) - p / (lp[..., None] + 8)).max(2) * 255
    return np.maximum(lum, chroma)

cam = sys.argv[1]; thr = 30.0
plate_full = Image.open(f"plates/{cam}.png").convert("RGB")
W, H = plate_full.size[0] // 2, plate_full.size[1] // 2
plate = np.asarray(plate_full.resize((W, H), Image.BILINEAR)).astype(np.float32)
pm = np.median(plate[H // 2:].reshape(-1, 3), 0)
frames = sorted(Path(f"play1/frames/{cam}").glob("*.jpg"))
out = np.zeros((len(frames), H, W), bool)
for i, fp in enumerate(frames):
    im = Image.open(fp); im.draft("RGB", (W, H))
    f = np.asarray(im.convert("RGB").resize((W, H), Image.BILINEAR))
    p = np.clip(plate * (np.median(f[H // 2:].reshape(-1, 3), 0) / (pm + 1e-6)), 0, 255)
    m = box_blur(change_score(f, p), 1) > thr
    m = grow(shrink(m, 1), 1); m = shrink(grow(m, 2), 2)
    out[i] = grow(m, 3)
np.save(f"play1/raw_{cam}.npy", np.packbits(out, axis=-1))
print(cam, len(frames), "frames, median coverage %.2f%%" % (100 * np.median(out.mean((1, 2)))))
