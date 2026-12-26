"""v7 masks: SAM 2 player masks, prompted by the existing empty-court masks.

For every camera and frame:
  - the existing mask (frame vs empty-court plate + 3D voxel check) gives the player's location;
  - SAM 2 (image predictor, Apache 2.0) gets a crop around the player at high resolution, a box
    and a few positive points from the mask's core, and returns a tight silhouette;
  - safety: the SAM mask is kept only inside a grown copy of the old mask (so it can't grab a
    tripod or the fence), and falls back to the old mask if its area is implausible;
  - other blobs of the old mask (the ball in flight) are kept as they are, since SAM is prompted
    on the player only.

In:  play1_full/frames/camXX/NNNNNN.jpg, play1_full/masks/camXX/NNNNNN.png
Out: play1_full/masks_sam2/camXX/NNNNNN.png, out/sam2_check/*.jpg, out/sam2_stats.json
"""
import argparse
import json
import os
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("--model", default="facebook/sam2.1-hiera-large")
ap.add_argument("--first", type=int, default=0)
ap.add_argument("--last", type=int, default=284)
ap.add_argument("--out", default=str(ROOT / "out"))
ap.add_argument("--min-ratio", type=float, default=0.30, help="SAM area / old-mask area, lower bound")
ap.add_argument("--max-ratio", type=float, default=1.15)
ap.add_argument("--core-cover", type=float, default=0.90, help="share of the old mask's core that SAM must cover")
ap.add_argument("--tag", default="sam2")
args = ap.parse_args()

SRC = ROOT / "play1_full" / "masks"
DST = ROOT / "play1_full" / os.environ.get("SP_SAM_OUT", "masks_sam2")
OUT = Path(args.out); (OUT / f"{args.tag}_check").mkdir(parents=True, exist_ok=True)
names = sorted(p.name for p in SRC.iterdir() if p.is_dir())


class FakePredictor:
    """CPU test stand-in: returns the old mask slightly shrunk."""
    def set_image(self, img):
        self.shape = img.shape[:2]

    def predict(self, point_coords, point_labels, box, multimask_output):
        m = np.zeros(self.shape, np.float32)
        x0, y0, x1, y1 = [int(v) for v in box]
        m[y0 + 3:y1 - 3, x0 + 3:x1 - 3] = 1
        return m[None], np.array([0.9]), None


if os.environ.get("SP_FAKE_SAM"):
    pred = FakePredictor()
else:
    import torch
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    pred = SAM2ImagePredictor.from_pretrained(args.model, device="cuda")
    torch.autocast("cuda", dtype=torch.bfloat16).__enter__()


def grow(m, r):
    return cv2.dilate(m.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2)) > 0


stats = {"sam": 0, "fallback": 0, "empty": 0}
check = {(n, f) for n in names for f in (60, 140, 220)}
t0 = time.time()
for n in names:
    (DST / n).mkdir(parents=True, exist_ok=True)
    for f in range(args.first, args.last + 1):
        src = SRC / n / f"{f:06d}.png"
        if not src.exists():
            continue
        old = cv2.imread(str(src), 0) > 127
        k, lab, st, _ = cv2.connectedComponentsWithStats(old.astype(np.uint8), 8)
        if k < 2 or st[1:, cv2.CC_STAT_AREA].max() < 200:
            cv2.imwrite(str(DST / n / f"{f:06d}.png"), old.astype(np.uint8) * 255); stats["empty"] += 1
            continue
        pid = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
        player = lab == pid
        H, W = old.shape
        x, y, w, h = st[pid, :4]
        # crop: the player's box grown by 35%, at least 512 px, so SAM sees the player large
        cx, cy, s = x + w / 2, y + h / 2, max(w, h) * 1.35
        s = max(s, 512)
        X0, Y0 = int(max(0, cx - s / 2)), int(max(0, cy - s / 2))
        X1, Y1 = int(min(W, cx + s / 2)), int(min(H, cy + s / 2))
        img = cv2.imread(str(ROOT / "play1_full" / "frames" / n / f"{f:06d}.jpg"))[Y0:Y1, X0:X1, ::-1].copy()
        pc = player[Y0:Y1, X0:X1]
        # prompts: a box slightly larger than the old blob, and 3 points from its thickest parts
        pad = max(4, int(0.03 * max(w, h)))
        box = np.array([x - X0 - pad, y - Y0 - pad, x - X0 + w + pad, y - Y0 + h + pad], np.float32)
        dist = cv2.distanceTransform(pc.astype(np.uint8), cv2.DIST_L2, 5)
        pts = []
        d = dist.copy()
        for _ in range(3):
            yy, xx = np.unravel_index(np.argmax(d), d.shape)
            if d[yy, xx] <= 0:
                break
            pts.append([xx, yy]); cv2.circle(d, (int(xx), int(yy)), int(max(8, h * 0.18)), 0, -1)
        pred.set_image(img)
        masks, scores, _ = pred.predict(point_coords=np.array(pts, np.float32), point_labels=np.ones(len(pts), np.int32),
                                        box=box, multimask_output=True)
        # v7b: the old masks carry a ~20 px border, so a correct tight SAM mask can be well under 0.55 of their area.
        # Judge SAM by what it must contain instead: the old mask's core (pixels far from its edge) and the prompts.
        r = max(6, int(0.06 * max(w, h)))
        near = grow(pc, r)
        core = dist > max(3.0, 0.25 * dist.max())
        new = old & ~player                                   # keep the ball / other blobs as they were
        best = None
        for k in np.argsort(-np.asarray(scores)):
            sm = (masks[k] > 0.5) & near
            if sm.sum() == 0:
                continue
            kk, lab2, st2, _ = cv2.connectedComponentsWithStats(sm.astype(np.uint8), 8)
            if kk > 2:                                        # keep the main piece and pieces touching the core
                keep = np.zeros(kk, bool); keep[1 + int(np.argmax(st2[1:, cv2.CC_STAT_AREA]))] = True
                for j in range(1, kk):
                    keep[j] |= bool((core & (lab2 == j)).any())
                sm = keep[lab2] & sm
            ratio = sm.sum() / max(1, pc.sum())
            cover = (sm & core).sum() / max(1, core.sum())
            hits = all(sm[int(py), int(px)] for px, py in pts)
            if args.min_ratio < ratio < args.max_ratio and cover >= args.core_cover and hits:
                best = sm; break
        if best is not None:
            new[Y0:Y1, X0:X1] |= best; stats["sam"] += 1
        else:
            new |= player; stats["fallback"] += 1
        cv2.imwrite(str(DST / n / f"{f:06d}.png"), new.astype(np.uint8) * 255)
        if (n, f) in check:
            vis = img[:, :, ::-1].copy()
            ov = vis.copy(); ov[pc & ~new[Y0:Y1, X0:X1]] = (0, 0, 255); ov[new[Y0:Y1, X0:X1]] = (0, 200, 0)
            vis = cv2.addWeighted(vis, 0.55, ov, 0.45, 0)
            for px, py in pts:
                cv2.circle(vis, (int(px), int(py)), 6, (255, 255, 0), -1)
            sc = 640 / max(vis.shape[:2])
            cv2.imwrite(str(OUT / f"{args.tag}_check" / f"{n}_{f:06d}.jpg"), cv2.resize(vis, None, fx=sc, fy=sc))
    print(f"{n} done  {time.time() - t0:.0f}s  {stats}", flush=True)
json.dump(stats, open(OUT / f"{args.tag}_stats.json", "w"))
print("masks written to", DST, stats)
