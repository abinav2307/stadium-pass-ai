"""v11 masks: the v10 SAM 2 masks plus the ball.

SAM 2 is prompted on the player only, so a ball held in the hands sits outside its mask, and v10 dropped it
(it touches the player, so it was not a separate blob of the old mask). Training then treated those pixels
as background and faded the ball out. Here the ball from an earlier trained player (default player_v8,
whose ball is visible in the hands) is rendered into each camera and added to the mask.

In:  play1_full/masks_sam2v10/camXX/*.png, out/<player>/NNNNNN.pt, cameras_full.json, out/body/<toff>
Out: play1_full/masks_sam2v11/camXX/*.png, out/ball_masks_check/*.jpg, out/ball_masks_stats.json
"""
import argparse, json
from pathlib import Path

import cv2
import numpy as np
import torch
from gsplat import rasterization

from common import DEV, activated, viewmat

ROOT = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("--src", default="masks_sam2v10")
ap.add_argument("--dst", default="masks_sam2v11")
ap.add_argument("--player", default="player_v8", help="trained player whose ball is used")
ap.add_argument("--toff", default="time_offsets_v10.json")
ap.add_argument("--grow", type=int, default=4, help="px added around the rendered ball")
ap.add_argument("--min-alpha", type=float, default=0.3)
ap.add_argument("--track", default="", help="3D ball track (.npy, F x 3); if given, a disc at the tracked ball is used "
                "instead of an earlier player's ball, and frames with no known position add nothing")
ap.add_argument("--ball-radius", type=float, default=0.119)
args = ap.parse_args()

NB = 600
OUT = ROOT / "out"
SRC = ROOT / "play1_full" / args.src
DST = ROOT / "play1_full" / args.dst
CHK = OUT / "ball_masks_check"; CHK.mkdir(parents=True, exist_ok=True)
rc = json.load(open(ROOT / "cameras_full.json"))["cameras"]
names = sorted(p.name for p in SRC.iterdir() if p.is_dir())
tp = OUT / "body" / args.toff
toff = json.load(open(tp)) if tp.exists() else {}
TRACK = np.load(args.track) if args.track else None
kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * args.grow + 1,) * 2)

def ball(t):
    f0 = int(min(max(round(t), 0), 284))
    p = {k: v.to(DEV) for k, v in torch.load(OUT / args.player / f"{f0:06d}.pt").items()}
    N = p["means"].shape[0]
    p = {k: (v[-NB:] if torch.is_tensor(v) and v.dim() > 0 and v.shape[0] == N else v) for k, v in p.items()}
    return activated(p)

DS = 2
stats = {"frames": 0, "with_ball": 0, "ball_px_added": 0, "ball_px_already_in_sam": 0}
check = {(n, f) for n in names for f in (56, 64, 72, 80, 130)}
for n in names:
    (DST / n).mkdir(parents=True, exist_ok=True)
    c = rc[n]; K = torch.tensor(c["K"], dtype=torch.float32, device=DEV).clone(); K[:2] /= DS
    V = viewmat(c["cam_from_court"]).to(DEV); W, H = c["width"], c["height"]
    for mp in sorted((SRC / n).glob("*.png")):
        f = int(mp.stem)
        m = cv2.imread(str(mp), 0) > 127
        if TRACK is not None:
            b = np.zeros((H, W), np.uint8)
            X = TRACK[f]
            if not np.isnan(X[0]):
                x = np.array(c["K"], float) @ (np.array(c["cam_from_court"], float) @ np.append(X, 1.0))
                if x[2] > 0.1:
                    r = c["K"][0][0] * args.ball_radius / x[2] + args.grow
                    cv2.circle(b, (int(round(x[0] / x[2])), int(round(x[1] / x[2]))), int(round(r)), 1, -1)
            b = b > 0
        else:
            g = ball(f + float(toff.get(n, 0.0)))
            _, al, _ = rasterization(**{k: v.float() for k, v in g.items()}, viewmats=V[None], Ks=K[None],
                                     width=W // DS, height=H // DS, sh_degree=0, render_mode="RGB", packed=False,
                                     near_plane=0.2)
            b = (al[0, ..., 0] > args.min_alpha).cpu().numpy().astype(np.uint8)
            b = cv2.dilate(cv2.resize(b, (W, H), interpolation=cv2.INTER_NEAREST), kern) > 0
        stats["frames"] += 1
        if b.any():
            stats["with_ball"] += 1
            stats["ball_px_added"] += int((b & ~m).sum()); stats["ball_px_already_in_sam"] += int((b & m).sum())
        out = m | b
        cv2.imwrite(str(DST / n / mp.name), out.astype(np.uint8) * 255)
        if (n, f) in check:
            img = cv2.imread(str(ROOT / "play1_full" / "frames" / n / f"{f:06d}.jpg"))
            ys, xs = np.nonzero(out)
            if len(xs):
                cx, cy = int(xs.mean()), int(ys.mean()); s = int(max(np.ptp(xs), np.ptp(ys)) * 0.7) + 40
                x0, y0 = max(0, cx - s), max(0, cy - s); x1, y1 = min(W, cx + s), min(H, cy + s)
                v = img[y0:y1, x0:x1].copy()
                v[m[y0:y1, x0:x1]] = (0.5 * v[m[y0:y1, x0:x1]] + [0, 110, 0]).astype(np.uint8)
                v[(b & ~m)[y0:y1, x0:x1]] = (0.4 * v[(b & ~m)[y0:y1, x0:x1]] + [0, 140, 255]).astype(np.uint8)
                cv2.imwrite(str(CHK / f"{n}_{f:06d}.jpg"), cv2.resize(v, (480, int(480 * v.shape[0] / v.shape[1]))))
    print(n, "done", stats, flush=True)
json.dump(stats, open(OUT / "ball_masks_stats.json", "w"), indent=1)
print("wrote", DST, stats)
