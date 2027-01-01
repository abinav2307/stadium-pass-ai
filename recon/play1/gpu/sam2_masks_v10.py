"""v10 masks: SAM 2 player masks judged on their own merits, not against the old oversized masks.

v7/v7b compared each SAM 2 mask with the old mask, which carries a ~20 px safety border, so correct tight
masks looked "too small" and only 55% (v7) / 25% (v7b) were kept. Here a SAM 2 mask is accepted when:
  1. SAM 2's own predicted quality score is high enough            (--min-score)
  2. it agrees with the fitted 3D body projected into that camera  (--min-body-iou, IoU vs a slightly grown
     body silhouette; the body is tight, unlike the old masks)
  3. it is a plausible size compared with that body silhouette      (--min-ratio .. --max-ratio)
  4. it contains the prompt points (from the player's core)
Then a second pass checks each camera over time: a mask that disagrees with BOTH neighbours (IoU after
aligning centroids) and has a lowish score is treated as an outlier.
Rejected views fall back to the nearest accepted SAM 2 mask in time (shifted by the body's motion), and only
then to the projected body silhouette, never to the old oversized mask. The ball and other blobs of the old
mask are kept as they were (SAM is prompted on the player only).

In:  play1_full/frames, play1_full/masks (only to find the player), out/<player>/NNNNNN.pt, cameras_full.json
Out: play1_full/<SP_SAM_OUT, default masks_sam2v10>/camXX/NNNNNN.png, out/<tag>_check/*.jpg, out/<tag>_stats.json
"""
import argparse, json, os, time
from pathlib import Path

import cv2
import numpy as np
import torch
from gsplat import rasterization

from common import DEV, activated, viewmat

ROOT = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("--model", default="facebook/sam2.1-hiera-large")
ap.add_argument("--player", default="player_v8")
ap.add_argument("--first", type=int, default=0)
ap.add_argument("--last", type=int, default=284)
ap.add_argument("--min-score", type=float, default=0.70)
ap.add_argument("--min-body-iou", type=float, default=0.55)
ap.add_argument("--min-ratio", type=float, default=0.55, help="SAM area / grown body-silhouette area")
ap.add_argument("--max-ratio", type=float, default=1.45)
ap.add_argument("--grow", type=int, default=6, help="px the body silhouette is grown before comparing (pose error)")
ap.add_argument("--tag", default="sam2v10")
ap.add_argument("--out", default=str(ROOT / "out"))
args = ap.parse_args()

SRC = ROOT / "play1_full" / "masks"
DST = ROOT / "play1_full" / os.environ.get("SP_SAM_OUT", "masks_sam2v10")
OUT = Path(args.out); (OUT / f"{args.tag}_check").mkdir(parents=True, exist_ok=True)
rc = json.load(open(ROOT / "cameras_full.json"))["cameras"]
names = sorted(p.name for p in SRC.iterdir() if p.is_dir())
toff = json.load(open(OUT / "body" / "time_offsets.json")) if (OUT / "body" / "time_offsets.json").exists() else {}
NB = 600

from sam2.sam2_image_predictor import SAM2ImagePredictor
pred = SAM2ImagePredictor.from_pretrained(args.model, device="cuda")
torch.autocast("cuda", dtype=torch.bfloat16).__enter__()

def player_body(t):
    f0 = int(min(max(round(t), 0), 284))
    p = {k: v.to(DEV) for k, v in torch.load(OUT / args.player / f"{f0:06d}.pt").items()}
    N = p["means"].shape[0]
    p = {k: (v[:-NB] if torch.is_tensor(v) and v.dim() > 0 and v.shape[0] == N else v) for k, v in p.items()}   # body only, no ball
    return activated(p)

DS = 2
def body_silhouette(n, f):
    c = rc[n]; K = torch.tensor(c["K"], dtype=torch.float32, device=DEV).clone(); K[:2] /= DS
    V = viewmat(c["cam_from_court"]).to(DEV); w, h = c["width"] // DS, c["height"] // DS
    g = player_body(f + float(toff.get(n, 0.0)))
    with torch.autocast("cuda", enabled=False):
        _, al, _ = rasterization(**{k: v.float() for k, v in g.items()}, viewmats=V[None], Ks=K[None], width=w, height=h,
                                 sh_degree=0, render_mode="RGB", packed=False, near_plane=0.2)
    m = (al[0, ..., 0] > 0.5).cpu().numpy().astype(np.uint8)
    return cv2.resize(m, (c["width"], c["height"]), interpolation=cv2.INTER_NEAREST) > 0

def grow(m, r): return cv2.dilate(m.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2)) > 0
def iou(a, b): u = (a | b).sum(); return (a & b).sum() / u if u else 0.0
def centroid(m):
    ys, xs = np.nonzero(m); return (xs.mean(), ys.mean()) if len(xs) else (0.0, 0.0)
def shift(m, dx, dy):
    M = np.float32([[1, 0, dx], [0, 1, dy]]); return cv2.warpAffine(m.astype(np.uint8), M, (m.shape[1], m.shape[0]), flags=cv2.INTER_NEAREST) > 0

stats = {"accepted": 0, "outlier_temporal": 0, "fallback_neighbour": 0, "fallback_body": 0, "empty": 0,
         "reject_score": 0, "reject_body_iou": 0, "reject_ratio": 0, "reject_points": 0}
scores_all = []
check = {(n, f) for n in names for f in (60, 140, 220)}
t0 = time.time()
for n in names:
    (DST / n).mkdir(parents=True, exist_ok=True)
    frames = list(range(args.first, args.last + 1))
    res = {}   # f -> dict(mask=full-res bool or None, score, body, other, crop, img)
    for f in frames:
        src = SRC / n / f"{f:06d}.png"
        old = cv2.imread(str(src), 0) > 127
        k, lab, st, _ = cv2.connectedComponentsWithStats(old.astype(np.uint8), 8)
        body = body_silhouette(n, f)
        if k < 2 or st[1:, cv2.CC_STAT_AREA].max() < 200:
            res[f] = dict(mask=None, score=0, body=body, other=old, empty=True); continue
        pid = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA])); player = lab == pid
        H, W = old.shape; x, y, w, h = st[pid, :4]
        cx, cy, s = x + w / 2, y + h / 2, max(512, max(w, h) * 1.35)
        X0, Y0, X1, Y1 = int(max(0, cx - s / 2)), int(max(0, cy - s / 2)), int(min(W, cx + s / 2)), int(min(H, cy + s / 2))
        img = cv2.imread(str(ROOT / "play1_full" / "frames" / n / f"{f:06d}.jpg"))[Y0:Y1, X0:X1, ::-1].copy()
        pc = player[Y0:Y1, X0:X1]
        pad = max(4, int(0.03 * max(w, h)))
        box = np.array([x - X0 - pad, y - Y0 - pad, x - X0 + w + pad, y - Y0 + h + pad], np.float32)
        dist = cv2.distanceTransform(pc.astype(np.uint8), cv2.DIST_L2, 5); d = dist.copy(); pts = []
        for _ in range(3):
            yy, xx = np.unravel_index(np.argmax(d), d.shape)
            if d[yy, xx] <= 0: break
            pts.append([xx, yy]); cv2.circle(d, (int(xx), int(yy)), int(max(8, h * 0.18)), 0, -1)
        pred.set_image(img)
        masks, scores, _ = pred.predict(point_coords=np.array(pts, np.float32), point_labels=np.ones(len(pts), np.int32),
                                        box=box, multimask_output=True)
        bodyc = grow(body[Y0:Y1, X0:X1], args.grow)
        near = grow(pc, max(6, int(0.06 * max(w, h))))      # never reach far outside where the player was found
        best, best_s, why = None, 0.0, None
        for kk in np.argsort(-np.asarray(scores)):
            sm = (masks[kk] > 0.5) & near
            if sm.sum() == 0: continue
            n2, lab2, st2, _ = cv2.connectedComponentsWithStats(sm.astype(np.uint8), 8)
            if n2 > 2: sm = lab2 == (1 + int(np.argmax(st2[1:, cv2.CC_STAT_AREA])))
            sc = float(scores[kk]); bi = iou(sm, bodyc); ratio = sm.sum() / max(1, bodyc.sum())
            hits = all(sm[int(py), int(px)] for px, py in pts)
            if sc < args.min_score: why = why or "reject_score"; continue
            if bi < args.min_body_iou: why = why or "reject_body_iou"; continue
            if not (args.min_ratio < ratio < args.max_ratio): why = why or "reject_ratio"; continue
            if not hits: why = why or "reject_points"; continue
            best, best_s = sm, sc; break
        full = None
        if best is not None:
            full = np.zeros_like(old); full[Y0:Y1, X0:X1] = best
        elif why: stats[why] += 1
        scores_all.append(float(np.max(scores)))
        res[f] = dict(mask=full, score=best_s, body=body, other=old & ~player, crop=(X0, Y0, X1, Y1), img=img, pts=pts, pc=pc)
    # temporal pass: drop masks that disagree with both neighbours, unless SAM was very sure
    acc = [f for f in frames if res[f].get("mask") is not None]
    for i, f in enumerate(acc):
        nb = [g for g in (acc[i - 1] if i > 0 else None, acc[i + 1] if i + 1 < len(acc) else None) if g is not None and abs(g - f) <= 3]
        if len(nb) < 2 or res[f]["score"] >= 0.9: continue
        a = res[f]["mask"]; ca = centroid(a); bad = 0
        for g in nb:
            b = res[g]["mask"]; cb = centroid(b)
            if iou(a, shift(b, ca[0] - cb[0], ca[1] - cb[1])) < 0.6: bad += 1
        if bad == 2: res[f]["outlier"] = True
    for f in frames:
        r = res[f]
        if r.get("empty"):
            cv2.imwrite(str(DST / n / f"{f:06d}.png"), r["other"].astype(np.uint8) * 255); stats["empty"] += 1; continue
        m = r["mask"]
        if m is not None and r.get("outlier"):
            stats["outlier_temporal"] += 1; m = None
        if m is not None:
            stats["accepted"] += 1
        else:
            good = [g for g in frames if res[g].get("mask") is not None and not res[g].get("outlier")]
            g = min(good, key=lambda g: abs(g - f)) if good else None
            if g is not None and abs(g - f) <= 4:
                cb, cf = centroid(res[g]["body"]), centroid(r["body"])      # move it with the body
                m = shift(res[g]["mask"], cf[0] - cb[0], cf[1] - cb[1]); stats["fallback_neighbour"] += 1
            else:
                m = grow(r["body"], 2); stats["fallback_body"] += 1
        out = r["other"] | m
        cv2.imwrite(str(DST / n / f"{f:06d}.png"), out.astype(np.uint8) * 255)
        if (n, f) in check:
            X0, Y0, X1, Y1 = r["crop"]; vis = r["img"][:, :, ::-1].copy(); ov = vis.copy()
            ov[r["pc"] & ~m[Y0:Y1, X0:X1]] = (0, 0, 255); ov[m[Y0:Y1, X0:X1]] = (0, 200, 0)
            vis = cv2.addWeighted(vis, 0.55, ov, 0.45, 0)
            sc = 640 / max(vis.shape[:2])
            cv2.imwrite(str(OUT / f"{args.tag}_check" / f"{n}_{f:06d}.jpg"), cv2.resize(vis, None, fx=sc, fy=sc))
    print(f"{n} done {time.time() - t0:.0f}s {stats}", flush=True)
tot = sum(stats[k] for k in ("accepted", "outlier_temporal", "fallback_neighbour", "fallback_body"))
stats["sam_share_after_fallbacks"] = round((stats["accepted"] + stats["fallback_neighbour"]) / max(1, tot), 3)
stats["sam_score_median"] = round(float(np.median(scores_all)), 3) if scores_all else None
json.dump(stats, open(OUT / f"{args.tag}_stats.json", "w"), indent=1)
print("masks written to", DST, stats)
