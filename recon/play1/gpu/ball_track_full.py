"""Track the ball in 3D on every frame, not only in flight.

The earlier track (play1/ball_track.npy) covers the flight only; elsewhere the ball position was a guess near
the body, which is why v10/v11 lost the ball while it was held or dribbled.

Per camera and frame:
  candidates = pixels that differ from the empty-court plate in colour (not just darker, so shadows drop out)
               AND are outside the SAM 2 person mask (SAM is prompted on the player only, so the ball is excluded)
               AND lie within ~1.4 m of the player (projected), which drops passers-by outside the fence
  blobs of roughly ball size (0.119 m radius at the player's distance), reasonably round, not purple/blue
Per frame: RANSAC over cameras (triangulate a pair, count cameras whose blob reprojects close), then a least
squares fix from all agreeing cameras. Then outliers in time are removed and short gaps interpolated.
The original flight track is kept where it exists.

In:  play1_full/frames, play1_full/plates, play1_full/<masks_sam2v10>, cameras_full.json, out/<player>/NNNNNN.pt,
     play1/ball_track.npy
Out: play1/ball_track_full.npy (285 x 3, NaN where unknown), out/balltrack_check/*.jpg, out/balltrack_stats.json
"""
import argparse, json, time
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("--masks", default="masks_sam2v10")
ap.add_argument("--player", default="player_v11", help="trained player, only for the body's position per frame")
ap.add_argument("--radius", type=float, default=0.119, help="ball radius in m")
ap.add_argument("--reach", type=float, default=1.4, help="max distance of the ball from the body centre, m")
ap.add_argument("--inlier-px", type=float, default=14.0, help="reprojection tolerance at full resolution")
ap.add_argument("--max-gap", type=int, default=8, help="longest gap (frames) filled by interpolation")
ap.add_argument("--ds", type=int, default=2, help="detection at 1/ds resolution")
args = ap.parse_args()

OUT = ROOT / "out"; CHK = OUT / "balltrack_check"; CHK.mkdir(parents=True, exist_ok=True)
rc = json.load(open(ROOT / "cameras_full.json"))["cameras"]
names = sorted(rc)
F = 285; NB = 600; DS = args.ds
P = {n: np.array(rc[n]["K"], float) @ np.array(rc[n]["cam_from_court"], float) for n in names}
R = {n: np.array(rc[n]["cam_from_court"], float) for n in names}
fx = {n: rc[n]["K"][0][0] for n in names}

def project(n, X):
    x = P[n] @ np.append(X, 1.0)
    return x[:2] / x[2], x[2]

def body_centre(f):
    p = torch.load(OUT / args.player / f"{f:06d}.pt", map_location="cpu")
    return p["means"][:-NB].mean(0).numpy().astype(float)

body = np.array([body_centre(f) for f in range(F)])
plates = {n: cv2.imread(str(ROOT / "play1_full" / "plates" / f"{n}.png")) for n in names}
plates = {n: cv2.resize(v, (v.shape[1] // DS, v.shape[0] // DS), interpolation=cv2.INTER_AREA) for n, v in plates.items()}

def chroma(img):
    x = img.astype(np.float32) + 8
    return x / x.sum(2, keepdims=True)

PCH = {n: chroma(v) for n, v in plates.items()}
PLUM = {n: v.astype(np.float32).mean(2) for n, v in plates.items()}

def detect(n, f):
    """Ball-sized blobs (full-res centre, radius px, score) in camera n at frame f."""
    img = cv2.imread(str(ROOT / "play1_full" / "frames" / n / f"{f:06d}.jpg"))
    img = cv2.resize(img, (img.shape[1] // DS, img.shape[0] // DS), interpolation=cv2.INTER_AREA)
    H, W = img.shape[:2]
    m = cv2.imread(str(ROOT / "play1_full" / args.masks / n / f"{f:06d}.png"), 0)
    person = cv2.resize(m, (W, H), interpolation=cv2.INTER_NEAREST) > 127
    person = cv2.dilate(person.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    uv, z = project(n, body[f])
    if z <= 0.3:
        return []
    reach = fx[n] * args.reach / z / DS; r_exp = fx[n] * args.radius / z / DS
    yy, xx = np.ogrid[:H, :W]
    near = (xx - uv[0] / DS) ** 2 + (yy - uv[1] / DS) ** 2 < reach ** 2
    dch = np.abs(chroma(img) - PCH[n]).sum(2)                     # colour change, ignores pure darkening
    lum = img.astype(np.float32).mean(2)
    changed = (dch > 0.06) | (np.abs(lum - PLUM[n]) > 45) & (dch > 0.03)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    not_clothes = ~(((hsv[..., 0] >= 100) & (hsv[..., 0] <= 165) & (hsv[..., 1] > 60)) |     # purple / blue
                    ((hsv[..., 0] >= 35) & (hsv[..., 0] <= 85) & (hsv[..., 1] > 90)))         # green shoes
    cand = (changed & ~person & near & not_clothes).astype(np.uint8)
    cand = cv2.morphologyEx(cand, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    cand = cv2.morphologyEx(cand, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    k, lab, st, cen = cv2.connectedComponentsWithStats(cand, 8)
    a_exp = np.pi * max(r_exp, 1.5) ** 2
    out = []
    for i in range(1, k):
        a = st[i, cv2.CC_STAT_AREA]; w, h = st[i, 2], st[i, 3]
        if not (0.2 * a_exp <= a <= 2.6 * a_exp):
            continue
        fill = a / (w * h); aspect = max(w, h) / max(1, min(w, h))
        if fill < 0.4 or aspect > 2.2:
            continue
        score = min(a / a_exp, a_exp / a) * fill / aspect
        out.append((cen[i] * DS, r_exp * DS, score))
    out.sort(key=lambda t: -t[2])
    return out[:4]

def triangulate(obs):
    A = []
    for n, uv in obs:
        Pn = P[n]; A.append(uv[0] * Pn[2] - Pn[0]); A.append(uv[1] * Pn[2] - Pn[1])
    _, _, Vt = np.linalg.svd(np.array(A)); X = Vt[-1]
    return X[:3] / X[3]

def fit_frame(dets, f):
    cams = [n for n in names if dets[n]]
    best = (0, 1e9, None, None)
    for i, a in enumerate(cams):
        for b in cams[i + 1:]:
            for ca in dets[a]:
                for cb in dets[b]:
                    X = triangulate([(a, ca[0]), (b, cb[0])])
                    if X[2] < 0.05 or X[2] > 4.6 or np.linalg.norm(X[:2] - body[f][:2]) > args.reach + 0.4:
                        continue
                    inl, err = [], 0.0
                    for n in cams:
                        uv, z = project(n, X)
                        if z <= 0:
                            continue
                        d = min(np.linalg.norm(uv - c[0]) for c in dets[n])
                        if d < args.inlier_px:
                            inl.append((n, min(dets[n], key=lambda c: np.linalg.norm(uv - c[0]))[0])); err += d
                    if len(inl) > best[0] or (len(inl) == best[0] and err < best[1]):
                        best = (len(inl), err, X, inl)
    if best[0] < 2:
        return None, 0, None
    X = triangulate(best[3])
    errs = [np.linalg.norm(project(n, X)[0] - uv) for n, uv in best[3]]
    return X, best[0], float(np.mean(errs))

t0 = time.time()
track = np.full((F, 3), np.nan); ncam = np.zeros(F, int); rerr = np.full(F, np.nan)
alld = {}
for f in range(F):
    dets = {n: detect(n, f) for n in names}
    alld[f] = dets
    X, k, e = fit_frame(dets, f)
    if X is not None:
        track[f], ncam[f], rerr[f] = X, k, e
    if f % 20 == 0:
        print(f"frame {f}: {sum(len(v) for v in dets.values())} blobs, ball from {k} cameras"
              + (f" at ({X[0]:.2f}, {X[1]:.2f}, {X[2]:.2f}) err {e:.1f}px" if X is not None else "")
              + f"  {time.time() - t0:.0f}s", flush=True)

raw_found = int((~np.isnan(track[:, 0])).sum())
# time consistency: drop points that jump away from both neighbours (ball moves < ~0.3 m per frame)
for f in range(F):
    if np.isnan(track[f, 0]):
        continue
    nb = [track[g] for g in (f - 2, f - 1, f + 1, f + 2) if 0 <= g < F and not np.isnan(track[g, 0])]
    if len(nb) >= 2 and np.median([np.linalg.norm(track[f] - x) for x in nb]) > 0.45:
        track[f] = np.nan; ncam[f] = 0
# the flight track stays authoritative where it exists
flight = np.load(ROOT / "play1" / "ball_track.npy")
fl = ~np.isnan(flight[:, 0])
diff_fl = [float(np.linalg.norm(track[f] - flight[f])) for f in np.nonzero(fl)[0] if not np.isnan(track[f, 0])]
track[fl] = flight[fl]
# fill short gaps
ok = ~np.isnan(track[:, 0]); idx = np.nonzero(ok)[0]
filled = 0
for a, b in zip(idx[:-1], idx[1:]):
    if 1 < b - a <= args.max_gap + 1:
        for g in range(a + 1, b):
            t = (g - a) / (b - a); track[g] = (1 - t) * track[a] + t * track[b]; filled += 1
np.save(ROOT / "play1" / "ball_track_full.npy", track.astype(np.float32))

stats = dict(frames=F, detected_by_cameras=raw_found, kept_after_time_check=int(((ncam >= 2)).sum()),
             flight_frames=int(fl.sum()), gap_filled=filled, known_total=int((~np.isnan(track[:, 0])).sum()),
             median_cameras=float(np.median(ncam[ncam >= 2])) if (ncam >= 2).any() else 0,
             median_reproj_px=float(np.nanmedian(rerr)) if raw_found else None,
             vs_flight_track_median_m=float(np.median(diff_fl)) if diff_fl else None,
             unknown_frames=[int(f) for f in np.nonzero(np.isnan(track[:, 0]))[0]])
json.dump(stats, open(OUT / "balltrack_stats.json", "w"), indent=1)
print("ball track:", {k: v for k, v in stats.items() if k != "unknown_frames"})

# check images: each camera's crop around the player with the tracked ball (yellow) and blobs (cyan)
for f in (20, 40, 56, 64, 72, 80, 100, 140, 180, 240):
    tiles = []
    for n in names:
        img = cv2.imread(str(ROOT / "play1_full" / "frames" / n / f"{f:06d}.jpg"))
        uvb, zb = project(n, body[f]); s = int(fx[n] * 1.6 / max(zb, 0.5))
        cx, cy = int(uvb[0]), int(uvb[1])
        for c in alld[f][n]:
            cv2.circle(img, (int(c[0][0]), int(c[0][1])), int(c[1]) + 4, (255, 255, 0), 2)
        if not np.isnan(track[f, 0]):
            uv, z = project(n, track[f]); r = fx[n] * args.radius / max(z, 0.1)
            cv2.circle(img, (int(uv[0]), int(uv[1])), int(r) + 2, (0, 230, 255), 3)
        y0, x0 = max(0, cy - s), max(0, cx - s)
        t = img[y0:cy + s, x0:cx + s]
        if t.size:
            tiles.append(cv2.resize(t, (300, 300)))
    if tiles:
        cv2.imwrite(str(CHK / f"{f:06d}.jpg"), np.hstack(tiles))
print("done")
