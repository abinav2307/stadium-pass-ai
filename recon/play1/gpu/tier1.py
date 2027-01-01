"""Tier 1 seat views: move one real camera's footage to a nearby seat using depth (no AI, no learned colour).

For every pixel of the new seat we find the 3D point it sees (depth from the reconstructed court + the
fitted body for this frame), look that point up in ONE real camera's frame and copy the real pixel.
Where the point was hidden behind the player in that camera, the colour comes from the same camera's
empty-court plate. Only pixels outside the camera's picture fall back to the reconstruction.

With --holdout <cam>, the seat is placed exactly at another real camera and the result is written next to
that camera's real footage, with PSNR/SSIM, to show how close Tier 1 gets to the real thing.
"""
import argparse, json, math, os
from pathlib import Path

import cv2
import imageio.v2 as imageio
import numpy as np
import torch
import torch.nn.functional as F
from gsplat import rasterization

from common import DEV, ROOT, activated, viewmat, ssim

ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True)
ap.add_argument("--src", required=True, help="real camera whose footage is moved, e.g. cam04")
ap.add_argument("--shift", default="0,0,0", help="seat = camera centre + this (court metres: x toward the hoop, y toward the open side, z up)")
ap.add_argument("--holdout", default=None, help="put the seat exactly at this real camera and compare with its footage")
ap.add_argument("--player", default="player_v8")
ap.add_argument("--first", type=int, default=0)
ap.add_argument("--last", type=int, default=284)
ap.add_argument("--crop", default="1920,1080")
ap.add_argument("--roi", default="", help="x0,y0,x1,y1 in the source frame where passers-by walk (blurred)")
ap.add_argument("--roi-holdout", default="", help="same, in the held-out camera's frame")
ap.add_argument("--out", default=str(ROOT / "out"))
args = ap.parse_args()

OUT = Path(args.out); R = OUT / "tier1"; R.mkdir(parents=True, exist_ok=True)
rc = json.load(open(ROOT / "cameras_full.json"))["cameras"]
def cam(n):
    c = rc[n]
    return (torch.tensor(c["K"], dtype=torch.float32, device=DEV), viewmat(c["cam_from_court"]).to(DEV), c["width"], c["height"])
Ks, Vs, Ws, Hs = cam(args.src)
Cs = torch.linalg.inv(Vs)[:3, 3]
if args.holdout:
    Kt, Vt, Wt, Ht = cam(args.holdout)
else:
    Kt, Wt, Ht = Ks.clone(), Ws, Hs
    shift = torch.tensor([float(v) for v in args.shift.split(",")], device=DEV)
    Ct = Cs + shift
    Vt = Vs.clone(); Vt[:3, 3] = -Vt[:3, :3] @ Ct                    # same direction as the camera, moved
Ct = torch.linalg.inv(Vt)[:3, 3]
base = float((Ct - Cs).norm())
print(f"{args.name}: footage from {args.src}, seat moved {base:.2f} m "
      f"({', '.join(f'{v:+.2f}' for v in (Ct - Cs).tolist())} m in x,y,z)" + (f" = {args.holdout}" if args.holdout else ""), flush=True)

# ---- scene: frozen court (net at rest; the real net is in the footage) + the fitted player for each frame
court = torch.load(OUT / "court.pt")
cp = activated({k: court[k].to(DEV) for k in ("means", "scales", "quats", "opacities", "sh0", "shN")}); SH = int(court["sh_degree"])
toff = json.load(open(OUT / "body" / "time_offsets.json")) if (OUT / "body" / "time_offsets.json").exists() else {}
TS = float(toff.get(args.src, 0.0))
NB = 600
def player_raw(f):
    f = int(min(max(f, 0), 284))
    p = {k: v.to(DEV) for k, v in torch.load(OUT / args.player / f"{f:06d}.pt").items()}
    z = p["means"][:-NB, 2]; low = torch.quantile(z[::7], 0.001)
    if 0 < float(low) < 0.06:
        p["means"] = p["means"].clone(); p["means"][:-NB, 2] -= low
    return p
def player_at(t):
    f0 = int(math.floor(t)); w = t - f0; a = player_raw(f0)
    if w < 1e-4: return activated(a)
    b = player_raw(f0 + 1)
    return activated({"means": a["means"] * (1 - w) + b["means"] * w, "quats": F.normalize(a["quats"] * (1 - w) + b["quats"] * w, dim=-1),
                      "scales": a["scales"], "opacities": a["opacities"], "sh0": a["sh0"]})

def render(g, V, K, w, h, sh):
    out, al, _ = rasterization(**g, viewmats=V[None], Ks=K[None], width=w, height=h, sh_degree=sh,
                               render_mode="RGB+ED", packed=False, near_plane=0.2)
    return out[0, ..., :3], out[0, ..., 3], al[0, ..., 0]

def sample(img, u, v, mode="bilinear"):
    h, w = img.shape[:2]
    g = torch.stack([u / w * 2 - 1, v / h * 2 - 1], -1)[None]
    x = img.permute(2, 0, 1)[None].float() if img.dim() == 3 else img[None, None].float()
    return F.grid_sample(x, g, align_corners=False, mode=mode, padding_mode="border")[0].permute(1, 2, 0)

def rays(K, w, h):
    yy, xx = torch.meshgrid(torch.arange(h, device=DEV), torch.arange(w, device=DEV), indexing="ij")
    return torch.stack([(xx + 0.5 - K[0, 2]) / K[0, 0], (yy + 0.5 - K[1, 2]) / K[1, 1], torch.ones_like(xx, dtype=torch.float32)], -1)
RT = rays(Kt, Wt, Ht)
VtI = torch.linalg.inv(Vt)

# ---- footage, plate, passers-by blur (done on the source frames, before anything is moved)
FR = ROOT / "play1_full" / "frames"
def load(n, f): return cv2.imread(str(FR / n / f"{f:06d}.jpg"))
plate_np = cv2.imread(str(ROOT / "play1_full" / "plates" / f"{args.src}.png"))
frames = list(range(args.first, args.last + 1))
def find_people(camname, roi, K, V, toff):
    """Boxes around passers-by in one camera's frames (difference from its empty-court plate inside roi)."""
    bx = {f: [] for f in frames}
    if not roi: return bx
    x0, y0, x1, y1 = [int(v) for v in roi.split(",")]; s = 4
    pl = cv2.resize(cv2.imread(str(ROOT / "play1_full" / "plates" / f"{camname}.png")), None, fx=1 / s, fy=1 / s, interpolation=cv2.INTER_AREA).astype(np.float32)
    smalls = {f: cv2.resize(load(camname, f), None, fx=1 / s, fy=1 / s, interpolation=cv2.INTER_AREA) for f in frames}
    pl *= np.median(np.stack(list(smalls.values())[::6]), 0).mean((0, 1)) / pl.mean((0, 1)); pl = np.clip(pl, 0, 255).astype(np.uint8)
    for f in frames:
        p = player_at(f + toff)["means"][:-NB]                       # player's box in this camera (from the body fit)
        Xc = p @ V[:3, :3].T + V[:3, 3]; u = (K[0, 0] * Xc[:, 0] / Xc[:, 2] + K[0, 2]); v = (K[1, 1] * Xc[:, 1] / Xc[:, 2] + K[1, 2])
        pb = (float(u.min()) - 40, float(v.min()) - 40, float(u.max()) + 40, float(v.max()) + 40)
        d = cv2.absdiff(smalls[f], pl).max(2); m = np.zeros_like(d, np.uint8)
        m[y0 // s:y1 // s, x0 // s:x1 // s] = d[y0 // s:y1 // s, x0 // s:x1 // s] > 40
        n, lab, st, _ = cv2.connectedComponentsWithStats(cv2.dilate(m, np.ones((5, 3), np.uint8)))
        for k in range(1, n):
            x, y, w, h, a = st[k]
            if h < 9 or a < 30 or h < 0.9 * w: continue
            X, Y, Wb, Hb = x * s, y * s, w * s, h * s
            if X < pb[2] and X + Wb > pb[0] and Y < pb[3] and Y + Hb > pb[1]: continue
            for g in range(f - 4, f + 5):
                if g in bx: bx[g].append((X - 16, Y - 24, X + Wb + 16, Y + Hb + 16))
    return bx
boxes = find_people(args.src, args.roi, Ks, Vs, TS)
def blur_people(img, f, bx=None):
    for (a, b, c, d) in (boxes if bx is None else bx)[f]:
        a, b, c, d = int(max(0, a)), int(max(0, b)), int(min(img.shape[1], c)), int(min(img.shape[0], d))
        if c - a > 4 and d - b > 4:
            roi = img[b:d, a:c]; k = max(31, (max(roi.shape[:2]) // 3) | 1); img[b:d, a:c] = cv2.GaussianBlur(roi, (k, k), 0)
    return img
PLATE = torch.from_numpy(plate_np[:, :, ::-1].copy()).to(DEV).float()
if args.holdout:
    hboxes = find_people(args.holdout, args.roi_holdout, Kt, Vt, float(toff.get(args.holdout, 0.0)))

# ---- crop that follows the player and keeps the hoop in frame
RIM = torch.tensor([8.93, 0.0, 3.05], device=DEV)
def proj(V, K, X):
    Xc = X @ V[:3, :3].T + V[:3, 3]; return K[0, 0] * Xc[..., 0] / Xc[..., 2] + K[0, 2], K[1, 1] * Xc[..., 1] / Xc[..., 2] + K[1, 2]
track = []
for f in frames:
    p = player_at(f + TS)["means"][:-NB]
    pu, pv = proj(Vt, Kt, p.mean(0)); hu, hv = proj(Vt, Kt, RIM)
    track.append((0.62 * float(pu) + 0.38 * float(hu), 0.5 * float(pv) + 0.5 * float(hv)))
track = np.array(track)
def smooth(a, sig=12):
    k = np.exp(-0.5 * (np.arange(-3 * sig, 3 * sig + 1) / sig) ** 2); k /= k.sum()
    return np.convolve(np.pad(a, 3 * sig, mode="edge"), k, mode="valid")
cw, ch = [int(v) for v in args.crop.split(",")]
tx = np.clip(smooth(track[:, 0]), cw / 2, Wt - cw / 2); ty = np.clip(smooth(track[:, 1]), ch / 2, Ht - ch / 2)

# ---- render
writer = imageio.get_writer(str(R / f"{args.name}.mp4"), fps=30000 / 1001, codec="libx264", quality=None,
                            output_params=["-crf", "15", "-preset", "veryfast", "-pix_fmt", "yuv420p"], macro_block_size=8)
if args.holdout:
    wcmp = imageio.get_writer(str(R / f"{args.name}_vs_real.mp4"), fps=30000 / 1001, codec="libx264", quality=None,
                              output_params=["-crf", "16", "-preset", "veryfast", "-pix_fmt", "yuv420p"], macro_block_size=8)
stats = {"psnr": [], "ssim": [], "psnr_player": [], "err_px": [], "from_plate": [], "from_model": []}
DS = 2
for i, f in enumerate(frames):
    src = torch.from_numpy(blur_people(load(args.src, f), f)[:, :, ::-1].copy()).to(DEV).float()
    pl = player_at(f + TS)
    # depth at the seat: court, then the player on top (player edge widened a little so the real edge comes along)
    if i == 0:
        crgb, cd, ca = render(cp, Vt, Kt, Wt, Ht, SH)
        Kd = Ks.clone(); Kd[:2] /= DS
        _, scd, sca = render(cp, Vs, Kd, Ws // DS, Hs // DS, SH)
        scd = torch.where(sca > 0.5, scd, torch.full_like(scd, 1e6))
    _, pd, pa = render(pl, Vt, Kt, Wt, Ht, 0)
    pmask = (pa > 0.5).float()[None, None]
    grow = F.max_pool2d(pmask, 9, 1, 4)[0, 0] > 0
    pd_far = torch.where(pa > 0.5, pd, torch.full_like(pd, 1e6))
    pd_grow = -F.max_pool2d(-pd_far[None, None], 9, 1, 4)[0, 0]
    sky = (ca < 0.5) & ~grow
    D = torch.where(grow, pd_grow, cd)
    # where each seat pixel lands in the real camera
    P = Ct + (RT * D[..., None]) @ VtI[:3, :3].T
    dirs = RT @ VtI[:3, :3].T
    Xs = torch.where(sky[..., None], dirs @ Vs[:3, :3].T, P @ Vs[:3, :3].T + Vs[:3, 3])
    z = Xs[..., 2].clamp(min=1e-4)
    u = Ks[0, 0] * Xs[..., 0] / z + Ks[0, 2]; v = Ks[1, 1] * Xs[..., 1] / z + Ks[1, 2]
    inside = (Xs[..., 2] > 0.05) & (u >= 0) & (u < Ws) & (v >= 0) & (v < Hs)
    # visibility in the real camera: compare with what the camera itself sees at that pixel
    _, spd, spa = render(pl, Vs, Kd, Ws // DS, Hs // DS, 0)
    sdep = torch.where(spa > 0.5, torch.minimum(spd, scd), scd)
    sp_mask = (spa > 0.5).float()
    dm = sample(sdep[..., None], u / DS, v / DS, "nearest")[..., 0]
    smk = sample(sp_mask[..., None], u / DS, v / DS, "nearest")[..., 0] > 0.5
    hidden = (~sky) & (z > dm * 1.03 + 0.12)
    # seat says background but the camera sees the player there -> the camera's view of that spot is blocked: use the plate
    hidden |= (~grow) & smk
    col = sample(src, u, v)
    col = torch.where(hidden[..., None], sample(PLATE, u, v), col)
    model = (crgb.clamp(0, 1) * 255)
    col = torch.where(inside[..., None], col, model)
    img = col.clamp(0, 255).byte().cpu().numpy()
    x0 = int(round(tx[i] - cw / 2)); y0 = int(round(ty[i] - ch / 2))
    crop = img[y0:y0 + ch, x0:x0 + cw]
    if (cw, ch) != (1920, 1080): crop = cv2.resize(crop, (1920, 1080), interpolation=cv2.INTER_AREA)
    writer.append_data(np.ascontiguousarray(crop))
    # how far a +-5 cm depth error moves the player in this seat (pixels)
    pz = pd[pa > 0.5]
    if len(pz):
        stats["err_px"].append(float((Kt[0, 0] * base * 0.05 / pz.median() ** 2)))
    stats["from_plate"].append(float((hidden & inside).float().mean())); stats["from_model"].append(float((~inside).float().mean()))
    if args.holdout:
        real = blur_people(load(args.holdout, f), f, hboxes)[:, :, ::-1]
        rcrop = np.ascontiguousarray(real[y0:y0 + ch, x0:x0 + cw])
        a = torch.from_numpy(crop).float().permute(2, 0, 1)[None].to(DEV) / 255; b = torch.from_numpy(rcrop).float().permute(2, 0, 1)[None].to(DEV) / 255
        mse = float(((a - b) ** 2).mean()); stats["psnr"].append(10 * math.log10(1 / max(mse, 1e-10))); stats["ssim"].append(float(ssim(a, b)))
        pm = grow[y0:y0 + ch, x0:x0 + cw]
        if int(pm.sum()) > 100:
            msep = float(((a - b) ** 2).mean(1)[0][pm].mean()); stats["psnr_player"].append(10 * math.log10(1 / max(msep, 1e-10)))
        if (cw, ch) == (1920, 1080):
            half = lambda x: cv2.resize(x, (960, 540), interpolation=cv2.INTER_AREA)
            wcmp.append_data(np.ascontiguousarray(np.hstack([half(crop), half(rcrop)])))
    if f % 30 == 0:
        print(f"  f{f}: from footage {100 * (1 - stats['from_plate'][-1] - stats['from_model'][-1]):.1f}%, "
              f"from plate {100 * stats['from_plate'][-1]:.2f}%, from model {100 * stats['from_model'][-1]:.2f}%"
              + (f", PSNR {stats['psnr'][-1]:.1f} dB" if args.holdout else ""), flush=True)
writer.close()
if args.holdout: wcmp.close()
summary = {"name": args.name, "src": args.src, "holdout": args.holdout, "shift_m": [round(v, 3) for v in (Ct - Cs).tolist()],
           "distance_m": round(base, 3), "crop": [cw, ch],
           "err_px_median": round(float(np.median(stats["err_px"])), 2) if stats["err_px"] else None,
           "pct_from_footage": round(100 * (1 - np.mean(stats["from_plate"]) - np.mean(stats["from_model"])), 2),
           "pct_from_plate": round(100 * float(np.mean(stats["from_plate"])), 2), "pct_from_model": round(100 * float(np.mean(stats["from_model"])), 2)}
if args.holdout:
    summary.update(psnr=round(float(np.mean(stats["psnr"])), 2), ssim=round(float(np.mean(stats["ssim"])), 4),
                   psnr_player=round(float(np.mean(stats["psnr_player"])), 2) if stats["psnr_player"] else None)
json.dump(summary, open(R / f"{args.name}.json", "w"), indent=1)
print("summary:", summary, flush=True)
