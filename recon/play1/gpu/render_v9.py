"""v9 renders: the player is coloured from ONE real camera at a time, at native resolution.

v8 blended 2-3 cameras per pixel. Each camera's pixels land a few pixels apart once warped to the seat
(the body model is a few cm off), so blending doubled and smeared detail like the lettering on the hoodie.
v9 picks the best camera for the seat (visible + closest in angle), takes the player's pixels from it alone,
and fills only what it can't see from the next-best camera, pixel by pixel. When the best camera changes
(orbits), it cross-fades over 8 frames; a switch needs a clear margin so it doesn't flicker back and forth.
The angle gate is relaxed (35-50 degrees) so seats between cameras still use real pixels, and the v8 edge
feather and weight smoothing are off by default. Everything else is v8 (court shading, time offsets,
feet on the court, simulated net).

v8 notes: v6 plus five changes aimed at the "pasted on" look and the patchy texture.

  * court shading from the footage: around the player (and the ball), every court pixel is looked up in the
    real frames and compared with that camera's empty-court plate. The ratio (frame / plate) is the shadow and
    any change in light at that instant; it is smoothed, blended over the cameras and applied to the trained
    court, feathered out to the untouched court ~3.5 m away. Shadows and contact darkening come from the footage.
  * per-camera time offsets (out/body/time_offsets.json): camera c is looked up where the body was at its own
    capture instant (player depth and pixel positions shifted by the body's motion over the offset).
  * calmer camera blending: camera weights are smoothed over the image (patches, not pixels) and sharpened, so
    one well-aligned camera dominates each region instead of a pixel-level mix of slightly misaligned views.
  * soft edges: the player's outline is feathered slightly to match the softness of the real footage.
  * feet on the court: a body hovering a few cm above the court is lowered onto it.

v6 notes:

v5 renders: same trained court + full-resolution player, two rendering upgrades.

  --mode aa    anti-aliased splatting (gsplat's Mip-Splatting-style 2D filter) for the player, rendered at
               --ss times the output size and shrunk down. Removes the sparkle of sub-pixel gaussians.
  --mode real  as aa, and the player's colours come from the real cameras at that instant: every player pixel
               is placed in 3D (from the rendered player depth), looked up in each of the 8 synced frames
               where that camera really sees it (depth test against the player seen from that camera, and
               inside that camera's player mask), and blended, favouring cameras whose viewing angle is
               closest to the seat's. Where no camera sees a pixel, the learned colour is kept.

  python render_v5.py --seat courtside --mode real
  python render_v5.py --seat courtside --bullet 140 --mode real
Output: out/renders/<seat>[_bullet<F>]_<player>_<mode>.mp4
"""
import argparse
import json
import os
import math
from pathlib import Path

import cv2
import imageio.v2 as imageio
import numpy as np
import torch
import torch.nn.functional as F
from gsplat import rasterization

from common import DEV, ROOT, activated, intrinsics, look_at, viewmat

ap = argparse.ArgumentParser()
ap.add_argument("--seat", default="courtside")
ap.add_argument("--mode", choices=["aa", "real"], default="real")
ap.add_argument("--player", default="player_v4full")
ap.add_argument("--bullet", type=int, default=None)
ap.add_argument("--orbit-seconds", type=float, default=5.0)
ap.add_argument("--orbit-radius", type=float, default=4.5)
ap.add_argument("--orbit-height", type=float, default=1.7)
ap.add_argument("--width", type=int, default=1920)
ap.add_argument("--height", type=int, default=1080)
ap.add_argument("--ss", type=int, default=2, help="render at ss x the size, then shrink (supersampling)")
ap.add_argument("--first", type=int, default=0)
ap.add_argument("--last", type=int, default=284)
ap.add_argument("--sharp", type=float, default=0.03, help="how strongly to prefer the closest camera angle")
ap.add_argument("--gate-lo", type=float, default=0.64, help="cos of the angle beyond which real colours are not used")
ap.add_argument("--gate-hi", type=float, default=0.82, help="cos of the angle within which real colours are fully used")
ap.add_argument("--out", default=str(ROOT / "out"))
ap.add_argument("--seats", default="seats_v6.json")
ap.add_argument("--net", choices=["recon", "sim", "static"], default="recon", help="reconstructed (v6), simulated (net_sim.py) or frozen net")
ap.add_argument("--agree", type=float, default=0.14, help="how far a camera colour may be from the model's before it is distrusted")
ap.add_argument("--ground-radius", type=float, default=3.5, help="metres around the player where court shading comes from the footage")
ap.add_argument("--blend-sigma", type=float, default=8.0, help="px (at render size) over which camera weights are smoothed")
ap.add_argument("--feather", type=float, default=0.0, help="px (at render size) of edge softening; 0 = off")
ap.add_argument("--toff", default=str(ROOT / "out" / "body" / "time_offsets.json"))
ap.add_argument("--tag", default="v9")
ap.add_argument("--switch-margin", type=float, default=1.15)
ap.add_argument("--fade-frames", type=int, default=8)
args = ap.parse_args()
OUT = Path(args.out); (OUT / "renders").mkdir(parents=True, exist_ok=True)
FPS = 30000 / 1001
W, H, SS = args.width, args.height, args.ss

court = torch.load(OUT / "court.pt"); sh = int(court["sh_degree"])
_craw = {k: court[k].to(DEV) for k in ("means", "scales", "quats", "opacities", "sh0", "shN")}
if os.environ.get("SP_CLEAN_COURT"):
    # remove floaters that show from raised seats (same rule as tier1.py --scene model): Gaussians floating over the
    # playing area (the hoop kept), very large ones, and large faint ones
    _m, _sc, _op = _craw["means"], torch.exp(_craw["scales"]).max(-1).values, torch.sigmoid(_craw["opacities"]).flatten()
    _vol = (_m[:, 0].abs() < 10.4) & (_m[:, 1].abs() < 6.6) & (_m[:, 2] > 0.12) & (_m[:, 2] < 3.4) & ~((_m[:, 0] > 8.2) & (_m[:, 1].abs() < 1.4))
    _drop = _vol | (_sc > 1.2) | ((_op < 0.35) & (_sc > 0.4))
    _craw = {k: v[~_drop] for k, v in _craw.items()}
    print(f"court cleaned: removed {int(_drop.sum()):,} Gaussians", flush=True)
_netinfo = OUT / "net_dyn" / "court_keep.pt"
_net_rest = None; _sim = None
if args.net == "sim" and (OUT / "net" / "net_frames.npz").exists():
    nz = np.load(OUT / "net" / "net_frames.npz"); meta = json.loads(str(nz["meta"]))
    rcen = torch.tensor(meta["rim_center"], dtype=torch.float32, device=DEV)
    rim_r, net_len = float(meta["rim_radius"]), float(meta["net_length"])
    d = _craw["means"] - rcen; r = torch.linalg.norm(d[:, :2], dim=1); z = _craw["means"][:, 2]
    frozen = ((r < rim_r + 0.03) & (z < rcen[2] - 0.035) & (z > rcen[2] - net_len - 0.15)) | \
             ((r < rim_r - 0.04) & (z < rcen[2] + 0.06) & (z > rcen[2] - net_len - 0.15))
    cp = activated({k: v[~frozen] for k, v in _craw.items()})
    _sim = {k: torch.from_numpy(nz[k]).to(DEV) for k in ("means", "quats", "scales")}
    n = _sim["means"].shape[1]
    _sim_fixed = {"opacities": torch.from_numpy(nz["opacities"]).to(DEV).reshape(n, *_craw["opacities"].shape[1:]),
                  "sh0": torch.from_numpy(nz["sh0"]).to(DEV),
                  "shN": torch.zeros((n, *_craw["shN"].shape[1:]), device=DEV)}
    print(f"simulated net: on ({int(frozen.sum())} frozen court Gaussians removed, {n} string Gaussians per frame)")
elif args.net == "recon" and _netinfo.exists():
    _keep = torch.load(_netinfo)["keep"].to(DEV)
    cp = activated({k: v[_keep] for k, v in _craw.items()}); _net_rest = {k: v[~_keep] for k, v in _craw.items()}
    print("moving net: on (reconstructed)")
else:
    cp = activated(_craw)
    print("net: frozen")


def net_moves(f):
    if _sim is not None:
        return True
    return _net_rest is not None and (OUT / "net_dyn" / f"{f:06d}.pt").exists()


def court_set(f):
    """Static court + the net for frame f (simulated, reconstructed, or rest shape)."""
    if _sim is not None:
        g = min(f, _sim["means"].shape[0] - 1)
        a = activated({"means": _sim["means"][g], "quats": _sim["quats"][g], "scales": _sim["scales"][g], **_sim_fixed})
        return {k: torch.cat([cp[k], a[k]]) for k in cp}
    if _net_rest is None:
        return cp
    p = OUT / "net_dyn" / f"{f:06d}.pt"
    n = {k: v.to(DEV) for k, v in torch.load(p).items()} if p.exists() else _net_rest
    a = activated(n)
    return {k: torch.cat([cp[k], a[k]]) for k in cp}
seats = json.load(open(ROOT / args.seats))
s = seats[args.seat]
Kseat = intrinsics(W * SS, H * SS, s["hfov_deg"]).to(DEV); Vseat = look_at(s["eye"], s["target"]).to(DEV)

# real cameras at native resolution
rc = json.load(open(ROOT / "cameras_full.json"))["cameras"]; names = sorted(rc); C = len(names)
Kr = [torch.tensor(rc[n]["K"], dtype=torch.float32, device=DEV) for n in names]
Vr = [viewmat(rc[n]["cam_from_court"]).to(DEV) for n in names]
WHr = [(rc[n]["width"], rc[n]["height"]) for n in names]
centers = [torch.linalg.inv(v)[:3, 3] for v in Vr]
Ainv = [torch.linalg.inv(court["affine"][n][:, :3]).to(DEV) for n in names]
bvec = [court["affine"][n][:, 3].to(DEV) for n in names]
DS = 2          # real-camera depth maps at half native resolution (plenty for a visibility test)


TOFF = json.load(open(args.toff)) if os.path.exists(args.toff) else {}
TOFF = [float(TOFF.get(n, 0.0)) for n in names]
print("time offsets (frames):", [round(x, 2) for x in TOFF])
NB = 600            # the last 600 gaussians of a player file are the ball
_raw = {}


def _raw_player(f):
    f = int(min(max(f, args.first), args.last))
    if f not in _raw:
        if len(_raw) > 6:
            _raw.pop(next(iter(_raw)))
        p = {k: v.to(DEV) for k, v in torch.load(OUT / args.player / f"{f:06d}.pt").items()}
        z = p["means"][:-NB, 2]
        low = torch.quantile(z[::7], 0.001)
        if 0 < float(low) < 0.06:                        # hovering: lower the body (not the ball) onto the court
            p["means"] = p["means"].clone(); p["means"][:-NB, 2] -= low
        _raw[f] = p
    return _raw[f]


def player_raw_at(t):
    f0 = int(math.floor(t)); w = t - f0
    a = _raw_player(f0)
    if w < 1e-4:
        return a
    b = _raw_player(f0 + 1)
    q = F.normalize(a["quats"] * (1 - w) + b["quats"] * w, dim=-1)
    return {"means": a["means"] * (1 - w) + b["means"] * w, "quats": q, "scales": a["scales"],
            "opacities": a["opacities"], "sh0": a["sh0"]}


def player(f):
    return activated(player_raw_at(f))


def render(g, V, K, w, h, sh_degree, mode="classic"):
    out, alpha, _ = rasterization(**g, viewmats=V[None], Ks=K[None], width=w, height=h, sh_degree=sh_degree,
                                  render_mode="RGB+ED", packed=False, near_plane=float(os.environ.get("SP_NEAR", "0.3")), rasterize_mode=mode)
    return out[0, ..., :3], out[0, ..., 3], alpha[0, ..., 0]


_cache = {}


def real_frame(f):
    """The 8 synced real frames, their player masks, player depth from each camera (at that camera's own
    capture instant), and the dilated mask used to keep the player out of the court-shading lookup."""
    if f in _cache:
        return _cache[f]
    _cache.clear()
    data = []
    for c, n in enumerate(names):
        p = player(f + TOFF[c])
        img = torch.from_numpy(cv2.imread(str(ROOT / "play1_full" / "frames" / n / f"{f:06d}.jpg"))[:, :, ::-1].copy()).to(DEV)
        m0 = cv2.imread(str(ROOT / "play1_full" / os.environ.get("SP_MASKS", "masks") / n / f"{f:06d}.png"), 0) > 127
        big = cv2.dilate(m0.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
        m = cv2.erode(m0.astype(np.uint8), np.ones((int(os.environ.get("SP_ERODE", "9")),) * 2, np.uint8)) > 0          # stay off the silhouette edge
        w, h = WHr[c]; Kd = Kr[c].clone(); Kd[:2] /= DS
        _, d, a = render(p, Vr[c], Kd, w // DS, h // DS, 0)
        d = torch.where(a > 0.3, d, torch.full_like(d, 1e6))
        data.append((img, torch.from_numpy(m).to(DEV), d, torch.from_numpy(big).to(DEV)))
    _cache[f] = data
    return data


PLATES = [torch.from_numpy(cv2.imread(str(ROOT / "play1_full" / "plates" / f"{n}.png"))[:, :, ::-1].copy()).to(DEV) for n in names]
PVALID = []
for n in names:
    vp = ROOT / "play1_full" / "plates" / f"{n}_valid.png"
    PVALID.append(torch.from_numpy(cv2.imread(str(vp), 0) > 127).to(DEV) if vp.exists() else None)
LUMA = torch.tensor([0.299, 0.587, 0.114], device=DEV)


def gblur(x, sigma):
    """Separable Gaussian blur of a [H,W] or [H,W,C] tensor."""
    if sigma <= 0:
        return x
    r = int(3 * sigma) + 1
    k = torch.exp(-torch.arange(-r, r + 1, device=x.device, dtype=torch.float32) ** 2 / (2 * sigma * sigma)); k = k / k.sum()
    t = x[None, None] if x.dim() == 2 else x.permute(2, 0, 1)[:, None]
    t = F.conv2d(F.pad(t, (r, r, 0, 0), mode="replicate"), k.view(1, 1, 1, -1))
    t = F.conv2d(F.pad(t, (0, 0, r, r), mode="replicate"), k.view(1, 1, -1, 1))
    return t[0, 0] if x.dim() == 2 else t[:, 0].permute(1, 2, 0)


def sample(img, u, v):
    """Bilinear sample of an image [H,W,C] at float pixel coords (pixel centres at +0.5)."""
    h, w = img.shape[:2]
    g = torch.stack([u / w * 2 - 1, v / h * 2 - 1], -1)[None, None]
    x = img.permute(2, 0, 1)[None].float() if img.dim() == 3 else img[None, None].float()
    return F.grid_sample(x, g, align_corners=False, mode="bilinear", padding_mode="border")[0, :, 0].T


_pick = {"primary": None, "prev": None, "fade": 1.0}


def colour_from_cameras(f, V, K, rgb, depth, alpha, vel=None):
    """Colour the player from one real camera (the best one for this seat), filling gaps from the next best."""
    ys, xs = torch.nonzero(alpha > 0.02, as_tuple=True)
    if len(ys) == 0:
        return rgb
    z = depth[ys, xs]
    x_cam = torch.stack([(xs.float() + 0.5 - K[0, 2]) / K[0, 0] * z, (ys.float() + 0.5 - K[1, 2]) / K[1, 1] * z, z], 1)
    Vi = torch.linalg.inv(V); P = x_cam @ Vi[:3, :3].T + Vi[:3, 3]
    eye = Vi[:3, 3]; to_eye = F.normalize(eye - P, dim=1)
    learned = rgb[ys, xs] / alpha[ys, xs].clamp(min=1e-3)[:, None]
    Pimg = torch.zeros(*depth.shape, 3, device=DEV); Pimg[ys, xs] = P
    dx = torch.zeros_like(Pimg); dy = torch.zeros_like(Pimg)
    dx[:, 1:-1] = Pimg[:, 2:] - Pimg[:, :-2]; dy[1:-1] = Pimg[2:] - Pimg[:-2]
    nrm = F.normalize(torch.cross(dx, dy, dim=-1), dim=-1)[ys, xs]
    pv = vel[ys, xs] if vel is not None else None
    usable, coss, cols, scores = [], [], [], []
    for c, (img, m, dmap, _) in enumerate(real_frame(f)):
        Pc = P + pv * TOFF[c] if pv is not None else P
        Xc = Pc @ Vr[c][:3, :3].T + Vr[c][:3, 3]
        zc = Xc[:, 2].clamp(min=1e-3)
        u = Kr[c][0, 0] * Xc[:, 0] / zc + Kr[c][0, 2]; v = Kr[c][1, 1] * Xc[:, 1] / zc + Kr[c][1, 2]
        w_, h_ = WHr[c]
        inside = (Xc[:, 2] > 0.2) & (u >= 1) & (u < w_ - 1) & (v >= 1) & (v < h_ - 1)
        dm = sample(dmap, u / DS, v / DS)[:, 0]
        mk = m[v.long().clamp(0, h_ - 1), u.long().clamp(0, w_ - 1)]
        to_cam = F.normalize(centers[c] - P, dim=1)
        cos = (to_cam * to_eye).sum(1)
        graze = (nrm * to_cam).sum(1).abs()
        ok = inside & mk & (zc <= dm + 0.04) & (graze > 0.25) & (cos > args.gate_lo)
        col = sample(img, u, v) / 255.0
        col = (col - bvec[c]) @ Ainv[c].T                                  # camera colours -> canonical
        usable.append(ok); coss.append(cos); cols.append(col)
        scores.append(float((ok.float() * cos.clamp(min=0) ** 8).mean()))
    sc = torch.tensor(scores)
    best = int(sc.argmax())
    st = _pick
    if st["primary"] is None:
        st["primary"] = best
    elif best != st["primary"] and sc[best] > args.switch_margin * max(sc[st["primary"]].item(), 1e-6):
        st["prev"], st["primary"], st["fade"] = st["primary"], best, 0.0
    st["fade"] = min(1.0, st["fade"] + 1.0 / max(1, args.fade_frames))
    p = st["primary"]
    # per pixel: primary camera where it can see; otherwise the best-aligned other camera that can
    other_cos = torch.stack([torch.where(usable[c], coss[c], torch.full_like(coss[c], -2.0)) if c != p
                             else torch.full_like(coss[c], -2.0) for c in range(len(cols))])
    alt = other_cos.argmax(0); alt_ok = other_cos.max(0).values > -1.5
    colstack = torch.stack(cols)                                          # [C,N,3]
    alt_col = colstack[alt, torch.arange(len(alt), device=DEV)]
    chosen = torch.where(usable[p][:, None], cols[p], alt_col)
    have = usable[p] | alt_ok
    cos_used = torch.where(usable[p], coss[p], other_cos.max(0).values)
    if st["fade"] < 1.0 and st["prev"] is not None:
        q = st["prev"]; both = usable[q] & usable[p]
        chosen = torch.where(both[:, None], cols[q] * (1 - st["fade"]) + cols[p] * st["fade"], chosen)
    gate = ((cos_used - args.gate_lo) / (args.gate_hi - args.gate_lo)).clamp(0, 1)
    conf = (have.float() * gate * gate * (3 - 2 * gate))[:, None]
    out = rgb.clone()
    out[ys, xs] = (conf * chosen + (1 - conf) * learned).clamp(0, 1) * alpha[ys, xs][:, None]
    if f % 30 == 0:
        print(f"  camera for the player f{f}: {names[p]} (score {sc[p]:.2f}; primary covers "
              f"{float(usable[p].float().mean()) * 100:.0f}% of the player, others fill {float((~usable[p] & alt_ok).float().mean()) * 100:.0f}%)", flush=True)
    return out


court_cache = {}
_gain_state = {"g": None}


def ground_shading(f, V, K, crgb, cdep, pl_xy, ball_xy):
    """Multiply the court render by the footage's own shading (frame / empty-court plate) near the player."""
    h, w = cdep.shape
    st = 2                                                            # work at half the render size
    dd = cdep[::st, ::st]; hs, ws = dd.shape
    yy, xx = torch.meshgrid(torch.arange(hs, device=DEV), torch.arange(ws, device=DEV), indexing="ij")
    xs = (xx.float() * st + 0.5 * st); ys = (yy.float() * st + 0.5 * st)
    x_cam = torch.stack([(xs - K[0, 2]) / K[0, 0] * dd, (ys - K[1, 2]) / K[1, 1] * dd, dd], -1)
    Vi = torch.linalg.inv(V); P = x_cam @ Vi[:3, :3].T + Vi[:3, 3]
    dist = (P[..., :2] - pl_xy).norm(dim=-1)
    if ball_xy is not None:
        dist = torch.minimum(dist, (P[..., :2] - ball_xy).norm(dim=-1) + (args.ground_radius - 1.5))
    region = (P[..., 2].abs() < 0.12) & (dist < args.ground_radius) & (dd < 200)
    if int(region.sum()) < 50:
        return crgb
    Q = P[region]; eye = Vi[:3, 3]; to_eye = F.normalize(eye - Q, dim=1)
    num = torch.zeros(len(Q), device=DEV); den = torch.zeros(len(Q), device=DEV)
    for c, (img, _, _, big) in enumerate(real_frame(f)):
        Xc = Q @ Vr[c][:3, :3].T + Vr[c][:3, 3]; zc = Xc[:, 2].clamp(min=1e-3)
        u = Kr[c][0, 0] * Xc[:, 0] / zc + Kr[c][0, 2]; v = Kr[c][1, 1] * Xc[:, 1] / zc + Kr[c][1, 2]
        w_, h_ = WHr[c]
        ok = (Xc[:, 2] > 0.3) & (u >= 1) & (u < w_ - 1) & (v >= 1) & (v < h_ - 1)
        ui, vi = u.long().clamp(0, w_ - 1), v.long().clamp(0, h_ - 1)
        ok &= ~big[vi, ui]
        if PVALID[c] is not None:
            ok &= PVALID[c][vi, ui]
        yf = sample(img, u, v) @ LUMA; yp = sample(PLATES[c], u, v) @ LUMA
        r = (yf + 2) / (yp + 2)
        cos = (F.normalize(centers[c] - Q, dim=1) * to_eye).sum(1)
        wc = torch.exp((cos - 1) / 0.25) * ok.float() * (yp > 8).float()
        num += r * wc; den += wc
    have = den > 1e-3
    if int(have.sum()) < 50:
        return crgb
    ratio = torch.where(have, num / den.clamp(min=1e-6), torch.zeros_like(num))
    g = float(ratio[have].median())
    if _gain_state["g"] is not None:                                  # steady overall brightness from frame to frame
        g = 0.85 * _gain_state["g"] + 0.15 * g
    _gain_state["g"] = g
    g = min(max(g, 0.85), 1.15)
    if f % 30 == 0:
        print(f"  court shading f{f}: {int(region.sum())} px in reach, {int(have.sum())} seen, gain {g:.3f}, "
              f"darkest {float(ratio[have].quantile(0.02)) / g:.2f}", flush=True)
    R_img = torch.zeros(hs, ws, device=DEV); Wt = torch.zeros(hs, ws, device=DEV)
    R_img[region] = torch.where(have, ratio / g, torch.ones_like(ratio)); Wt[region] = have.float()
    sm = gblur(R_img * Wt, 2.0) / gblur(Wt, 2.0).clamp(min=1e-3)
    local = torch.where(gblur(Wt, 2.0) > 0.2, sm, torch.ones_like(sm)).clamp(0.35, 1.25)
    fe = ((args.ground_radius - dist) / 1.0).clamp(0, 1) * region.float()
    fe = gblur(fe, 2.0)
    mod = g * (1 + fe * (local - 1))
    mod = F.interpolate(mod[None, None], size=(h, w), mode="bilinear", align_corners=False)[0, 0]
    return (crgb * mod[..., None]).clamp(0, 1)


@torch.no_grad()
def draw(f, V, K, cache_key=None):
    w, h = W * SS, H * SS
    key = (cache_key, f if net_moves(f) else -1)
    if cache_key is not None and key in court_cache:
        crgb, cdep = court_cache[key]
    else:
        crgb, cdep, _ = render(court_set(f), V, K, w, h, sh)
        if cache_key is not None:
            court_cache.clear(); court_cache[key] = (crgb, cdep)
    praw = player_raw_at(f); pg = activated(praw)
    rgb, dep, a = render(pg, V, K, w, h, 0, mode="antialiased")
    if args.mode == "real":
        vel = None
        if any(TOFF):
            nxt = player_raw_at(min(f + 1, args.last)); disp = nxt["means"] - praw["means"]
            g2 = dict(pg); g2["colors"] = disp
            out, al, _ = rasterization(**g2, viewmats=V[None], Ks=K[None], width=w, height=h, sh_degree=None,
                                       render_mode="RGB", packed=False, near_plane=float(os.environ.get("SP_NEAR", "0.3")), rasterize_mode="antialiased")
            vel = out[0] / al[0].clamp(min=1e-3)
        rgb = colour_from_cameras(f, V, K, rgb, dep, a, vel)
        body = praw["means"][:-NB]; wts = torch.sigmoid(praw["opacities"][:-NB])
        pl_xy = (body[:, :2] * wts[:, None]).sum(0) / wts.sum()
        bxy = praw["means"][-NB:, :2].mean(0)
        crgb = ground_shading(f, V, K, crgb, cdep, pl_xy, bxy if float(praw["means"][-NB:, 2].mean()) < 4 else None)
    if args.feather > 0:
        rgb = gblur(rgb, args.feather); a = gblur(a, args.feather)
    hidden = (cdep < dep - 0.15) & (a > 0.01)
    a = torch.where(hidden, torch.zeros_like(a), a)
    rgb = torch.where(hidden[..., None], torch.zeros_like(rgb), rgb)
    img = (rgb + (1 - a[..., None]) * crgb).clamp(0, 1).cpu().numpy()
    if SS > 1:
        img = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)
    return (img * 255).astype(np.uint8)


name = args.seat + (f"_bullet{args.bullet}" if args.bullet is not None else "") + f"_{args.player}_{args.mode}_{args.tag}" + ("_simnet" if args.net == "sim" else "")
path = OUT / "renders" / f"{name}.mp4"
wr = imageio.get_writer(path, fps=FPS, codec="libx264", quality=9, macro_block_size=2)
for f in range(args.first, args.last + 1):
    wr.append_data(draw(f, Vseat, Kseat, cache_key="seat"))
    if args.bullet is not None and f == args.bullet:
        p = _raw_player(f)
        wgt = torch.sigmoid(p["opacities"][:-NB])[:, None]
        centre = ((p["means"][:-NB] * wgt).sum(0) / wgt.sum()).cpu().numpy()
        eye0 = np.linalg.inv(Vseat.cpu().numpy())[:3, 3]
        a0 = math.atan2(eye0[1] - centre[1], eye0[0] - centre[0])
        n = int(args.orbit_seconds * FPS); Ko = intrinsics(W * SS, H * SS, 55.0).to(DEV)
        for k in range(n):
            t = 0.5 - 0.5 * math.cos(math.pi * k / (n - 1)); ang = a0 + 2 * math.pi * t
            eye = [centre[0] + args.orbit_radius * math.cos(ang), centre[1] + args.orbit_radius * math.sin(ang), args.orbit_height]
            wr.append_data(draw(f, look_at(eye, [centre[0], centre[1], 1.2]).to(DEV), Ko))
    if f % 30 == 0:
        print(name, "frame", f, flush=True)
wr.close()
print("wrote", path)
