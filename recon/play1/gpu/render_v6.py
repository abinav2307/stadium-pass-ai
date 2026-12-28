"""v6 renders (v5 plus: cross-camera colour check, grazing-angle cut-off, moving net, lower seats).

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
ap.add_argument("--gate-lo", type=float, default=0.82, help="cos of the angle beyond which real colours are not used")
ap.add_argument("--gate-hi", type=float, default=0.94, help="cos of the angle within which real colours are fully used")
ap.add_argument("--out", default=str(ROOT / "out"))
ap.add_argument("--seats", default="seats_v6.json")
ap.add_argument("--net", choices=["recon", "sim", "static"], default="recon", help="reconstructed (v6), simulated (net_sim.py) or frozen net")
ap.add_argument("--agree", type=float, default=0.14, help="how far a camera colour may be from the model's before it is distrusted")
args = ap.parse_args()
OUT = Path(args.out); (OUT / "renders").mkdir(parents=True, exist_ok=True)
FPS = 30000 / 1001
W, H, SS = args.width, args.height, args.ss

court = torch.load(OUT / "court.pt"); sh = int(court["sh_degree"])
_craw = {k: court[k].to(DEV) for k in ("means", "scales", "quats", "opacities", "sh0", "shN")}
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


def player(f):
    return activated({k: v.to(DEV) for k, v in torch.load(OUT / args.player / f"{f:06d}.pt").items()})


def render(g, V, K, w, h, sh_degree, mode="classic"):
    out, alpha, _ = rasterization(**g, viewmats=V[None], Ks=K[None], width=w, height=h, sh_degree=sh_degree,
                                  render_mode="RGB+ED", packed=False, near_plane=0.3, rasterize_mode=mode)
    return out[0, ..., :3], out[0, ..., 3], alpha[0, ..., 0]


_cache = {}


def real_frame(f):
    """The 8 synced real frames (as float tensors), their player masks and player depth from each camera."""
    if f in _cache:
        return _cache[f]
    _cache.clear()
    p = player(f); data = []
    for c, n in enumerate(names):
        img = torch.from_numpy(cv2.imread(str(ROOT / "play1_full" / "frames" / n / f"{f:06d}.jpg"))[:, :, ::-1].copy()).to(DEV)
        m = cv2.imread(str(ROOT / "play1_full" / os.environ.get("SP_MASKS", "masks") / n / f"{f:06d}.png"), 0) > 127
        m = cv2.erode(m.astype(np.uint8), np.ones((int(os.environ.get("SP_ERODE", "9")),) * 2, np.uint8)) > 0          # stay off the silhouette edge
        w, h = WHr[c]; Kd = Kr[c].clone(); Kd[:2] /= DS
        _, d, a = render(p, Vr[c], Kd, w // DS, h // DS, 0)
        d = torch.where(a > 0.3, d, torch.full_like(d, 1e6))
        data.append((img, torch.from_numpy(m).to(DEV), d))
    _cache[f] = data
    return data


def sample(img, u, v):
    """Bilinear sample of an image [H,W,C] at float pixel coords (pixel centres at +0.5)."""
    h, w = img.shape[:2]
    g = torch.stack([u / w * 2 - 1, v / h * 2 - 1], -1)[None, None]
    x = img.permute(2, 0, 1)[None].float() if img.dim() == 3 else img[None, None].float()
    return F.grid_sample(x, g, align_corners=False, mode="bilinear", padding_mode="border")[0, :, 0].T


def colour_from_cameras(f, V, K, rgb, depth, alpha):
    """Replace the learned player colour by a view-weighted blend of the real cameras (canonical colours)."""
    ys, xs = torch.nonzero(alpha > 0.02, as_tuple=True)
    if len(ys) == 0:
        return rgb
    z = depth[ys, xs]
    x_cam = torch.stack([(xs.float() + 0.5 - K[0, 2]) / K[0, 0] * z, (ys.float() + 0.5 - K[1, 2]) / K[1, 1] * z, z], 1)
    Vi = torch.linalg.inv(V); P = x_cam @ Vi[:3, :3].T + Vi[:3, 3]
    eye = Vi[:3, 3]; to_eye = F.normalize(eye - P, dim=1)
    acc = torch.zeros(len(P), 3, device=DEV); wsum = torch.zeros(len(P), device=DEV)
    best = torch.full((len(P),), -1.0, device=DEV)
    learned = rgb[ys, xs] / alpha[ys, xs].clamp(min=1e-3)[:, None]
    # surface normal from the rendered depth (for the grazing-angle cut-off)
    Pimg = torch.zeros(*depth.shape, 3, device=DEV); Pimg[ys, xs] = P
    dx = torch.zeros_like(Pimg); dy = torch.zeros_like(Pimg)
    dx[:, 1:-1] = Pimg[:, 2:] - Pimg[:, :-2]; dy[1:-1] = Pimg[2:] - Pimg[:-2]
    nrm = F.normalize(torch.cross(dx, dy, dim=-1), dim=-1)[ys, xs]
    for c, (img, m, dmap) in enumerate(real_frame(f)):
        Xc = P @ Vr[c][:3, :3].T + Vr[c][:3, 3]
        zc = Xc[:, 2].clamp(min=1e-3)
        u = Kr[c][0, 0] * Xc[:, 0] / zc + Kr[c][0, 2]; v = Kr[c][1, 1] * Xc[:, 1] / zc + Kr[c][1, 2]
        w_, h_ = WHr[c]
        inside = (Xc[:, 2] > 0.2) & (u >= 1) & (u < w_ - 1) & (v >= 1) & (v < h_ - 1)
        dm = sample(dmap, u / DS, v / DS)[:, 0]
        mk = m[v.long().clamp(0, h_ - 1), u.long().clamp(0, w_ - 1)]
        vis = inside & mk & (zc <= dm + 0.04)
        to_cam = F.normalize(centers[c] - P, dim=1)
        cos = (to_cam * to_eye).sum(1)
        graze = ((nrm * to_cam).sum(1).abs() - 0.2) / 0.25                  # skip cameras that see the surface edge-on
        wc = torch.exp((cos - 1) / args.sharp) * vis.float() * graze.clamp(0, 1)
        col = sample(img, u, v) / 255.0
        col = (col - bvec[c]) @ Ainv[c].T                                  # camera colours -> canonical
        # cross-camera check: a camera whose colour is far from what the model expects is probably seeing
        # something else (background past the silhouette, a mis-fit limb) and is down-weighted
        wc = wc * torch.exp(-(((col - learned) ** 2).sum(1) / args.agree ** 2))
        acc += col * wc[:, None]; wsum += wc
        best = torch.where(vis, torch.maximum(best, cos), best)
    blend = acc / wsum.clamp(min=1e-6)[:, None]
    # only trust real-camera colour when some camera looked from a similar angle (within ~20-35 degrees);
    # beyond that the lookup lands on the wrong surface and shows as ghosting, so fade to the learned colour
    gate = ((best - args.gate_lo) / (args.gate_hi - args.gate_lo)).clamp(0, 1)
    conf = (wsum / (wsum + 0.01) * gate * gate * (3 - 2 * gate))[:, None]
    out = rgb.clone()
    out[ys, xs] = (conf * blend + (1 - conf) * learned).clamp(0, 1) * alpha[ys, xs][:, None]
    return out


court_cache = {}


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
    rgb, dep, a = render(player(f), V, K, w, h, 0, mode="antialiased")
    if args.mode == "real":
        rgb = colour_from_cameras(f, V, K, rgb, dep, a)
    hidden = (cdep < dep - 0.15) & (a > 0.01)
    a = torch.where(hidden, torch.zeros_like(a), a)
    rgb = torch.where(hidden[..., None], torch.zeros_like(rgb), rgb)
    img = (rgb + (1 - a[..., None]) * crgb).clamp(0, 1).cpu().numpy()
    if SS > 1:
        img = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)
    return (img * 255).astype(np.uint8)


name = args.seat + (f"_bullet{args.bullet}" if args.bullet is not None else "") + f"_{args.player}_{args.mode}_v6" + ("_simnet" if args.net == "sim" else "")
path = OUT / "renders" / f"{name}.mp4"
wr = imageio.get_writer(path, fps=FPS, codec="libx264", quality=9, macro_block_size=2)
for f in range(args.first, args.last + 1):
    wr.append_data(draw(f, Vseat, Kseat, cache_key="seat"))
    if args.bullet is not None and f == args.bullet:
        p = torch.load(OUT / args.player / f"{f:06d}.pt")
        wgt = torch.sigmoid(p["opacities"][:-600])[:, None]
        centre = ((p["means"][:-600] * wgt).sum(0) / wgt.sum()).numpy()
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
