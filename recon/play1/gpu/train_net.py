"""Reconstruct the moving net, frame by frame, from the 8 real cameras.

The court splat is static, so its net never moves. Here the court gaussians inside a small cylinder under the
rim are lifted out and, for the frames around the ball going through, re-fitted in every frame to the real
footage (warm-started from the previous frame and held close to the net's rest shape). Everything else
(court, player, ball) is frozen and rendered alongside, so occlusion is handled by the renderer.

Output: out/net_dyn/court_keep.pt (which court gaussians are not the net), out/net_dyn/<frame>.pt (net per frame),
        out/net_dyn_check/*.jpg
"""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from gsplat import rasterization

from common import DEV, ROOT, ssim, viewmat

ap = argparse.ArgumentParser()
ap.add_argument("--first", type=int, default=135)
ap.add_argument("--last", type=int, default=200)
ap.add_argument("--steps", type=int, default=250)
ap.add_argument("--rim", type=float, nargs=3, default=[8.93, 0.0, 3.05])
ap.add_argument("--radius", type=float, default=0.32)
ap.add_argument("--depth", type=float, default=0.62, help="how far below the rim the net region goes (m)")
ap.add_argument("--player", default="player_v4full")
args = ap.parse_args()
OUT = ROOT / "out"; (OUT / "net_dyn").mkdir(exist_ok=True); (OUT / "net_dyn_check").mkdir(exist_ok=True)

court = torch.load(OUT / "court.pt"); sh = int(court["sh_degree"])
keys = ("means", "scales", "quats", "opacities", "sh0", "shN")
cp = {k: court[k].to(DEV) for k in keys}
rim = torch.tensor(args.rim, device=DEV)
d_xy = (cp["means"][:, :2] - rim[:2]).norm(dim=1)
in_net = (d_xy < args.radius) & (cp["means"][:, 2] < rim[2] - 0.03) & (cp["means"][:, 2] > rim[2] - args.depth)
keep = ~in_net
torch.save({"keep": keep.cpu(), "rim": args.rim, "radius": args.radius, "depth": args.depth}, OUT / "net_dyn" / "court_keep.pt")
rest = {k: v[in_net].clone() for k, v in cp.items()}
base = {k: v[keep] for k, v in cp.items()}
print(f"net region: {int(in_net.sum())} court gaussians lifted out")
if int(in_net.sum()) < 300:
    # the static court barely captured the net: seed a white, cone-shaped net (rim 0.23 m -> 0.14 m at 0.45 m down)
    n = 2500 - int(in_net.sum())
    t = torch.rand(n, device=DEV); a = torch.rand(n, device=DEV) * 6.2832
    r = 0.23 - 0.09 * t
    seed = {"means": torch.stack([rim[0] + r * a.cos(), rim[1] + r * a.sin(), rim[2] - 0.04 - 0.41 * t], 1),
            "scales": torch.full((n, 3), -4.6, device=DEV),
            "quats": torch.tensor([1.0, 0, 0, 0], device=DEV).repeat(n, 1),
            "opacities": torch.zeros((n, *cp["opacities"].shape[1:]), device=DEV),
            "sh0": torch.full((n, *cp["sh0"].shape[1:]), (0.85 - 0.5) / 0.28209, device=DEV),
            "shN": torch.zeros((n, *cp["shN"].shape[1:]), device=DEV)}
    rest = {k: torch.cat([rest[k], seed[k]]) for k in keys}
    print(f"seeded {n} net gaussians")

cams = json.load(open(ROOT / "cameras_full.json"))["cameras"]; names = sorted(cams)
K = [torch.tensor(cams[n]["K"], dtype=torch.float32, device=DEV) for n in names]
V = [viewmat(cams[n]["cam_from_court"]).to(DEV) for n in names]
WH = [(cams[n]["width"], cams[n]["height"]) for n in names]
A = [court["affine"][n].to(DEV) for n in names]

# crop around the net in each camera (projection of the cylinder), skipping cameras where it is tiny or off-screen
ang = torch.linspace(0, 2 * np.pi, 24, device=DEV)
ring = torch.cat([torch.stack([rim[0] + args.radius * torch.cos(ang), rim[1] + args.radius * torch.sin(ang),
                               torch.full_like(ang, z)], 1) for z in (float(rim[2]) + 0.05, float(rim[2]) - args.depth)])
crops = []
for c in range(len(names)):
    Xc = ring @ V[c][:3, :3].T + V[c][:3, 3]
    if (Xc[:, 2] <= 0.3).any():
        crops.append(None); continue
    u = K[c][0, 0] * Xc[:, 0] / Xc[:, 2] + K[c][0, 2]; v = K[c][1, 1] * Xc[:, 1] / Xc[:, 2] + K[c][1, 2]
    w, h = WH[c]; m = 24
    x0, x1 = int(max(0, u.min() - m)), int(min(w, u.max() + m)); y0, y1 = int(max(0, v.min() - m)), int(min(h, v.max() + m))
    crops.append((y0, x0, y1 - y0, x1 - x0) if (x1 - x0) > 40 and (y1 - y0) > 40 else None)
print("cameras that see the net:", [n for n, cr in zip(names, crops) if cr])


def act(p):
    return dict(means=p["means"], quats=p["quats"], scales=torch.exp(p["scales"]), opacities=torch.sigmoid(p["opacities"]),
                colors=torch.cat([p["sh0"], p["shN"]], 1))


def player_set(f):
    p = torch.load(OUT / args.player / f"{f:06d}.pt")
    p = {k: v.to(DEV) for k, v in p.items()}
    n = len(p["means"]); kk = (sh + 1) ** 2
    return dict(means=p["means"], quats=p["quats"], scales=torch.exp(p["scales"]), opacities=torch.sigmoid(p["opacities"]),
                colors=torch.cat([p["sh0"], torch.zeros(n, kk - 1, 3, device=DEV)], 1))


def cat(*sets):
    return {k: torch.cat([s[k] for s in sets]) for k in sets[0]}


def render_crop(g, c, cr):
    y0, x0, h, w = cr
    Kc = K[c].clone(); Kc[0, 2] -= x0; Kc[1, 2] -= y0
    out, _, _ = rasterization(**g, viewmats=V[c][None], Ks=Kc[None], width=w, height=h, sh_degree=sh, packed=False, near_plane=0.05)
    return out[0] @ A[c][:, :3].T + A[c][:, 3]


with torch.no_grad():
    base_a = act(base)
net = {k: torch.nn.Parameter(v.clone()) for k, v in rest.items()}
t0 = time.time()
for f in range(args.first, args.last + 1):
    imgs = []
    for c, n in enumerate(names):
        if crops[c] is None:
            imgs.append(None); continue
        y0, x0, h, w = crops[c]
        im = cv2.imread(str(ROOT / "play1_full" / "frames" / n / f"{f:06d}.jpg"))[y0:y0 + h, x0:x0 + w, ::-1].copy()
        imgs.append(torch.from_numpy(im).to(DEV).float() / 255)
    with torch.no_grad():
        pl = player_set(f)
        # per-camera brightness of this frame vs the static court render in the crop (light drift)
        gains = []
        for c in range(len(names)):
            if crops[c] is None:
                gains.append(None); continue
            r = render_crop(cat(base_a, act(rest), pl), c, crops[c]).clamp(0, 1)
            gains.append((imgs[c].reshape(-1, 3).median(0).values / r.reshape(-1, 3).median(0).values.clamp(min=1e-3)).clamp(0.7, 1.4))
    opt = torch.optim.Adam([{"params": [net["means"]], "lr": 2e-4}, {"params": [net["sh0"]], "lr": 2e-3},
                            {"params": [net["opacities"]], "lr": 2e-2}, {"params": [net["scales"]], "lr": 2e-3},
                            {"params": [net["quats"]], "lr": 1e-3}])
    for step in range(args.steps):
        g = cat(base_a, act(net), pl)
        losses = []
        for c in range(len(names)):
            if crops[c] is None:
                continue
            pred = render_crop(g, c, crops[c]) * gains[c]
            losses.append(0.8 * (pred - imgs[c]).abs().mean() + 0.2 * (1 - ssim(pred.permute(2, 0, 1)[None], imgs[c].permute(2, 0, 1)[None])))
        drift = (net["means"] - rest["means"]).norm(dim=1)
        loss = torch.stack(losses).mean() + 2.0 * torch.relu(drift - 0.25).mean() + 0.05 * (drift ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():                                    # stay inside a slightly larger cylinder
            off = net["means"][:, :2] - rim[:2]; r = off.norm(dim=1, keepdim=True)
            net["means"][:, :2] = rim[:2] + off * (r.clamp(max=args.radius + 0.08) / r.clamp(min=1e-6))
            net["means"][:, 2] = net["means"][:, 2].clamp(float(rim[2]) - args.depth - 0.15, float(rim[2]) + 0.05)
    torch.save({k: v.detach().cpu() for k, v in net.items()}, OUT / "net_dyn" / f"{f:06d}.pt")
    if f % 10 == 0 or f == args.first:
        with torch.no_grad():
            tiles = []
            for c in range(len(names)):
                if crops[c] is None:
                    continue
                pred = (render_crop(cat(base_a, act(net), pl), c, crops[c]) * gains[c]).clamp(0, 1)
                t = torch.cat([imgs[c], pred], 1).cpu().numpy()
                tiles.append(cv2.resize(t, (int(300 * t.shape[1] / t.shape[0]), 300)))
            cv2.imwrite(str(OUT / "net_dyn_check" / f"{f:06d}.jpg"), (np.hstack(tiles)[:, :, ::-1] * 255).astype(np.uint8))
        print(f"frame {f}  loss {loss.item():.4f}  mean drift {float(drift.mean()) * 100:.1f} cm  {time.time() - t0:.0f}s", flush=True)
print("done")
