"""Stage 2: the player (and ball), frame by frame, on top of the frozen court.

For every frame:
  1. carve a 4 cm visual hull from the 8 masks (where the player can be),
  2. start from the previous frame's gaussians, drop the ones that left the hull, seed new ones on the
     hull surface where nothing covers it yet (frame 0 starts from the hull alone),
  3. fit to the 8 real frames: the player is rendered, colour-corrected per camera with the court stage's
     correction, and laid over that camera's empty-court plate; court geometry in front of the player
     (pole, backboard) hides it via the court depth.
Output: out/player/000000.pt ... (one small file per frame) + out/player_check/*.jpg
"""
import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from gsplat import rasterization
from gsplat.strategy import DefaultStrategy

from common import DEV, ROOT, activated, apply_affine, load_cameras, load_image, load_mask, rgb_to_sh0, save_gaussians, ssim, viewmat

ap = argparse.ArgumentParser()
ap.add_argument("--first", type=int, default=0)
ap.add_argument("--last", type=int, default=284)
ap.add_argument("--steps0", type=int, default=3000, help="steps for the first frame")
ap.add_argument("--steps", type=int, default=400, help="steps for each later frame")
ap.add_argument("--voxel", type=float, default=0.04)
ap.add_argument("--max-gaussians", type=int, default=60000)
ap.add_argument("--out", default=str(ROOT / "out"))
ap.add_argument("--tag", default="player", help="output folder name under out/")
args = ap.parse_args()
OUT = Path(args.out); (OUT / args.tag).mkdir(parents=True, exist_ok=True); (OUT / (args.tag + "_check")).mkdir(exist_ok=True)
torch.manual_seed(0)
CW, CH = 1440, 1080                                    # common canvas; 16:9 HERO10 views are padded top/bottom

# ---------------- cameras, plates, court ----------------
cams = load_cameras("tripod"); names = sorted(cams)
court = torch.load(OUT / "court.pt")
court_sh = int(court["sh_degree"])
cp = {k: court[k].to(DEV) for k in ("means", "scales", "quats", "opacities", "sh0", "shN")}
Ks, V, pads, plates, valid, aff = [], [], [], [], [], []
for n in names:
    c = cams[n]; pad = (CH - c["height"]) // 2
    K = torch.tensor(c["K"], dtype=torch.float32); K[1, 2] += pad
    Ks.append(K); V.append(viewmat(c["cam_from_court"])); pads.append(pad)
    pl = torch.zeros(CH, CW, 3, dtype=torch.uint8, device=DEV); pl[pad:pad + c["height"]] = load_image(ROOT / c["image"])
    va = torch.zeros(CH, CW, dtype=torch.bool, device=DEV); va[pad:pad + c["height"]] = load_mask(ROOT / c["valid"])
    plates.append(pl); valid.append(va); aff.append(court["affine"][n].to(DEV))
Ks = torch.stack(Ks).to(DEV); V = torch.stack(V).to(DEV)
plates = torch.stack(plates).float() / 255; valid = torch.stack(valid); aff = torch.stack(aff)
C = len(names)

with torch.no_grad():   # court depth per camera, for occlusion by the pole / backboard / fence
    a = activated(cp)
    out, _, _ = rasterization(**a, viewmats=V, Ks=Ks, width=CW, height=CH, sh_degree=court_sh, render_mode="RGB+ED",
                              packed=False, near_plane=0.05)
    court_depth = out[..., 3]

# ---------------- visual hull grid ----------------
vx = args.voxel
gx = torch.arange(-3.0, 11.8, vx, device=DEV) + vx / 2
gy = torch.arange(-7.5, 7.5, vx, device=DEV) + vx / 2
gz = torch.arange(0.0, 4.6, vx, device=DEV) + vx / 2
G = torch.stack(torch.meshgrid(gx, gy, gz, indexing="ij"), -1)
shape = G.shape[:3]; Gf = G.reshape(-1, 3)


def project(X):
    """X [N,3] court meters -> pixel (u,v) [C,N,2], depth [C,N]."""
    Xc = torch.einsum("cij,nj->cni", V[:, :3, :3], X) + V[:, None, :3, 3]
    z = Xc[..., 2]
    uv = torch.einsum("cij,cnj->cni", Ks[:, :2, :2], Xc[..., :2] / z.clamp(min=1e-3)[..., None]) + Ks[:, None, :2, 2]
    return uv, z


# visibility of each voxel per camera never changes: compute once
vis_cnt = torch.zeros(len(Gf), dtype=torch.int8, device=DEV)
pix_idx = torch.full((C, len(Gf)), -1, dtype=torch.int64, device=DEV)
for s in range(0, len(Gf), 2_000_000):
    uv, z = project(Gf[s:s + 2_000_000])
    u, v = uv[..., 0].floor().long(), uv[..., 1].floor().long()
    ok = (z > 0.2) & (u >= 0) & (u < CW) & (v >= 0) & (v < CH)
    idx = (v.clamp(0, CH - 1) * CW + u.clamp(0, CW - 1))
    ok &= valid.reshape(C, -1).gather(1, idx)
    pix_idx[:, s:s + 2_000_000] = torch.where(ok, idx, torch.full_like(idx, -1))
    vis_cnt[s:s + 2_000_000] = ok.sum(0).to(torch.int8)


def hull(masks):
    hit = torch.zeros(len(Gf), dtype=torch.int8, device=DEV)
    mflat = masks.reshape(C, -1)
    for c in range(C):
        ok = pix_idx[c] >= 0
        hit[ok] += mflat[c][pix_idx[c][ok]].to(torch.int8)
    occ = (vis_cnt >= 3) & (hit >= vis_cnt - (vis_cnt >= 6).to(torch.int8))
    return occ.reshape(shape)


def voxel_of(X):
    i = ((X - torch.stack([gx[0], gy[0], gz[0]])) / vx).round().long()
    ok = (i >= 0).all(1) & (i[:, 0] < shape[0]) & (i[:, 1] < shape[1]) & (i[:, 2] < shape[2])
    return torch.minimum(i.clamp(min=0), torch.tensor(shape, device=DEV) - 1), ok


# ---------------- frames ----------------
def load_frame(f):
    imgs = torch.zeros(C, CH, CW, 3, device=DEV); masks = torch.zeros(C, CH, CW, dtype=torch.bool, device=DEV)
    for c, n in enumerate(names):
        p = pads[c]; h = cams[n]["height"]
        imgs[c, p:p + h] = load_image(ROOT / "play1" / "frames" / n / f"{f:06d}.jpg").float() / 255
        masks[c, p:p + h] = load_mask(ROOT / "play1" / "masks" / n / f"{f:06d}.png")
    return imgs, masks & valid


def dilate2d(m, r):
    return F.max_pool2d(m[:, None].float(), 2 * r + 1, 1, r)[:, 0] > 0


def new_params(X, rgb):
    N = len(X)
    return {"means": X, "scales": torch.full((N, 3), float(np.log(vx * 0.6)), device=DEV),
            "quats": F.normalize(torch.randn(N, 4, device=DEV), dim=1),
            "opacities": torch.logit(torch.full((N,), 0.5, device=DEV)), "sh0": rgb_to_sh0(rgb)[:, None, :]}


def colour_at(X, imgs):
    uv, z = project(X)
    u, v = uv[..., 0].long().clamp(0, CW - 1), uv[..., 1].long().clamp(0, CH - 1)
    ok = (z > 0.2) & (uv[..., 0] >= 0) & (uv[..., 0] < CW) & (uv[..., 1] >= 0) & (uv[..., 1] < CH)
    col = torch.stack([imgs[c][v[c], u[c]] for c in range(C)])         # [C,N,3]
    w = ok.float()[..., None]
    return ((col * w).sum(0) / w.sum(0).clamp(min=1)).clamp(0.02, 0.98)


def render_player(p):
    a = activated(p)
    out, alpha, info = rasterization(**a, viewmats=V, Ks=Ks, width=CW, height=CH, sh_degree=0, render_mode="RGB+ED",
                                     packed=False, near_plane=0.05)
    return out[..., :3], out[..., 3], alpha[..., 0], info


def composite(rgb, depth, alpha, frame_gain):
    """Player (premultiplied, canonical colours) -> each camera's colours, over that camera's plate."""
    cam_rgb = torch.einsum("cij,chwj->chwi", aff[:, :, :3], rgb) + aff[:, None, None, :, 3] * alpha[..., None]
    bg = (plates * frame_gain[:, None, None, :]).clamp(0, 1)
    hidden = (court_depth < depth - 0.15) & (alpha > 0.01)                # court geometry in front of the player
    a = torch.where(hidden, torch.zeros_like(alpha), alpha)
    return torch.where(hidden[..., None], bg, cam_rgb + (1 - a[..., None]) * bg), a


prev = None
t_start = time.time()
for f in range(args.first, args.last + 1):
    imgs, masks = load_frame(f)
    occ = hull(masks)
    occ_d = F.max_pool3d(occ[None, None].float(), 5, 1, 2)[0, 0] > 0            # hull grown by 2 voxels
    surf = occ & ~(-F.max_pool3d(-occ[None, None].float(), 3, 1, 1)[0, 0] > 0)  # hull voxels with an empty neighbour
    if prev is None:
        X = Gf[surf.reshape(-1)]
        p = new_params(X, colour_at(X, imgs)); steps = args.steps0
    else:
        p = {k: v.detach().clone() for k, v in prev.items()}
        vi, ok = voxel_of(p["means"])
        inside = ok & occ_d[vi[:, 0], vi[:, 1], vi[:, 2]] & (p["means"][:, 2] > 0.0)
        inside &= (torch.sigmoid(p["opacities"]) > 0.05) & (torch.exp(p["scales"]).max(1).values < 0.06)
        p = {k: v[inside] for k, v in p.items()}
        covered = torch.zeros(shape, dtype=torch.bool, device=DEV)
        vi, ok = voxel_of(p["means"]); covered[vi[ok, 0], vi[ok, 1], vi[ok, 2]] = True
        covered = F.max_pool3d(covered[None, None].float(), 3, 1, 1)[0, 0] > 0
        X = Gf[(surf & ~covered).reshape(-1)]
        if len(X):
            q = new_params(X, colour_at(X, imgs))
            p = {k: torch.cat([p[k], q[k]]) for k in p}
        steps = args.steps
    params = torch.nn.ParameterDict({k: torch.nn.Parameter(v) for k, v in p.items()})
    if len(p["means"]) > args.max_gaussians:            # keep the most opaque ones
        top = torch.sigmoid(p["opacities"]).topk(args.max_gaussians).indices
        p = {k: v[top] for k, v in p.items()}
    lrs = {"means": 1e-3 if prev is not None else 4e-4, "scales": 5e-3, "quats": 1e-3, "opacities": 5e-2, "sh0": 2.5e-3}
    optimizers = {k: torch.optim.Adam([{"params": params[k], "lr": lr, "name": k}], eps=1e-15) for k, lr in lrs.items()}
    densify = prev is None
    strategy = DefaultStrategy(refine_start_iter=100, refine_stop_iter=max(101, int(steps * 0.6)), refine_every=100, grow_grad2d=0.0006,
                               reset_every=10 ** 9, prune_opa=0.02, verbose=False)
    state = strategy.initialize_state(scene_scale=2.0)

    # per-camera brightness of this frame vs its plate (light drifted a few % during the session)
    with torch.no_grad():
        bgm = valid & ~dilate2d(masks, 40)
        gain = torch.stack([(imgs[c][bgm[c]].median(0).values / plates[c][bgm[c]].median(0).values.clamp(min=1e-3))
                            for c in range(C)])
        region = dilate2d(masks, 30)                    # where the loss looks: around the player
        outside = valid & ~dilate2d(masks, 4)           # where the player must be transparent
        boxes = []
        for c in range(C):
            nz = region[c].nonzero()
            boxes.append(None if len(nz) == 0 else (int(nz[:, 0].min()), int(nz[:, 0].max()) + 1, int(nz[:, 1].min()), int(nz[:, 1].max()) + 1))

    for step in range(steps):
        rgb, depth, alpha, info = render_player(params)
        comp, a = composite(rgb, depth, alpha, gain)
        w = region.float()[..., None]
        l1 = ((comp - imgs).abs() * w).sum() / (w.sum() * 3 + 1)
        s_terms = []
        for c, b in enumerate(boxes):
            if b is None or (b[1] - b[0]) < 16 or (b[3] - b[2]) < 16: continue
            s_terms.append(ssim(comp[c, b[0]:b[1], b[2]:b[3]].permute(2, 0, 1)[None], imgs[c, b[0]:b[1], b[2]:b[3]].permute(2, 0, 1)[None]))
        s_loss = 1 - torch.stack(s_terms).mean() if s_terms else torch.zeros((), device=DEV)
        l_out = (a * outside).sum() / (outside.sum() + 1)
        sc = torch.exp(params["scales"]); op = torch.sigmoid(params["opacities"])
        reg = torch.relu(sc - 0.03).mean() * 10 + (op * (1 - op)).mean() * 0.05   # no blobs > 3 cm, opacities near 0/1
        loss = 0.8 * l1 + 0.2 * s_loss + 1.0 * l_out + reg
        if densify: strategy.step_pre_backward(params, optimizers, state, step, info)
        loss.backward()
        for o in optimizers.values():
            o.step(); o.zero_grad(set_to_none=True)
        if densify: strategy.step_post_backward(params, optimizers, state, step, info, packed=False)

    prev = {k: v.detach() for k, v in params.items()}
    save_gaussians(OUT / args.tag / f"{f:06d}.pt", prev)
    with torch.no_grad():
        mse = (((comp - imgs) ** 2) * w).sum() / (w.sum() * 3 + 1)
    print(f"frame {f:3d}  hull voxels {int(occ.sum()):6d}  gaussians {len(prev['means']):6d}  "
          f"player PSNR {(-10 * torch.log10(mse)).item():.1f} dB  {time.time() - t_start:.0f}s", flush=True)
    if f % 20 == 0:
        with torch.no_grad():
            tiles = []
            for c in range(C):
                b = boxes[c]
                if b is None: continue
                y0, y1 = max(0, b[0] - 20), min(CH, b[1] + 20); x0, x1 = max(0, b[2] - 20), min(CW, b[3] + 20)
                t = torch.cat([imgs[c, y0:y1, x0:x1], comp[c, y0:y1, x0:x1]], 1).cpu().numpy()
                t = cv2.resize(t, (int(400 * t.shape[1] / t.shape[0]), 400))
                tiles.append(t)
            if tiles:
                cv2.imwrite(str(OUT / (args.tag + "_check") / f"{f:06d}.jpg"), (np.hstack(tiles)[:, :, ::-1].clip(0, 1) * 255).astype(np.uint8))
