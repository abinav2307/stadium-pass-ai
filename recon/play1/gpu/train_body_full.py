"""Full-resolution v4c: the body-bound player trained on the cameras' native frames (2.7K / 4K).

Same model as train_body.py (gaussians bound to the fitted MHR body, a separate ball), with three changes:
  * every camera keeps its native resolution, and each training step renders only a crop around the player
    in each camera (all the detail is there; full 4K frames for 285 frames would not fit in memory),
  * 4 gaussians per body triangle instead of 2, so the extra detail has somewhere to go,
  * the ball's colour is learned only from frames where it is in the air (it was turning grey-blue from
    frames where it sits in the hands), starting from the colour the cameras actually saw.
Reuses out/court.pt, out/body/poses.npz, play1/ball_track.npy and, if present, the v4c ball positions.
Output: out/<tag>/000000.pt ... (same format as before; render.py works unchanged) + out/<tag>_check/*.jpg
"""
import argparse
import json
import os
import math
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from gsplat import rasterization

from body_common import axis_angle_to_matrix, face_frames, matrix_to_quat, quat_to_matrix
from common import DEV, ROOT, activated, rgb_to_sh0, save_gaussians, ssim, viewmat

ap = argparse.ArgumentParser()
ap.add_argument("--steps", type=int, default=30000)
ap.add_argument("--per-face", type=int, default=4)
ap.add_argument("--tag", default="player_v4full")
ap.add_argument("--init-ball", default="player_v4c", help="earlier run whose ball positions seed this one")
ap.add_argument("--out", default=str(ROOT / "out"))
args = ap.parse_args()
OUT = Path(args.out); (OUT / args.tag).mkdir(parents=True, exist_ok=True); (OUT / (args.tag + "_check")).mkdir(exist_ok=True)
torch.manual_seed(0)
NB = 600

# ---------------- cameras, plates, court depth (native resolution, one camera at a time) ----------------
cams = json.load(open(ROOT / "cameras_full.json"))["cameras"]; names = sorted(cams); C = len(names)
court = torch.load(OUT / "court.pt"); court_sh = int(court["sh_degree"])
cp = {k: court[k].to(DEV) for k in ("means", "scales", "quats", "opacities", "sh0", "shN")}
K = [torch.tensor(cams[n]["K"], dtype=torch.float32, device=DEV) for n in names]
V = [viewmat(cams[n]["cam_from_court"]).to(DEV) for n in names]
WH = [(cams[n]["width"], cams[n]["height"]) for n in names]
SC = [cams[n]["scale_from_1440"] for n in names]
aff = torch.stack([court["affine"][n].to(DEV) for n in names])
plates, valid, cdepth = [], [], []
with torch.no_grad():
    a = activated(cp)
    for c, n in enumerate(names):
        pl = cv2.imread(str(ROOT / "play1_full" / "plates" / f"{n}.png"))[:, :, ::-1].copy()
        plates.append(torch.from_numpy(pl).to(DEV))
        valid.append(torch.from_numpy(cv2.imread(str(ROOT / "play1_full" / "plates" / f"{n}_valid.png"), 0) > 127).to(DEV))
        out, _, _ = rasterization(**a, viewmats=V[c][None], Ks=K[c][None], width=WH[c][0], height=WH[c][1],
                                  sh_degree=court_sh, render_mode="RGB+ED", packed=False, near_plane=0.05)
        cdepth.append(out[0, ..., 3].half())
        del out
torch.cuda.empty_cache()

# ---------------- body ----------------
B = np.load(OUT / "body" / os.environ.get("SP_POSES", "poses.npz"))
frames = [int(f) for f in B["frames"]]; Fn = len(frames)
verts = torch.tensor(B["verts"], device=DEV)
faces = torch.tensor(B["faces"], device=DEV).long()


# ---------------- crops around the player, per frame and camera ----------------
def grow(m, r):
    return cv2.dilate(m.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))) > 0


t0 = time.time()
PL4 = [plates[c].cpu().numpy()[::4, ::4] for c in range(C)]
VA = [valid[c].cpu().numpy() for c in range(C)]
CROP = [[None] * C for _ in range(Fn)]          # (y0, x0, img uint8 [h,w,3], mask bool, region bool, outside bool, gain[3])
for i, f in enumerate(frames):
    for c, n in enumerate(names):
        m = cv2.imread(str(ROOT / "play1_full" / os.environ.get("SP_MASKS", "masks") / n / f"{f:06d}.png"), 0) > 127
        ys, xs = np.nonzero(m)
        if len(xs) < 200:
            continue
        mg = int(90 * SC[c] / 2)
        W, H = WH[c]
        y0, y1 = max(0, ys.min() - mg), min(H, ys.max() + mg + 1)
        x0, x1 = max(0, xs.min() - mg), min(W, xs.max() + mg + 1)
        img = cv2.imread(str(ROOT / "play1_full" / "frames" / n / f"{f:06d}.jpg"))[:, :, ::-1]
        # brightness of this frame vs the plate, from background well away from the player (downsampled)
        bg = ~grow(m[::4, ::4], 20) & VA[c][::4, ::4]
        pl = PL4[c]
        gain = np.median(img[::4, ::4][bg], 0) / np.maximum(np.median(pl[bg], 0), 1)
        mc = m[y0:y1, x0:x1]; vc = VA[c][y0:y1, x0:x1]
        r = max(4, int(30 * SC[c]))
        CROP[i][c] = (y0, x0, torch.from_numpy(img[y0:y1, x0:x1].copy()), torch.from_numpy(mc),
                      torch.from_numpy(grow(mc, r)), torch.from_numpy(vc & ~grow(mc, max(2, int(4 * SC[c])))),
                      torch.tensor(gain, dtype=torch.float32))
    if i % 50 == 0:
        print(f"loaded frame {i}  {time.time() - t0:.0f}s", flush=True)
print(f"crops ready in {time.time() - t0:.0f}s")

# ---------------- ball: flight track (authoritative) + earlier run's positions elsewhere ----------------
track = np.load(os.environ.get("SP_BALL_TRACK", str(ROOT / "play1" / "ball_track.npy")))[frames]   # full track if given
fly = torch.tensor(~np.isnan(track[:, 0]), device=DEV)      # frames whose ball position is anchored
cfly = torch.tensor(~np.isnan(np.load(ROOT / "play1" / "ball_track.npy")[frames][:, 0]), device=DEV)   # colour: flight only
ball_c = torch.zeros(Fn, 3, device=DEV)
prev_dir = OUT / args.init_ball
for i, f in enumerate(frames):
    if fly[i]:
        ball_c[i] = torch.tensor(track[i], device=DEV)
    elif (prev_dir / f"{f:06d}.pt").exists():
        ball_c[i] = torch.load(prev_dir / f"{f:06d}.pt")["means"][-NB:].mean(0).to(DEV)
    else:
        ball_c[i] = verts[i].mean(0)
print(f"ball: {int(fly.sum())} flight frames anchored, others from {args.init_ball}")

# ball colour from what the cameras saw at the ball centre during flight
with torch.no_grad():
    samples = []
    for i in torch.nonzero(cfly).flatten().tolist():
        for c in range(C):
            if CROP[i][c] is None:
                continue
            Xc = V[c][:3, :3] @ ball_c[i] + V[c][:3, 3]
            u = (K[c][0, 0] * Xc[0] / Xc[2] + K[c][0, 2]).item() - CROP[i][c][1]
            v = (K[c][1, 1] * Xc[1] / Xc[2] + K[c][1, 2]).item() - CROP[i][c][0]
            img = CROP[i][c][2]
            if 2 <= u < img.shape[1] - 2 and 2 <= v < img.shape[0] - 2:
                samples.append(img[int(v) - 2:int(v) + 3, int(u) - 2:int(u) + 3].reshape(-1, 3).float().mean(0) / 255)
    ball_rgb = torch.stack(samples).median(0).values.to(DEV) if samples else torch.tensor([0.75, 0.38, 0.18], device=DEV)
print("ball colour from the footage:", [round(x, 2) for x in ball_rgb.tolist()])

# ---------------- gaussians bound to triangles ----------------
NF = len(faces); G = NF * args.per_face
fid = torch.arange(NF, device=DEV).repeat_interleave(args.per_face)
bary = torch.rand(G, 2, device=DEV); flip = bary.sum(1) > 1; bary[flip] = 1 - bary[flip]
bary = torch.cat([1 - bary.sum(1, keepdim=True), bary], 1)
_, area0, _ = face_frames(verts[0], faces)
s_in = torch.sqrt(area0[fid] / args.per_face).clamp(5e-4, 0.025) * 0.8
with torch.no_grad():                    # starting colours: average over the cameras of a well-lit early frame
    X0 = (bary[:, :, None] * verts[0][faces[fid]]).sum(1)
    col = torch.zeros(G, 3, device=DEV); cnt = torch.zeros(G, 1, device=DEV)
    for c in range(C):
        if CROP[0][c] is None:
            continue
        y0, x0, img, m = CROP[0][c][:4]
        Xc = X0 @ V[c][:3, :3].T + V[c][:3, 3]
        u = (K[c][0, 0] * Xc[:, 0] / Xc[:, 2] + K[c][0, 2] - x0).long(); v = (K[c][1, 1] * Xc[:, 1] / Xc[:, 2] + K[c][1, 2] - y0).long()
        ok = (u >= 0) & (u < img.shape[1]) & (v >= 0) & (v < img.shape[0])
        imgd = img.to(DEV).float() / 255; md = m.to(DEV)
        ok[ok.clone()] &= md[v[ok], u[ok]]
        col[ok] += imgd[v[ok], u[ok]]; cnt[ok] += 1
    col = torch.where(cnt > 0, col / cnt.clamp(min=1), torch.full_like(col, 0.4)).clamp(0.02, 0.98)

body = torch.nn.ParameterDict({
    "offset": torch.nn.Parameter(torch.full((G,), 0.004, device=DEV)),
    "quat": torch.nn.Parameter(torch.tensor([1.0, 0, 0, 0], device=DEV).repeat(G, 1)),
    "scales": torch.nn.Parameter(torch.stack([torch.log(s_in), torch.log(s_in), torch.full_like(s_in, math.log(0.003))], 1)),
    "opacities": torch.nn.Parameter(torch.logit(torch.full((G,), 0.8, device=DEV))),
    "sh0": torch.nn.Parameter(rgb_to_sh0(col)[:, None, :]),
})
d_rot = torch.nn.Parameter(torch.zeros(Fn, 3, device=DEV)); d_tr = torch.nn.Parameter(torch.zeros(Fn, 3, device=DEV))
k = torch.arange(NB, device=DEV).float() + 0.5
phi = torch.acos(1 - 2 * k / NB); th_ = math.pi * (1 + 5 ** 0.5) * k
sph = torch.stack([torch.cos(th_) * torch.sin(phi), torch.sin(th_) * torch.sin(phi), torch.cos(phi)], 1)
ball = torch.nn.ParameterDict({
    "local": torch.nn.Parameter(sph * 0.115),
    "scales": torch.nn.Parameter(torch.full((NB, 3), math.log(0.011), device=DEV)),
    "opacities": torch.nn.Parameter(torch.logit(torch.full((NB,), 0.9, device=DEV)), requires_grad=False),
    "sh0": torch.nn.Parameter(rgb_to_sh0(ball_rgb).repeat(NB, 1)[:, None, :]),
})
ball_pos = torch.nn.Parameter(ball_c.clone())
fly_w = fly.float()
opt = torch.optim.Adam([
    {"params": [body["offset"]], "lr": 1e-4}, {"params": [body["quat"]], "lr": 1e-3},
    {"params": [body["scales"]], "lr": 5e-3}, {"params": [body["opacities"]], "lr": 3e-2},
    {"params": [body["sh0"]], "lr": 2.5e-3}, {"params": [d_rot, d_tr], "lr": 2e-4},
    {"params": [ball["local"]], "lr": 1e-4}, {"params": [ball["scales"]], "lr": 5e-3},
    {"params": [ball["sh0"]], "lr": 2.5e-3}, {"params": [ball_pos], "lr": 1e-3},
], eps=1e-15)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.1 ** (s / args.steps))


# v8: per-camera sub-frame time offsets (frames). Camera c captured frame i at i + TOFF[c], so it is
# compared with the body and ball interpolated to that instant.
_toff_path = os.environ.get("SP_TOFF")
TOFF = [float(json.load(open(_toff_path)).get(n, 0.0)) for n in names] if _toff_path else [0.0] * C


def _lerp_frame(x, i, dt):
    if dt == 0.0:
        return x[i]
    j = min(Fn - 1, i + 1) if dt > 0 else max(0, i - 1)
    return x[i] + abs(dt) * (x[j] - x[i])


def player_gaussians(i, dt=0.0):
    vbase = _lerp_frame(verts, i, dt)
    R = axis_angle_to_matrix(d_rot[i]); ctr = vbase.mean(0)
    vi = (vbase - ctr) @ R.T + ctr + d_tr[i]
    fr, _, _ = face_frames(vi, faces)
    frm = fr[fid]
    mean = (bary[:, :, None] * vi[faces[fid]]).sum(1) + body["offset"].clamp(-0.1, 0.1)[:, None] * frm[:, 2]
    q = matrix_to_quat(frm.transpose(1, 2) @ quat_to_matrix(body["quat"]))
    return {"means": torch.cat([mean, ball["local"] + _lerp_frame(ball_pos, i, dt)]),
            "quats": torch.cat([q, torch.tensor([1.0, 0, 0, 0], device=DEV).expand(NB, 4)]),
            "scales": torch.cat([body["scales"], ball["scales"]]),
            "opacities": torch.cat([body["opacities"], ball["opacities"]]),
            "sh0": torch.cat([body["sh0"], ball["sh0"]])}


def render_crop(p, c, y0, x0, h, w):
    Kc = K[c].clone(); Kc[0, 2] -= x0; Kc[1, 2] -= y0
    out, alpha, _ = rasterization(**activated(p), viewmats=V[c][None], Ks=Kc[None], width=w, height=h, sh_degree=0,
                                  render_mode="RGB+ED", packed=False, near_plane=0.05)
    return out[0, ..., :3], out[0, ..., 3], alpha[0, ..., 0]


def composite(c, rgb, depth, alpha, y0, x0, gain):
    h, w = alpha.shape
    cam_rgb = rgb @ aff[c, :, :3].T + aff[c, :, 3] * alpha[..., None]
    bg = (plates[c][y0:y0 + h, x0:x0 + w].float() / 255 * gain).clamp(0, 1)
    hidden = (cdepth[c][y0:y0 + h, x0:x0 + w].float() < depth - 0.15) & (alpha > 0.01)
    a = torch.where(hidden, torch.zeros_like(alpha), alpha)
    return torch.where(hidden[..., None], bg, cam_rgb + (1 - a[..., None]) * bg), a


t0 = time.time()
for step in range(args.steps):
    i = int(torch.randint(Fn, (1,)))
    p0 = player_gaussians(i) if not any(TOFF) else None
    l1s, ss, outs = [], [], []
    for c in range(C):
        cr = CROP[i][c]
        if cr is None:
            continue
        y0, x0, img, m, region, outside, gain = cr
        img = img.to(DEV, non_blocking=True).float() / 255; region = region.to(DEV); outside = outside.to(DEV)
        p = p0 if p0 is not None else player_gaussians(i, TOFF[c])
        rgb, depth, alpha = render_crop(p, c, y0, x0, img.shape[0], img.shape[1])
        comp, a = composite(c, rgb, depth, alpha, y0, x0, gain.to(DEV))
        w = region.float()[..., None]
        l1s.append(((comp - img).abs() * w).sum() / (w.sum() * 3 + 1))
        ss.append(ssim(comp.permute(2, 0, 1)[None], img.permute(2, 0, 1)[None]))
        outs.append((a * outside).sum() / (outside.sum() + 1))
    if not l1s:
        continue
    reg = torch.relu(torch.exp(body["scales"]) - 0.03).mean() * 10 + (d_rot ** 2).mean() + (d_tr ** 2).mean() * 10 \
        + ((ball_pos[1:] - ball_pos[:-1]) ** 2).sum(1).mean() * 0.1 + (body["offset"] ** 2).mean() * 10 \
        + (((ball_pos - ball_c) ** 2).sum(1) * fly_w).mean() * 100
    loss = 0.8 * torch.stack(l1s).mean() + 0.2 * (1 - torch.stack(ss).mean()) + torch.stack(outs).mean() + reg
    opt.zero_grad(set_to_none=True); loss.backward()
    if not bool(cfly[i]):
        ball["sh0"].grad = None            # ball colour only from frames where it's in the air
    opt.step(); sched.step()
    if step % 1000 == 0 or step == args.steps - 1:
        print(f"step {step:6d}  loss {loss.item():.4f}  L1 {torch.stack(l1s).mean().item():.4f}  "
              f"gaussians {G + NB:,}  {time.time() - t0:.0f}s", flush=True)

# ---------------- export + checks ----------------
with torch.no_grad():
    for i, f in enumerate(frames):
        p = player_gaussians(i)
        save_gaussians(OUT / args.tag / f"{f:06d}.pt", {k_: p[k_] for k_ in ("means", "quats", "scales", "opacities", "sh0")})
        if i % 20 == 0:
            tiles = []
            for c in range(C):
                cr = CROP[i][c]
                if cr is None:
                    continue
                y0, x0, img = cr[:3]; img = img.to(DEV).float() / 255
                rgb, depth, alpha = render_crop(p, c, y0, x0, img.shape[0], img.shape[1])
                comp, _ = composite(c, rgb, depth, alpha, y0, x0, cr[6].to(DEV))
                t = torch.cat([img, comp], 1).clamp(0, 1).cpu().numpy()
                tiles.append(cv2.resize(t, (int(500 * t.shape[1] / t.shape[0]), 500)))
            if tiles:
                cv2.imwrite(str(OUT / (args.tag + "_check") / f"{f:06d}.jpg"), (np.hstack(tiles)[:, :, ::-1] * 255).astype(np.uint8))
print("exported", OUT / args.tag)
