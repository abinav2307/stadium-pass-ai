"""v4 step 3: one player, learned once from the whole play, moved by the fitted body.

Gaussians live on the body mesh's triangles (fixed spot on the triangle + learned offset along its normal + local
rotation/size), so the same gaussians, with the same colours, are reused in every frame and simply carried along
by the body. All 285 frames x 8 cameras train one appearance, which is what removes the per-frame speckle.
The ball is a separate small sphere of gaussians with a learned position per frame.

Loss and compositing are the same as v2/v3: the player is laid over each camera's empty-court plate with that
camera's colour correction, and court geometry in front of him (pole, backboard) hides him.
Output: out/<tag>/000000.pt ... (same format as before, so render.py works unchanged) + out/<tag>_check/*.jpg
"""
import argparse
import math
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from gsplat import rasterization

from body_common import axis_angle_to_matrix, face_frames, matrix_to_quat, quat_to_matrix
from common import DEV, ROOT, activated, load_cameras, load_image, load_mask, rgb_to_sh0, save_gaussians, ssim, viewmat

ap = argparse.ArgumentParser()
ap.add_argument("--steps", type=int, default=30000)
ap.add_argument("--per-face", type=int, default=2)
ap.add_argument("--tag", default="player_v4")
ap.add_argument("--out", default=str(ROOT / "out"))
args = ap.parse_args()
OUT = Path(args.out); (OUT / args.tag).mkdir(parents=True, exist_ok=True); (OUT / (args.tag + "_check")).mkdir(exist_ok=True)
torch.manual_seed(0)
CW, CH = 1440, 1080

# ---------------- cameras, plates, court (as in train_player.py) ----------------
cams = load_cameras("tripod"); names = sorted(cams); C = len(names)
court = torch.load(OUT / "court.pt"); court_sh = int(court["sh_degree"])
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
with torch.no_grad():
    out, _, _ = rasterization(**activated(cp), viewmats=V, Ks=Ks, width=CW, height=CH, sh_degree=court_sh,
                              render_mode="RGB+ED", packed=False, near_plane=0.05)
    court_depth = out[..., 3]
    del out

# ---------------- body ----------------
B = np.load(OUT / "body" / "poses.npz")
frames = [int(f) for f in B["frames"]]; Fn = len(frames)
verts = torch.tensor(B["verts"], device=DEV)              # [F,V,3] court metres
faces = torch.tensor(B["faces"], device=DEV).long()
print(f"{Fn} frames, {verts.shape[1]} vertices, {len(faces)} faces")

# ---------------- frames into CPU memory (uint8), masks too ----------------
t0 = time.time()
IMG = torch.zeros(Fn, C, CH, CW, 3, dtype=torch.uint8); MSK = torch.zeros(Fn, C, CH, CW, dtype=torch.bool)
for i, f in enumerate(frames):
    for c, n in enumerate(names):
        p = pads[c]; h = cams[n]["height"]
        IMG[i, c, p:p + h] = torch.from_numpy(cv2.imread(str(ROOT / "play1" / "frames" / n / f"{f:06d}.jpg"))[:, :, ::-1].copy())
        MSK[i, c, p:p + h] = torch.from_numpy(cv2.imread(str(ROOT / "play1" / "masks" / n / f"{f:06d}.png"), 0) > 127)
print(f"loaded frames in {time.time() - t0:.0f}s")


def dilate2d(m, r):
    return F.max_pool2d(m[:, None].float(), 2 * r + 1, 1, r)[:, 0] > 0


def project(X):
    Xc = torch.einsum("cij,nj->cni", V[:, :3, :3], X) + V[:, None, :3, 3]
    z = Xc[..., 2]
    uv = torch.einsum("cij,cnj->cni", Ks[:, :2, :2], Xc[..., :2] / z.clamp(min=1e-3)[..., None]) + Ks[:, None, :2, 2]
    return uv, z


# ---------------- ball track: hull residual far from the body, per frame ----------------
vx = 0.04
gx = torch.arange(-3.0, 11.8, vx, device=DEV) + vx / 2
gy = torch.arange(-7.5, 7.5, vx, device=DEV) + vx / 2
gz = torch.arange(0.0, 4.6, vx, device=DEV) + vx / 2
Gf = torch.stack(torch.meshgrid(gx, gy, gz, indexing="ij"), -1).reshape(-1, 3)
vis_cnt = torch.zeros(len(Gf), dtype=torch.int8, device=DEV)
pix_idx = torch.full((C, len(Gf)), -1, dtype=torch.int64, device=DEV)
for s in range(0, len(Gf), 2_000_000):
    uv, z = project(Gf[s:s + 2_000_000])
    u, v = uv[..., 0].floor().long(), uv[..., 1].floor().long()
    ok = (z > 0.2) & (u >= 0) & (u < CW) & (v >= 0) & (v < CH)
    idx = v.clamp(0, CH - 1) * CW + u.clamp(0, CW - 1)
    ok &= valid.reshape(C, -1).gather(1, idx)
    pix_idx[:, s:s + 2_000_000] = torch.where(ok, idx, torch.full_like(idx, -1))
    vis_cnt[s:s + 2_000_000] = ok.sum(0).to(torch.int8)

ball_c = torch.full((Fn, 3), float("nan"), device=DEV)


def clusters(P, link=0.085):
    """Connected groups of residual voxels (neighbours within `link` m)."""
    lab = torch.arange(len(P), device=P.device)
    A = torch.cdist(P, P) < link
    for _ in range(60):                                  # min-label propagation
        new = torch.where(A, lab[None, :], torch.full_like(A, len(P), dtype=lab.dtype)).min(1).values
        new = torch.minimum(new, lab)
        if torch.equal(new, lab):
            break
        lab = new
    return [P[lab == u] for u in torch.unique(lab)]


with torch.no_grad():
    for i in range(Fn):
        m = MSK[i].to(DEV).reshape(C, -1)
        hit = torch.zeros(len(Gf), dtype=torch.int8, device=DEV)
        for c in range(C):
            ok = pix_idx[c] >= 0
            hit[ok] += m[c][pix_idx[c][ok]].to(torch.int8)
        occ = (vis_cnt >= 4) & (hit >= vis_cnt - (vis_cnt >= 6).to(torch.int8))
        P = Gf[occ]
        if len(P) == 0:
            continue
        vs = verts[i][::3]
        d = torch.cat([torch.cdist(P[a:a + 4096], vs).min(1).values for a in range(0, len(P), 4096)])
        R = P[d > 0.12]
        if len(R) < 5 or len(R) > 6000:
            continue
        best, best_score = None, -1e9
        for g in clusters(R):
            ext = (g.max(0).values - g.min(0).values).max()
            ctr = g.mean(0)
            if len(g) < 5 or len(g) > 400 or ext > 0.6 or ctr[2] < 0.1:
                continue                              # not ball-shaped: shadow patches, loose clothing, noise
            gap = torch.cdist(ctr[None], vs).min()   # how clearly separate from the body
            score = float(gap) + 0.002 * len(g)
            if score > best_score:
                best, best_score = ctr, score
        if best is not None:
            ball_c[i] = best
# reject isolated jumps (ball moves < ~0.5 m between frames at 30 fps)
bc = ball_c.clone()
for i in range(Fn):
    if torch.isnan(bc[i, 0]):
        continue
    nb = [bc[j] for j in (i - 2, i - 1, i + 1, i + 2) if 0 <= j < Fn and not torch.isnan(bc[j, 0])]
    if len(nb) >= 2 and min(float((bc[i] - q).norm()) for q in nb) > 0.6:
        ball_c[i] = float("nan")
# ball in free flight: the track from the 8-camera mask carving (play1/ball_track.npy) is authoritative
track = None
tp = ROOT / "play1" / "ball_track.npy"
if tp.exists():
    t = np.load(tp)
    track = torch.tensor(t[frames], device=DEV, dtype=torch.float32)
    fly = ~torch.isnan(track[:, 0])
    near = torch.zeros(Fn, dtype=torch.bool, device=DEV)           # own guesses next to a flight frame are dropped
    for j in torch.nonzero(fly).flatten().tolist():
        near[max(0, j - 3):j + 4] = True
    ball_c[near] = float("nan")
    ball_c[fly] = track[fly]
    print(f"ball in flight in {int(fly.sum())} frames (from the mask carving)")
# fill gaps by interpolation (ball in the hands, hidden by the body)
known = torch.nonzero(~torch.isnan(ball_c[:, 0])).flatten().cpu().numpy()
print(f"ball found in {len(known)} of {Fn} frames")
if len(known) == 0:
    ball_c[:] = verts[:, :, :].mean(1) + torch.tensor([0.3, 0, 0.2], device=DEV)
else:
    kc = ball_c[known].cpu().numpy()
    allf = np.arange(Fn)
    ball_c = torch.tensor(np.stack([np.interp(allf, known, kc[:, k]) for k in range(3)], 1), device=DEV, dtype=torch.float32)

# ---------------- gaussians bound to triangles ----------------
NF = len(faces); G = NF * args.per_face
fid = torch.arange(NF, device=DEV).repeat_interleave(args.per_face)
bary = torch.rand(G, 2, device=DEV); flip = bary.sum(1) > 1; bary[flip] = 1 - bary[flip]
bary = torch.cat([1 - bary.sum(1, keepdim=True), bary], 1)                        # [G,3]
frame0, area0, _ = face_frames(verts[0], faces)
s_in = torch.sqrt(area0[fid] / args.per_face).clamp(1e-3, 0.03) * 0.8
with torch.no_grad():
    tri = verts[0][faces[fid]]                                                     # [G,3,3]
    X0 = (bary[:, :, None] * tri).sum(1)
    uv, z = project(X0)
    col = torch.zeros(G, 3, device=DEV); cnt = torch.zeros(G, 1, device=DEV)
    img0 = IMG[0].to(DEV).float() / 255; m0 = MSK[0].to(DEV)
    for c in range(C):
        u, v = uv[c, :, 0].long().clamp(0, CW - 1), uv[c, :, 1].long().clamp(0, CH - 1)
        ok = (z[c] > 0.2) & m0[c][v, u]
        col[ok] += img0[c][v[ok], u[ok]]; cnt[ok] += 1
    col = torch.where(cnt > 0, col / cnt.clamp(min=1), torch.full_like(col, 0.4)).clamp(0.02, 0.98)

body = torch.nn.ParameterDict({
    "offset": torch.nn.Parameter(torch.full((G,), 0.005, device=DEV)),
    "quat": torch.nn.Parameter(torch.tensor([1.0, 0, 0, 0], device=DEV).repeat(G, 1)),
    "scales": torch.nn.Parameter(torch.stack([torch.log(s_in), torch.log(s_in), torch.full_like(s_in, math.log(0.004))], 1)),
    "opacities": torch.nn.Parameter(torch.logit(torch.full((G,), 0.8, device=DEV))),
    "sh0": torch.nn.Parameter(rgb_to_sh0(col)[:, None, :]),
})
# per-frame small rigid correction of the fitted body (fixes residual misalignment)
d_rot = torch.nn.Parameter(torch.zeros(Fn, 3, device=DEV)); d_tr = torch.nn.Parameter(torch.zeros(Fn, 3, device=DEV))

# ball: gaussians on and inside a 12 cm sphere, learned colours, learned centre per frame
NB = 600
k = torch.arange(NB, device=DEV).float() + 0.5
phi = torch.acos(1 - 2 * k / NB); th_ = math.pi * (1 + 5 ** 0.5) * k
sph = torch.stack([torch.cos(th_) * torch.sin(phi), torch.sin(th_) * torch.sin(phi), torch.cos(phi)], 1)
ball = torch.nn.ParameterDict({
    "local": torch.nn.Parameter(sph * 0.115),
    "scales": torch.nn.Parameter(torch.full((NB, 3), math.log(0.012), device=DEV)),
    "opacities": torch.nn.Parameter(torch.logit(torch.full((NB,), 0.9, device=DEV)), requires_grad=False),
    "sh0": torch.nn.Parameter(rgb_to_sh0(torch.tensor([0.75, 0.38, 0.18], device=DEV)).repeat(NB, 1)[:, None, :]),
})
ball_pos = torch.nn.Parameter(ball_c.clone())
fly_w = (~torch.isnan(track[:, 0])).float() if track is not None else torch.zeros(Fn, device=DEV)

opt = torch.optim.Adam([
    {"params": [body["offset"]], "lr": 1e-4}, {"params": [body["quat"]], "lr": 1e-3},
    {"params": [body["scales"]], "lr": 5e-3}, {"params": [body["opacities"]], "lr": 3e-2},
    {"params": [body["sh0"]], "lr": 2.5e-3},
    {"params": [d_rot, d_tr], "lr": 2e-4},
    {"params": [ball["local"]], "lr": 1e-4}, {"params": [ball["scales"]], "lr": 5e-3},
    {"params": [ball["sh0"]], "lr": 2.5e-3},
    {"params": [ball_pos], "lr": 1e-3},
], eps=1e-15)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.1 ** (s / args.steps))


def player_gaussians(i):
    """World-space gaussians for frame i (body + ball)."""
    R = axis_angle_to_matrix(d_rot[i]); ctr = verts[i].mean(0)
    vi = (verts[i] - ctr) @ R.T + ctr + d_tr[i]
    fr, _, _ = face_frames(vi, faces)
    tri = vi[faces[fid]]
    frm = fr[fid]                                                          # [G,3,3] rows e1,e2,n
    mean = (bary[:, :, None] * tri).sum(1) + body["offset"].clamp(-0.1, 0.1)[:, None] * frm[:, 2]
    Rw = frm.transpose(1, 2) @ quat_to_matrix(body["quat"])                 # local -> world
    q = matrix_to_quat(Rw)
    bm = ball["local"] + ball_pos[i]
    return {"means": torch.cat([mean, bm]),
            "quats": torch.cat([q, torch.tensor([1.0, 0, 0, 0], device=DEV).expand(NB, 4)]),
            "scales": torch.cat([body["scales"], ball["scales"]]),
            "opacities": torch.cat([body["opacities"], ball["opacities"]]),
            "sh0": torch.cat([body["sh0"], ball["sh0"]])}


def render(p):
    a = activated(p)
    out, alpha, info = rasterization(**a, viewmats=V, Ks=Ks, width=CW, height=CH, sh_degree=0, render_mode="RGB+ED",
                                     packed=False, near_plane=0.05)
    return out[..., :3], out[..., 3], alpha[..., 0]


def composite(rgb, depth, alpha, gain):
    cam_rgb = torch.einsum("cij,chwj->chwi", aff[:, :, :3], rgb) + aff[:, None, None, :, 3] * alpha[..., None]
    bg = (plates * gain[:, None, None, :]).clamp(0, 1)
    hidden = (court_depth < depth - 0.15) & (alpha > 0.01)
    a = torch.where(hidden, torch.zeros_like(alpha), alpha)
    return torch.where(hidden[..., None], bg, cam_rgb + (1 - a[..., None]) * bg), a


# per-frame plate brightness gain, computed once
gains = torch.zeros(Fn, C, 3, device=DEV)
with torch.no_grad():
    for i in range(Fn):
        img = IMG[i].to(DEV).float() / 255; bgm = valid & ~dilate2d(MSK[i].to(DEV), 40)
        for c in range(C):
            gains[i, c] = img[c][bgm[c]].median(0).values / plates[c][bgm[c]].median(0).values.clamp(min=1e-3)

t0 = time.time()
for step in range(args.steps):
    i = int(torch.randint(Fn, (1,)))
    imgs = IMG[i].to(DEV, non_blocking=True).float() / 255
    masks = MSK[i].to(DEV) & valid
    region = dilate2d(masks, 30); outside = valid & ~dilate2d(masks, 4)
    rgb, depth, alpha = render(player_gaussians(i))
    comp, a = composite(rgb, depth, alpha, gains[i])
    w = region.float()[..., None]
    l1 = ((comp - imgs).abs() * w).sum() / (w.sum() * 3 + 1)
    s_terms = []
    for c in range(C):
        nz = region[c].nonzero()
        if len(nz) < 256:
            continue
        y0, y1, x0, x1 = int(nz[:, 0].min()), int(nz[:, 0].max()) + 1, int(nz[:, 1].min()), int(nz[:, 1].max()) + 1
        s_terms.append(ssim(comp[c, y0:y1, x0:x1].permute(2, 0, 1)[None], imgs[c, y0:y1, x0:x1].permute(2, 0, 1)[None]))
    s_loss = 1 - torch.stack(s_terms).mean() if s_terms else torch.zeros((), device=DEV)
    l_out = (a * outside).sum() / (outside.sum() + 1)
    reg = torch.relu(torch.exp(body["scales"]) - 0.04).mean() * 10 + (d_rot ** 2).mean() + (d_tr ** 2).mean() * 10 \
        + ((ball_pos[1:] - ball_pos[:-1]) ** 2).sum(1).mean() * 0.1 + (body["offset"] ** 2).mean() * 10 \
        + (((ball_pos - ball_c) ** 2).sum(1) * fly_w).mean() * 100
    loss = 0.8 * l1 + 0.2 * s_loss + 1.0 * l_out + reg
    opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
    if step % 1000 == 0 or step == args.steps - 1:
        with torch.no_grad():
            mse = (((comp - imgs) ** 2) * w).sum() / (w.sum() * 3 + 1)
        print(f"step {step:6d}  loss {loss.item():.4f}  player PSNR {(-10 * torch.log10(mse)).item():.1f} dB  {time.time() - t0:.0f}s", flush=True)

# ---------------- export per frame + checks ----------------
with torch.no_grad():
    for i, f in enumerate(frames):
        p = player_gaussians(i)
        save_gaussians(OUT / args.tag / f"{f:06d}.pt", {"means": p["means"], "quats": p["quats"], "scales": p["scales"],
                                                         "opacities": p["opacities"], "sh0": p["sh0"]})
        if i % 20 == 0:
            imgs = IMG[i].to(DEV).float() / 255; masks = MSK[i].to(DEV) & valid
            rgb, depth, alpha = render(p); comp, _ = composite(rgb, depth, alpha, gains[i])
            tiles = []
            for c in range(C):
                nz = masks[c].nonzero()
                if len(nz) == 0:
                    continue
                y0, y1 = max(0, int(nz[:, 0].min()) - 40), min(CH, int(nz[:, 0].max()) + 40)
                x0, x1 = max(0, int(nz[:, 1].min()) - 40), min(CW, int(nz[:, 1].max()) + 40)
                t = torch.cat([imgs[c, y0:y1, x0:x1], comp[c, y0:y1, x0:x1]], 1).cpu().numpy()
                tiles.append(cv2.resize(t, (int(400 * t.shape[1] / t.shape[0]), 400)))
            if tiles:
                cv2.imwrite(str(OUT / (args.tag + "_check") / f"{f:06d}.jpg"),
                            (np.hstack(tiles)[:, :, ::-1].clip(0, 1) * 255).astype(np.uint8))
print("exported", OUT / args.tag)
