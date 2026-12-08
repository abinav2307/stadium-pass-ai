"""v4 step 2: fuse the 8 single-camera SAM 3D Body estimates into one body per frame, in court metres.

Each camera alone guesses depth poorly, but the eight together pin the body down:
  * one shared identity (shape + bone scales) for the whole play: the median over all good views,
  * per frame, local joint angles start from the median over that frame's views (they don't depend on viewpoint),
  * per frame, a rigid placement R,T starts from whichever view's mesh best explains all the other cameras,
  * then all frames are refined together so every camera agrees: joint reprojection (robust) + silhouette
    (projected vertices must fall on the player mask) + staying near the SAM 3D Body poses + smooth over time.
Output: out/body/poses.npz (verts per frame in court metres, faces, params) + out/body_check/*.jpg overlays
"""
import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from body_common import (BODY, N_PARAMS, find_mhr, kabsch, load_mhr, matrix_to_rot6d, mhr_forward, project,
                         rot6d_to_matrix)
from common import DEV, ROOT, load_cameras, viewmat

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", default="/workspace/ckpt/sam-3d-body-dinov3")
ap.add_argument("--first", type=int, default=0)
ap.add_argument("--last", type=int, default=284)
ap.add_argument("--iters", type=int, default=400)
ap.add_argument("--chunk", type=int, default=48, help="frames optimised together (GPU memory)")
ap.add_argument("--out", default=str(ROOT / "out"))
ap.add_argument("--sam3d", default=None, help="folder with per-frame SAM 3D Body npz (default out/sam3d)")
args = ap.parse_args()
OUT = Path(args.out); (OUT / "body").mkdir(parents=True, exist_ok=True); (OUT / "body_check").mkdir(exist_ok=True)
SRC = Path(args.sam3d) if args.sam3d else OUT / "sam3d"

mhr = load_mhr(find_mhr(args.ckpt), DEV)
faces = mhr.character_torch.mesh.faces.long().to(DEV)
cams = load_cameras("tripod"); names = sorted(cams)
C = len(names)
Ks = torch.stack([torch.tensor(cams[n]["K"], dtype=torch.float32) for n in names]).to(DEV)
Vs = torch.stack([viewmat(cams[n]["cam_from_court"]) for n in names]).to(DEV)
WH = [(cams[n]["width"], cams[n]["height"]) for n in names]
frames = list(range(args.first, args.last + 1))
Fn = len(frames)

# ---------------- load per-view estimates ----------------
P = np.zeros((Fn, C, N_PARAMS), np.float32); S = np.zeros((Fn, C, 45), np.float32)
J = np.zeros((Fn, C, 127, 3), np.float32); VV = np.zeros((Fn, C, 18439, 3), np.float16); OK = np.zeros((Fn, C), bool)
for i, f in enumerate(frames):
    d = np.load(SRC / f"{f:06d}.npz")
    assert list(d["names"]) == names
    P[i], S[i], J[i], VV[i], OK[i] = d["params"], d["shape"], d["joints"], d["verts"], d["ok"]
print(f"{OK.sum()} of {OK.size} views have a body estimate")

# 2D joint observations: each camera's own 3D guess projected into its own image (its 2D is reliable, its depth isn't)
Jt = torch.tensor(J, device=DEV)                                     # [F,C,127,3] camera frame
obs = Jt[..., :2] / Jt[..., 2:].clamp(min=1e-3) * Ks[None, :, None, [0, 1], [0, 1]] + Ks[None, :, None, [0, 1], [2, 2]]
w_obs = torch.tensor(OK, device=DEV).float()[..., None].expand(-1, -1, 127).clone()

# silhouette penalty maps: distance (px) to the player mask, 0 inside
def mask_distance(n, f):
    m = cv2.imread(str(ROOT / "play1" / "masks" / n / f"{f:06d}.png"), cv2.IMREAD_GRAYSCALE) > 127
    m = cv2.dilate(m.astype(np.uint8), np.ones((9, 9), np.uint8))
    return cv2.distanceTransform((1 - m).astype(np.uint8), cv2.DIST_L2, 5).astype(np.float32)


# shared identity
good = OK.reshape(-1)
shape = torch.tensor(np.median(S.reshape(-1, 45)[good], 0), device=DEV)[None]
scales = torch.tensor(np.median(P.reshape(-1, N_PARAMS)[good][:, 136:], 0), device=DEV)


def base_params(i):
    """Median local joint parameters over this frame's good views (global parts zeroed)."""
    p = np.zeros(N_PARAMS, np.float32)
    sel = P[i][OK[i]] if OK[i].any() else P.reshape(-1, N_PARAMS)[good]
    p[6:136] = np.median(sel[:, 6:136], 0)
    p[136:] = scales.cpu().numpy()
    return p


theta0 = torch.tensor(np.stack([base_params(i) for i in range(Fn)]), device=DEV)

# ---------------- rigid initialisation per frame ----------------
R0 = torch.zeros(Fn, 3, 3, device=DEV); T0 = torch.zeros(Fn, 3, device=DEV)
with torch.no_grad():
    for a in range(0, Fn, 16):
        idx = list(range(a, min(Fn, a + 16)))
        v_nat, j_nat = mhr_forward(mhr, shape, theta0[idx])
        for k, i in enumerate(idx):
            best, best_err = None, 1e18
            for c in range(C):
                if not OK[i, c]:
                    continue
                vc = torch.tensor(VV[i, c].astype(np.float32), device=DEV)
                Rw = Vs[c, :3, :3].T; vw = (vc - Vs[c, :3, 3]) @ Rw.T        # camera -> court
                sub = slice(None, None, 7)
                R, T = kabsch(v_nat[k][sub], vw[sub])
                jw = j_nat[k] @ R.T + T
                uv, z = project(Ks, Vs, jw)
                e = ((uv - obs[i]).norm(dim=-1).clamp(max=80) * w_obs[i]).sum() / w_obs[i].sum().clamp(min=1)
                if e < best_err:
                    best, best_err = (R, T), e
            if best is None:            # no camera saw the player: copy the previous frame
                best = (R0[i - 1], T0[i - 1]) if i > 0 else (torch.eye(3, device=DEV), torch.zeros(3, device=DEV))
            R0[i], T0[i] = best
print("rigid init done")


# ---------------- joint refinement, in overlapping chunks of frames ----------------
def gm(r, s):           # Geman-McClure robust penalty, r in px
    r2 = r * r
    return r2 / (r2 + s * s)


final_theta = theta0.clone(); final_R = R0.clone(); final_T = T0.clone()
t0 = time.time()
for a in range(0, Fn, args.chunk):
    idx = list(range(max(0, a - 4), min(Fn, a + args.chunk + 4)))      # small overlap keeps chunk edges smooth
    B = len(idx)
    dmaps = []
    for c, n in enumerate(names):
        dmaps.append(torch.stack([torch.tensor(mask_distance(n, frames[i]), device=DEV) for i in idx]))
    d_theta = torch.zeros(B, 130, device=DEV, requires_grad=True)
    r6 = matrix_to_rot6d(final_R[idx]).clone().requires_grad_(True)
    T = final_T[idx].clone().requires_grad_(True)
    opt = torch.optim.Adam([{"params": [d_theta], "lr": 0.01}, {"params": [r6], "lr": 0.01}, {"params": [T], "lr": 0.01}])
    vsub = torch.arange(0, 18439, 9, device=DEV)
    for it in range(args.iters):
        th = theta0[idx].clone(); th[:, BODY] = th[:, BODY] + d_theta
        v, j = mhr_forward(mhr, shape, th)
        R = rot6d_to_matrix(r6)
        jw = torch.einsum("bij,bnj->bni", R, j) + T[:, None]
        vw = torch.einsum("bij,bnj->bni", R, v[:, vsub]) + T[:, None]
        uv, z = project(Ks, Vs, jw)                                        # [C,B,127,2]
        o = obs[idx].transpose(0, 1); w = w_obs[idx].transpose(0, 1)
        l_kp = (gm((uv - o).norm(dim=-1), 25.0) * w).sum() / w.sum().clamp(min=1)
        uvv, _ = project(Ks, Vs, vw)                                       # [C,B,n,2]
        l_sil = 0
        for c in range(C):
            Wc, Hc = WH[c]
            g = torch.stack([uvv[c][..., 0] / (Wc - 1) * 2 - 1, uvv[c][..., 1] / (Hc - 1) * 2 - 1], -1)[:, :, None]
            dist = F.grid_sample(dmaps[c][:, None], g, align_corners=True, padding_mode="border")[:, 0, :, 0]
            wc = torch.tensor(OK[idx, c], device=DEV).float()[:, None]
            l_sil = l_sil + (gm(dist, 20.0) * wc).mean()
        l_sil = l_sil / C
        l_prior = (d_theta ** 2).mean()
        l_smooth = ((T[1:] - T[:-1]) ** 2).sum(-1).mean() * 50 + ((d_theta[1:] - d_theta[:-1]) ** 2).mean() * 5 \
            + ((r6[1:] - r6[:-1]) ** 2).sum(-1).mean() * 5
        loss = l_kp + 0.5 * l_sil + 0.05 * l_prior + l_smooth
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        keep = [k for k, i in enumerate(idx) if a <= i < a + args.chunk]
        for k in keep:
            i = idx[k]
            final_theta[i] = theta0[i]; final_theta[i, BODY] += d_theta[k]
            final_R[i] = rot6d_to_matrix(r6[k]); final_T[i] = T[k]
    print(f"frames {frames[idx[0]]}-{frames[idx[-1]]}: keypoints {l_kp.item():.3f} silhouette {float(l_sil):.3f}  {time.time() - t0:.0f}s", flush=True)

# ---------------- export ----------------
with torch.no_grad():
    allv = []
    for a in range(0, Fn, 16):
        idx = list(range(a, min(Fn, a + 16)))
        v, _ = mhr_forward(mhr, shape, final_theta[idx])
        allv.append(torch.einsum("bij,bnj->bni", final_R[idx], v) + final_T[idx][:, None])
    allv = torch.cat(allv)
np.savez(OUT / "body" / "poses.npz", frames=np.array(frames), verts=allv.cpu().numpy().astype(np.float32),
         faces=faces.cpu().numpy(), theta=final_theta.cpu().numpy(), R=final_R.cpu().numpy(), T=final_T.cpu().numpy(),
         shape=shape.cpu().numpy())
print("saved", OUT / "body" / "poses.npz", "feet height (median lowest vertex):",
      float(allv[..., 2].min(1).values.median()))

# overlay checks: mesh points over the real frames, all 8 cameras, a few frames
for i in range(0, Fn, max(1, Fn // 6)):
    tiles = []
    for c, n in enumerate(names):
        img = cv2.imread(str(ROOT / "play1" / "frames" / n / f"{frames[i]:06d}.jpg"))
        uv, z = project(Ks[c:c + 1], Vs[c:c + 1], allv[i][::4])
        for x, y in uv[0].cpu().numpy().astype(int):
            if 0 <= x < img.shape[1] and 0 <= y < img.shape[0]:
                img[y, x] = (0, 255, 255)
        ys, xs = np.nonzero(cv2.imread(str(ROOT / "play1" / "masks" / n / f"{frames[i]:06d}.png"), 0))
        if len(xs):
            y0, y1, x0, x1 = max(0, ys.min() - 40), ys.max() + 40, max(0, xs.min() - 40), xs.max() + 40
            crop = img[y0:y1, x0:x1]
            tiles.append(cv2.resize(crop, (int(300 * crop.shape[1] / crop.shape[0]), 300)))
    if tiles:
        cv2.imwrite(str(OUT / "body_check" / f"{frames[i]:06d}.jpg"), np.hstack(tiles))
