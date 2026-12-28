"""v8 step 1: refine the body pose per frame, joint by joint, so the body lines up with all 8 cameras.

The v4 fusion fitted joint angles to SAM 3D Body keypoints and loose 1440-wide masks. This pass starts from
that fit and refines it against the tight SAM 2 masks (v7b), the way LiveSplats' skeleton optimisation refines
a noisy skeleton against the images:
  * silhouette, both ways: projected body vertices must land inside each camera's mask, and the mask must be
    covered by the body (views whose SAM 2 mask fell back to the loose mask count less for coverage),
  * the original 2D keypoints, robust and down-weighted,
  * one sub-frame time offset per camera (the cameras capture up to ~half a frame apart): camera c sees the
    body at frame i + dt_c. Offsets are MEASURED, not learned by gradient descent (which drifts to the limits
    when the player moves slowly): after a first pose sweep, each camera's silhouette fit is scored for 9
    candidate offsets over the frames with real motion, and an offset is kept only if it clearly improves it,
  * foot contact: the lowest point of the body may not go below the court, and is pulled onto it when close,
  * staying near the fused pose, smooth over time.
Sweep 1 refines poses with no offsets; the offsets are then measured; sweep 2 refines poses with them.

In:  out/body/poses.npz, out/sam3d/*.npz, play1_full/<masks>/camXX/*.png
Out: out/body/poses_v8.npz (same format), out/body/time_offsets.json, out/body_v8_check/*.jpg
"""
import argparse
import json
import os
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from body_common import BODY, find_mhr, load_mhr, matrix_to_rot6d, mhr_forward, project, rot6d_to_matrix
from common import DEV, ROOT, load_cameras, viewmat

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", default="/workspace/ckpt/sam-3d-body-dinov3")
ap.add_argument("--masks", default=os.environ.get("SP_MASKS", "masks_sam2b"))
ap.add_argument("--iters", type=int, default=300)
ap.add_argument("--chunk", type=int, default=24)
ap.add_argument("--max-offset", type=float, default=0.5, help="largest time offset, in frames")
ap.add_argument("--min-gain", type=float, default=0.03, help="keep an offset only if it lowers that camera's silhouette cost by this share")
ap.add_argument("--out", default=str(ROOT / "out"))
args = ap.parse_args()
OUT = Path(args.out); (OUT / "body_v8_check").mkdir(parents=True, exist_ok=True)
torch.manual_seed(0)

B0 = np.load(OUT / "body" / "poses.npz")
frames = [int(f) for f in B0["frames"]]; Fn = len(frames)
theta0 = torch.tensor(B0["theta"], device=DEV); R0 = torch.tensor(B0["R"], device=DEV); T0 = torch.tensor(B0["T"], device=DEV)
shape = torch.tensor(B0["shape"], device=DEV)
mhr = load_mhr(find_mhr(args.ckpt), DEV)
faces = torch.tensor(B0["faces"], device=DEV).long()

cams = load_cameras("tripod"); names = sorted(cams); C = len(names)
Ks = torch.stack([torch.tensor(cams[n]["K"], dtype=torch.float32) for n in names]).to(DEV)
Vs = torch.stack([viewmat(cams[n]["cam_from_court"]) for n in names]).to(DEV)
WH = [(cams[n]["width"], cams[n]["height"]) for n in names]

# 2D keypoints from the per-view SAM 3D Body estimates (as in fuse_body.py)
J = np.zeros((Fn, C, 127, 3), np.float32); OK = np.zeros((Fn, C), bool)
for i, f in enumerate(frames):
    p = OUT / "sam3d" / f"{f:06d}.npz"
    if p.exists():
        d = np.load(p); J[i], OK[i] = d["joints"], d["ok"]
Jt = torch.tensor(J, device=DEV)
obs = Jt[..., :2] / Jt[..., 2:].clamp(min=1e-3) * Ks[None, :, None, [0, 1], [0, 1]] + Ks[None, :, None, [0, 1], [2, 2]]
w_obs = torch.tensor(OK, device=DEV).float()[..., None].expand(-1, -1, 127).clone()


def load_mask(n, f, c):
    """Mask at the 1440-wide calibration size, and whether SAM 2 tightened it (vs the loose plate mask)."""
    w, h = WH[c]
    p = ROOT / "play1_full" / args.masks / n / f"{f:06d}.png"
    m = cv2.imread(str(p), 0)
    if m is None:
        return np.zeros((h, w), bool), 0.0
    m = cv2.resize(m, (w, h), interpolation=cv2.INTER_AREA) > 127
    lo = cv2.imread(str(ROOT / "play1_full" / "masks" / n / f"{f:06d}.png"), 0)
    tight = 1.0
    if lo is not None:
        lo = cv2.resize(lo, (w, h), interpolation=cv2.INTER_AREA) > 127
        tight = 1.0 if m.sum() < 0.9 * max(1, lo.sum()) else 0.25     # SAM 2 fell back: trust coverage less
    return m, tight


def gm(r, s):
    r2 = r * r
    return r2 / (r2 + s * s)


def softmin(x, tau=0.005, dim=-1):
    return -tau * torch.logsumexp(-x / tau, dim=dim)


def shift(v, dt):
    """Body vertices v [B,N,3] moved by dt frames (|dt| <= 1) using the neighbouring frames in the chunk."""
    nxt = torch.cat([v[1:], v[-1:]]); prv = torch.cat([v[:1], v[:-1]])
    return v + dt.clamp(min=0) * (nxt - v) + (-dt).clamp(min=0) * (prv - v)


vsub = torch.arange(0, 18439, 9, device=DEV)            # ~2,050 vertices for silhouettes
toff = torch.zeros(C, device=DEV)
final_theta = theta0.clone(); final_R = R0.clone(); final_T = T0.clone()
t0 = time.time()


def chunk_masks(idx):
    dmaps, samples, tights = [], [], []
    for c, n in enumerate(names):
        dm, sp, tw = [], [], []
        for i in idx:
            m, tight = load_mask(n, frames[i], c)
            md = cv2.dilate(m.astype(np.uint8), np.ones((3, 3), np.uint8))
            dm.append(torch.tensor(cv2.distanceTransform((1 - md).astype(np.uint8), cv2.DIST_L2, 5), device=DEV))
            core = cv2.erode(m.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
            ys, xs = np.nonzero(core)
            if len(xs) > 50:
                k = np.random.choice(len(xs), 300, replace=len(xs) < 300)
                sp.append(torch.tensor(np.stack([xs[k], ys[k]], 1), dtype=torch.float32, device=DEV) + 0.5)
                tw.append(tight)
            else:
                sp.append(torch.zeros(300, 2, device=DEV)); tw.append(0.0)
        dmaps.append(torch.stack(dm)); samples.append(torch.stack(sp)); tights.append(torch.tensor(tw, device=DEV))
    return dmaps, torch.stack(samples), torch.stack(tights)


def sil_cost(c, vc, dmaps, samples, tights):
    """Per-frame silhouette cost of body vertices vc [B,N,3] in camera c."""
    uv, z = project(Ks[c:c + 1], Vs[c:c + 1], vc)
    Wc, Hc = WH[c]
    g = torch.stack([uv[0][..., 0] / Wc * 2 - 1, uv[0][..., 1] / Hc * 2 - 1], -1)[:, :, None]
    dist = F.grid_sample(dmaps[c][:, None], g, align_corners=False, padding_mode="border")[:, 0, :, 0]
    has = (tights[c] > 0).float()
    out = gm(dist, 6.0).mean(-1) * has
    dd = torch.cdist(samples[c], uv[0][:, ::2])
    cov = gm(dd.min(-1).values, 6.0).mean(-1) * tights[c]
    return out, cov


for sweep in (1, 2):
    learn_dt = False
    for a in range(0, Fn, args.chunk):
        idx = list(range(max(0, a - 4), min(Fn, a + args.chunk + 4)))
        Bn = len(idx)
        dmaps, samples, tights = chunk_masks(idx)
        d_theta = (final_theta[idx, BODY] - theta0[idx, BODY]).clone().requires_grad_(True)
        r6 = matrix_to_rot6d(final_R[idx]).clone().requires_grad_(True)
        T = final_T[idx].clone().requires_grad_(True)
        groups = [{"params": [d_theta], "lr": 0.005}, {"params": [r6], "lr": 0.003}, {"params": [T], "lr": 0.003}]
        opt = torch.optim.Adam(groups)
        o = obs[idx].transpose(0, 1); wk = w_obs[idx].transpose(0, 1)
        for it in range(args.iters):
            th = theta0[idx].clone(); th[:, BODY] = th[:, BODY] + d_theta
            v, j = mhr_forward(mhr, shape, th)
            R = rot6d_to_matrix(r6)
            vw = torch.einsum("bij,bnj->bni", R, v[:, vsub]) + T[:, None]
            jw = torch.einsum("bij,bnj->bni", R, j) + T[:, None]
            dt = toff.clamp(-args.max_offset, args.max_offset)
            l_out = 0; l_cov = 0; l_kp = 0
            for c in range(C):
                vc = shift(vw, dt[c]); jc = shift(jw, dt[c])
                uv, z = project(Ks[c:c + 1], Vs[c:c + 1], vc)                  # [1,B,N,2]
                Wc, Hc = WH[c]
                g = torch.stack([uv[0][..., 0] / Wc * 2 - 1, uv[0][..., 1] / Hc * 2 - 1], -1)[:, :, None]
                dist = F.grid_sample(dmaps[c][:, None], g, align_corners=False, padding_mode="border")[:, 0, :, 0]
                has = (tights[c] > 0).float()[:, None]
                l_out = l_out + (gm(dist, 6.0) * has).mean()
                dd = torch.cdist(samples[c], uv[0][:, ::2])                     # [B,300,N/2]
                l_cov = l_cov + (gm(dd.min(-1).values, 6.0).mean(-1) * tights[c]).mean()
                uj, _ = project(Ks[c:c + 1], Vs[c:c + 1], jc)
                l_kp = l_kp + (gm((uj[0] - o[c]).norm(dim=-1), 25.0) * wk[c]).sum() / wk[c].sum().clamp(min=1)
            l_out, l_cov, l_kp = l_out / C, l_cov / C, l_kp / C
            fz = softmin(vw[..., 2])                                          # lowest point per frame
            l_foot = (torch.relu(-fz) ** 2).mean() * 400 + ((fz ** 2) * (fz < 0.06).float()).mean() * 100
            l_prior = ((d_theta - (final_theta[idx, BODY] - theta0[idx, BODY]).detach()) ** 2).mean() * 0.02 \
                + (d_theta ** 2).mean() * 0.02
            l_smooth = ((T[1:] - T[:-1]) ** 2).sum(-1).mean() * 50 + ((d_theta[1:] - d_theta[:-1]) ** 2).mean() * 5 \
                + ((r6[1:] - r6[:-1]) ** 2).sum(-1).mean() * 5
            loss = l_out + l_cov + 0.3 * l_kp + l_foot + l_prior + l_smooth
            opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            for k, i in enumerate(idx):
                if a <= i < a + args.chunk:
                    final_theta[i] = theta0[i]; final_theta[i, BODY] += d_theta[k]
                    final_R[i] = rot6d_to_matrix(r6[k]); final_T[i] = T[k]
        print(f"sweep {sweep} frames {frames[idx[0]]}-{frames[idx[-1]]}: outside {float(l_out):.3f} coverage {float(l_cov):.3f} "
              f"keypoints {float(l_kp):.3f} feet {float(fz.mean()) * 100:.1f} cm  offsets {[round(x, 2) for x in dt.tolist()]}  "
              f"{time.time() - t0:.0f}s", flush=True)
    if sweep == 1:
        # measure each camera's offset: score 9 candidates on frames where the body really moves
        cand = torch.linspace(-args.max_offset, args.max_offset, 9, device=DEV)
        score = torch.zeros(C, len(cand), device=DEV); wsum = torch.zeros(C, device=DEV)
        with torch.no_grad():
            for a in range(0, Fn, args.chunk):
                idx = list(range(a, min(Fn, a + args.chunk)))
                ctx = list(range(max(0, idx[0] - 1), min(Fn, idx[-1] + 2)))
                v, _ = mhr_forward(mhr, shape, final_theta[ctx])
                vw = torch.einsum("bij,bnj->bni", final_R[ctx], v[:, vsub]) + final_T[ctx][:, None]
                motion = torch.cat([vw[1:] - vw[:-1], vw[-1:] - vw[-2:-1]]).norm(dim=-1).quantile(0.9, dim=-1)
                inner = [ctx.index(i) for i in idx]
                dm, sp, tg = chunk_masks(ctx)
                mw = (motion > 0.02).float()                                    # > 2 cm per frame at the fast parts
                for c in range(C):
                    for k, dtc in enumerate(cand):
                        o_, c_ = sil_cost(c, shift(vw, dtc), dm, sp, tg)
                        score[c, k] += ((o_ + c_) * mw)[inner].sum()
                    wsum[c] += mw[inner].sum()
        base = score[:, len(cand) // 2]
        best = score.argmin(1)
        for c in range(C):
            gain = float((base[c] - score[c, best[c]]) / base[c].clamp(min=1e-6))
            if gain >= args.min_gain and wsum[c] >= 10:
                k = int(best[c])
                if 0 < k < len(cand) - 1:                                      # parabolic refinement between grid points
                    y0, y1, y2 = score[c, k - 1], score[c, k], score[c, k + 1]
                    den = float(y0 - 2 * y1 + y2)
                    off = 0.5 * float(y0 - y2) / den if den > 1e-9 else 0.0
                    step = float(cand[1] - cand[0])
                    toff[c] = cand[k] + max(-0.5, min(0.5, off)) * step
                else:
                    toff[c] = cand[k]
            else:
                toff[c] = 0.0
            print(f"  {names[c]}: offset {float(toff[c]):+.2f} frames (cost gain {gain * 100:.1f}%, "
                  f"{int(wsum[c])} moving frames)", flush=True)
        print("time offsets (frames):", {n: round(float(x), 3) for n, x in zip(names, toff)}, flush=True)

# ---------------- export ----------------
with torch.no_grad():
    allv = []
    for a in range(0, Fn, 16):
        idx = list(range(a, min(Fn, a + 16)))
        v, _ = mhr_forward(mhr, shape, final_theta[idx])
        allv.append(torch.einsum("bij,bnj->bni", final_R[idx], v) + final_T[idx][:, None])
    allv = torch.cat(allv)
np.savez(OUT / "body" / "poses_v8.npz", frames=np.array(frames), verts=allv.cpu().numpy().astype(np.float32),
         faces=faces.cpu().numpy(), theta=final_theta.cpu().numpy(), R=final_R.cpu().numpy(), T=final_T.cpu().numpy(),
         shape=shape.cpu().numpy())
dt = toff.detach().clamp(-args.max_offset, args.max_offset)
json.dump({n: float(x) for n, x in zip(names, dt)}, open(OUT / "body" / "time_offsets.json", "w"), indent=1)
moved = (allv - torch.tensor(B0["verts"], device=DEV)).norm(dim=-1)
print(f"saved poses_v8.npz: vertices moved median {float(moved.median()) * 100:.1f} cm, 95th pct "
      f"{float(moved.flatten()[::97].quantile(0.95)) * 100:.1f} cm; lowest point median "
      f"{float(allv[..., 2].min(1).values.median()) * 100:.1f} cm")

# overlays: old fit (red) vs new fit (yellow) on the real frames, all cameras, a few frames
old = torch.tensor(B0["verts"], device=DEV)
for i in range(0, Fn, max(1, Fn // 6)):
    tiles = []
    for c, n in enumerate(names):
        img = cv2.imread(str(ROOT / "play1" / "frames" / n / f"{frames[i]:06d}.jpg"))
        m, _ = load_mask(n, frames[i], c)
        if img is None or m.sum() < 50:
            continue
        for vv, colr in ((old[i][::5], (0, 0, 255)), (shift(allv, dt[c])[i][::5], (0, 255, 255))):
            uv, _ = project(Ks[c:c + 1], Vs[c:c + 1], vv)
            for x, y in uv[0].cpu().numpy().astype(int):
                if 0 <= x < img.shape[1] and 0 <= y < img.shape[0]:
                    img[y, x] = colr
        ys, xs = np.nonzero(m)
        y0, y1, x0, x1 = max(0, ys.min() - 30), ys.max() + 30, max(0, xs.min() - 30), xs.max() + 30
        crop = img[y0:y1, x0:x1]
        tiles.append(cv2.resize(crop, (int(320 * crop.shape[1] / crop.shape[0]), 320)))
    if tiles:
        cv2.imwrite(str(OUT / "body_v8_check" / f"{frames[i]:06d}.jpg"), np.hstack(tiles))
print("done")
