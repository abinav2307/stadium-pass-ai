"""Stage 1: the empty court as a static gaussian splat, in court meters.

Trains on the 270 iPhone walk stills plus the 8 tripod empty-court plates, with the cameras fixed at their
calibrated poses. Each image gets a small learned colour correction (3x3 + bias), because the phone, the
HERO12s, the HERO10s and the darker cam02 all render colour differently; the correction maps the shared
"canonical" colours to what that camera saw. Renders later use the canonical colours.

Output: out/court.pt  (+ out/court_check/*.jpg: each tripod view, real plate | render)
"""
import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch
from gsplat import rasterization
from gsplat.strategy import DefaultStrategy

from common import DEV, ROOT, apply_affine, load_cameras, load_image, load_mask, rgb_to_sh0, save_gaussians, ssim, viewmat

ap = argparse.ArgumentParser()
ap.add_argument("--steps", type=int, default=30000)
ap.add_argument("--sh", type=int, default=3)
ap.add_argument("--plate-share", type=float, default=0.25, help="fraction of steps that use a tripod plate")
ap.add_argument("--out", default=str(ROOT / "out"))
args = ap.parse_args()
OUT = Path(args.out); OUT.mkdir(parents=True, exist_ok=True); (OUT / "court_check").mkdir(exist_ok=True)
torch.manual_seed(0); np.random.seed(0)

# ---------------- data ----------------
cams = load_cameras()
names = sorted(cams)
imgs, valid, Ks, V, WH = [], [], [], [], []
for n in names:
    c = cams[n]
    im = load_image(ROOT / c["image"])
    imgs.append(im)
    valid.append(load_mask(ROOT / c["valid"]) if "valid" in c else (im.max(-1).values > 3))
    Ks.append(torch.tensor(c["K"], dtype=torch.float32)); V.append(viewmat(c["cam_from_court"])); WH.append((c["width"], c["height"]))
Ks = torch.stack(Ks).to(DEV); V = torch.stack(V).to(DEV)
tripod_idx = [i for i, n in enumerate(names) if cams[n]["kind"] == "tripod"]
walk_idx = [i for i, n in enumerate(names) if cams[n]["kind"] == "walk"]
centers = torch.linalg.inv(V)[:, :3, 3]
scene_scale = float((centers - centers.mean(0)).norm(dim=1).max()) * 1.1
print(f"{len(walk_idx)} walk stills, {len(tripod_idx)} plates, scene scale {scene_scale:.1f} m")

# ---------------- init ----------------
sp = np.load(ROOT / "sparse_points.npz")
xyz = torch.tensor(sp["xyz"], device=DEV); rgb = torch.tensor(sp["rgb"], device=DEV).float() / 255
keep = xyz.norm(dim=1) < 60; xyz, rgb = xyz[keep], rgb[keep]
# far shell for sky / distant trees that the sparse points don't cover
n_sky = 30000
d = torch.randn(n_sky, 3, device=DEV); d[:, 2] = d[:, 2].abs() * 0.8 - 0.1; d = d / d.norm(dim=1, keepdim=True)
xyz = torch.cat([xyz, d * 80.0]); rgb = torch.cat([rgb, torch.full((n_sky, 3), 0.75, device=DEV)])


def knn_mean_dist(x, k=3, chunk=4096):
    out = []
    for i in range(0, len(x), chunk):
        dd = torch.cdist(x[i:i + chunk], x)
        out.append(dd.topk(k + 1, largest=False).values[:, 1:].mean(1))
    return torch.cat(out)


dist = knn_mean_dist(xyz).clamp(1e-3, 5.0)
N = len(xyz)
K_sh = (args.sh + 1) ** 2
params = torch.nn.ParameterDict({
    "means": torch.nn.Parameter(xyz),
    "scales": torch.nn.Parameter(torch.log(dist)[:, None].repeat(1, 3)),
    "quats": torch.nn.Parameter(torch.nn.functional.normalize(torch.rand(N, 4, device=DEV), dim=1)),
    "opacities": torch.nn.Parameter(torch.logit(torch.full((N,), 0.1, device=DEV))),
    "sh0": torch.nn.Parameter(rgb_to_sh0(rgb)[:, None, :]),
    "shN": torch.nn.Parameter(torch.zeros(N, K_sh - 1, 3, device=DEV)),
}).to(DEV)
lrs = {"means": 1.6e-4 * scene_scale, "scales": 5e-3, "quats": 1e-3, "opacities": 5e-2, "sh0": 2.5e-3, "shN": 2.5e-3 / 20}
optimizers = {k: torch.optim.Adam([{"params": params[k], "lr": lr, "name": k}], eps=1e-15) for k, lr in lrs.items()}
means_sched = torch.optim.lr_scheduler.ExponentialLR(optimizers["means"], gamma=0.01 ** (1.0 / args.steps))

affine = torch.nn.Parameter(torch.eye(3, 4, device=DEV)[None].repeat(len(names), 1, 1))
aff_opt = torch.optim.Adam([affine], lr=1e-3)

strategy = DefaultStrategy(refine_stop_iter=int(args.steps * 0.5), reset_every=3000, verbose=False)
strategy.check_sanity(params, optimizers)
state = strategy.initialize_state(scene_scale=scene_scale)


def render(i, sh_degree):
    w, h = WH[i]
    colors = torch.cat([params["sh0"], params["shN"]], 1)
    out, alpha, info = rasterization(
        means=params["means"], quats=params["quats"], scales=torch.exp(params["scales"]),
        opacities=torch.sigmoid(params["opacities"]), colors=colors, viewmats=V[i:i + 1], Ks=Ks[i:i + 1],
        width=w, height=h, sh_degree=sh_degree, packed=False, near_plane=0.05)
    return out[0], info


# ---------------- train ----------------
t0 = time.time()
for step in range(args.steps):
    i = int(np.random.choice(tripod_idx)) if np.random.rand() < args.plate_share else int(np.random.choice(walk_idx))
    sh_deg = min(step // 1000, args.sh)
    pred, info = render(i, sh_deg)
    if step >= 1000:
        pred = apply_affine(pred, affine[i])
    gt = imgs[i].float() / 255
    m = valid[i][..., None].float()
    l1 = ((pred - gt).abs() * m).sum() / (m.sum() * 3)
    s = ssim((pred * m).permute(2, 0, 1)[None], (gt * m).permute(2, 0, 1)[None])
    loss = 0.8 * l1 + 0.2 * (1 - s) + 1e-2 * (affine - torch.eye(3, 4, device=DEV)).pow(2).mean()
    strategy.step_pre_backward(params, optimizers, state, step, info)
    loss.backward()
    for o in optimizers.values():
        o.step(); o.zero_grad(set_to_none=True)
    aff_opt.step(); aff_opt.zero_grad(set_to_none=True)
    means_sched.step()
    strategy.step_post_backward(params, optimizers, state, step, info, packed=False)
    if step % 500 == 0 or step == args.steps - 1:
        print(f"step {step:6d}  loss {loss.item():.4f}  gaussians {len(params['means']):,}  {time.time() - t0:.0f}s", flush=True)

aff = {n: affine[i].detach().cpu() for i, n in enumerate(names)}
save_gaussians(OUT / "court.pt", params, {"sh_degree": args.sh, "affine": aff})
print("saved", OUT / "court.pt")

# ---------------- check renders ----------------
import cv2
with torch.no_grad():
    for i in tripod_idx:
        pred, _ = render(i, args.sh)
        pred = apply_affine(pred, affine[i]).clamp(0, 1)
        both = torch.cat([imgs[i].float() / 255, pred], 1)
        cv2.imwrite(str(OUT / "court_check" / f"{names[i]}.jpg"), (both.cpu().numpy()[:, :, ::-1] * 255).astype(np.uint8))
        mse = ((pred - imgs[i].float() / 255) ** 2)[valid[i]].mean()
        print(f"{names[i]}: PSNR {(-10 * torch.log10(mse)).item():.1f} dB")
