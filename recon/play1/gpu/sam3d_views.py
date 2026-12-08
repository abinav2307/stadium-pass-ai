"""v4 step 1: run Meta's SAM 3D Body on every frame of every camera (GPU).

Each view is prompted with our player mask, its bounding box and the camera's real intrinsics, so the estimate
lives in that camera's true geometry. Saves per frame: out/sam3d/000123.npz with, per camera,
  params [204]  MHR model parameters (global trans/rot left as SAM 3D Body predicted them; fusion ignores them)
  shape  [45]   MHR identity
  joints [127,3] MHR joints in that camera's frame (metres, OpenCV axes)
  verts  [18439,3] float16 mesh in that camera's frame
  ok     whether the view had a usable person
"""
import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from common import ROOT, load_cameras

ap = argparse.ArgumentParser()
ap.add_argument("--repo", default="/workspace/sam-3d-body")
ap.add_argument("--ckpt", default="/workspace/ckpt/sam-3d-body-dinov3")
ap.add_argument("--first", type=int, default=0)
ap.add_argument("--last", type=int, default=284)
ap.add_argument("--out", default=str(ROOT / "out"))
args = ap.parse_args()
sys.path.insert(0, args.repo)
from sam_3d_body import SAM3DBodyEstimator, load_sam_3d_body  # noqa: E402

OUT = Path(args.out) / "sam3d"; OUT.mkdir(parents=True, exist_ok=True)
model, cfg = load_sam_3d_body(str(Path(args.ckpt) / "model.ckpt"), device="cuda",
                              mhr_path=str(Path(args.ckpt) / "assets" / "mhr_model.pt"))
est = SAM3DBodyEstimator(sam_3d_body_model=model, model_cfg=cfg)
cams = load_cameras("tripod"); names = sorted(cams)
t0 = time.time()
for f in range(args.first, args.last + 1):
    dst = OUT / f"{f:06d}.npz"
    if dst.exists():
        continue
    rec = {k: [] for k in ("params", "shape", "joints", "verts", "ok", "bbox")}
    for n in names:
        img = cv2.imread(str(ROOT / "play1" / "frames" / n / f"{f:06d}.jpg"))[:, :, ::-1].copy()
        m = cv2.imread(str(ROOT / "play1" / "masks" / n / f"{f:06d}.png"), cv2.IMREAD_GRAYSCALE) > 127
        ys, xs = np.nonzero(m)
        ok = len(xs) > 400
        if ok:
            x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
            px, py = 0.15 * (x1 - x0) + 10, 0.15 * (y1 - y0) + 10
            box = np.array([max(0, x0 - px), max(0, y0 - py), min(img.shape[1] - 1, x1 + px), min(img.shape[0] - 1, y1 + py)], np.float32)
            K = torch.tensor(cams[n]["K"], dtype=torch.float32)[None]
            outs = est.process_one_image(img, bboxes=box[None], masks=m[None].astype(np.uint8), cam_int=K)
            ok = len(outs) > 0
        if ok:
            o = outs[0]; t = np.asarray(o["pred_cam_t"], np.float32)
            rec["params"].append(np.asarray(o["mhr_model_params"], np.float32).reshape(-1))
            rec["shape"].append(np.asarray(o["shape_params"], np.float32).reshape(-1))
            rec["joints"].append(np.asarray(o["pred_joint_coords"], np.float32) + t)
            rec["verts"].append((np.asarray(o["pred_vertices"], np.float32) + t).astype(np.float16))
            rec["bbox"].append(box)
        else:
            rec["params"].append(np.zeros(204, np.float32)); rec["shape"].append(np.zeros(45, np.float32))
            rec["joints"].append(np.zeros((127, 3), np.float32)); rec["verts"].append(np.zeros((18439, 3), np.float16))
            rec["bbox"].append(np.zeros(4, np.float32))
        rec["ok"].append(ok)
    np.savez(dst, names=np.array(names), **{k: np.stack(v) for k, v in rec.items()})
    if f % 10 == 0:
        print(f"frame {f:3d}  views ok {sum(rec['ok'])}/8  {time.time() - t0:.0f}s", flush=True)
print("done")
