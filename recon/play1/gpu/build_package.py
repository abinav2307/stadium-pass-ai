"""Build the static half of the RunPod package: cameras in court meters (undistorted pinhole), undistorted walk
stills and plates, sparse points in court meters, and the lens data the pod needs to undistort play frames."""
import json, shutil
from pathlib import Path
import numpy as np, cv2, pycolmap

OUT = Path("/home/claude/work/pkg/stadium_play1"); 
if OUT.exists(): shutil.rmtree(OUT)
(OUT / "court_images").mkdir(parents=True)
A = json.load(open("court_alignment.json")); s, R, t = A["scale"], np.array(A["R"]), np.array(A["t"])
CAL = json.load(open("tripods_calibration.json"))["cameras"]

def to_court_pose(M):   # M: 3x4 cam_from_world in scan coords -> cam_from_court in meters
    Rc, tc = M[:, :3], M[:, 3]
    return np.hstack([Rc @ R, ((Rc @ t + tc) / s)[:, None]])

def lens(model, params, w, h, new_f=None):
    p = np.array(params, float)
    K = np.array([[p[0], 0, p[2] - .5], [0, p[1], p[3] - .5], [0, 0, 1]])
    D = p[4:8]
    if model == "OPENCV_FISHEYE":
        f = new_f or p[0]; Kn = np.array([[f, 0, w / 2 - .5], [0, f, h / 2 - .5], [0, 0, 1]])
        m1, m2 = cv2.fisheye.initUndistortRectifyMap(K, D, np.eye(3), Kn, (w, h), cv2.CV_32FC1)
    else:
        Kn = K.copy(); m1, m2 = cv2.initUndistortRectifyMap(K, D, None, Kn, (w, h), cv2.CV_32FC1)
    Kout = Kn.copy(); Kout[0, 2] += .5; Kout[1, 2] += .5          # back to pixel-centre-at-0.5 (gsplat/COLMAP)
    return Kout, m1, m2

def check(name, model, params, w, h, M, Kout, m1, m2):
    cam = pycolmap.Camera(model=model, width=w, height=h, params=params)
    P = np.array([[8.93, 0, 3.05], [4.73, 1.83, 0], [10.53, -1.83, 0], [0, 0, 0]])
    S = s * P @ R.T + t; pc = S @ M[:, :3].T + M[:, 3]
    d = cam.img_from_cam(pc); C = to_court_pose(M); q = P @ C[:, :3].T + C[:, 3]; u = q[:, :2] / q[:, 2:] @ Kout[:2, :2].T + Kout[:2, 2]
    err = [np.hypot(cv2.remap(m1, np.float32([[x - .5]]), np.float32([[y - .5]]), cv2.INTER_LINEAR)[0, 0] - (a - .5),
                    cv2.remap(m2, np.float32([[x - .5]]), np.float32([[y - .5]]), cv2.INTER_LINEAR)[0, 0] - (b - .5))
           for (x, y), (a, b) in zip(u, d) if 0 < x < w and 0 < y < h]
    print(f"{name}: undistort check max err {max(err) if err else float('nan'):.3f} px over {len(err)} landmarks")

cams = {}
# tripods
(OUT / "plates").mkdir()
for name, c in CAL.items():
    w, h = int(c["width"]), int(c["height"]); M = np.array(c["cam_from_world"])
    Kout, m1, m2 = lens(c["model"], c["params"], w, h, new_f=620.0 if c["model"] == "OPENCV_FISHEYE" else None)
    check(name, c["model"], c["params"], w, h, M, Kout, m1, m2)
    plate = cv2.imread(f"/mnt/user-data/uploads/Stadium Pass AI/work/plates/{name}.png")
    cv2.imwrite(str(OUT / "plates" / f"{name}.png"), cv2.remap(plate, m1, m2, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT))
    valid = cv2.remap(np.full((h, w), 255, np.uint8), m1, m2, cv2.INTER_NEAREST, borderValue=0)
    cv2.imwrite(str(OUT / "plates" / f"{name}_valid.png"), cv2.erode(valid, np.ones((5, 5), np.uint8)))
    cams[name] = {"kind": "tripod", "width": w, "height": h, "K": Kout.tolist(), "cam_from_court": to_court_pose(M).tolist(),
                  "src_model": c["model"], "src_params": list(map(float, c["params"])),
                  "image": f"plates/{name}.png", "valid": f"plates/{name}_valid.png"}
# walk stills (phone)
rec = pycolmap.Reconstruction("calib_full/sparse/0")
n = 0
for im in rec.images.values():
    if not im.name.startswith("walk/"): continue
    cam = rec.cameras[im.camera_id]; w, h = cam.width, cam.height
    Kout, m1, m2 = lens(cam.model.name, list(cam.params), w, h)
    M = im.cam_from_world().matrix() if callable(im.cam_from_world) else im.cam_from_world.matrix()
    img = cv2.remap(cv2.imread(f"calib/{im.name}"), m1, m2, cv2.INTER_LINEAR)
    sc = 1440 / w; img = cv2.resize(img, (1440, round(h * sc)), interpolation=cv2.INTER_AREA)
    Ks = Kout.copy(); Ks[:2] *= sc
    out = f"court_images/{Path(im.name).stem}.jpg"; cv2.imwrite(str(OUT / out), img, [cv2.IMWRITE_JPEG_QUALITY, 94])
    cams[Path(im.name).stem] = {"kind": "walk", "width": 1440, "height": img.shape[0], "K": Ks.tolist(),
                                "cam_from_court": to_court_pose(np.asarray(M)).tolist(), "image": out}
    n += 1
print("walk stills", n)
xyz = np.array([p.xyz for p in rec.points3D.values()]); rgb = np.array([p.color for p in rec.points3D.values()])
err = np.array([p.error for p in rec.points3D.values()])
keep = err < 2.0
court_xyz = ((xyz[keep] - t) @ R) / s
np.savez_compressed(OUT / "sparse_points.npz", xyz=court_xyz.astype(np.float32), rgb=rgb[keep].astype(np.uint8))
print("points", keep.sum(), "bounds", np.percentile(court_xyz, [2, 98], 0).round(1).tolist())
json.dump({"units": "meters", "frame": "court: origin centre court, +x toward the hoop, +y left facing the hoop, z up",
           "cameras": cams}, open(OUT / "cameras.json", "w"), indent=1)
