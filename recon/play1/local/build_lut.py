"""Voxel -> pixel lookup tables for multi-view mask carving (half-resolution masks, 720 wide)."""
import json, numpy as np, pycolmap
CAL = json.load(open("tripods_calibration.json"))["cameras"]
A = json.load(open("court_alignment.json"))
s, R, t = A["scale"], np.array(A["R"]), np.array(A["t"])
cs = {k: np.array(v) for k, v in A["court_points"].items()}; ss = {k: np.array(v) for k, v in A["scan_points"].items()}
# work out direction of the stored transform
e1 = np.linalg.norm(s * R @ cs["rim"] + t - ss["rim"]); e2 = np.linalg.norm((R.T @ (ss["rim"] - t)) / s - cs["rim"])
print("court->scan err", e1, "| scan->court err", e2)
fwd = e1 < e2
def court_to_scan(P):
    return (s * P @ R.T + t) if fwd else ((P / s) @ R.T * 0 + ((P - t) @ R) / s) if False else (s * (P @ R) + t) if not fwd else None
V = 0.10
xs = np.arange(-3.0, 11.8, V) + V / 2; ys = np.arange(-7.5, 7.5, V) + V / 2; zs = np.arange(0.10, 4.6, V) + V / 2
G = np.stack(np.meshgrid(xs, ys, zs, indexing="ij"), -1).reshape(-1, 3)
if fwd: S = s * G @ R.T + t
else:
    # scan = R^T (court ... ) inverse of court = R (scan - t)/s  ->  scan = s R^T court + t? solve generally
    S = np.linalg.solve(R, (G * s).T).T + t if False else None
    raise SystemExit("unexpected direction; fix")
out = {"shape": np.array([len(xs), len(ys), len(zs)]), "voxel": V, "origin": np.array([xs[0], ys[0], zs[0]])}
for name, c in CAL.items():
    cam = pycolmap.Camera(model=c["model"], width=c["width"], height=c["height"], params=c["params"])
    M = np.array(c["cam_from_world"]); pc = S @ M[:, :3].T + M[:, 3]
    ok = pc[:, 2] > 0.05
    uv = np.full((len(S), 2), -1.0); uv[ok] = cam.img_from_cam(pc[ok])
    if c["model"] == "OPENCV_FISHEYE":  # reject rays beyond ~75 deg where the fisheye model folds back
        ang = np.degrees(np.arccos(np.clip(pc[:, 2] / np.linalg.norm(pc, axis=1), -1, 1))); ok &= ang < 75
    W, H = int(c["width"]) // 2, int(c["height"]) // 2
    u, v = np.floor(uv[:, 0] / 2).astype(np.int32), np.floor(uv[:, 1] / 2).astype(np.int32)
    ok &= (u >= 0) & (u < W) & (v >= 0) & (v < H)
    out[name] = np.where(ok, v * W + u, -1).astype(np.int32)
    out[name + "_wh"] = np.array([W, H])
    print(name, "visible voxels %.1f%%" % (100 * ok.mean()), "WxH", W, H)
np.savez_compressed("/mnt/user-data/outputs/hull_lut.npz", **out)
