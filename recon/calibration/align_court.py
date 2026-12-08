"""Triangulate court landmarks marked in the calibrated tripod images and fit them to court meters."""
import json, sys
import numpy as np
import pycolmap

sys.path.insert(0, "/home/claude/stadium-pass-agent/src")
from stadium_pass.align import fit_similarity

CAL = json.load(open("/home/claude/work/tripods_calibration.json"))["cameras"]

# Court coordinates (meters): origin at centre court, +x toward this hoop, +y to the left
# when facing the hoop from half court, z up. Same court and numbers as data/landmarks.json.
COURT = {
    "rim":       [8.93, 0.0, 3.05],
    "ft_A":      [4.73, 1.83, 0.0],
    "ft_B":      [4.73, -1.83, 0.0],
    "base_A":    [10.53, 1.83, 0.0],
    "base_B":    [10.53, -1.83, 0.0],
}
# Pixel positions marked in the 1440-wide empty-court images (side A = image left from half court).
CLICKS = {
    "cam07": {"rim": (664.0, 312.8), "ft_A": (550.0, 579.3), "ft_B": (880.0, 559.3),
              "base_A": (552.0, 483.3), "base_B": (748.3, 476.7)},
    "cam08": {"rim": (815.4, 266.5), "ft_A": (595.0, 502.7), "ft_B": (926.7, 538.9),
              "base_A": (728.3, 431.0), "base_B": (926.7, 442.7)},
}


def camera(name):
    c = CAL[name]
    return pycolmap.Camera(model=c["model"], width=c["width"], height=c["height"], params=c["params"]), np.array(c["cam_from_world"])


def triangulate(name_pts):
    """Linear (DLT) triangulation from normalized, undistorted image rays."""
    A = []
    for cam_name, uv in name_pts:
        cam, M = camera(cam_name)
        xn = cam.cam_from_img(np.array([uv], float))[0]
        A.append(xn[0] * M[2] - M[0])
        A.append(xn[1] * M[2] - M[1])
    _, _, Vt = np.linalg.svd(np.array(A))
    X = Vt[-1]
    return X[:3] / X[3]


def project(name, X):
    cam, M = camera(name)
    pc = M[:, :3] @ np.asarray(X) + M[:, 3]
    if pc[2] <= 0:
        return None
    return cam.img_from_cam(np.array([pc]))[0]


if __name__ == "__main__":
    names = list(COURT)
    scan = {n: triangulate([(c, CLICKS[c][n]) for c in CLICKS if n in CLICKS[c]]) for n in names}
    for n in names:
        errs = [np.linalg.norm(project(c, scan[n]) - np.array(CLICKS[c][n])) for c in CLICKS]
        print(f"{n:7s} reprojection error in marked views: {np.round(errs, 2)} px")
    sim = fit_similarity(np.array([COURT[n] for n in names]), np.array([scan[n] for n in names]))
    print(f"scale {sim.scale:.4f} scan units per meter; fit RMS {sim.rms_error / sim.scale * 100:.1f} cm")
    for n in names:
        back = sim.invert_point(scan[n])
        print(f"  {n:7s} court {COURT[n]}  ->  fitted {np.round(back, 2).tolist()}  (off by {np.linalg.norm(back - COURT[n]) * 100:.0f} cm)")
    tri = {}
    for name, c in CAL.items():
        p = sim.invert_point(np.array(c["center"]))
        tri[name] = p
        print(f"  {name}: court position {np.round(p, 2).tolist()}  height {p[2]:.2f} m ({p[2] / 0.3048:.1f} ft)")
    json.dump({"scale": sim.scale, "R": sim.R.tolist(), "t": sim.t.tolist(), "rms_m": sim.rms_error / sim.scale,
               "court_points": COURT, "scan_points": {n: scan[n].tolist() for n in names}, "clicks": CLICKS,
               "tripods_court_m": {k: v.tolist() for k, v in tri.items()}},
              open("/home/claude/work/court_alignment.json", "w"), indent=1)
