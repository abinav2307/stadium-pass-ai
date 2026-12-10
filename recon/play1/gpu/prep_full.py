"""Full-resolution v4c: undistort the native-size Play 1 frames, the empty-court plates and the (upscaled) masks.

Input (uploaded from the PC):  play1_full_raw/frames/camXX/000000.jpg  (2704x2028 HERO12, 3840x2160 HERO10)
                               play1_full_raw/plates/camXX.png
                               play1_raw/masks720/camXX/000000.png      (already on the pod from Play 1)
Output:                        play1_full/frames, play1_full/masks, play1_full/plates (+ *_valid.png)
"""
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
CAMS = json.load(open(ROOT / "cameras_full.json"))["cameras"]


def maps(c):
    p = np.array(c["src_params"], float); w, h = c["width"], c["height"]
    K = np.array([[p[0], 0, p[2] - .5], [0, p[1], p[3] - .5], [0, 0, 1]]); D = p[4:8]
    Kn = np.array(c["K"], float); Kn[0, 2] -= .5; Kn[1, 2] -= .5
    if c["src_model"] == "OPENCV_FISHEYE":
        return cv2.fisheye.initUndistortRectifyMap(K, D, np.eye(3), Kn, (w, h), cv2.CV_32FC1)
    return cv2.initUndistortRectifyMap(K, D, None, Kn, (w, h), cv2.CV_32FC1)


def do_cam(name):
    c = CAMS[name]; m1, m2 = maps(c); w, h = c["width"], c["height"]
    src = ROOT / "play1_full_raw"; dst = ROOT / "play1_full"
    for sub in ("frames", "masks", "plates"):
        (dst / sub / name if sub != "plates" else dst / sub).mkdir(parents=True, exist_ok=True)
    pl = cv2.imread(str(src / "plates" / f"{name}.png"))
    assert pl.shape[1] == w and pl.shape[0] == h, (name, pl.shape)
    cv2.imwrite(str(dst / "plates" / f"{name}.png"), cv2.remap(pl, m1, m2, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT))
    valid = cv2.remap(np.full((h, w), 255, np.uint8), m1, m2, cv2.INTER_NEAREST, borderValue=0)
    cv2.imwrite(str(dst / "plates" / f"{name}_valid.png"), cv2.erode(valid, np.ones((9, 9), np.uint8)))
    n = 0
    for fp in sorted((src / "frames" / name).glob("*.jpg")):
        im = cv2.imread(str(fp))
        assert im.shape[1] == w and im.shape[0] == h, (name, im.shape)
        cv2.imwrite(str(dst / "frames" / name / fp.name), cv2.remap(im, m1, m2, cv2.INTER_LINEAR), [cv2.IMWRITE_JPEG_QUALITY, 95])
        mk = cv2.imread(str(ROOT / "play1_raw" / "masks720" / name / (fp.stem + ".png")), cv2.IMREAD_GRAYSCALE)
        mk = cv2.resize(mk, (w, h), interpolation=cv2.INTER_LINEAR)              # smoother edges than nearest
        cv2.imwrite(str(dst / "masks" / name / (fp.stem + ".png")), cv2.remap(mk, m1, m2, cv2.INTER_LINEAR))
        n += 1
    return name, n


if __name__ == "__main__":
    with ProcessPoolExecutor(8) as ex:
        for name, n in ex.map(do_cam, sorted(CAMS)):
            print(name, n, "frames undistorted at", CAMS[name]["width"], "x", CAMS[name]["height"], flush=True)
