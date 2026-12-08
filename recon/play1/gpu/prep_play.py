"""Undistort the Play 1 frames and masks to the pinhole cameras in cameras.json.

Input (uploaded from the PC):   play1_raw/frames/camXX/000000.jpg   (1440 wide, distorted)
                                play1_raw/masks720/camXX/000000.png (720 wide, distorted)
Output:                         play1/frames/camXX/*.jpg, play1/masks/camXX/*.png (full size, undistorted)
"""
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
CAMS = json.load(open(ROOT / "cameras.json"))["cameras"]


def maps(c):
    p = np.array(c["src_params"], float); w, h = c["width"], c["height"]
    K = np.array([[p[0], 0, p[2] - .5], [0, p[1], p[3] - .5], [0, 0, 1]]); D = p[4:8]
    Kn = np.array(c["K"], float); Kn[0, 2] -= .5; Kn[1, 2] -= .5
    if c["src_model"] == "OPENCV_FISHEYE":
        return cv2.fisheye.initUndistortRectifyMap(K, D, np.eye(3), Kn, (w, h), cv2.CV_32FC1)
    return cv2.initUndistortRectifyMap(K, D, None, Kn, (w, h), cv2.CV_32FC1)


def do_cam(name):
    c = CAMS[name]; m1, m2 = maps(c)
    src_f = ROOT / "play1_raw" / "frames" / name; src_m = ROOT / "play1_raw" / "masks720" / name
    out_f = ROOT / "play1" / "frames" / name; out_m = ROOT / "play1" / "masks" / name
    out_f.mkdir(parents=True, exist_ok=True); out_m.mkdir(parents=True, exist_ok=True)
    n = 0
    for fp in sorted(src_f.glob("*.jpg")):
        im = cv2.imread(str(fp))
        assert im.shape[1] == c["width"] and im.shape[0] == c["height"], (name, im.shape)
        cv2.imwrite(str(out_f / fp.name), cv2.remap(im, m1, m2, cv2.INTER_LINEAR), [cv2.IMWRITE_JPEG_QUALITY, 95])
        mk = cv2.imread(str(src_m / (fp.stem + ".png")), cv2.IMREAD_GRAYSCALE)
        mk = cv2.resize(mk, (c["width"], c["height"]), interpolation=cv2.INTER_NEAREST)
        cv2.imwrite(str(out_m / (fp.stem + ".png")), cv2.remap(mk, m1, m2, cv2.INTER_NEAREST))
        n += 1
    return name, n


if __name__ == "__main__":
    names = [k for k, v in CAMS.items() if v["kind"] == "tripod"]
    with ProcessPoolExecutor(8) as ex:
        for name, n in ex.map(do_cam, names):
            print(name, n, "frames undistorted")
