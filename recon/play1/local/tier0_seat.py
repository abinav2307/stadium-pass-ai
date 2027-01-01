"""Tier 0 seat view: re-frame one real camera feed around the action (no 3D, no AI).
Tracks the player (purple hoodie), keeps the hoop in frame, blurs other people who walk through."""
import sys, glob, json, cv2, numpy as np
cam = sys.argv[1]; out = sys.argv[2]
ROOT = sys.argv[3] if len(sys.argv) > 3 else "../play1_full/frames"
files = sorted(glob.glob(f"{ROOT}/{cam}/*.jpg"))
N = len(files); s = 4                                   # analysis at 1/4 scale
small = [cv2.resize(cv2.imread(f), None, fx=1/s, fy=1/s, interpolation=cv2.INTER_AREA) for f in files]
H, W = cv2.imread(files[0]).shape[:2]
import os
_plate = f"{ROOT}/../plates/{cam}.png"
if os.path.exists(_plate):   # clean plate (no passers-by); fall back to a temporal median
    med = cv2.resize(cv2.imread(_plate), (small[0].shape[1], small[0].shape[0]), interpolation=cv2.INTER_AREA)
    # match the plate's exposure to this clip
    medt = np.median(np.stack(small[::6]), axis=0).astype(np.float32)
    med = np.clip(med.astype(np.float32) * (medt.mean((0, 1)) / med.astype(np.float32).mean((0, 1))), 0, 255).astype(np.uint8)
else:
    med = np.median(np.stack(small[::3]), axis=0).astype(np.uint8)

def purple(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    return cv2.inRange(hsv, (122, 70, 35), (160, 255, 255))

px, py, ph, ok = np.zeros(N), np.zeros(N), np.zeros(N), np.zeros(N, bool)
for i, im in enumerate(small):
    m = cv2.morphologyEx(purple(im), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    n, lab, st, cen = cv2.connectedComponentsWithStats(m)
    if n > 1:
        k = 1 + np.argmax(st[1:, cv2.CC_STAT_AREA])
        if st[k, cv2.CC_STAT_AREA] >= 12:
            px[i], py[i] = cen[k]; ph[i] = st[k, cv2.CC_STAT_HEIGHT]; ok[i] = True
idx = np.arange(N)
for a in (px, py, ph):
    a[~ok] = np.interp(idx[~ok], idx[ok], a[ok])
def smooth(a, sig):
    k = np.exp(-0.5 * (np.arange(-3 * sig, 3 * sig + 1) / sig) ** 2); k /= k.sum()
    return np.convolve(np.pad(a, 3 * sig, mode="edge"), k, mode="valid")
# player box in full-res pixels (hoodie centroid -> whole body)
hood = smooth(ph, 3) * s
pcx, pcy = smooth(px, 3) * s, smooth(py, 3) * s
# virtual camera: follow the player, biased toward the hoop, slow like an operator
cfg = json.load(open(sys.argv[4])) if len(sys.argv) > 4 else {}
hx, hy = cfg.get("hoop", [W / 2, H / 3])
cw, ch = cfg.get("crop", [1920, 1080])
tx = smooth(0.62 * pcx + 0.38 * hx, 12); ty = smooth(0.5 * (pcy + 1.2 * hood) + 0.5 * hy, 12)
tx = np.clip(tx, cw / 2, W - cw / 2); ty = np.clip(ty, ch / 2, H - ch / 2)

import subprocess, os
NOBLUR = os.environ.get("NOBLUR") == "1"
blurred = 0
ROI = cfg.get("people_roi")          # where passers-by can appear (full-res x0,y0,x1,y1); None = nobody to blur
boxes = [[] for _ in range(N)]
if ROI is not None:
    rx0, ry0, rx1, ry1 = [v // s for v in ROI]
    for i in range(N):
        d = cv2.absdiff(small[i], med).max(axis=2)
        m = np.zeros_like(d, np.uint8); m[ry0:ry1, rx0:rx1] = (d[ry0:ry1, rx0:rx1] > 40)
        m = cv2.dilate(m, np.ones((5, 3), np.uint8))
        n, lab, st, cen = cv2.connectedComponentsWithStats(m)
        for k in range(1, n):
            x, y, w, h, a_ = st[k]
            if h < 9 or a_ < 30 or h < 0.9 * w: continue
            X, Y, Wb, Hb = x * s, y * s, w * s, h * s
            cx_ = X + Wb / 2
            if abs(cx_ - pcx[i]) < 0.8 * hood[i] and Y < pcy[i] + 3.4 * hood[i] and Y + Hb > pcy[i] - 1.2 * hood[i]: continue
            boxes[i].append((X - 16, Y - 24, X + Wb + 16, Y + Hb + 16))
    # hold each box a few frames either side so a missed detection never shows a face
    held = [list(b) for b in boxes]
    for i in range(N):
        for j in range(max(0, i - 4), min(N, i + 5)):
            held[j].extend(boxes[i])
    boxes = held
import subprocess
ff = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", "1920x1080", "-r", "30000/1001",
                       "-i", "-", "-c:v", "libx264", "-crf", "14", "-preset", "veryfast", "-pix_fmt", "yuv420p", out], stdin=subprocess.PIPE)
for i, f in enumerate(files):
    img = cv2.imread(f)
    for (x0b, y0b, x1b, y1b) in boxes[i]:
        x0b, y0b = int(max(0, x0b)), int(max(0, y0b)); x1b, y1b = int(min(W, x1b)), int(min(H, y1b))
        if x1b - x0b < 4 or y1b - y0b < 4: continue
        roi = img[y0b:y1b, x0b:x1b]; k_ = max(31, (max(roi.shape[:2]) // 3) | 1)
        img[y0b:y1b, x0b:x1b] = cv2.GaussianBlur(roi, (k_, k_), 0); blurred += 1
    x0 = int(round(tx[i] - cw / 2)); y0 = int(round(ty[i] - ch / 2))
    crop = img[y0:y0 + ch, x0:x0 + cw]
    if (cw, ch) != (1920, 1080):
        crop = cv2.resize(crop, (1920, 1080), interpolation=cv2.INTER_AREA if cw > 1920 else cv2.INTER_LANCZOS4)
    ff.stdin.write(np.ascontiguousarray(crop).tobytes())
ff.stdin.close(); ff.wait()
print(cam, "frames", N, "player found", int(ok.sum()), "blurred boxes", blurred, "crop", cw, ch)
