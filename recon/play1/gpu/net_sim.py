"""Simulated basketball net for Play 1, written out as per-frame 3D Gaussians.

The court splat has the real net frozen in place, so on a make the ball passes through a still net.
This script replaces it with a simulated net:
  1. builds a diamond-mesh net hanging from the rim (12 loops, tapered),
  2. runs a string simulation (position-based dynamics) driven by the tracked ball,
  3. turns every string segment into a few thin, needle-shaped Gaussians, frame by frame.

render.py picks up the result (out/net/net_frames.npz), removes the frozen net from the court splat,
and draws the simulated net together with the court, the player and the ball.

Everything is in court meters (origin centre court, +x toward the hoop, +y left facing it, z up).
Rim and net measurements were fitted from sparse_points.npz and checked against all 8 tripod plates.

  python net_sim.py                       # defaults: ball_track.npy next to this script
  python net_sim.py --preview cam05       # also writes out/net/preview_cam05.mp4 (strings drawn on the plate)
CPU only, a few seconds.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
C0 = 0.28209479177387814

ap = argparse.ArgumentParser()
ap.add_argument("--ball", default=str(ROOT / "ball_track.npy"), help="[frames,3] ball centre per frame, NaN = not seen")
ap.add_argument("--frames", type=int, default=285)
ap.add_argument("--fps", type=float, default=30000 / 1001)
# hoop, measured from the point cloud
ap.add_argument("--rim-center", type=float, nargs=3, default=[8.9655, 0.0352, 3.039])
ap.add_argument("--rim-radius", type=float, default=0.2254)
ap.add_argument("--backboard-x", type=float, default=9.356, help="the net can't pass the backboard face")
ap.add_argument("--net-length", type=float, default=0.44)
ap.add_argument("--top-radius", type=float, default=0.212)
ap.add_argument("--bottom-radius", type=float, default=0.10)
ap.add_argument("--loops", type=int, default=12)
ap.add_argument("--rows", type=int, default=7)
# physics
ap.add_argument("--ball-radius", type=float, default=0.12)
ap.add_argument("--substeps", type=int, default=16)
ap.add_argument("--iters", type=int, default=12, help="constraint passes per substep")
ap.add_argument("--damping", type=float, default=0.012, help="velocity lost per substep")
ap.add_argument("--memory", type=float, default=0.006, help="pull back toward the resting shape per substep")
ap.add_argument("--friction", type=float, default=0.35, help="how much the ball drags strings it touches")
ap.add_argument("--settle", type=float, default=2.0, help="seconds of settling before frame 0")
ap.add_argument("--max-gap", type=int, default=4, help="fill ball-track gaps up to this many frames")
ap.add_argument("--max-offset", type=float, default=0.06,
                help="max sideways distance of the ball from the rim axis while it is in the hoop (0 = use the raw track)")
# look
ap.add_argument("--color", type=float, nargs=3, default=[154, 153, 145], help="RGB 0-255, from the real net")
ap.add_argument("--string-width", type=float, default=0.004, help="Gaussian std across the string, meters")
ap.add_argument("--per-seg", type=int, default=3, help="Gaussians per string segment")
ap.add_argument("--opacity", type=float, default=0.9)
ap.add_argument("--out", default=str(ROOT / "out" / "net"))
ap.add_argument("--preview", default=None, help="tripod name: draw the strings on its plate into an mp4")
args = ap.parse_args()

RC = np.array(args.rim_center, float)
L, R = args.loops, args.rows


# ---------------- net topology: knots on rows, each knot tied to the two below it ----------------
def knot_index(r, k):
    return r * L + (k % L)


rest = np.zeros(((R + 1) * L, 3))
for r in range(R + 1):
    s = r / R
    rad = args.top_radius - (args.top_radius - args.bottom_radius) * s ** 0.85     # slight belly near the top
    z = RC[2] - 0.015 - args.net_length * s
    for k in range(L):
        a = 2 * math.pi * (k + 0.5 * (r % 2)) / L
        rest[knot_index(r, k)] = RC + [rad * math.cos(a), rad * math.sin(a), 0.0]
        rest[knot_index(r, k), 2] = z
rest[:L, :2] = RC[:2] + (rest[:L, :2] - RC[:2]) * (args.rim_radius - 0.008) / args.top_radius  # tied just inside the rim

edges = []
for r in range(R):
    for k in range(L):
        below = (k - 1, k) if r % 2 == 0 else (k, k + 1)
        for kb in below:
            edges.append((knot_index(r, k), knot_index(r + 1, kb)))
edges = np.array(edges)
rest_len = np.linalg.norm(rest[edges[:, 0]] - rest[edges[:, 1]], axis=1)
pinned = np.zeros(len(rest), bool); pinned[:L] = True


# ---------------- ball track: fill short gaps, light smoothing ----------------
def clean_ball(path, n):
    b = np.full((n, 3), np.nan)
    if Path(path).exists():
        t = np.load(path)[:, :3].astype(float)
        b[:min(n, len(t))] = t[:n]
    else:
        print("no ball track at", path, "- the net will just hang")
    ok = ~np.isnan(b[:, 0])
    idx = np.flatnonzero(ok)
    for a, c in zip(idx[:-1], idx[1:]):                     # linear fill across short gaps
        if 1 < c - a <= args.max_gap + 1:
            for f in range(a + 1, c):
                w = (f - a) / (c - a); b[f] = (1 - w) * b[a] + w * b[c]
    ok = ~np.isnan(b[:, 0])
    sm = b.copy()                                           # 3-tap smoothing inside each seen run
    for f in range(1, n - 1):
        if ok[f - 1] and ok[f] and ok[f + 1]:
            sm[f] = 0.25 * b[f - 1] + 0.5 * b[f] + 0.25 * b[f + 1]
    return sm, ok


def centre_through_hoop(b, ok):
    """The track wobbles by several cm, enough to put the ball through the rim itself. A make has to pass
    inside the rim, so near the hoop the ball's sideways offset from the rim axis is limited."""
    top = RC[2] + args.ball_radius * 1.2
    bot = RC[2] - args.net_length - args.ball_radius
    ramp = 0.10
    for f in np.flatnonzero(ok):
        z = b[f, 2]
        w = np.clip(min(top - z, z - bot) / ramp, 0.0, 1.0)            # 1 inside the hoop band, fading out
        if w <= 0:
            continue
        h = b[f, :2] - RC[:2]; n = np.linalg.norm(h)
        if args.max_offset < n < args.rim_radius + args.ball_radius:   # only a ball that is actually at the hoop
            b[f, :2] = RC[:2] + h * (1 - w + w * args.max_offset / n)
    return b


ball, seen = clean_ball(args.ball, args.frames)
if args.max_offset > 0:
    ball = centre_through_hoop(ball, seen)
FAR = np.array([0.0, 0.0, -50.0])


def ball_at(t):
    """Ball centre at continuous frame time t (None when it isn't tracked)."""
    f = int(math.floor(t)); w = t - f
    if f < 0 or f >= args.frames - 1:
        return None
    if seen[f] and seen[f + 1]:
        return (1 - w) * ball[f] + w * ball[f + 1]
    return None


# ---------------- simulation (position-based dynamics) ----------------
dt = 1.0 / (args.fps * args.substeps)
g = np.array([0.0, 0.0, -9.81])
x = rest.copy(); prev = rest.copy()
anchor = rest[:L].copy()
hit_r = args.ball_radius + args.string_width * 2
contacts_per_frame = np.zeros(args.frames, int)


def substep(bc, bc_prev):
    global x, prev
    v = (x - prev) * (1 - args.damping)
    prev = x.copy()
    x = x + v + g * dt * dt
    x += args.memory * (rest - x)                          # gentle return to the hanging shape
    for _ in range(args.iters):
        a, b = edges[:, 0], edges[:, 1]
        d = x[b] - x[a]; dist = np.linalg.norm(d, axis=1) + 1e-9
        stretch = np.maximum(dist - rest_len, 0.0)         # strings resist stretching, not slack
        corr = (d / dist[:, None]) * (stretch / 2)[:, None]
        delta = np.zeros_like(x)
        np.add.at(delta, a, corr); np.add.at(delta, b, -corr)
        cnt = np.zeros(len(x)); np.add.at(cnt, a, 1); np.add.at(cnt, b, 1)
        x += delta / np.maximum(cnt, 1)[:, None] * 1.6     # over-relaxed Jacobi
        x[pinned] = anchor
        x[:, 0] = np.minimum(x[:, 0], args.backboard_x - 0.01)
    if bc is None:
        return 0
    d = x - bc; dist = np.linalg.norm(d, axis=1)
    inside = (dist < hit_r) & ~pinned
    if inside.any():
        n = d[inside] / np.maximum(dist[inside], 1e-6)[:, None]
        x[inside] = bc + n * hit_r
        vb = bc - (bc_prev if bc_prev is not None else bc)    # ball motion this substep
        vk = x[inside] - prev[inside]
        prev[inside] = x[inside] - (vk + args.friction * (vb - vk))
    return int(inside.sum())


for _ in range(int(args.settle * args.fps * args.substeps)):   # let it hang before frame 0
    substep(None, None)

knots = np.zeros((args.frames, len(x), 3), np.float32)
for f in range(args.frames):
    knots[f] = x
    bprev = ball_at(f)
    for s in range(1, args.substeps + 1):
        bc = ball_at(f + s / args.substeps)
        contacts_per_frame[f] += substep(bc, bprev)
        bprev = bc
touch = np.flatnonzero(contacts_per_frame)
print("ball touches the net on frames", f"{touch.min()}-{touch.max()}" if len(touch) else "none")
disp = np.linalg.norm(knots - knots[0], axis=2).max(1)
print("largest knot movement: %.3f m (frame %d)" % (disp.max(), disp.argmax()))


# ---------------- strings -> Gaussians ----------------
def quat_from_x(d):
    """wxyz quaternions rotating +x onto each unit vector in d."""
    ex = np.array([1.0, 0.0, 0.0])
    w = 1.0 + d @ ex
    xyz = np.cross(np.broadcast_to(ex, d.shape), d)
    q = np.concatenate([w[:, None], xyz], 1)
    flip = w < 1e-6                                          # pointing along -x
    q[flip] = [0.0, 0.0, 0.0, 1.0]
    return q / np.linalg.norm(q, axis=1, keepdims=True)


m = args.per_seg
E = len(edges); N = E * m
means = np.zeros((args.frames, N, 3), np.float32)
quats = np.zeros((args.frames, N, 4), np.float32)
scales = np.zeros((args.frames, N, 3), np.float32)
tpos = (np.arange(m) + 0.5) / m
for f in range(args.frames):
    p0, p1 = knots[f][edges[:, 0]], knots[f][edges[:, 1]]
    seg = p1 - p0; ln = np.linalg.norm(seg, axis=1) + 1e-9; dirn = seg / ln[:, None]
    means[f] = (p0[:, None, :] + tpos[None, :, None] * seg[:, None, :]).reshape(N, 3)
    quats[f] = np.repeat(quat_from_x(dirn), m, 0)
    sc = np.stack([ln / m * 0.55, np.full(E, args.string_width), np.full(E, args.string_width)], 1)
    scales[f] = np.log(np.repeat(sc, m, 0))
rgb = np.clip(np.array(args.color) / 255.0, 0.02, 0.98)
sh0 = np.tile(((rgb - 0.5) / C0)[None, None, :], (N, 1, 1)).astype(np.float32)
op = np.full(N, math.log(args.opacity / (1 - args.opacity)), np.float32)

out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
meta = dict(rim_center=RC.tolist(), rim_radius=args.rim_radius, net_length=args.net_length,
            top_radius=args.top_radius, frames=args.frames)
np.savez_compressed(out / "net_frames.npz", means=means, quats=quats, scales=scales, opacities=op, sh0=sh0,
                    knots=knots, edges=edges, meta=json.dumps(meta))
print("wrote", out / "net_frames.npz", f"({N} Gaussians per frame, {args.frames} frames)")


# ---------------- optional preview: strings drawn over a tripod plate ----------------
if args.preview:
    import cv2
    import imageio.v2 as imageio
    cam = json.load(open(ROOT / "cameras.json"))["cameras"][args.preview]
    K = np.array(cam["K"]); M = np.array(cam["cam_from_court"])
    plate = cv2.imread(str(ROOT / cam["image"]))[:, :, ::-1]

    def proj(X):
        Xc = X @ M[:, :3].T + M[:, 3]; uv = Xc @ K.T
        return uv[:, :2] / uv[:, 2:3]

    c = proj(RC[None])[0]; half = 140
    x0, y0 = int(max(c[0] - half, 0)), int(max(c[1] - half * 0.8, 0))
    wr = imageio.get_writer(out / f"preview_{args.preview}.mp4", fps=args.fps, codec="libx264", quality=8,
                            macro_block_size=2)
    for f in range(max(0, touch.min() - 20) if len(touch) else 0, min(args.frames, (touch.max() + 60) if len(touch) else 60)):
        im = plate.copy()
        uv = proj(knots[f]) * 4
        for a, b in edges:
            cv2.line(im, tuple(uv[a].astype(int)), tuple(uv[b].astype(int)), (255, 80, 80), 1, cv2.LINE_AA, shift=2)
        if seen[f]:
            bc = proj(ball[f][None])[0]; rr = args.ball_radius * K[0, 0] / ((M[:, :3] @ ball[f] + M[:, 3])[2])
            cv2.circle(im, tuple((bc * 4).astype(int)), int(rr * 4), (255, 160, 0), 1, cv2.LINE_AA, shift=2)
        crop = im[y0:y0 + 2 * half, x0:x0 + 2 * half]
        crop = cv2.resize(crop, (crop.shape[1] * 3, crop.shape[0] * 3), interpolation=cv2.INTER_CUBIC)
        cv2.putText(crop, f"frame {f}", (10, 28), 0, 0.8, (255, 255, 255), 2)
        wr.append_data(crop)
    wr.close()
    print("wrote", out / f"preview_{args.preview}.mp4")
