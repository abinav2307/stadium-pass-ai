"""Full calibration: phone walk-around stills + the 8 tripod empty-court images.

Lens types (one COLMAP camera each, shared within the group):
  walk   - iPhone walk-around, OPENCV
  h12    - HERO12 Linear (cam01, cam03, cam04, cam05), OPENCV
  cam02  - HERO12 in Wide mode, OPENCV_FISHEYE
  h10    - HERO10 (cam06, cam07, cam08), OPENCV
"""
import shutil, time
from pathlib import Path

import pycolmap

WORK = Path("/home/claude/work/calib_full")
WALK = Path("/home/claude/work/calib/walk")
PLATES = Path("/mnt/user-data/uploads/Stadium Pass AI/work/plates")
GROUPS = {"h12": (["cam01", "cam03", "cam04", "cam05"], "OPENCV"),
          "cam02": (["cam02"], "OPENCV_FISHEYE"),
          "h10": (["cam06", "cam07", "cam08"], "OPENCV")}
STEP, WINDOW, LOOP_STEP = 3, 12, 4


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


if WORK.exists():
    shutil.rmtree(WORK)
img = WORK / "images"
(img / "walk").mkdir(parents=True)
walk = sorted(WALK.glob("*.jpg"))[::STEP]
for p in walk:
    shutil.copy(p, img / "walk" / p.name)
walk_names = [f"walk/{p.name}" for p in walk]
plate_names = []
for g, (cams, _) in GROUPS.items():
    (img / g).mkdir()
    for c in cams:
        shutil.copy(PLATES / f"{c}.png", img / g / f"{c}.png")
        plate_names.append(f"{g}/{c}.png")
log(f"{len(walk_names)} walk stills + {len(plate_names)} tripod images")

db = WORK / "database.db"
ext = pycolmap.FeatureExtractionOptions()
ext.max_image_size = 1920
ext.num_threads = 2
ext.sift.max_num_features = 8192
for names, model in [(walk_names, "OPENCV")] + [([f"{g}/{c}.png" for c in cams], m) for g, (cams, m) in GROUPS.items()]:
    reader = pycolmap.ImageReaderOptions()
    reader.camera_model = model
    pycolmap.extract_features(db, img, image_names=names, camera_mode=pycolmap.CameraMode.SINGLE,
                              reader_options=reader, extraction_options=ext, device=pycolmap.Device.cpu)
    log(f"features: {names[0].split('/')[0]} ({len(names)} images, {model})")

pairs = set()
for i in range(len(walk_names)):
    for j in range(i + 1, min(len(walk_names), i + 1 + WINDOW)):
        pairs.add((walk_names[i], walk_names[j]))
loop = walk_names[::LOOP_STEP]
for i in range(len(loop)):
    for j in range(i + 1, len(loop)):
        pairs.add((loop[i], loop[j]))
for p in plate_names:
    for w in walk_names:
        pairs.add((p, w))
    for q in plate_names:
        if p < q:
            pairs.add((p, q))
pair_file = WORK / "pairs.txt"
pair_file.write_text("\n".join(f"{a} {b}" for a, b in sorted(pairs)) + "\n")
log(f"{len(pairs)} pairs")

mopt = pycolmap.FeatureMatchingOptions()
mopt.num_threads = 2
popt = pycolmap.ImportedPairingOptions()
popt.match_list_path = str(pair_file)
pycolmap.match_image_pairs(db, matching_options=mopt, pairing_options=popt, device=pycolmap.Device.cpu)
log("matched")

opts = pycolmap.IncrementalPipelineOptions()
opts.num_threads = 2
recs = pycolmap.incremental_mapping(db, img, WORK / "sparse", options=opts)
for k, r in recs.items():
    names = {im.name for im in r.images.values()}
    got = [p for p in plate_names if p in names]
    log(f"model {k}: {r.num_reg_images()} images, {r.num_points3D()} points, "
        f"reproj {r.compute_mean_reprojection_error():.3f}px, tripods placed: {len(got)}/8 {sorted(got)}")
    out = WORK / "sparse" / str(k)
    out.mkdir(parents=True, exist_ok=True)
    r.write_text(str(out))
log("done")
