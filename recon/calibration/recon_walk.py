"""Test reconstruction of the court from the phone walk-around stills alone (CPU).

Uses every 3rd sharp still, matches each to its near neighbours in time plus
every 4th still against every other 4th still (to tie the loops together),
then runs COLMAP's incremental mapper.
"""
import shutil, sys, time
from pathlib import Path

import pycolmap

WORK = Path("/home/claude/work/recon")
SRC = Path("/home/claude/work/calib/walk")
STEP, WINDOW, LOOP_STEP = 3, 12, 4


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


if WORK.exists():
    shutil.rmtree(WORK)
images = WORK / "images"
images.mkdir(parents=True)
stills = sorted(SRC.glob("*.jpg"))[::STEP]
for p in stills:
    shutil.copy(p, images / p.name)
names = [p.name for p in stills]
log(f"{len(names)} images")

db = WORK / "database.db"
ext = pycolmap.FeatureExtractionOptions()
ext.max_image_size = 1600
ext.num_threads = 2
ext.sift.max_num_features = 4096
reader = pycolmap.ImageReaderOptions()
reader.camera_model = "OPENCV"
pycolmap.extract_features(db, images, camera_mode=pycolmap.CameraMode.SINGLE,
                          reader_options=reader, extraction_options=ext, device=pycolmap.Device.cpu)
log("features extracted")

pairs = set()
for i in range(len(names)):
    for j in range(i + 1, min(len(names), i + 1 + WINDOW)):
        pairs.add((names[i], names[j]))
loop = names[::LOOP_STEP]
for i in range(len(loop)):
    for j in range(i + 1, len(loop)):
        pairs.add((loop[i], loop[j]))
pair_file = WORK / "pairs.txt"
pair_file.write_text("\n".join(f"{a} {b}" for a, b in sorted(pairs)) + "\n")
log(f"{len(pairs)} pairs to match")

mopt = pycolmap.FeatureMatchingOptions()
mopt.num_threads = 2
popt = pycolmap.ImportedPairingOptions()
popt.match_list_path = str(pair_file)
pycolmap.match_image_pairs(db, matching_options=mopt, pairing_options=popt, device=pycolmap.Device.cpu)
log("matched")

opts = pycolmap.IncrementalPipelineOptions()
opts.num_threads = 2
recs = pycolmap.incremental_mapping(db, images, WORK / "sparse", options=opts)
log(f"models: {len(recs)}")
for k, r in recs.items():
    log(f"model {k}: {r.num_reg_images()} / {len(names)} images registered, {r.num_points3D()} points, "
        f"mean reprojection error {r.compute_mean_reprojection_error():.3f} px")
    out = WORK / "sparse" / str(k)
    out.mkdir(parents=True, exist_ok=True)
    r.write_text(str(out))
    r.export_PLY(str(out / "points.ply"))
log("done")
