#!/bin/bash
# v10: redo the pose refinement and retrain the player with the new SAM 2 masks (masks_sam2v10),
# then render the same seats as v9. Keeps every v8 file: v10 outputs get their own names.
set -e
source /workspace/env.sh
cd /workspace/stadium_play1
[ -d play1_full/masks_sam2v10 ] || { echo "masks_sam2v10 missing: run run_masks10.sh first"; exit 1; }

echo "== keep the v8 pose files safe =="
cp -n out/body/poses_v8.npz out/body/poses_v8_keep.npz 2>/dev/null || true
cp -n out/body/time_offsets.json out/body/time_offsets_v8_keep.json 2>/dev/null || true
[ -d out/body_v8_check ] && [ ! -d out/body_v8_check_keep ] && mv out/body_v8_check out/body_v8_check_keep

echo "== refine pose with the new masks =="
python refine_pose.py --masks masks_sam2v10
mv out/body/poses_v8.npz out/body/poses_v10.npz
mv out/body/time_offsets.json out/body/time_offsets_v10.json
rm -rf out/body_v10_check; mv out/body_v8_check out/body_v10_check

echo "== put the v8 files back =="
cp out/body/poses_v8_keep.npz out/body/poses_v8.npz 2>/dev/null || true
cp out/body/time_offsets_v8_keep.json out/body/time_offsets.json 2>/dev/null || true
[ -d out/body_v8_check_keep ] && mv out/body_v8_check_keep out/body_v8_check

echo "== train the player on the new masks and poses =="
SP_MASKS=masks_sam2v10 SP_POSES=poses_v10.npz SP_TOFF=out/body/time_offsets_v10.json \
  python train_body_full.py --tag player_v10 --init-ball player_v4full

echo "== renders (same seats as v9) =="
export SP_MASKS=masks_sam2v10 SP_ERODE=3
for s in courtside corner_mid cam06_seat; do
  python render_v9.py --seat $s --mode real --player player_v10 --net sim --tag v10 \
    --toff out/body/time_offsets_v10.json
done

tar cf /workspace/results_play1_v10.tar out/body_v10_check out/body/time_offsets_v10.json out/player_v10_check \
  out/renders/*_player_v10_*_v10_simnet.mp4 $(ls run_v10.log 2>/dev/null)
echo "== done: /workspace/results_play1_v10.tar =="
