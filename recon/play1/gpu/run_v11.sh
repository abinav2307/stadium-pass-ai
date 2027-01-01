#!/bin/bash
# v11: v10 masks + the ball (held-ball fix), retrain the player on the v10 pose fit, render the same seats.
# Start it with:  nohup bash run_v11.sh > run_v11.log 2>&1 &     (survives a dropped terminal)
set -e
source /workspace/env.sh
cd /workspace/stadium_play1
[ -f out/body/poses_v10.npz ] || { echo "poses_v10.npz missing"; exit 1; }

echo "== masks v11: v10 masks + ball =="
python add_ball_masks.py

echo "== train the player (v10 poses, v11 masks) =="
SP_MASKS=masks_sam2v11 SP_POSES=poses_v10.npz SP_TOFF=out/body/time_offsets_v10.json \
  python train_body_full.py --tag player_v11 --init-ball player_v4full

echo "== renders =="
export SP_MASKS=masks_sam2v11 SP_ERODE=3
for s in courtside corner_mid cam06_seat; do
  python render_v9.py --seat $s --mode real --player player_v11 --net sim --tag v11 \
    --toff out/body/time_offsets_v10.json
done

tar cf /workspace/results_play1_v11.tar out/ball_masks_check out/ball_masks_stats.json out/player_v11_check \
  out/renders/*_player_v11_*_v11_simnet.mp4 $(ls run_v11.log 2>/dev/null)
echo "== done: /workspace/results_play1_v11.tar =="
