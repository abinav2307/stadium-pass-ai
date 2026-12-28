#!/bin/bash
# v9: one real camera at a time for the player (no cross-camera blending), seats at real camera positions.
# Render-only: reuses the v8 player (refined poses), SAM 2 masks, time offsets and simulated net.
set -e
source /workspace/env.sh
cd /workspace/stadium_play1
export SP_MASKS=masks_sam2b SP_ERODE=3
for s in cam06_seat near_cam06 cam02_seat courtside corner_mid; do
  python render_v9.py --seat $s --mode real --player player_v8 --net sim
done
python render_v9.py --seat courtside --bullet 140 --mode real --player player_v8 --net sim
tar cf /workspace/results_play1_v9.tar out/renders/*_v9_simnet.mp4 run_v9.log
echo "== done: /workspace/results_play1_v9.tar =="
