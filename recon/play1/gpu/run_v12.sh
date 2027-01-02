#!/bin/bash
# v12: track the ball on every frame, put it in the masks, retrain the player with the ball anchored to the track.
# Start it with:  nohup bash run_v12.sh > run_v12.log 2>&1 &
# /workspace/results_balltrack.tar is written after the first step (~10-20 min), so the track can be checked
# while the player trains.
set -e
source /workspace/env.sh
cd /workspace/stadium_play1
[ -d out/player_v11 ] || { echo "player_v11 missing: run run_v11.sh first"; exit 1; }

echo "== 1. ball track on every frame =="
python ball_track_full.py --player player_v11
tar cf /workspace/results_balltrack.tar out/balltrack_check out/balltrack_stats.json play1/ball_track_full.npy
echo "== ball track check written: /workspace/results_balltrack.tar =="

echo "== 2. masks v12: v10 masks + the tracked ball =="
python add_ball_masks.py --track play1/ball_track_full.npy --dst masks_sam2v12

echo "== 3. train the player (v10 poses, v12 masks, ball anchored to the track) =="
SP_MASKS=masks_sam2v12 SP_POSES=poses_v10.npz SP_TOFF=out/body/time_offsets_v10.json \
SP_BALL_TRACK=play1/ball_track_full.npy \
  python train_body_full.py --tag player_v12 --init-ball player_v4full

echo "== 4. renders =="
export SP_MASKS=masks_sam2v12 SP_ERODE=3
for s in courtside corner_mid cam06_seat; do
  python render_v9.py --seat $s --mode real --player player_v12 --net sim --tag v12 \
    --toff out/body/time_offsets_v10.json
done

tar cf /workspace/results_play1_v12.tar out/balltrack_check out/balltrack_stats.json play1/ball_track_full.npy \
  out/ball_masks_check out/player_v12_check out/renders/*_player_v12_*_v12_simnet.mp4 $(ls run_v12.log 2>/dev/null)
echo "== done: /workspace/results_play1_v12.tar =="
