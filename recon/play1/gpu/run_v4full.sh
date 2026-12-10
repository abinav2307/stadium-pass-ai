#!/bin/bash
# Full-resolution v4c: undistort native frames -> body-bound player on 2.7K/4K crops -> renders
set -e
source /workspace/env.sh
cd /workspace/stadium_play1
echo "== undistort native-resolution frames, plates, masks =="; python prep_full.py
echo "== train the body-bound player at full resolution =="; python train_body_full.py --tag player_v4full
echo "== renders =="
for s in cam07 courtside corner_mid baseline; do python render.py --seat $s --player player_v4full; done
python render.py --seat courtside --bullet 140 --player player_v4full
tar cf /workspace/results_play1_v4full.tar out/player_v4full_check out/renders/*player_v4full* run_v4full.log
echo "== done: /workspace/results_play1_v4full.tar =="
