#!/bin/bash
# v4c: same body fit as v4, ball flight from the 8-camera mask carving -> retrain the body-bound player and re-render
set -e
source /workspace/env.sh
cd /workspace/stadium_play1
echo "== train the body-bound player (v4c) =="; python train_body.py --tag player_v4c
echo "== renders =="
for s in cam07 courtside corner_mid baseline; do python render.py --seat $s --player player_v4c; done
python render.py --seat courtside --bullet 140 --player player_v4c
tar cf /workspace/results_play1_v4c.tar out/player_v4c_check out/renders/*player_v4c* run_v4c.log
echo "== done: /workspace/results_play1_v4c.tar =="
