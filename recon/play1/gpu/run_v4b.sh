#!/bin/bash
# v4b: same body fit as v4, better ball tracking -> retrain the body-bound player and re-render
set -e
source /workspace/env.sh
cd /workspace/stadium_play1
echo "== train the body-bound player (v4b) =="; python train_body.py --tag player_v4b
echo "== renders =="
for s in cam07 courtside corner_mid baseline; do python render.py --seat $s --player player_v4b; done
python render.py --seat courtside --bullet 140 --player player_v4b
tar cf /workspace/results_play1_v4b.tar out/player_v4b_check out/renders/*player_v4b* run_v4b.log
echo "== done: /workspace/results_play1_v4b.tar =="
