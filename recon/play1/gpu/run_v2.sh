#!/bin/bash
# Player v2 (fewer, tidier gaussians) on the existing court -> results_play1_v2.tar
set -e
source /workspace/env.sh
cd /workspace/stadium_play1
echo "== player v2 =="; python train_player.py --tag player_v2
echo "== renders =="
for s in cam07 courtside corner_mid baseline; do python render.py --seat $s --player player_v2; done
python render.py --seat courtside --bullet 140 --player player_v2
tar cf /workspace/results_play1_v2.tar out/player_v2_check out/renders/*player_v2* run_v2.log
echo "== done: /workspace/results_play1_v2.tar =="
