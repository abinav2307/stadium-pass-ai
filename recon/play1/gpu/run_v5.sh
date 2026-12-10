#!/bin/bash
# v5 renders: anti-aliased player, and anti-aliased + colours from the real cameras (no retraining)
set -e
source /workspace/env.sh
cd /workspace/stadium_play1
for m in aa real; do
  for s in courtside corner_mid baseline; do python render_v5.py --seat $s --mode $m; done
  python render_v5.py --seat courtside --bullet 140 --mode $m
done
tar cf /workspace/results_play1_v5.tar out/renders/*_player_v4full_aa.mp4 out/renders/*_player_v4full_real.mp4 run_v5.log
echo "== done: /workspace/results_play1_v5.tar =="
