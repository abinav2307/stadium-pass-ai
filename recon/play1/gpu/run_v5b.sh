#!/bin/bash
# v5b: real-camera colours only where a camera looked from a similar angle (fixes ghosting in the orbit)
set -e
source /workspace/env.sh
cd /workspace/stadium_play1
for s in courtside corner_mid baseline; do python render_v5.py --seat $s --mode real; done
python render_v5.py --seat courtside --bullet 140 --mode real
tar cf /workspace/results_play1_v5b.tar out/renders/*_player_v4full_real.mp4 run_v5b.log
echo "== done: /workspace/results_play1_v5b.tar =="
