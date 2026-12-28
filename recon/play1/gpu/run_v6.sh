#!/bin/bash
# v6: moving net from the 8 cameras, cross-camera colour check + grazing cut-off, lower seats, empty-court orbit
set -e
source /workspace/env.sh
cd /workspace/stadium_play1
echo "== net =="; python train_net.py
echo "== renders =="
for s in courtside corner_mid baseline; do python render_v6.py --seat $s --mode real; done
python render_v6.py --seat courtside --bullet 140 --mode real
python render_court_orbit.py
tar cf /workspace/results_play1_v6.tar out/net_dyn_check out/renders/*_v6.mp4 out/renders/court_orbit.mp4 run_v6.log
echo "== done: /workspace/results_play1_v6.tar =="
