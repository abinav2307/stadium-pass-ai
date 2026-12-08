#!/bin/bash
# v4: SAM 3D Body per view -> one fused body per frame -> gaussians bound to the body -> renders
set -e
source /workspace/env.sh
cd /workspace/stadium_play1
echo "== SAM 3D Body, 285 frames x 8 cameras =="; python sam3d_views.py
echo "== fuse the 8 views into one body per frame =="; python fuse_body.py
echo "== train the body-bound player =="; python train_body.py --tag player_v4
echo "== renders =="
for s in cam07 courtside corner_mid baseline; do python render.py --seat $s --player player_v4; done
python render.py --seat courtside --bullet 140 --player player_v4
tar cf /workspace/results_play1_v4.tar out/body_check out/player_v4_check out/renders/*player_v4* run_v4.log
echo "== done: /workspace/results_play1_v4.tar =="
