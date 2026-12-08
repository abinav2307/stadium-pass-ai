#!/bin/bash
# Play 1 end to end: undistort -> court -> player -> renders -> results_play1.tar
set -e
source /workspace/env.sh
cd /workspace/stadium_play1
python -c "import cv2, imageio_ffmpeg" 2>/dev/null || pip install -q opencv-python-headless "imageio[ffmpeg]"
nvidia-smi --query-gpu=name,memory.total --format=csv
echo "== undistort =="; python prep_play.py
echo "== court ==";     python train_court.py
echo "== player ==";    python train_player.py
echo "== renders =="
for s in cam04 cam07 courtside baseline corner_mid sideline_upper halfcourt_upper; do python render.py --seat $s; done
python render.py --seat courtside --bullet 140
cd /workspace/stadium_play1 && tar cf /workspace/results_play1.tar out/court_check out/player_check out/renders run.log
echo "== done: /workspace/results_play1.tar =="
