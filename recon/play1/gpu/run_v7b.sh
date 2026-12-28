#!/bin/bash
# v7b: SAM 2 masks judged by core coverage instead of area ratio -> retrain the player -> renders with the simulated net
set -e
source /workspace/env.sh
cd /workspace/stadium_play1
python -c "import sam2" 2>/dev/null || { pip install -q hydra-core iopath huggingface_hub; SAM2_BUILD_CUDA=0 pip install -q --no-deps "git+https://github.com/facebookresearch/sam2.git"; }
echo "== SAM 2 masks (v7b) =="
SP_SAM_OUT=masks_sam2b python sam2_masks.py --tag sam2b
echo "== train the player =="
SP_MASKS=masks_sam2b python train_body_full.py --tag player_v7b --init-ball player_v4full
echo "== renders =="
[ -f out/net/net_frames.npz ] || python net_sim.py --ball play1/ball_track.npy --string-width 0.006 --opacity 0.95
export SP_MASKS=masks_sam2b SP_ERODE=3
for s in courtside corner_mid baseline_side; do python render_v6.py --seat $s --mode real --player player_v7b --net sim; done
python render_v6.py --seat courtside --bullet 140 --mode real --player player_v7b --net sim
tar cf /workspace/results_play1_v7b.tar out/sam2b_check out/sam2b_stats.json out/player_v7b_check out/renders/*player_v7b* run_v7b.log
echo "== done: /workspace/results_play1_v7b.tar =="
