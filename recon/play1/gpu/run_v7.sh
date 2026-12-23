#!/bin/bash
# v7: SAM 2 masks -> retrain the full-resolution player on them -> v6 renders with the tighter masks
set -e
source /workspace/env.sh
cd /workspace/stadium_play1
echo "== install SAM 2 =="
python -c "import sam2" 2>/dev/null || { pip install -q hydra-core iopath huggingface_hub; SAM2_BUILD_CUDA=0 pip install -q --no-deps "git+https://github.com/facebookresearch/sam2.git"; }
echo "== SAM 2 masks =="; python sam2_masks.py
echo "== train the player on the new masks =="
SP_MASKS=masks_sam2 python train_body_full.py --tag player_v7 --init-ball player_v4full
echo "== renders =="
for s in courtside corner_mid baseline; do SP_MASKS=masks_sam2 SP_ERODE=3 python render_v6.py --seat $s --mode real --player player_v7; done
SP_MASKS=masks_sam2 SP_ERODE=3 python render_v6.py --seat courtside --bullet 140 --mode real --player player_v7
tar cf /workspace/results_play1_v7.tar out/sam2_check out/sam2_stats.json out/player_v7_check out/renders/*player_v7* run_v7.log
echo "== done: /workspace/results_play1_v7.tar =="
