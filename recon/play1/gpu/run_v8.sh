#!/bin/bash
# v8: joint-level pose refinement + per-camera time offsets -> retrain the player -> renders with court shading
#     from the footage (shadows), calmer camera blending, soft edges, feet on the court, simulated net
set -e
source /workspace/env.sh
cd /workspace/stadium_play1
if [ ! -f out/sam2b_stats.json ]; then
  echo "== SAM 2 masks (v7b) =="
  python -c "import sam2" 2>/dev/null || { pip install -q hydra-core iopath huggingface_hub; SAM2_BUILD_CUDA=0 pip install -q --no-deps "git+https://github.com/facebookresearch/sam2.git"; }
  SP_SAM_OUT=masks_sam2b python sam2_masks.py --tag sam2b
fi
echo "== refine pose (joints, time offsets, feet) =="
python refine_pose.py --masks masks_sam2b
echo "== train the player on the refined poses =="
SP_MASKS=masks_sam2b SP_POSES=poses_v8.npz SP_TOFF=out/body/time_offsets.json \
  python train_body_full.py --tag player_v8 --init-ball player_v4full
echo "== renders =="
[ -f out/net/net_frames.npz ] || python net_sim.py --ball play1/ball_track.npy --string-width 0.006 --opacity 0.95
export SP_MASKS=masks_sam2b SP_ERODE=3
for s in courtside corner_mid baseline_side; do python render_v8.py --seat $s --mode real --player player_v8 --net sim; done
python render_v8.py --seat courtside --bullet 140 --mode real --player player_v8 --net sim
tar cf /workspace/results_play1_v8.tar out/body_v8_check out/body/time_offsets.json out/player_v8_check \
  out/renders/*player_v8* out/sam2b_stats.json run_v8.log $( [ -d out/sam2b_check ] && echo out/sam2b_check )
echo "== done: /workspace/results_play1_v8.tar =="
