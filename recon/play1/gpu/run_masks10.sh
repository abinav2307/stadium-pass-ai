#!/bin/bash
# Test: SAM 2 masks judged by SAM's own score + the fitted body (not the old oversized masks),
# then re-render two v9 seats with them. Only the masks change; the trained player (player_v8) is reused.
set -e
source /workspace/env.sh
cd /workspace/stadium_play1
python -c "import sam2" 2>/dev/null || { pip install -q hydra-core iopath huggingface_hub; SAM2_BUILD_CUDA=0 pip install -q --no-deps "git+https://github.com/facebookresearch/sam2.git"; }
echo "== SAM 2 masks v10 =="
SP_SAM_OUT=masks_sam2v10 python sam2_masks_v10.py --tag sam2v10
echo "== renders with the new masks (tag v10m) =="
export SP_MASKS=masks_sam2v10 SP_ERODE=3
for s in courtside corner_mid; do
  python render_v9.py --seat $s --mode real --player player_v8 --net sim --tag v10m
done
tar cf /workspace/results_masks10.tar out/sam2v10_check out/sam2v10_stats.json out/renders/*_v10m_simnet.mp4 $(ls run_masks10.log 2>/dev/null)
echo "== done: /workspace/results_masks10.tar =="
