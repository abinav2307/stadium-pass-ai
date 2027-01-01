#!/bin/bash
# Tier 3 seats again, skipping everything within 6 m of the seat (bushes and grass behind the fence).
set -e
source /workspace/env.sh
cd /workspace/stadium_play1
export SP_MASKS=masks_sam2v12 SP_ERODE=3 SP_CLEAN_COURT=1 SP_NEAR=6
for s in t3_bb_mid t3_bb_upper; do
  python render_v9.py --seat $s --mode aa --player player_v12 --net sim --tag t23n --toff out/body/time_offsets_v10.json
done
tar cf /workspace/results_t3near.tar out/renders/*_t23n_simnet.mp4
echo "== done: /workspace/results_t3near.tar =="
