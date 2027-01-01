#!/bin/bash
# Tier 2 and Tier 3 seats for the tier video. Tier 2: reconstruction coloured from the real cameras (--mode real).
# Tier 3: the same reconstruction with the model's own colours (--mode aa). Court floaters removed for raised seats.
# Start with:  nohup bash run_t23.sh > run_t23.log 2>&1 &
set -e
source /workspace/env.sh
cd /workspace/stadium_play1
export SP_MASKS=masks_sam2v12 SP_ERODE=3 SP_CLEAN_COURT=1
T=out/body/time_offsets_v10.json
for s in open_key open_corner_r4 t2_open_mid; do
  python render_v9.py --seat $s --mode real --player player_v12 --net sim --tag t23 --toff $T
done
for s in t3_bb_mid t3_bb_upper; do
  python render_v9.py --seat $s --mode aa --player player_v12 --net sim --tag t23 --toff $T
done
tar cf /workspace/results_t23.tar out/renders/*_t23_simnet.mp4 $(ls run_t23.log 2>/dev/null)
echo "== done: /workspace/results_t23.tar =="
