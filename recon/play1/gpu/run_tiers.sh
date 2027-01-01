#!/bin/bash
# Tier comparison: Tier 1 views (one real camera's footage moved by depth) incl. a hold-out test against real
# camera 3, two raised Tier 1 views, plus three new Tier 2 seats. Player and masks are set by SP_PLAYER / SP_MASKS
# (defaults: player_v12, masks_sam2v12). Start with:  nohup bash run_tiers.sh > run_tiers.log 2>&1 &
set -e
source /workspace/env.sh
cd /workspace/stadium_play1
R4=400,720,1200,1000; R3=200,850,1400,1180
P=${SP_PLAYER:-player_v12}
T=${SP_TOFF:-out/body/time_offsets_v10.json}
python tier1.py --player $P --toff $T --name t1_cam04_0p3  --src cam04 --shift 0,0.30,0    --roi $R4
python tier1.py --player $P --toff $T --name t1_cam01_0p7  --src cam01 --shift=-0.60,0.30,0
python tier1.py --player $P --toff $T --name t1_cam04_1p0  --src cam04 --shift 0,0.85,0.45 --roi $R4
python tier1.py --player $P --toff $T --name t1_cam03_1p0  --src cam03 --shift 0,0.85,0.45 --roi $R3
python tier1.py --player $P --toff $T --name t1_cam03_1p9  --src cam03 --shift 0,1.70,0.90 --roi $R3
python tier1.py --player $P --toff $T --name t1_holdout_cam04_to_cam03 --src cam04 --holdout cam03 --roi $R4 --roi-holdout $R3
python tier1.py --player $P --toff $T --name t1_cam07_up2p3 --src cam07 --shift 0,0,2.30 --crop 2560,1440 --roi 2050,980,3840,1240
python tier1.py --player $P --toff $T --name t1_cam04_up2p2 --src cam04 --shift 0,0.40,2.20 --roi $R4
export SP_MASKS=${SP_MASKS:-masks_sam2v12} SP_ERODE=3
if [ -z "$SKIP_T2" ]; then                                       # SKIP_T2=1: Tier 1 only
  for s in open_key open_corner_r4 behind_basket; do
    python render_v9.py --seat $s --mode real --player $P --net sim --tag tiers --toff $T
  done
fi
tar cf /workspace/results_tiers.tar out/tier1 out/renders/*_tiers_simnet.mp4 $(ls run_tiers.log 2>/dev/null)
echo "== done: /workspace/results_tiers.tar =="
