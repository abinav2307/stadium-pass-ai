# Stadium Pass AI · Play 1 on RunPod

Everything is in court meters (origin centre court, +x toward the hoop, +y left when facing it, z up).

## 0. Once per pod start
    source /workspace/env.sh
    pip install opencv-python-headless "imageio[ffmpeg]"
    cd /workspace/stadium_play1

## 1. Undistort the play frames and masks (CPU, ~2 min)
    python prep_play.py

## 2. Court (~10-15 min on the 5090)
    python train_court.py
Check `out/court_check/*.jpg` (real plate | render) and the PSNR lines at the end (25+ dB is good).

## 3. Player, frame by frame (~20-40 min)
    python train_player.py --last 20      # quick test first
    python train_player.py                # all 285 frames
Check `out/player_check/*.jpg` (real | fitted, cropped around the player).

## 4. Renders
    python render.py --seat cam04                    # a real camera's view, to compare with the footage
    python render.py --seat courtside
    python render.py --seat courtside --bullet 140   # freeze at frame 140 and orbit
Seats are in `seats.json`. Videos land in `out/renders/`.

## 5. v4: body-model player (needs access to facebook/sam-3d-body-dinov3)
    bash setup_v4.sh                      # once: packages, SAM 3D Body checkout and weights (asks for an HF token)
    nohup bash run_v4.sh > run_v4.log 2>&1 &
`run_v4c.sh` retrains with the ball flight track (`play1/ball_track.npy`, from `local/balltrack.py`).

## 6. Full resolution (native 2.7K / 4K frames from `local/extract_full.py` and `local/plates_full.py`)
    nohup bash run_v4full.sh > run_v4full.log 2>&1 &

## 7. Renders with real-camera colours (no retraining)
    python render_v5.py --seat courtside --mode real     # or --mode aa for anti-aliased only
    python render_v5.py --seat courtside --bullet 140 --mode aa

## 8. v6–v9 (moving net, SAM 2 masks, per-frame pose, one-camera colours)
    nohup bash run_v6.sh > run_v6.log 2>&1 &     # then run_v7.sh, run_v7b.sh, run_v8.sh, run_v9.sh in order
`render_v9.py --seat <seat> --mode real --player player_v8 --net sim` is the current renderer.

## 9. v10: SAM 2 masks judged on their own merits, then a retrain
    nohup bash run_masks10.sh > run_masks10.log 2>&1 &   # masks only (~15 min), check out/sam2v10_stats.json
    nohup bash run_v10.sh > run_v10.log 2>&1 &           # pose refit + player_v10 (keeps the v8 files)

## 10. v11: keep the ball in the masks, retrain on the v10 pose
    nohup bash run_v11.sh > run_v11.log 2>&1 &

## 11. v12: ball tracked on every frame, retrain
    nohup bash run_v12.sh > run_v12.log 2>&1 &     # /workspace/results_balltrack.tar appears after ~15 min for checking

## 12. Tiers: Tier 1 views, hold-out test, raised views, Tier 2 seats (defaults: player_v12, masks_sam2v12)
    nohup bash run_tiers.sh > run_tiers.log 2>&1 &
Tier 0 (re-framing one camera) runs on the laptop: `python local/tier0_seat.py cam04 seat_cam04.mp4`.

Always start long runs with `nohup ... &` so a dropped web terminal doesn't stop them; follow with `tail -f <log>`.
