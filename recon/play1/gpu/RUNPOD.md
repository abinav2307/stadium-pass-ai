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
