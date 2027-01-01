# Changelog

Newest first. Version numbers (v1–v11) refer to the Play 1 player reconstruction; each one changed one thing
for a stated reason, and the result of each fed the next.

## Tier 1 with the court from the model

- Moving the whole frame by depth worked for small moves (0.3 m) but broke for 1–2 m and raised seats: the court
  model has no reliable depth for thin structures (hoop, pole, fence) or distant scenery, so they doubled or
  smeared, and a hold-out test against a real camera scored only about 16 dB.
- `tier1.py --scene model` (now the default) moves only the player's and ball's pixels, cut out with the source
  camera's own SAM 2 mask so the silhouette is real, and draws the court, hoop, fence and scenery from the court
  reconstruction, colour-matched to that camera on its empty-court plate. Open sky still comes from the footage.
  `--scene footage` keeps the earlier behaviour.
- Floaters in the court model (stray Gaussians over the playing area, very large or large-and-faint ones) are
  removed for Tier 1, and where the model is thin or empty the camera's empty-court plate fills in the sky.
  First run: hold-out against a real camera rose from about 15 dB to 24 dB (SSIM 0.46 to 0.80).
  Raised views (about 2 m up) still show sky haze and streaks: no camera saw the court model from that height.
- The behind-the-basket Tier 2 seat moved back, up and to the side of the backboard.

## v12: the ball tracked on every frame

- The earlier ball track covered the flight only; elsewhere the ball position was a guess near the body. v11's
  masks therefore put the ball in the wrong place while it was held or dribbled, and training faded it out.
- `ball_track_full.py` finds the ball in each camera (pixels that differ in colour from the empty court, outside
  the SAM 2 person mask, near the player, of ball size), triangulates it where at least two cameras agree, drops
  jumps, fills short gaps and keeps the flight track. Result: all 285 frames, typically 4 cameras, about 4 px error.
- `add_ball_masks.py --track` adds a disc at the tracked ball to the masks; `train_body_full.py` anchors the ball
  to the full track (`SP_BALL_TRACK`) while still learning its colour from flight frames only (`run_v12.sh`).
- The ball now follows the real dribble; it is sharpest at seats near the cameras that see it best.

## Tiered rendering: real footage first

- **Tier 0** (`recon/play1/local/tier0_seat.py`): one real camera's footage, re-framed around the action.
  Tracks the player, keeps the hoop in frame and blurs passers-by found against the empty-court plate.
- **Tier 1** (`recon/play1/gpu/tier1.py`): one real camera's pixels moved to a nearby seat. Depth comes from
  the court splat and the fitted player; in this first version every colour came from the footage (hidden
  areas from the empty-court plate, areas outside the source frame from the model). Reports the shift, an error estimate
  in pixels and where each pixel came from. A hold-out mode renders one real camera's view from another and
  scores it against the real footage (PSNR, SSIM).
- **Tier 2 seats** on the open side and behind the basket (`open_key`, `open_corner_r4`, `behind_basket` in
  `seats_v6.json`).
- `run_tiers.sh` runs five Tier 1 shifts, the hold-out test, two raised Tier 1 views and the Tier 2 seats.
  The player and masks are set with `SP_PLAYER` and `SP_MASKS`.

## v11: the ball is kept in the masks

- v10's tight masks covered the player only, so a ball held in the hands was treated as background and
  faded out of the render.
- `add_ball_masks.py` renders an earlier player's ball into every camera and adds it to the v10 masks
  (`masks_sam2v11`). The player is retrained on the v10 pose fit (`run_v11.sh`).

## v10: SAM 2 masks judged on their own merits

- v7 and v7b accepted a SAM 2 mask only if it matched the old plate-difference mask, which carries a ~20 px
  safety border. Correct tight masks looked too small and only 55% (v7) and 25% (v7b) were kept.
- `sam2_masks_v10.py` accepts a mask by SAM 2's own quality score, its overlap with the fitted body
  projected into that camera, a size check and the prompt points, then checks each camera over time.
  Rejected views borrow the nearest accepted SAM 2 mask (shifted with the body) or fall back to the body
  outline, never to the old mask. Result: 70% accepted, 92% of views SAM-based.
- `run_v10.sh` refits the pose and retrains the player on these masks. Edges are cleaner; this run also
  showed the held-ball problem fixed in v11.

## v9: one real camera colours the player

- Blending colours from several cameras that disagree (timing, exposure, pose error) caused ghosting.
  `render_v9.py` colours the player from the single best camera for the seat, fills the rest from others
  and cross-fades when the best camera changes.
- Seats at the real camera positions, for direct comparison with the footage.

## v8: pose refined per frame, timing measured

- `refine_pose.py` refits the body's joints in 24-frame chunks against masks and keypoints, with foot
  contact on the court.
- Per-camera time offsets are measured by grid search (gradient descent was unreliable). Only camera 7
  needed a shift, of half a frame.
- Court shading taken from the footage, calmer colour blending and soft edges.

## v7 and v7b: SAM 2 masks and a simulated net

- SAM 2.1 masks prompted from the empty-court masks (v7); v7b accepts them by core coverage and keeps the
  main components.
- A simulated net (`net_sim.py`, `--net sim|recon|static`). The net is simulated, not reconstructed.

## v6: moving net, colour checks, lower seats

- A moving net, a cross-camera colour check, lower seats and a court orbit.

## v4c–v5b: ball, full resolution, real-camera colours

- **Ball:** the 3D mask cross-check finds the ball in flight (release, rim, drop); that track anchors it.
- **Full resolution:** native 2.7K and 4K frames, training on crops around the player. Cleaner, with the
  right ball colour, but not much sharper.
- **Real-camera colours (v5, v5b):** each player pixel is placed in 3D and coloured from the synced real
  frames that see it from a similar angle. Courtside and corner views look close to the footage.

## v4: body-model player

- Meta's SAM 3D Body estimates the body in each camera; the eight estimates are fused into one MHR body per
  frame in court meters, and one set of Gaussians (148,096) is bound to the body's triangles and trained on
  all 285 frames from all 8 cameras. This removed the per-frame speckle of v1–v3. Feet sit within a few cm
  of the court.

## v1–v3: free Gaussians per frame

- The player trained frame by frame on top of the frozen court. v1 let the Gaussian count run away (up to
  1.5 M) and looked like coloured noise from new angles; v2 capped and pruned it; v3 loosened it and got
  noisier. Lesson: with 8 cameras a moving person needs a body model.

## Play 1 capture and reconstruction pipeline

- **Shoot:** 8 tripod cameras (5 GoPro HERO12 Black, 3 HERO10 Black) and an iPhone walk-around on a park
  court; 9 plays.
- **Sync:** sound onsets cross-correlated between cameras, refined on about 30 sharp sounds, with the sound
  travel time to each tripod removed. Two GoPros dropped audio packets, which showed up as fake drift;
  re-extracting the audio with gaps filled fixed it. Cameras agree to within 2–12 ms; the leftover is the
  gap to each camera's nearest frame, since the cameras aren't triggered together.
- **Calibration:** 270 iPhone stills plus one empty-court frame per tripod in one COLMAP run (277 images,
  0.62 px mean error at 1440 px width, about 6–8 mm at the player). One HERO12 had been left in its fisheye
  lens mode and was placed via a fisheye model and PnP.
- **Masks:** each frame against that camera's empty-court plate, then a 3D cross-check: a 10 cm voxel only
  counts as the player if nearly every camera that sees it agrees.
- **Court:** gsplat with the cameras fixed at their calibrated poses and a learned colour correction per
  image; 26–32 dB PSNR against the real cameras.

## Multi-camera capture code

- GoPro chapter joining, three-signal sync (sound, flash, timecode), synced frames and empty-court plates,
  masks, COLMAP calibration with one lens model per camera model, seat and bullet-time camera paths.
  Written before the shoot and tested on generated clips with known start times, claps and a flash.

## Seat renders and first demo video

- The agent's camera files imported into SuperSplat and rendered from three seats, cut into a demo next to
  real arena footage. SuperSplat shows the scan rotated 180 degrees (undone in
  `align.undo_viewer_rotation`); free-throw look-at points added because rim-aimed cameras showed mostly sky.

## Seat-mapping agent and court alignment

- Court measured on site (21.06 m × 13.35 m); five landmarks read from a Polycam Gaussian Splat; a
  least-squares similarity fit (`align.py`) with 17 cm average error (6.7 cm without the weakest point).
- The seat-mapping agent: Claude reads the seating chart and the request; deterministic Python turns
  section, row and seat into a camera and writes COLMAP camera files.
- Reference footage of real seat views filmed at an NBA arena; broadcast footage ruled out for technical
  reasons (one moving camera at a time) and rights.
