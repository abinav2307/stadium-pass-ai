# Stadium Pass AI: seat-specific views of a live game

**Goal:** let a fan watch a game from a specific seat, so a team could sell seat-priced virtual tickets
beyond the arena's physical capacity.

The approach is **real footage first**. Every seat is served by the cheapest method that still looks real:

| Tier | What the seat gets | Where the pixels come from |
| --- | --- | --- |
| 0 | One camera's footage, re-framed | Real footage |
| 1 | One camera's player pixels moved to a nearby seat using depth | Player from real footage; court from the 3D model |
| 2 | The 3D reconstruction, coloured from the best nearby camera | Real footage projected onto the model |
| 3 | The model's own colours, or labelled AI fill where no camera saw | Model / generative (labelled "AI-enhanced") |

A seat qualifies for Tier 1 when the move from the nearest camera stays within about 2.5 px of error and
20 degrees of angle. Reconstruction is only spent where no camera is close enough. See
[CHANGELOG.md](CHANGELOG.md) for how the project got here.

## Pipeline

```
"Section 112, Row F"
        |
   Claude (vision) reads the seating chart + request, chooses the seat and the tools to call
        |
   seats.py    section / row / seat  ->  eye position + look-at point (court meters)
   align.py    court meters          ->  scan coordinates (fitted from measured landmarks)
   colmap.py   camera pose           ->  camera files for rendering
```

```
8 tripod clips + handheld walk-around
        |
   capture/sync.py       sound + flash + timecode  ->  per-camera offsets
   capture/frames.py     synced frames per camera, empty-court plates, sharp walk-around stills
   capture/calibrate.py  COLMAP  ->  tripod positions in court meters
        |
   [GPU] court as a Gaussian splat (gsplat), once
   [GPU] SAM 3D Body per camera -> one MHR body per frame -> Gaussians bound to the body
   [GPU] SAM 2.1 masks, per-frame pose refinement, player training
        |
   Tier 0 / Tier 1 / Tier 2 renders per seat  ->  one MP4 per seat, plus bullet time
```

## Current state

- **Capture:** 8 tripod cameras (5 GoPro HERO12 Black, 3 HERO10 Black) and an iPhone walk-around on a park
  court; Play 1 is 285 frames. Cameras are synced by sound to within 2–12 ms and calibrated to 0.62 px.
- **Court:** a Gaussian splat trained with gsplat, 26–32 dB PSNR against the real cameras.
- **Player:** an MHR body with 148,096 Gaussians bound to it, pose refined per 24-frame chunk, trained on
  SAM 2.1 masks, coloured from the single best real camera at render time (v12).
- **Ball:** tracked in 3D on every frame from the cameras, so it follows the real dribble and shot.
- **Tiers:** Tier 0 clips for five camera seats; Tier 1 moves one camera's real player pixels and draws the
  court from the model, with a hold-out test against a real camera; Tier 2 seats on both sides and behind the basket.

## Seat coverage on this rig

For a sample three-level seating bowl along the open sideline and behind the basket, about 290 of 432
sideline seats qualify for Tier 1 with the current 8 cameras. Higher seats and seats behind the basket fall
to Tier 2 or 3. Raising cameras by about 2 m brings raised seats into Tier 1.

---

---

## Known limitations

- **Face, hands and clothing are soft.** Faces cover only 33–50 px in the cameras; hands move fast; the
  player has one fixed appearance with no clothing layer, so wrinkles are flattened.
- **Cameras aren't triggered together.** Free-running GoPros leave each camera up to half a frame from the
  shared moment (worst pair about 12 ms), which smears fast motion. Rolling shutter and hand-set exposure
  add to it.
- **Eight cameras is sparse,** and none are higher than about 2.2 m, so high seats rely on reconstruction.
- **Pose is refined per chunk, not per frame,** so fast limbs lag.
- **The net is simulated,** not reconstructed.
- **The `recon/` scripts are as they were run.** Paths point at the RunPod volume and the capture laptop;
  they document the process rather than install as a package.
- **The seating chart is a demo layout** around a park court, not a real arena chart.

## Next steps

1. Per-frame pose fitting with RTMPose keypoints and temporal smoothing.
2. Capture: triggered, global-shutter cameras with matched exposure; 12–16 cameras; a short T-pose or
   A-pose scan of each player before the play; ChArUco boards for calibration.
3. A clothing layer on top of the body.
4. More than one player: identity tracking, one body per player, occlusion-aware fitting.
5. Fold the `recon/` scripts into the `stadium_pass` package and its tests.

## Design decisions

- **Claude decides; Python calculates.** Claude reads the seating chart image and interprets the request.
  All geometry runs in deterministic, tested Python, so camera positions are exact and repeatable.
- **Ticket holders don't need an LLM.** For a purchased seat, the `pose` path goes straight from section
  and row to a camera with no model call. The agent is for seat discovery before purchase ("courtside near
  the hoop," "show me row A vs row F").
- **Errors are fed back to the agent.** An invalid section or row raises a clear error, which goes back to
  Claude so it can correct itself. A test covers this.
- **Every run is logged.** Each step goes to `log.jsonl`: requests, Claude's reasoning, tool calls and results.
- **COLMAP camera format,** a widely supported standard that SuperSplat imports onto its timeline.
- **Head drift.** Each seat gets two keyframes 15 cm apart, so renders look like a seated person rather
  than a frozen photo.
- **Three sync signals, not one.** Sound gives sub-millisecond offsets; a phone flash confirms each to the
  frame with no travel delay; camera timecode is a third check. Sound travels about 1 ms per 34 cm, so once
  calibration knows where each tripod stands, the travel time is subtracted.
- **Masks from an empty-court plate, not a model.** The tripods never move, so each camera's empty court
  is a perfect background. Shadows darken without changing colour, so darkening counts for less.
- **The tripods are placed in court meters with the same landmark fit as the scan.** That's what lets
  the seat agent's cameras drop straight into the new capture.
- **Seats stay inside the captured area.** Row heights are capped at the highest point captured (about
  2.4 m), because a splat looks right only near the angles it was captured from.

## Project layout

| Path | What it is |
| --- | --- |
| `src/stadium_pass/seats.py` | Seat to court position |
| `src/stadium_pass/align.py` | Line the court up with a scan |
| `src/stadium_pass/colmap.py` | Write camera files |
| `src/stadium_pass/pipeline.py` | Connects the three tools; adds the head drift |
| `src/stadium_pass/paths.py` | Camera paths over time: a fixed seat for a play, or bullet time between seats |
| `src/stadium_pass/render.py` | Reads splat .ply files and renders camera paths with gsplat (GPU) |
| `src/stadium_pass/capture/` | GoPro chapter joining, sync, frames, plates, masks, COLMAP calibration |
| `src/stadium_pass/agent.py`, `chart.py`, `__main__.py` | Claude agent loop, seating chart, command line |
| `data/` | Capture rig, seating layout, measured landmarks |
| `recon/calibration/` | Walk-around + tripod calibration (COLMAP), court alignment, and their results |
| `recon/play1/local/` | CPU steps on the capture laptop: frames, masks, 3D mask cross-check, ball track, Tier 0 re-framing |
| `recon/play1/gpu/` | RunPod steps: court and player training, masks, pose refinement, renders, Tier 1; see `RUNPOD.md` |
| `tests/` | 43 tests (geometry, alignment, camera files, agent loop, sync, frames, masks, calibration, paths, splat reading); none call the API |

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\Activate.ps1
pip install -e ".[dev]"
cp .env.example .env               # then add your Anthropic API key
pytest
```

## Commands

```bash
python -m stadium_pass chart                                               # draw the seating chart
python -m stadium_pass pose --section 111 --row A --landmarks data/landmarks.json    # one seat, no API call
python -m stadium_pass agent "Section 111, Row C" "courtside near the east hoop" --landmarks data/landmarks.json
python -m stadium_pass verify --image render.png --request "Section 111, Row C"
```

The capture commands also need [ffmpeg](https://ffmpeg.org/) on the PATH (`winget install ffmpeg` on Windows).

### After the shoot

GoPros split long recordings into ~4 GB chapters (GX010012.MP4, GX020012.MP4, ...). Copy each card's
DCIM/100GOPRO folder to `cards/cam01` ... `cards/cam08`, then join each into one clip. Times for `plates`
and `take` are in the reference camera's seconds (cam01 by default).

```bash
python -m stadium_pass join --card cards/cam01 --out shoot/cam01.mp4                 # repeat for cam02 ... cam08
python -m stadium_pass sync shoot/cam*.mp4 --events 5 --out work/sync.json           # 3 claps + 2 bounces; every camera should say "ok"
python -m stadium_pass plates --sync work/sync.json --start 31 --duration 4 --out work/take1   # empty court
python -m stadium_pass take   --sync work/sync.json --start 45 --duration 10 --out work/take1  # the play
python -m stadium_pass masks work/take1                                               # look at masks/preview_*.jpg
python -m stadium_pass walkaround shoot/walk.MOV --out work/calib/walk
python -m stadium_pass calibrate --walk work/calib/walk --plates work/take1/plates --work work/calib
python -m stadium_pass tripods --model work/calib/sparse/0 --landmarks work/court_landmarks.json --out work/tripods.json
python -m stadium_pass sync shoot/cam*.mp4 --events 5 --tripods work/tripods.json --source 4.3 0 1.0 --out work/sync.json  # re-sync without sound delay
```

On Windows PowerShell, join all eight at once:
`1..8 | % { $n = "{0:D2}" -f $_; python -m stadium_pass join --card cards/cam$n --out shoot/cam$n.mp4 }`

`data/capture_rig.json` lists each tripod camera's model, spot and height. `calibrate` uses its
`lens_group` field so the HERO12s share one lens model in COLMAP and the HERO10s another; edit it if
cameras move between spots. Use the same `--width` for `plates` and `take` (default 1440). `calibrate` needs COLMAP installed; for the
155-degree ultra-wide lens mode add `--camera-model OPENCV_FISHEYE`. When training the court splat from
this COLMAP model, keep its coordinates (in gsplat's trainer, turn off world-space normalisation) so the
landmarks and tripod positions stay valid.

### Seat videos and bullet time

```bash
python -m stadium_pass path --section 111 --row A --look-at east_free_throw --frames 300 --landmarks work/court_landmarks.json
python -m stadium_pass path --section 111 --row A --to-section 114 --to-row A --look-at east_free_throw --frames 75
python -m stadium_pass agent "Section 111 Row A and Section 114 Row A, then swing between them, for a 10-second play"
# on the GPU machine (pip install torch gsplat):
python -m stadium_pass render --cameras runs/.../path.json --static court.ply --frames-dir player/ --out renders/sec111
```

Each agent run writes `runs/<timestamp>/` with the chart Claude saw, `log.jsonl`, and
`cameras/<seat>/images.txt` to import into SuperSplat.

Defaults to `claude-sonnet-5-5`; set `CLAUDE_MODEL` in `.env` to override.

## How this was built

The code was written with AI assistance (Claude), working from the design decisions above. The capture,
court measurements and landmark readings were done by hand and checked numerically, as shown in the
build log.

## Third-party software

gsplat (Apache 2.0) does the splatting; no Inria Gaussian Splatting code is used. The body model is Meta's
MHR (Apache 2.0) with SAM 3D Body (Meta SAM License, which allows commercial use); masks use SAM 2.1
(Apache 2.0). Model weights are downloaded by the user, not redistributed here. COLMAP/pycolmap (BSD) for
calibration. No footage, frames or trained models are in this repository.

## License

Copyright (c) 2026 Abinav Rameesh. All rights reserved. This code is public so it can be reviewed; it is
not open source. See [LICENSE](LICENSE).
