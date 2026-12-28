# Stadium Pass AI: seat-mapping prototype

**Goal:** show that one 3D reconstruction of a venue can be rendered from any specific seat, so a team
could sell unlimited, seat-priced virtual tickets beyond the arena's physical capacity.

This repository is the first working slice of that pipeline: a real Gaussian Splat captured on a basketball
court, lined up with real court measurements, and an agent that turns a seat request into an exact camera
position for rendering.

```
"Section 112, Row F"
        |
   Claude (vision) reads the seating chart + request, chooses the seat and the tools to call
        |
   Tool 1  seats.py    section / row / seat  ->  eye position + look-at point (court meters)
   Tool 2  align.py    court meters          ->  scan coordinates (fitted from measured landmarks)
   Tool 3  colmap.py   camera pose           ->  COLMAP images.txt, imported into SuperSplat
        |
   SuperSplat renders that seat's view  ->  `verify` asks Claude whether the render matches the seat
```

The second slice, in progress, adds motion: eight synced tripod cameras film a real play, and the same
seat cameras render it as video.

```
8 tripod clips + handheld walk-around
        |
   capture/sync.py       clap/dribbles + flash + timecode  ->  per-camera offsets (sub-millisecond)
   capture/frames.py     synced frames per camera, empty-court plates, sharp walk-around stills
   capture/calibrate.py  COLMAP  ->  tripod positions, placed in court meters with align.py
   capture/masks.py      player masks from each camera's empty-court plate
        |
   [GPU] train court splat once, then the player frame by frame
        |
   paths.py + render.py  fixed seat or bullet-time camera  ->  one MP4 per seat
```

---

## Status (as of December 10, 2026)

| Stage | Status |
| --- | --- |
| Reference footage of real seat views (Chase Center) | Done: 7 phone clips, 4 distinct seat views |
| 3D capture of a court | Done: Polycam Gaussian Splat, about 1.9 million Gaussians |
| Court measured on site | Done: 69.1 ft x 43.8 ft (21.06 m x 13.35 m) |
| Scan lined up with court coordinates | Done: 5 landmarks, about 17 cm average error |
| Seat-mapping agent and geometry tools | Done |
| Seat renders in SuperSplat, 2:45 demo video | Done (Nov 25) |
| Multi-camera capture code: GoPro chapter joining, sync, frames, plates, masks, calibration (one lens model per camera model), seat and bullet-time paths | Done, tested on generated clips; 43 tests passing |
| Shoot with 8 tripod cameras (5 GoPro HERO12 Black, 3 HERO10 Black; see `data/capture_rig.json`) | Done (Dec 6): 9 plays, all 8 cameras synced to within a frame |
| Calibration: all 8 tripods placed in court meters | Done: 0.6 px reprojection error, 6.7 cm court fit |
| Court as a 3D Gaussian splat, trained on a rented RTX 5090 | Done: 26-32 dB PSNR against the real cameras |
| Player, frame by frame (Play 1, 285 frames) | Done. Body-model player (v4c, full resolution) with real-camera colouring (v5b) is what the demo update uses; earlier versions v1–v3 are kept for comparison |
| Rendered seat videos and bullet time of a real play | Done for Play 1 |
| Body-model player (v4): SAM 3D Body + MHR, gaussians bound to the body | Done: one solid player across all 285 frames, no per-frame speckle |
| Ball tracked in 3D through the shot (v4c) | Done: release, rim, drop |
| Full-resolution training (native 2.7K / 4K, crops around the player) | Done: cleaner surfaces, correct ball colour |
| Rendering with real-camera colours near the cameras (v5) | Done: courtside and corner close to real footage; far angles fall back to the learned model |

---

## Build log

### 1. Real seat views as ground truth
Seven phone clips filmed at Chase Center (Golden State Warriors) across two games, covering courtside,
lower bowl and an elevated corner about 20 rows up. They show how differently one game looks from
different seats, which is the product's core promise, and serve as the reference the reconstructions
are compared against.

### 2. Ruled out broadcast and highlight footage
Public NBA and YouTube footage was considered and rejected for two reasons:
- **Technical:** a broadcast shows one moving camera at a time, while rebuilding a new viewpoint needs
  several synchronized cameras at known positions.
- **Rights:** game footage belongs to the league and its broadcast partners.

All footage used here was shot by the founder.

### 3. Capturing a court in 3D
A public park court, with one person holding a still basketball pose as the "player."

| Attempt | Method | Result |
| --- | --- | --- |
| 1 | Scaniverse, continuous video walk-around at seated, standing and overhead heights | On-device splat built and shared for review; not sharp enough |
| 2 | Overlapping still photos, Gaussian Splat trained in the cloud by Polycam | **Two usable splats.** The better one was kept |

The kept scan was exported as a Splat PLY (461 MB, about 1.9 million Gaussians), which is not the same
as an ordinary point-cloud PLY. It was checked in SuperSplat Editor v3.7 (browser-based, local only, not
published). Rendered views from new angles stay sharp on the subject and the court lines; stray "floater"
splats in the sky have been identified for cleanup.

### 4. Measuring the court and lining up the scan
The scan has its own arbitrary scale and orientation. To place a seat accurately, court coordinates
(meters) have to be mapped into scan coordinates.

- **Court size,** measured on site: 21.06 m x 13.35 m.
- **Landmarks** read in SuperSplat with its Sphere Selection tool: the rim (the average of its left and
  right edges) and the four corners of the lane. See `data/landmarks.json`.
- **Fit:** a least-squares similarity transform (scale, rotation, translation; Umeyama, 1991) in
  `align.py`.

**Cross-checks on the measurements**

| Check | Result |
| --- | --- |
| Rim equidistant from both free-throw line ends | 1.559 vs 1.559 scan units |
| Free-throw line at right angles to the lane | Confirmed (dot product ~0) |
| Scale from rim height vs. scale from lane width | 0.326 vs 0.326 units per meter |
| Lane width worked out from the scan | **3.66 m (12-ft lane),** not the NBA's 4.88 m |
| Court "up" maps to scan "up" | (-0.005, 1.000, 0.002) |
| Average landmark error | **17 cm** (6.7 cm without the weakest point) |
| Same fit with left and right swapped | 2.9 m error, so the labelling is confirmed correct |

The weakest landmark is the far baseline corner, which sits near the edge of the captured area. It's kept
for now and will be re-measured.

### 5. The seat-mapping agent
Built and tested before the capture, so the pipeline could be checked end to end in court coordinates.
See "Design decisions" below.

### 6. Seat renders and the first demo video (November 25)
The agent's camera files were imported into SuperSplat and rendered from three seats around the park court,
then cut into a 2:45 demo next to the Chase Center footage. Two fixes came out of testing: SuperSplat
displays the scan rotated 180 degrees (now undone in `align.undo_viewer_rotation`), and seat cameras aimed
at the rim showed mostly sky, so free-throw look-at points were added.

### 7. Multi-camera capture pipeline (November 28)
A single scan is a frozen moment. To show a moving play, eight action cameras on tripods ring a half court.
This code takes their clips from the card to synced, masked frames ready for training, and places every
tripod in court meters. It was written before the shoot and tested on generated clips with known start
times, claps and a flash, so problems show up in the tests rather than on the day.

### 8. Shoot and Play 1 reconstruction (December 6-7)
Eight tripod cameras and an iPhone walk-around at a park court; nine plays. The code that took it from
memory cards to seat videos is under `recon/`:
- **Sync:** sound onsets cross-correlated between cameras, refined on about 30 sharp sounds. Two GoPros
  dropped audio packets, which showed up as fake drift; re-extracting the audio with gaps filled fixed it.
  All 8 cameras agree to within 2-12 ms.
- **Calibration:** 270 iPhone stills plus one empty-court frame per tripod in one COLMAP run (277 images,
  0.62 px error). One HERO12 had been left in its wide fisheye lens mode and only placed via a fisheye
  model and PnP. Court axes from the rim, free-throw and baseline corners clicked in two cameras.
- **Masks:** each frame against that camera's empty-court plate, then a 3D cross-check: a 10 cm voxel
  only counts as the player if nearly every camera that sees it agrees. That removes moving trees and
  people walking outside the fence, and keeps the ball in flight.
- **Court:** gsplat, the cameras fixed at their calibrated poses, a learned colour correction per image.
- **Player:** frame by frame on top of the frozen court, laid over each camera's plate. v1 let the
  gaussian count run away (up to 1.5 M) and looked like coloured noise from new angles; v2 capped and
  pruned it and is what the demo update uses; v3 loosened it again and got noisier.
- **v4 (written, not yet run):** Meta's SAM 3D Body estimates the body in each camera; the 8 estimates are
  fused into one MHR body per frame in court meters; one set of gaussians is bound to the body's
  triangles and trained on all 285 frames x 8 cameras at once. The fusion step recovers a known
  synthetic pose to 1-4 cm from noisy single-camera guesses.

### 9. Body model, ball tracking and real-camera colours (December 7-10)
- **v4 ran on a GPU:** SAM 3D Body found the player in all 8 cameras on all 285 frames; fusing the 8
  estimates put the body on the court to within a few cm (feet 3.9 cm above the surface). One set of
  gaussians bound to the body removed the per-frame speckle of v1-v3.
- **Ball (v4b, v4c):** looking for the ball in what the body model doesn't explain failed during the
  shot. The 3D mask cross-check from the start of the project finds it cleanly in flight (frames
  116-163: release at ~2.6 m, rolling on the rim at ~3.3 m, dropping), so that track now anchors it.
- **Full resolution:** frames re-extracted at the cameras' native size; training renders crops around
  the player. Cleaner, with the right ball colour, but not much sharper: training views alone can't
  add detail where pose and clothing vary.
- **Real-camera colours (v5, v5b):** at render time, each player pixel is placed in 3D and coloured from
  the synced real frames that see it from a similar angle (depth test, mask test, angle weighting),
  rendered anti-aliased at 2x and shrunk. Courtside and corner views now look close to the footage.
  At angles far from every camera the masks' generous edges let background colour in around the
  head; those shots use the anti-aliased render without real colours for now.

---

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

---

## Known limitations

- **The player is softer away from the cameras.** Near the 8 cameras, real-camera colours make him look
  like the footage; elsewhere the learned colours are smoother and less detailed. A pose-driven
  appearance model and a cross-camera colour check are the next steps.
- **High seats look smeared.** Nothing was filmed from above about 2 m, so upper-bowl views are rough.
- **The `recon/` scripts are as they were run.** Some paths point at the machines they ran on (the
  RunPod volume, the capture laptop); they document the process rather than install as a package yet.
- **Eight cameras is sparse.** Fast, small things (the ball, hands) will be the softest parts of a render.
- **Fence placement.** On this court, a fence sits just behind the baselines, so the baseline sections
  fall outside the captured area. Demo seats will be chosen along the sidelines and inside the fence.
- **The seating chart is a demo layout** around a park court, not a real arena chart.
- **Seat position along a row** is set as a fraction (0 to 1), not a seat number, and 0 means the
  lower-numbered end on the court axis rather than the fan's left.
- **The 3D reconstruction itself** comes from Polycam. This project's own code covers seat mapping,
  alignment, camera generation and render checking.

## Next steps

1. Cross-camera colour check, so the real-camera colours also work for the bullet-time orbit.
2. Pose-driven appearance (a small network from the skeleton to per-gaussian corrections); SAM 3 masks.
3. Play 9 (a miss, a rebound and a make) with the same pipeline.
4. Fold the `recon/` scripts into the `stadium_pass` package and its tests.
5. Later: live reconstruction.

---

## Project layout

| Path | What it is |
| --- | --- |
| `src/stadium_pass/seats.py` | Tool 1: seat to court position |
| `src/stadium_pass/align.py` | Tool 2: line the court up with a scan |
| `src/stadium_pass/colmap.py` | Tool 3: write camera files |
| `src/stadium_pass/pipeline.py` | Connects the three tools; adds the head drift |
| `src/stadium_pass/paths.py` | Camera paths over time: a fixed seat for a play, or bullet time between seats |
| `src/stadium_pass/render.py` | Reads splat .ply files and renders camera paths with gsplat (GPU) |
| `src/stadium_pass/capture/sync.py` | Lines up the tripod clips: sound, flash, timecode |
| `src/stadium_pass/capture/frames.py` | Synced frames per camera, empty-court plates, walk-around stills, MP4 encode |
| `src/stadium_pass/capture/masks.py` | Player masks from each camera's empty-court plate |
| `src/stadium_pass/capture/calibrate.py` | Runs COLMAP; places tripods in court meters |
| `src/stadium_pass/capture/gopro.py` | Joins GoPro's split recordings into one clip per camera |
| `src/stadium_pass/capture/media.py` | ffmpeg/ffprobe wrappers |
| `data/capture_rig.json` | The 8 tripod cameras: model, lens group, spot, height |
| `src/stadium_pass/agent.py` | Claude agent loop, logging, render check |
| `src/stadium_pass/chart.py` | Draws the seating chart image Claude reads |
| `src/stadium_pass/__main__.py` | Command line |
| `data/park_seating.json` | Measured court size, rows and sections |
| `recon/calibration/` | Walk-around + tripod calibration (COLMAP), court alignment, and their results |
| `recon/play1/local/` | CPU steps on the capture laptop: frame extraction, masks, 3D mask cross-check |
| `recon/play1/gpu/` | RunPod steps: lens correction, court and player training (v2, v4), seat and bullet-time renders; see `RUNPOD.md` |
| `data/landmarks.json` | Measured landmarks: court and scan positions |
| `tests/` | 43 tests (geometry, alignment, camera files, agent loop, sync, frames, masks, calibration, paths, splat reading); none call the API. Capture tests generate fake clips with ffmpeg |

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

gsplat (Apache 2.0) does the splatting; no Inria Gaussian Splatting code is used. v4 uses Meta's MHR body
model (Apache 2.0) and SAM 3D Body (Meta SAM License, which allows commercial use; weights are downloaded
by the user, not redistributed here). COLMAP/pycolmap (BSD) for calibration.

## License

Copyright (c) 2026 Abinav Rameesh. All rights reserved. This code is public so it can be reviewed; it is
not open source. See [LICENSE](LICENSE).
