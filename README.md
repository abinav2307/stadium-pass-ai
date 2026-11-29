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

## Status (as of November 28, 2026)

| Stage | Status |
| --- | --- |
| Reference footage of real seat views (Chase Center) | Done: 7 phone clips, 4 distinct seat views |
| 3D capture of a court | Done: Polycam Gaussian Splat, about 1.9 million Gaussians |
| Court measured on site | Done: 69.1 ft x 43.8 ft (21.06 m x 13.35 m) |
| Scan lined up with court coordinates | Done: 5 landmarks, about 17 cm average error |
| Seat-mapping agent and geometry tools | Done |
| Seat renders in SuperSplat, 2:45 demo video | Done (Nov 25) |
| Multi-camera capture code: sync, frames, plates, masks, calibration, seat and bullet-time paths | Done, tested on generated clips; 40 tests passing |
| Shoot with 8 tripod cameras (DJI Osmo Action 4) | **Next** |
| Per-frame player training on a rented GPU | After the shoot |
| Rendered seat videos of a real play | December |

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

- **Motion is not trained yet.** Capture, sync, masks, calibration and rendering are written; the
  frame-by-frame player training will be built against the real footage, using gsplat on a rented GPU.
  `render.py` follows gsplat's documented API but has not yet run on a GPU.
- **Eight cameras is sparse.** Fast, small things (the ball, hands) will be the softest parts of a render.
- **Fence placement.** On this court, a fence sits just behind the baselines, so the baseline sections
  fall outside the captured area. Demo seats will be chosen along the sidelines and inside the fence.
- **The seating chart is a demo layout** around a park court, not a real arena chart.
- **Seat position along a row** is set as a fraction (0 to 1), not a seat number, and 0 means the
  lower-numbered end on the court axis rather than the fan's left.
- **The 3D reconstruction itself** comes from Polycam. This project's own code covers seat mapping,
  alignment, camera generation and render checking.

## Next steps

1. Shoot: 8 tripod cameras around a half court, clap + flash + three dribbles, empty-court plates,
   handheld walk-around, then 10-15 second plays.
2. `sync` -> `plates` -> `take` -> `masks`; `walkaround` -> `calibrate` -> `tripods`.
3. Train the empty court once; then the player frame by frame, each frame starting from the last.
4. Render three seats and one bullet-time move; cut the December demo video.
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
| `src/stadium_pass/capture/media.py` | ffmpeg/ffprobe wrappers |
| `src/stadium_pass/agent.py` | Claude agent loop, logging, render check |
| `src/stadium_pass/chart.py` | Draws the seating chart image Claude reads |
| `src/stadium_pass/__main__.py` | Command line |
| `data/park_seating.json` | Measured court size, rows and sections |
| `data/landmarks.json` | Measured landmarks: court and scan positions |
| `tests/` | 40 tests (geometry, alignment, camera files, agent loop, sync, frames, masks, calibration, paths, splat reading); none call the API. Capture tests generate fake clips with ffmpeg |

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

Name the clips `cam01.MP4` ... `cam08.MP4` (any name containing `camN` works). Times for `plates` and
`take` are in the reference camera's seconds (cam01 by default).

```bash
python -m stadium_pass sync shoot/cam*.MP4 --out work/sync.json                      # check every camera says "ok"
python -m stadium_pass plates --sync work/sync.json --start 31 --duration 4 --out work/take1   # empty court
python -m stadium_pass take   --sync work/sync.json --start 45 --duration 10 --out work/take1  # the play
python -m stadium_pass masks work/take1                                               # look at masks/preview_*.jpg
python -m stadium_pass walkaround shoot/walk.MOV --out work/calib/walk
python -m stadium_pass calibrate --walk work/calib/walk --plates work/take1/plates --work work/calib
python -m stadium_pass tripods --model work/calib/sparse/0 --landmarks work/court_landmarks.json --out work/tripods.json
python -m stadium_pass sync shoot/cam*.MP4 --tripods work/tripods.json --source 4.3 0 1.0 --out work/sync.json  # re-sync without sound delay
```

Use the same `--width` for `plates` and `take` (default 1440). `calibrate` needs COLMAP installed; for the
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

## License

Copyright (c) 2026 Abinav Rameesh. All rights reserved. This code is public so it can be reviewed; it is
not open source. See [LICENSE](LICENSE).
