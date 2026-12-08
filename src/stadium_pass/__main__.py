"""Command line: python -m stadium_pass <command> ...

Seats (no footage needed):
  chart                          draw the seating chart PNG
  pose    --section 112 --row F  compute one seat without calling Claude (no API key needed)
  agent   "Section 112, Row F"   let Claude plan seats and write camera files
  verify  --image f.png --request "..."   ask Claude if a render matches the seat
  path    --section 111 --row A --frames 300 [--to-section 114 --to-row A]
                                 per-frame camera path for a seat, or a bullet-time move

Capture (after the shoot; needs ffmpeg, and COLMAP for `calibrate`):
  join       --card cards/cam01 --out shoot/cam01.mp4  join one GoPro's split recording into one clip
  sync       shoot/cam*.mp4 --events 5 --out work/sync.json   line the 8 clips up in time
  plates     --sync work/sync.json --start 31 --duration 4 --out work/take1
  take       --sync work/sync.json --start 45 --duration 10 --out work/take1
  masks      work/take1                                 player masks from the empty-court plates
  walkaround shoot/walk.MOV --out work/calib/walk       sharp stills for calibration
  calibrate  --walk work/calib/walk --plates work/take1/plates --work work/calib
                                 (lens groups per camera model come from data/capture_rig.json)
  tripods    --model work/calib/sparse/0 --landmarks work/court_landmarks.json --out work/tripods.json

GPU machine:
  render     --cameras runs/.../play_path.json --static court.ply [--frames-dir player/] --out renders/sec111
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from dotenv import load_dotenv

from .align import Similarity, load_landmarks
from .chart import render_chart
from .pipeline import write_seat_files
from .seats import LOOK_AT_CHOICES, load_chart, seat_to_court_pose

DEFAULT_RIG = Path(__file__).resolve().parents[2] / "data" / "capture_rig.json"


def _build_parser() -> argparse.ArgumentParser:
    """Define the commands and their options.

    Returns:
        The configured argument parser.
    """
    p = argparse.ArgumentParser(prog="stadium_pass", description="Stadium Pass AI seat-mapping agent")
    sub = p.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("chart", help="Draw the seating chart PNG")
    c.add_argument("--out", default="data/park_seating.png")

    q = sub.add_parser("pose", help="Compute one seat's camera with no API call")
    q.add_argument("--section", required=True)
    q.add_argument("--row", required=True)
    q.add_argument("--seat", type=float, default=0.5, help="0 = first seat, 1 = last, 0.5 = middle")
    q.add_argument("--look-at", default="center_court", choices=LOOK_AT_CHOICES)
    q.add_argument("--landmarks", help="Landmarks JSON to line up with your scan")
    q.add_argument("--out", default="runs")

    a = sub.add_parser("agent", help="Let Claude plan seats from plain-language requests")
    a.add_argument("requests", nargs="+", help='e.g. "Section 112, Row F" "courtside near the east hoop"')
    a.add_argument("--landmarks", help="Landmarks JSON to line up with your scan")
    a.add_argument("--out", default="runs")
    a.add_argument("--drift", type=float, default=0.15, help="Sideways head drift in meters (0 = still)")

    v = sub.add_parser("verify", help="Ask Claude if a rendered frame matches the requested seat")
    v.add_argument("--image", required=True)
    v.add_argument("--request", required=True)

    pa = sub.add_parser("path", help="Per-frame camera path: a fixed seat, or bullet time to a second seat")
    pa.add_argument("--section", required=True)
    pa.add_argument("--row", required=True)
    pa.add_argument("--look-at", default="center_court", choices=LOOK_AT_CHOICES)
    pa.add_argument("--to-section", help="Second seat for a bullet-time move")
    pa.add_argument("--to-row")
    pa.add_argument("--to-look-at", default=None, choices=LOOK_AT_CHOICES)
    pa.add_argument("--frames", type=int, default=300, help="Frames (30 per second)")
    pa.add_argument("--lift", type=float, default=0.5, help="Bullet time: extra height mid-move, meters")
    pa.add_argument("--landmarks", help="Landmarks JSON for the scan you'll render")
    pa.add_argument("--out", default="runs")

    sy = sub.add_parser("sync", help="Line up the tripod clips using clap/dribbles, flash and timecode")
    sy.add_argument("clips", nargs="+", help="One clip per camera; name them cam01.MP4 ... cam08.MP4")
    sy.add_argument("--reference", help="Camera to measure against (default: first)")
    sy.add_argument("--search", type=float, nargs=2, default=[0.0, 90.0], metavar=("START", "END"),
                    help="Seconds of the reference clip that hold the clap/flash/dribbles")
    sy.add_argument("--events", type=int, default=3, help="Claps/dribbles to look for")
    sy.add_argument("--tripods", help="tripods.json from `tripods`, to remove sound travel time")
    sy.add_argument("--source", type=float, nargs=3, metavar=("X", "Y", "Z"),
                    help="Where the clap happened, court meters (needed with --tripods)")
    sy.add_argument("--out", default="work/sync.json")

    for cmd, helptext in (("plates", "Save each camera's empty-court image"),
                          ("take", "Extract a synced play as frames, one folder per camera")):
        t = sub.add_parser(cmd, help=helptext)
        t.add_argument("--sync", required=True, help="sync.json from `sync`")
        t.add_argument("--start", type=float, required=True, help="Start, in the reference camera's seconds")
        t.add_argument("--duration", type=float, required=True, help="Length in seconds")
        t.add_argument("--out", required=True, help="Take folder, e.g. work/take1")
        t.add_argument("--width", type=int, default=1440, help="Use the same width for plates and take")
        if cmd == "take":
            t.add_argument("--format", default="jpg", choices=["jpg", "png"])

    mk = sub.add_parser("masks", help="Player masks for a take, from its empty-court plates")
    mk.add_argument("take")
    mk.add_argument("--threshold", type=float, default=30.0, help="Lower catches more; raise if shadows leak in")
    mk.add_argument("--grow", type=int, default=6, help="Safety margin around the player, pixels")

    jn = sub.add_parser("join", help="Join one GoPro's split recording (GX01..., GX02...) into one clip")
    jn.add_argument("--card", required=True, help="That camera's video folder, e.g. E:/DCIM/100GOPRO or a copy")
    jn.add_argument("--out", required=True, help="Joined clip, e.g. shoot/cam01.mp4")
    jn.add_argument("--recording", help="Recording number, e.g. 0012 (default: the largest on the card)")

    wa = sub.add_parser("walkaround", help="Pull sharp stills from the handheld walk-around")
    wa.add_argument("clips", nargs="+")
    wa.add_argument("--out", required=True)
    wa.add_argument("--every", type=float, default=0.4, help="Seconds between stills")
    wa.add_argument("--width", type=int, default=1920)

    ca = sub.add_parser("calibrate", help="Run COLMAP on the walk-around stills plus the tripod plates")
    ca.add_argument("--walk", required=True, help="Folder from `walkaround`")
    ca.add_argument("--plates", required=True, help="Plates folder from `plates`")
    ca.add_argument("--work", required=True)
    ca.add_argument("--camera-model", default="OPENCV", choices=["OPENCV", "OPENCV_FISHEYE", "PINHOLE"])
    ca.add_argument("--matcher", default="exhaustive", choices=["exhaustive", "sequential"])
    ca.add_argument("--rig", default=str(DEFAULT_RIG), help="Camera list with each camera's lens group")

    tr = sub.add_parser("tripods", help="Place the tripod cameras in court meters and check all were found")
    tr.add_argument("--model", required=True, help="COLMAP sparse/0 folder")
    tr.add_argument("--landmarks", required=True, help="Court landmarks clicked in the calibration splat")
    tr.add_argument("--rig", default=str(DEFAULT_RIG), help="Camera list (names to expect)")
    tr.add_argument("--out", default="work/tripods.json")

    rd = sub.add_parser("render", help="Render a camera path from trained splats (GPU machine)")
    rd.add_argument("--cameras", required=True, help="play_path.json or path.json")
    rd.add_argument("--static", required=True, help="Court .ply")
    rd.add_argument("--frames-dir", help="Per-frame player splats (frame_000000.ply ...)")
    rd.add_argument("--out", required=True)
    rd.add_argument("--width", type=int, default=1920)
    rd.add_argument("--height", type=int, default=1080)
    rd.add_argument("--fov", type=float, default=60.0)
    rd.add_argument("--freeze", type=int, help="Hold this player frame (bullet time)")
    rd.add_argument("--fps", type=float, default=30.0)
    return p


def _run_pose(args: argparse.Namespace) -> None:
    """Handle the `pose` command: one seat, computed locally, written as camera files.

    Useful for checking the geometry without an API key or any cost.

    Args:
        args: Parsed command-line options.
    """
    chart = load_chart()
    sim = load_landmarks(args.landmarks, chart) if args.landmarks else Similarity.identity()
    pose = seat_to_court_pose(args.section, args.row, args.seat, args.look_at, chart)
    name = f"sec{pose.section}_row{pose.row}"
    out = Path(args.out) / time.strftime("%Y%m%d-%H%M%S")
    files = write_seat_files(out / "cameras", [(name, pose)], sim)
    print(json.dumps({"court_pose": pose.to_dict(), "alignment_rms": sim.rms_error, "files": files}, indent=2))


def _stamp_dir(root: str) -> Path:
    """Make a timestamped output folder.

    Args:
        root: Parent folder.

    Returns:
        The new folder.
    """
    out = Path(root) / time.strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    return out


def _run_path(args: argparse.Namespace) -> None:
    """Handle `path`: write per-frame cameras for one seat, or a bullet-time move between two.

    Writes path.json (for `render`) and a COLMAP folder (to preview in SuperSplat).

    Args:
        args: Parsed command-line options.
    """
    from .colmap import write_colmap
    from .paths import bullet_time_path, fixed_seat_path

    chart = load_chart()
    sim = load_landmarks(args.landmarks, chart) if args.landmarks else Similarity.identity()
    a = seat_to_court_pose(args.section, args.row, 0.5, args.look_at, chart)
    if args.to_section:
        b = seat_to_court_pose(args.to_section, args.to_row or args.row, 0.5, args.to_look_at or args.look_at, chart)
        label = f"bullet_sec{a.section}{a.row}_to_sec{b.section}{b.row}"
        cams = bullet_time_path(a, b, sim, args.frames, args.lift, label)
    else:
        label = f"sec{a.section}_row{a.row}_play"
        cams = fixed_seat_path(a, sim, label, args.frames)
    out = _stamp_dir(args.out) / label
    write_colmap(out, cams if args.to_section else cams[:1])
    (out / "path.json").write_text(json.dumps(cams), encoding="utf-8")
    print(json.dumps({"frames": len(cams), "path": str(out / "path.json"), "colmap": str(out / "images.txt")}, indent=2))


def _run_capture(args: argparse.Namespace) -> None:
    """Handle the capture commands: join, sync, plates, take, masks, walkaround, calibrate, tripods.

    Args:
        args: Parsed command-line options.
    """
    from .capture import frames, masks
    from .capture.media import camera_clips
    from .capture.sync import SyncReport, sync_clips

    if args.cmd == "sync":
        positions = None
        if args.tripods:
            if not args.source:
                raise SystemExit("--tripods needs --source X Y Z (where the clap happened)")
            data = json.loads(Path(args.tripods).read_text(encoding="utf-8"))
            positions = {k: v["court_position"] for k, v in data["cameras"].items()}
        clips = camera_clips(args.clips)
        report = sync_clips(clips, args.reference, tuple(args.search), args.events, positions, args.source)
        report.save(args.out)
        for c in report.cameras:
            flag = "" if c.status == "ok" else "  <-- " + "; ".join(c.notes)
            print(f"{c.name}  offset {c.offset_s:+.4f} s  flash {c.flash_offset_s}  {c.status}{flag}")
        print(f"events in {report.reference}: {report.events_s}  flash: {report.flash_s}\nsaved {args.out}")
    elif args.cmd == "plates":
        print(json.dumps(frames.extract_plates(SyncReport.load(args.sync), args.start, args.duration,
                                               args.out, args.width), indent=2))
    elif args.cmd == "take":
        m = frames.extract_take(SyncReport.load(args.sync), args.start, args.duration, args.out,
                                args.width, args.format)
        for name, c in m["cameras"].items():
            print(f"{name}: {c['frames']} frames, timing error {c['timing_error_ms']:+.1f} ms")
    elif args.cmd == "masks":
        print(json.dumps(masks.write_masks(args.take, args.threshold, args.grow), indent=2))
        print(f"check the previews in {Path(args.take) / 'masks'}")
    elif args.cmd == "walkaround":
        kept = frames.extract_walkaround(args.clips, args.out, args.every, args.width)
        print(f"kept {len(kept)} sharp stills in {args.out}")
    elif args.cmd == "join":
        from .capture.gopro import find_recordings, join_chapters, pick_recording

        recordings = find_recordings(args.card)
        number = pick_recording(recordings, args.recording)
        chapters = recordings[number]
        out = join_chapters(chapters, args.out)
        others = [n for n in recordings if n != number]
        print(f"recording {number}: joined {len(chapters)} chapter(s) -> {out}")
        if others:
            print(f"also on this card (not used): {others}; pass --recording to pick one of these instead")
    elif args.cmd == "calibrate":
        from .capture.calibrate import lens_groups, load_rig, prepare_workspace, run_colmap

        plates = {p.stem: str(p) for p in sorted(Path(args.plates).glob("*.png"))}
        walk = sorted(str(p) for p in Path(args.walk).glob("*.jpg"))
        groups = lens_groups(load_rig(args.rig))
        prepare_workspace(args.work, walk, plates, groups)
        for g in sorted(set(groups.values())):
            print(f"lens group {g}: {', '.join(n for n in sorted(groups) if groups[n] == g)}")
        print(f"COLMAP model: {run_colmap(args.work, args.camera_model, args.matcher)}")
    elif args.cmd == "tripods":
        from .capture.calibrate import save_report, tripod_report

        sim = load_landmarks(args.landmarks, load_chart())
        from .capture.calibrate import load_rig

        expected = sorted(load_rig(args.rig))
        report = tripod_report(args.model, sim, expected)
        save_report(report, args.out)
        for name, c in report["cameras"].items():
            print(f"{name}: court {c['court_position']}  height {c['height_m']} m")
        if report["missing"]:
            print(f"NOT FOUND: {report['missing']}  (re-shoot the walk-around near these cameras)")
        print(f"alignment error {sim.rms_error:.3f} scan units; saved {args.out}")


def _run_render(args: argparse.Namespace) -> None:
    """Handle `render`: draw a camera path from splats, then encode an MP4.

    Args:
        args: Parsed command-line options.
    """
    from .capture.frames import encode_video
    from .render import render_path

    cams = json.loads(Path(args.cameras).read_text(encoding="utf-8"))
    n = render_path(cams, args.out, args.static, args.frames_dir, args.width, args.height,
                    args.fov, freeze_frame=args.freeze)
    video = encode_video(args.out, Path(args.out).with_suffix(".mp4"), args.fps)
    print(f"rendered {n} frames -> {video}")


def main() -> None:
    """Entry point: load the API key from .env, parse the command, and run it."""
    load_dotenv()
    args = _build_parser().parse_args()

    if args.cmd == "chart":
        print(render_chart(args.out))
    elif args.cmd == "pose":
        _run_pose(args)
    elif args.cmd == "agent":
        from .agent import run_agent  # imported here so `chart` and `pose` work without the API package configured
        run_agent(args.requests, args.landmarks, args.out, args.drift)
    elif args.cmd == "verify":
        from .agent import verify_render
        print(verify_render(args.image, args.request))
    elif args.cmd == "path":
        _run_path(args)
    elif args.cmd == "render":
        _run_render(args)
    else:
        _run_capture(args)


if __name__ == "__main__":
    main()
