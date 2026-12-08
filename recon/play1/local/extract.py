"""Extract Play 1 from every camera: same instants, every 2nd frame (29.97 fps), 1440 wide."""
import json, subprocess, sys
from pathlib import Path
FPS = 60000 / 1001
START, N = 248.0, 285            # reference (camera 4) time, frames at 29.97 fps
FILES = {"cam01": "GX010004", "cam02": "GX010002", "cam03": "GX010004", "cam04": "GX010003",
         "cam05": "GX010002", "cam06": "GX010002", "cam07": "GX010003", "cam08": "GX010002"}
OFFS = {"cam01": -25.5727, "cam02": -165.4405, "cam03": -59.5566, "cam04": 0.0,
        "cam05": -141.2478, "cam06": -154.1172, "cam07": -111.9707, "cam08": -0.2072}
out = Path("../work/play1/frames"); out.mkdir(parents=True, exist_ok=True)
man = Path("../work/play1/manifest.json")
info = json.loads(man.read_text()) if man.exists() else {"ref_start_s": START, "frames": N, "fps": FPS / 2, "cameras": {}}
for cam in sys.argv[1:]:
    t = START + OFFS[cam]
    idx = round(t * FPS); seek = idx / FPS
    d = out / cam; d.mkdir(exist_ok=True)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{seek - 0.5 / FPS:.5f}", "-i",
                    f"{cam}/DCIM/100GOPRO/{FILES[cam]}.MP4", "-an",
                    "-vf", "select='not(mod(n\\,2))',scale=1440:-2:flags=lanczos", "-vsync", "0",
                    "-frames:v", str(N), "-q:v", "2", "-start_number", "0", str(d / "%06d.jpg")], check=True)
    n = len(list(d.glob("*.jpg")))
    info["cameras"][cam] = {"clip": FILES[cam], "first_frame_index": idx, "timing_error_ms": round((seek - t) * 1000, 2), "frames": n}
    print(cam, n, "frames, timing error", round((seek - t) * 1000, 2), "ms", flush=True)
man.write_text(json.dumps(info, indent=1))
