"""Empty-court plates at native resolution: median of 15 frames between reference 176 s and 206 s."""
import subprocess, sys, tempfile
from pathlib import Path
import numpy as np
from PIL import Image
FILES = {"cam01": "GX010004", "cam02": "GX010002", "cam03": "GX010004", "cam04": "GX010003",
         "cam05": "GX010002", "cam06": "GX010002", "cam07": "GX010003", "cam08": "GX010002"}
OFFS = {"cam01": -25.5727, "cam02": -165.4405, "cam03": -59.5566, "cam04": 0.0,
        "cam05": -141.2478, "cam06": -154.1172, "cam07": -111.9707, "cam08": -0.2072}
out = Path("../work/play1_full/plates"); out.mkdir(parents=True, exist_ok=True)
for cam in sys.argv[1:]:
    with tempfile.TemporaryDirectory() as td:
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{176 + OFFS[cam]:.3f}", "-i", f"{cam}/DCIM/100GOPRO/{FILES[cam]}.MP4",
                        "-an", "-vf", "fps=0.5", "-frames:v", "15", f"{td}/%02d.png"], check=True)
        ims = [np.asarray(Image.open(p).convert("RGB")) for p in sorted(Path(td).glob("*.png"))]
        st = np.stack(ims); plate = np.empty_like(st[0])
        for r in range(0, st.shape[1], 256):
            plate[r:r + 256] = np.median(st[:, r:r + 256], 0).astype(np.uint8)
        Image.fromarray(plate).save(out / f"{cam}.png")
        print(cam, len(ims), "frames ->", plate.shape, flush=True)
