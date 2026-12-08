"""Camera 7's real frames for the side-by-side, with anything outside the play area blurred
(people walking past the fence, moving trees): raw change mask minus the cleaned player mask."""
import numpy as np
from PIL import Image, ImageFilter
raw = np.load("play1/raw_cam07.npy")
def grow(m, r):
    k = 2 * r + 1; p = np.pad(m.astype(np.float32), r)
    c = np.pad(np.cumsum(np.cumsum(p, 0), 1), ((1, 0), (1, 0)))
    return (c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]) > 0
for i in range(40, 231):
    W = 720
    r = np.unpackbits(raw[i], axis=-1)[:, :W].astype(bool)
    f = np.asarray(Image.open(f"play1/masks720/cam07/{i:06d}.png")) > 0
    other = grow(r & ~grow(f, 6), 10)
    im = Image.open(f"play1/frames/cam07/{i:06d}.jpg").convert("RGB")
    if other.any():
        bl = im.filter(ImageFilter.GaussianBlur(14))
        m = Image.fromarray((other * 255).astype(np.uint8)).resize(im.size, Image.BILINEAR)
        im = Image.composite(bl, im, m)
    im.save(f"demo_v2/real07/{i:06d}.jpg", quality=92)
print("done")
