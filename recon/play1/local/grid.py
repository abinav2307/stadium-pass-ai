import sys, numpy as np
from PIL import Image
a,b=int(sys.argv[1]),int(sys.argv[2])
for i in range(a,b):
    S=Image.new('RGB',(1920,720))
    for k in range(8):
        c=f"cam{k+1:02d}"; im=Image.open(f"frames/{c}/{i:06d}.jpg"); im.draft("RGB",(720,540))
        im=im.convert("RGB").resize((720,540 if k<5 else 405)); t=np.asarray(im).copy()
        m=np.asarray(Image.open(f"masks720/{c}/{i:06d}.png"))>0
        t[m]=(0.5*t[m]+0.5*np.array([255,0,160])).astype(np.uint8)
        S.paste(Image.fromarray(t).resize((480,360)),((k%4)*480,(k//4)*360))
    S.save(f"grid/{i:06d}.jpg",quality=88)
