"""Several close-ups side by side, drawn on the processor:
    python3 sheet.py out.png cos 1000x1400 "q//0,0,1,1,0.5" "back/run_f:0.2" "faceq//0,0,1,1,0.5" "side/emote_wave:1.0/0,0,1,0.6,0.5"
Each picture is view/clip:second/x0,y0,x1,y1,scale. The crop is a share of the size given, so a large size with a small crop is a magnifying glass.
Views: q front side back face faceq bust feet, game (the player's camera). The result lies in the preview folder (printed)."""
import os
import subprocess
import sys

from PIL import Image

import paths

out, skin, size = sys.argv[1:4]
pics = []
for i, a in enumerate(sys.argv[4:]):
    view, clip, crop = (a.split("/") + ["", ""])[:3]
    tmp = f"_{os.getpid()}_{i}.png"
    cmd = [sys.executable, os.path.join(paths.HERE, "look.py"), "--views", view, "--size", size, "--out", tmp]
    cmd += ["--clip", clip] if clip else []
    cmd += ["--crop", ",".join(crop.split(",")[:4])] if crop else []
    r = subprocess.run(cmd + [skin], capture_output=True, text=True)
    if r.returncode:
        sys.exit(r.stderr[-800:])
    p = os.path.join(paths.PREVIEW, tmp)
    im = Image.open(p).convert("RGB")
    os.remove(p)
    if crop:
        k = float(crop.split(",")[4])
        im = im.resize((int(im.width * k), int(im.height * k)), Image.LANCZOS)
    pics.append(im)
sheet, x = Image.new("RGB", (sum(p.width + 4 for p in pics), max(p.height for p in pics)), "white"), 0
for p in pics:
    sheet.paste(p, (x, 0))
    x += p.width + 4
sheet.save(os.path.join(paths.PREVIEW, out))
print(os.path.join(paths.PREVIEW, out), sheet.size)
