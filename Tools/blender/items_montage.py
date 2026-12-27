#!/usr/bin/env python3
"""Joins the tiles of items_render.py into one labelled picture.

usage: items_montage.py <tile folder> <out.png> [--cols N] [name ...]
"""
import glob
import json
import os
import sys

from PIL import Image, ImageDraw

args = sys.argv[1:]
cols = None
if "--cols" in args:
    i = args.index("--cols")
    cols = int(args[i + 1])
    del args[i:i + 2]
folder, out, names = args[0], args[1], args[2:]
if not names:
    names = sorted({os.path.basename(p).split("__")[0] for p in glob.glob(os.path.join(folder, "*__*.png"))})
tris = json.load(open(os.path.join(folder, "tris.json"))) if os.path.exists(os.path.join(folder, "tris.json")) else {}
rows = []
for n in names:
    # Tiles in the order they were rendered.
    rows.append((n, sorted(glob.glob(os.path.join(folder, n + "__*.png")), key=os.path.getmtime)))
w, h = Image.open(rows[0][1][0]).size
cells = [(n, p) for n, ps in rows for p in ps] if cols else None
cols = cols or max(len(p) for _, p in rows)
if cells is None:
    cells = []
    for n, ps in rows:
        cells += [(n, p) for p in ps] + [None] * (cols - len(ps))
R = (len(cells) + cols - 1) // cols
im = Image.new("RGB", (cols * w, R * h), (20, 20, 22))
d = ImageDraw.Draw(im)
for i, c in enumerate(cells):
    if c is None:
        continue
    x, y = i % cols * w, i // cols * h
    im.paste(Image.open(c[1]).convert("RGB"), (x, y))
    tag = os.path.basename(c[1])[:-4].split("__")[1]
    lod = int(tag.split("_")[-1])
    t = tris.get(c[0], [])
    d.text((x + 6, y + 4), f"{c[0]}  {tag}  {t[lod] if lod < len(t) else ''}", fill=(255, 255, 255))
im.save(out)
